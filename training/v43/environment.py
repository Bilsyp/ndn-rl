"""
environment.py — AbrEnvV43: environment ABR berbasis aset video nyata.

Beda dari V42:
  * Unduhan = ukuran segmen NYATA (video [+ audio]) dari media_assets, bukan BITRATE x 5 dtk.
  * Buffer bertambah sebesar durasi segmen NYATA (4.835–5.035 dtk).
  * Episode = playback penuh 47 segmen. Segmen terakhir selesai -> terminated=True (bukan truncation).
  * Posisi awal acak (non-startup) punya indeks segmen konsisten; warmup memakai segmen sebelum posisi itu.
  * Dua mode trace: "scaled" (rescale rata-rata, seperti V42) dan "native" (apa adanya).
Observation (6 fitur), estimator, link, dan governor identik V42.
"""
import copy
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import config as cfg
from .estimator import BandwidthEstimator, compute_trend
from .governor import apply_gov_mode, shadow_flags
from .media_assets import MediaAssets
from .network import NetworkLink, prepare_trace
from .reward import compute_reward


class AbrEnvV43(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, traces, gov_mode="full", reward_mode="r1", assets=None, scale_mode="scaled",
                 episode_mode="train", rebuf_penalty=cfg.REBUF_PENALTY, veto_penalty=False,
                 r2_weight=cfg.R2_BUFFER_WEIGHT, gov_opts=None, log_counterfactual=False,
                 log_shadow=False):
        """
        gov_mode     : full | panic | none
        reward_mode  : r0 | r1 | r2
        scale_mode   : scaled (default training) | native
        episode_mode : "train" -> startup acak (STARTUP_PROB) / mid-start acak; "full" -> selalu playback penuh dari awal.
        gov_opts     : opsi ablasi governor (lihat governor.governor); None = governor V42 persis. Hanya untuk evaluasi.
        log_counterfactual : tambahkan info["stall_if_240p"] (stall pada langkah ini seandainya level 0 dipilih,
                             simulasi link yang sama dari titik waktu yang sama). Satu simulasi unduhan ekstra per langkah.
        log_shadow   : catat `shadow_*` = apakah tiap aturan governor AKAN campur tangan pada usulan ini
                       (dievaluasi terpisah, tidak dieksekusi). Bermakna terutama pada run G0 (tanpa governor).
        """
        super().__init__()
        assert traces, "List trace kosong"
        assert gov_mode in ("full", "panic", "none")
        assert reward_mode in cfg.REWARD_MODES
        assert scale_mode in cfg.SCALE_MODES and episode_mode in ("train", "full")
        self.traces = traces
        self.gov_mode = gov_mode
        self.reward_mode = reward_mode
        self.scale_mode = scale_mode
        self.episode_mode = episode_mode
        self.rebuf_penalty = rebuf_penalty
        self.veto_penalty = veto_penalty
        self.r2_weight = r2_weight
        self.gov_opts = gov_opts
        self.log_counterfactual = log_counterfactual
        self.log_shadow = log_shadow
        self.assets = assets or MediaAssets()
        self.ladder = self.assets.nominal_mbps          # referensi bitrate (governor, reward, heuristik)
        self.num_segments = self.assets.num_segments
        self.observation_space = spaces.Box(0.0, 1.0, shape=(cfg.OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(cfg.NUM_ACTIONS)

    # ---- observation ----------------------------------------------------------
    def _est_mbps(self):
        return self.bw.get_estimate() / 1e6

    def _obs(self):
        b = self.buffer
        buffer_norm = np.clip(b / cfg.BUFFER_CAP, 0.0, 1.0) ** 2
        tp_norm = np.clip(self._est_mbps() / cfg.SCALE_TARGET_MBPS, 0.0, 1.0)
        last_norm = self.last_idx / (cfg.NUM_ACTIONS - 1)
        safety = np.clip(max(0.0, b - cfg.SAFETY_LIMIT) / cfg.SAFETY_RANGE, 0.0, 1.0)
        vol = self.bw.volatility()
        trend_norm = np.clip((compute_trend(self.tp_history) + cfg.TREND_RANGE) / (2 * cfg.TREND_RANGE), 0.0, 1.0)
        return np.array([buffer_norm, tp_norm, last_norm, safety, vol, trend_norm], dtype=np.float32)

    # ---- unduhan --------------------------------------------------------------
    def _download(self, action, segment):
        megabits = self.assets.segment_megabits(action, segment)
        dt = self.link.download(megabits)
        self.bw.add_sample(dt * 1000.0, megabits * 1e6 / 8.0)
        seg_tp = megabits / dt
        self.tp_history.append(seg_tp)
        return dt, seg_tp

    def _loads(self, seg, seg_dur):
        """Beban aktual (Mbps) tiap level untuk segmen `seg`; None bila tak ada yang memerlukannya."""
        need = self.log_shadow or (self.gov_opts and (
            self.gov_opts.get("margin_load") == "actual" or self.gov_opts.get("buffer_load") == "actual"
            or self.gov_opts.get("predstall") is not None))
        if not need:
            return None
        return np.array([self.assets.segment_megabits(a, seg) / seg_dur for a in range(cfg.NUM_ACTIONS)])

    def preview_governor(self, action):
        """Hasil governor untuk usulan `action` pada state SEKARANG, tanpa mengubah environment
        (state cooldown/hyst disalin). Dipakai evaluasi memoization untuk membandingkan aksi cache vs aksi segar."""
        target_idx = int(np.clip(np.asarray(action).item(), 0, cfg.NUM_ACTIONS - 1))
        seg_dur = self.assets.duration(self.segment)
        state = copy.deepcopy(self.gov_state)
        return apply_gov_mode(self.gov_mode, self.ladder, seg_dur, self.buffer, target_idx, self.last_idx,
                              self._est_mbps(), self.bw.volatility(), compute_trend(self.tp_history),
                              self.gov_opts, self._loads(self.segment, seg_dur), state)

    # ---- gym API --------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}

        trace_idx = options.get("trace_idx", int(rng.integers(len(self.traces))))
        name, raw = self.traces[trace_idx % len(self.traces)]
        scale_mode = options.get("scale_mode", self.scale_mode)
        target_mean = options.get("target_mean")
        if scale_mode == "scaled" and target_mean is None:
            target_mean = float(rng.uniform(*cfg.TRACE_MEAN_RANGE))
        mbps = prepare_trace(raw, scale_mode, target_mean)
        if "start_t" in options:                       # offset awal eksplisit (evaluasi multi-offset)
            start_t = float(options["start_t"])
        elif "trace_idx" in options or self.episode_mode == "full":
            start_t = 0.0
        else:
            start_t = float(rng.uniform(0, len(mbps)))

        self.gov_state = {"cooldown_left": 0, "held_down": False} if (
            self.gov_opts and ("cooldown" in self.gov_opts or "hyst" in self.gov_opts)) else None
        self.link = NetworkLink(mbps, start_t)
        self.bw = BandwidthEstimator()
        self.tp_history = deque(maxlen=cfg.TREND_WINDOW)
        self.step_count = 0

        if self.episode_mode == "full":
            startup = options.get("startup", True)
        else:
            startup = options.get("startup", bool(rng.random() < cfg.STARTUP_PROB))

        if startup:
            self.segment = int(options.get("start_segment", 0))
            self.buffer = 0.0
            self.last_idx = 0
        else:
            hi = self.num_segments - cfg.MID_START_MIN_REMAINING
            self.segment = int(options.get("start_segment", rng.integers(cfg.MID_START_MIN_SEGMENT, hi + 1)))
            self.last_idx = int(rng.integers(cfg.NUM_ACTIONS))
            self.buffer = float(rng.uniform(cfg.PANIC_THRESHOLD, cfg.BUFFER_CAP))
            for k in range(max(0, self.segment - cfg.WARMUP_SEGMENTS), self.segment):
                self._download(self.last_idx, k)
        self.is_startup = startup

        return self._obs(), {"trace": name, "target_mean": target_mean, "scale_mode": scale_mode,
                             "start_segment": self.segment}

    def step(self, action):
        target_idx = int(np.clip(np.asarray(action).item(), 0, cfg.NUM_ACTIONS - 1))
        prev_idx = self.last_idx
        buffer = self.buffer
        seg = self.segment
        seg_dur = self.assets.duration(seg)

        est_mbps = self._est_mbps()
        vol = self.bw.volatility()
        trend = compute_trend(self.tp_history)

        loads = self._loads(seg, seg_dur)
        g = apply_gov_mode(self.gov_mode, self.ladder, seg_dur, buffer, target_idx, prev_idx,
                           est_mbps, vol, trend, self.gov_opts, loads, self.gov_state)
        exec_idx = g["executed_idx"]
        panic = g["panic"]
        vetoed = g["is_vetoed"] and not panic
        violated = g["violated"]

        shadow = None
        if self.log_shadow:
            shadow = shadow_flags(self.ladder, seg_dur, buffer, target_idx, prev_idx, est_mbps, vol, trend, loads)
        t_before = self.link.t
        dt, seg_tp = self._download(exec_idx, seg)
        stall_cf = None
        if self.log_counterfactual:
            cf_dt = NetworkLink(self.link.mbps, t_before).download(self.assets.segment_megabits(0, seg))
            stall_cf = 0.0 if self.is_startup else max(0.0, cf_dt - buffer)

        stall = max(0.0, dt - buffer)
        new_buffer = max(0.0, buffer - dt) + seg_dur
        if new_buffer > cfg.BUFFER_CAP:
            self.link.idle(new_buffer - cfg.BUFFER_CAP)
            new_buffer = cfg.BUFFER_CAP
        counted_stall = 0.0 if self.is_startup else stall
        startup_delay = dt if self.is_startup else 0.0

        reward, parts = compute_reward(
            self.reward_mode, ladder=self.ladder, exec_idx=exec_idx, prev_idx=prev_idx,
            new_buffer=new_buffer, dt=dt, seg_duration=seg_dur, stall_s=counted_stall, volatility=vol,
            vetoed=vetoed, violated=violated, rebuf_penalty=self.rebuf_penalty,
            veto_penalty=self.veto_penalty, r2_weight=self.r2_weight)

        self.buffer = new_buffer
        self.last_idx = exec_idx
        self.is_startup = False
        self.step_count += 1
        self.segment += 1
        terminated = self.segment >= self.num_segments     # akhir video = terminal state asli

        info = {
            "segment": seg, "seg_duration": seg_dur,
            "estimate_before": est_mbps, "megabits": self.assets.segment_megabits(exec_idx, seg),
            "hold_checked": g["hold_checked"], "cooldown_blocked": g["cooldown_blocked"],
            "hyst_blocked": g["hyst_blocked"], "predstall_capped": g["predstall_capped"],
            "buffer": new_buffer, "buffer_before": buffer,
            "bitrate": float(self.ladder[exec_idx]),        # nominal MPD (Mbps) -> dasar QoE
            "effective_mbps": self.assets.segment_megabits(exec_idx, seg) / seg_dur,
            "prev_idx": prev_idx, "target_idx": target_idx, "exec_idx": exec_idx,
            "is_vetoed": vetoed, "clamped": g["clamped"], "down_clamped": g["down_clamped"],
            "veto_margin": vetoed and violated["margin"], "veto_buffer": vetoed and violated["buffer"],
            "veto_trend": vetoed and violated["trend"], "buffer_req": g["buffer_req"], "panic": panic,
            "stalling": counted_stall, "startup_delay": startup_delay, "download_time": dt,
            "segment_tp": seg_tp, "estimate_mbps": self._est_mbps(), "volatility": vol, "trend": trend,
            "reward_breakdown": parts,
        }
        if stall_cf is not None:
            info["stall_if_240p"] = stall_cf
        if shadow is not None:
            info.update({f"shadow_{k}": v for k, v in shadow.items()})
        return self._obs(), reward, terminated, False, info
