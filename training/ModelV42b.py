"""
ModelV42b — V42 dilatih di level NATIVE trace (peak 5.1 Mbps, tanpa rescale mean)
=============================================================================
Basis V42b = V42 PERSIS (obs, link, estimator EWMA, reward, governor V41c,
hyperparameter PPO, harness ablation, export ONNX). Yang berubah cuma satu hal:

  LEVEL BANDWIDTH SAAT TRAINING
    V42  : tiap episode trace di-rescale ke mean acak U(0.5, 4.5) Mbps
           -> bentuk trace dipakai, level absolutnya ditimpa
    V42b : trace dipakai APA ADANYA (native) dari hasil convert_scaled_traces
           (peak 5.1 Mbps, smoothing 3s) -> sama dengan yang diputar emulasi browser

  Jadi dunia training V42b == dunia emulasi web app. Pertanyaan eksperimennya:
  apakah model yang dilatih di distribusi persis emulasi lebih bagus di kondisi
  itu, dan seberapa jauh dia kehilangan generalisasi di level lain (2.5-4.5,
  stress 1.5/0.8) dibanding V42.

Evaluasi
  Skenario: native (BARU, == emulasi browser) + 2.5 / 3.5 / 4.5 + stress_1.5 / stress_0.8
  (skenario non-native tetap pakai rescale mean, identik V42 -> bisa dibandingkan).

  Spec "model@mode" sama seperti V42, plus model referensi V42:
      gov, pure, gov@nogov, rate@gov     model V42b (atau rate-based)
      v42-gov, v42-pure                  model V42 dari REF_MODEL_ROOT,
                                         dievaluasi di env & test trace YANG SAMA
      v42-gov@nogov                      dst, format @mode tetap berlaku

  PENTING: test trace harus folder hasil scaling (peak <= ~5.1). Kalau folder
  yang kebaca masih trace mentah (puluhan Mbps), script kasih peringatan.

Penamaan:  v42b_{variant}_s{seed}
    models/v42b/v42b_gov_s42/final.zip, best/best_model.zip, vecnormalize.pkl
    models/v42b/deploy/v42b_gov_s42.onnx + v42b_gov_s42_contract.json
  Kontrak obs/aksi identik V42 -> ONNX bisa langsung dipakai abr-ndnv6.js.

Cara jalan:
    python training/ModelV42b.py train  --variants gov pure --seeds 42
    python training/ModelV42b.py eval   --specs gov pure v42-gov v42-pure rate@gov --seeds 42
    python training/ModelV42b.py export --variants gov pure --seeds 42
    python training/ModelV42b.py all    --variants gov pure --seeds 42

    Override folder trace (opsional):
    python training/ModelV42b.py all --train-dir PATH --test-dir PATH
=============================================================================
"""

import os
import json
import shutil
import argparse
from collections import deque

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.utils import set_random_seed


# =============================================================================
# KONTRAK SIM <-> JS  (identik V42/V41c; WAJIB sama dengan abr-ndnv6.js)
# =============================================================================
MODEL_VERSION = "v42b"
BASE_VERSION = "v42"
REF_VERSION = "v42"            # model referensi untuk perbandingan

BITRATES = [0.55, 0.95, 1.67, 3.40]   # Mbps -> 240p, 360p, 480p, 720p
NUM_ACTIONS = len(BITRATES)

SEGMENT_DURATION = 5.0
BUFFER_CAP = 30.0
SCALE_TARGET_MBPS = 5.1
SAFETY_LIMIT = 15.0
SAFETY_RANGE = 15.0

EWMA_FAST_HALFLIFE = 2.0
EWMA_SLOW_HALFLIFE = 5.0
EWMA_DEFAULT_BPS = 500_000
EWMA_MIN_TOTAL_BYTES = 128_000
EWMA_MIN_BYTES = 16_000
EWMA_MIN_DELAY_MS = 50

TREND_WINDOW = 10
TREND_RANGE = 0.5

# ---- Governor V41c (tidak berubah) ------------------------------------------
PANIC_THRESHOLD = 5.1
GOV_MAX_UP_STEP = 1
GOV_SAFETY_FACTOR = 2.0
GOV_VOL_CAP = 0.8
GOV_MARGIN_RATIO_MIN = 1.0
GOV_MARGIN_RATIO_MAX = 1.3
GOV_MARGIN_BUF_LO = 15.0
GOV_MARGIN_BUF_HI = 30.0
GOV_MAX_DOWN_STEP = 1
GOV_DOWN_FREE_BUFFER = 10.0
GOV_TREND_REL_MIN = -0.05
GOV_EST_FLOOR = 0.1

GATES = ["margin", "buffer", "trend"]

OBS_ORDER = ["bufferNorm", "tpNorm", "lastBrNorm", "safetyNorm", "volatility", "trendNorm"]
OBS_DIM = len(OBS_ORDER)

# =============================================================================
# SIMULASI JARINGAN
# =============================================================================
PACKET_SIZE_BITS = 1500 * 8
LINK_EFFICIENCY = 0.95
REQUEST_RTT_S = 0.08
TP_FLOOR_MBPS = 0.1
STARTUP_PROB = 0.3
WARMUP_SEGMENTS = 3
MAX_STEPS = 100

# V42b: level training. "native" = trace apa adanya (peak 5.1).
#       "rescale" = perilaku V42 (mean acak dari TRACE_MEAN_RANGE).
TRAIN_LEVEL = "native"
TRACE_MEAN_RANGE = (0.5, 4.5)   # hanya dipakai kalau TRAIN_LEVEL == "rescale"
TRACE_PEAK_WARN_MBPS = 6.0      # peak di atas ini -> kemungkinan folder trace mentah

VETO_PENALTY = {"margin": 0.5, "buffer": 0.7, "trend": 0.3}

# =============================================================================
# TRAINING (identik V42)
# =============================================================================
NUM_CPU = 4
TOTAL_STEPS = 2_000_000
VAL_FRACTION = 0.15
GAMMA = 0.99
SPLIT_SEED = 42
DEFAULT_SEEDS = [42]
EVAL_RESET_SEED = 1234

# Folder trace HASIL SCALING (output convert_scaled_traces.ipynb), dibagi train/test
# dengan pembagian file yang sama seperti V42.
TRAIN_DIR = "./traces_folder/scaled_traces/train_traces"
TEST_DIR = "./traces_folder/scaled_traces/test_traces"
MODEL_ROOT = "./models/v42b"
REF_MODEL_ROOT = "./models/v42"
DEPLOY_DIR = os.path.join(MODEL_ROOT, "deploy")
LOG_ROOT = "./logs/rl_logs_v42b"
RESULT_DIR = os.path.join(LOG_ROOT, "results")

# =============================================================================
# VARIAN & SPESIFIKASI EVALUASI
# =============================================================================
GOV_MODES = ("full", "panic", "none")
VARIANTS = {"gov": "full", "pure": "none", "panic": "panic"}
EVAL_MODE_TOKENS = {"gov": "full", "nogov": "none", "panic": "panic"}
REF_PREFIX = f"{REF_VERSION}-"           # "v42-gov" -> model V42 varian gov
DEFAULT_TRAIN_VARIANTS = ["gov", "pure"]
DEFAULT_EVAL_SPECS = ["gov", "pure", "v42-gov", "v42-pure", "rate@gov"]

# (label, target_mean, stress); target_mean None = native
EVAL_SCENARIOS = [
    ("native", None, False),
    ("2.5", 2.5, False),
    ("3.5", 3.5, False),
    ("4.5", 4.5, False),
    ("stress_1.5", 1.5, True),
    ("stress_0.8", 0.8, True),
]
PLOT_SCENARIOS = ["native", "stress_1.5"]

REBUF_PENALTY = max(BITRATES)
SMOOTH_PENALTY = 1.0

SPEC_COLORS = {"gov": "black", "pure": "crimson", "gov@nogov": "darkorange",
               "rate@gov": "steelblue", "panic": "purple",
               "v42-gov": "gray", "v42-pure": "lightcoral", "v42-gov@nogov": "navajowhite"}

# Pasangan head-to-head yang dicetak kalau dua-duanya ada
H2H_PAIRS = [("gov", "pure"), ("gov", "v42-gov"), ("pure", "v42-pure")]


def run_name(variant, seed, version=MODEL_VERSION):
    return f"{version}_{variant}_s{seed}"


def run_dir(variant, seed, root=None, version=MODEL_VERSION):
    return os.path.join(root or MODEL_ROOT, run_name(variant, seed, version))


def resolve_model_path(variant, seed, root=None, version=MODEL_VERSION):
    """Model untuk eval/deploy: best (validasi) kalau ada, kalau tidak final. Tanpa .zip."""
    d = run_dir(variant, seed, root, version)
    best = os.path.join(d, "best", "best_model")
    final = os.path.join(d, "final")
    if os.path.exists(best + ".zip"):
        return best
    if os.path.exists(final + ".zip"):
        return final
    return None


# =============================================================================
# BANDWIDTH ESTIMATOR (identik V42 / JS)
# =============================================================================
class Ewma:
    def __init__(self, half_life):
        self.alpha = np.exp(np.log(0.5) / half_life)
        self.estimate = 0.0
        self.total_weight = 0.0

    def sample(self, weight, value):
        adj_alpha = self.alpha ** weight
        new_estimate = value * (1 - adj_alpha) + adj_alpha * self.estimate
        if np.isfinite(new_estimate):
            self.estimate = new_estimate
            self.total_weight += weight

    def get_estimate(self):
        zero_factor = 1 - self.alpha ** self.total_weight
        return self.estimate / zero_factor if zero_factor > 0 else 0.0


class BandwidthEstimator:
    def __init__(self):
        self.fast = Ewma(EWMA_FAST_HALFLIFE)
        self.slow = Ewma(EWMA_SLOW_HALFLIFE)
        self.bytes_sampled = 0

    def add_sample(self, duration_ms, num_bytes):
        if num_bytes < EWMA_MIN_BYTES:
            return
        duration_ms = max(duration_ms, EWMA_MIN_DELAY_MS)
        bandwidth_bps = 8000.0 * num_bytes / duration_ms
        weight = duration_ms / 1000.0
        self.bytes_sampled += num_bytes
        self.fast.sample(weight, bandwidth_bps)
        self.slow.sample(weight, bandwidth_bps)

    def get_estimate(self, default=EWMA_DEFAULT_BPS):
        if self.bytes_sampled < EWMA_MIN_TOTAL_BYTES:
            return default
        return min(self.fast.get_estimate(), self.slow.get_estimate())

    def volatility(self):
        if self.fast.total_weight == 0:
            return 0.0
        f, s = self.fast.get_estimate(), self.slow.get_estimate()
        return float(min(abs(f - s) / (s + 1e-6), 1.0))


def compute_trend(tp_history):
    if len(tp_history) < 2:
        return 0.0
    return (tp_history[-1] - tp_history[0]) / len(tp_history)


# =============================================================================
# GOVERNOR V41c (identik) + DISPATCH MODE
# =============================================================================
def buffer_requirement(target_idx, est_mbps, volatility):
    est_pessimistic = max(est_mbps * (1.0 - min(volatility, GOV_VOL_CAP)), GOV_EST_FLOOR)
    dl_pessimistic = BITRATES[target_idx] * SEGMENT_DURATION / est_pessimistic
    return PANIC_THRESHOLD + dl_pessimistic * GOV_SAFETY_FACTOR


def margin_ratio(buffer_s):
    t = (buffer_s - GOV_MARGIN_BUF_LO) / (GOV_MARGIN_BUF_HI - GOV_MARGIN_BUF_LO)
    t = min(max(t, 0.0), 1.0)
    return GOV_MARGIN_RATIO_MIN + t * (GOV_MARGIN_RATIO_MAX - GOV_MARGIN_RATIO_MIN)


def _passthrough(target_idx):
    return {
        "executed_idx": target_idx,
        "is_vetoed": False,
        "clamped": False,
        "down_clamped": False,
        "violated": {g: False for g in GATES},
        "panic": False,
        "buffer_req": -1.0,
    }


def governor(buffer_s, target_idx, current_idx, est_mbps, volatility, trend):
    """Governor V41c — acuan port ke JS (lihat docstring ModelV41c.governor)."""
    out = _passthrough(target_idx)

    if buffer_s <= PANIC_THRESHOLD:
        out.update(executed_idx=0, is_vetoed=target_idx > 0, panic=True)
        return out

    if target_idx < current_idx:
        if buffer_s < GOV_DOWN_FREE_BUFFER:
            return out
        lowest = current_idx - GOV_MAX_DOWN_STEP
        if target_idx < lowest:
            out.update(executed_idx=lowest, down_clamped=True)
        return out

    if target_idx == current_idx:
        return out

    proposed = min(target_idx, current_idx + GOV_MAX_UP_STEP)
    out["clamped"] = proposed != target_idx

    buffer_req = buffer_requirement(proposed, est_mbps, volatility)
    out["buffer_req"] = buffer_req

    margin_ok = BITRATES[proposed] <= est_mbps * margin_ratio(buffer_s)
    buffer_ok = buffer_s > buffer_req
    trend_ok = (trend / max(est_mbps, GOV_EST_FLOOR)) >= GOV_TREND_REL_MIN

    if margin_ok and buffer_ok and trend_ok:
        out["executed_idx"] = proposed
        return out

    out.update(
        executed_idx=current_idx,
        is_vetoed=True,
        violated={"margin": not margin_ok, "buffer": not buffer_ok, "trend": not trend_ok},
    )
    return out


def apply_gov_mode(mode, buffer_s, target_idx, current_idx, est_mbps, volatility, trend):
    """full = governor V41c | panic = hanya rem darurat | none = usulan dieksekusi apa adanya."""
    if mode == "full":
        return governor(buffer_s, target_idx, current_idx, est_mbps, volatility, trend)
    out = _passthrough(target_idx)
    if mode == "panic" and buffer_s <= PANIC_THRESHOLD:
        out.update(executed_idx=0, panic=True)
    return out


# =============================================================================
# TRACE & LINK
# =============================================================================
def load_mahimahi_trace(path):
    with open(path) as f:
        ts = np.array([float(line) for line in f if line.strip()])
    if ts.size == 0:
        return None
    seconds = (ts // 1000).astype(int)
    counts = np.bincount(seconds, minlength=seconds.max() + 1)
    return counts * PACKET_SIZE_BITS / 1e6


def load_traces(folder, verbose=False):
    traces = []
    if not os.path.isdir(folder):
        return traces
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".log"):
            continue
        try:
            mbps = load_mahimahi_trace(os.path.join(folder, name))
            if mbps is not None and mbps.mean() > 0:
                traces.append((name, mbps))
        except Exception as e:
            print(f"Gagal memproses {name}: {e}")
    if verbose:
        report_trace_levels(folder, traces)
    return traces


def report_trace_levels(folder, traces):
    """Cetak mean/peak tiap trace + peringatan kalau folder kelihatannya trace mentah."""
    if not traces:
        return
    means = np.array([t.mean() for _, t in traces])
    peaks = np.array([t.max() for _, t in traces])
    over = [n for (n, _), p in zip(traces, peaks) if p > TRACE_PEAK_WARN_MBPS]
    print(f"📈 {folder}: {len(traces)} trace | mean {means.min():.2f}-{means.max():.2f} "
          f"(rata2 {means.mean():.2f}) Mbps | peak {peaks.min():.2f}-{peaks.max():.2f} Mbps")
    if over:
        print(f"⚠️  {len(over)} trace punya peak > {TRACE_PEAK_WARN_MBPS} Mbps "
              f"(mis. {over[0]}). Ini kemungkinan BUKAN trace hasil scaling. "
              f"Cek --train-dir / --test-dir.")


def split_traces(traces, val_fraction, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(traces))
    n_val = max(1, int(len(traces) * val_fraction))
    val = [traces[i] for i in idx[:n_val]]
    train = [traces[i] for i in idx[n_val:]]
    return train, val


class NetworkLink:
    def __init__(self, mbps, start_t=0.0):
        self.mbps = mbps
        self.t = float(start_t)

    def _rate(self):
        raw = self.mbps[int(self.t) % len(self.mbps)]
        return max(TP_FLOOR_MBPS, raw) * LINK_EFFICIENCY

    def download(self, megabits):
        start = self.t
        self.t += REQUEST_RTT_S
        remaining = megabits
        while remaining > 1e-9:
            rate = self._rate()
            sec_left = np.floor(self.t) + 1.0 - self.t
            capacity = rate * sec_left
            if capacity >= remaining:
                self.t += remaining / rate
                remaining = 0.0
            else:
                remaining -= capacity
                self.t += sec_left
        return self.t - start

    def idle(self, seconds):
        self.t += seconds


# =============================================================================
# ENVIRONMENT
# =============================================================================
_TRAIN_DEFAULT = "train_default"


class AbrEnvV42b(gym.Env):
    """
    Identik AbrEnvV42 kecuali penentuan level bandwidth di reset():
      options["target_mean"] tidak diisi -> ikut TRAIN_LEVEL (V42b: native)
      options["target_mean"] = None      -> native (trace apa adanya)
      options["target_mean"] = angka     -> rescale ke mean itu (identik V42)
    """

    metadata = {"render_modes": []}

    def __init__(self, traces, gov_mode="full", max_steps=MAX_STEPS):
        super().__init__()
        assert traces, "List trace kosong"
        assert gov_mode in GOV_MODES, f"gov_mode harus salah satu {GOV_MODES}"
        self.traces = traces
        self.gov_mode = gov_mode
        self.max_steps = max_steps
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(NUM_ACTIONS)

    def _est_mbps(self):
        return self.bw.get_estimate() / 1e6

    def _obs(self):
        b = self.buffer
        buffer_norm = np.clip(b / BUFFER_CAP, 0.0, 1.0) ** 2
        tp_norm = np.clip(self._est_mbps() / SCALE_TARGET_MBPS, 0.0, 1.0)
        last_norm = self.last_idx / (NUM_ACTIONS - 1)
        safety = np.clip(max(0.0, b - SAFETY_LIMIT) / SAFETY_RANGE, 0.0, 1.0)
        vol = self.bw.volatility()
        trend_norm = np.clip((compute_trend(self.tp_history) + TREND_RANGE) / (2 * TREND_RANGE), 0.0, 1.0)
        return np.array([buffer_norm, tp_norm, last_norm, safety, vol, trend_norm], dtype=np.float32)

    def _download(self, idx):
        megabits = BITRATES[idx] * SEGMENT_DURATION
        dt = self.link.download(megabits)
        num_bytes = megabits * 1e6 / 8
        self.bw.add_sample(dt * 1000.0, num_bytes)
        seg_tp = megabits / dt
        self.tp_history.append(seg_tp)
        return dt, seg_tp

    def _resolve_level(self, raw, options, rng):
        tm = options.get("target_mean", _TRAIN_DEFAULT)
        if tm == _TRAIN_DEFAULT:
            tm = None if TRAIN_LEVEL == "native" else float(rng.uniform(*TRACE_MEAN_RANGE))
        if tm is None:
            return raw.copy(), float(raw.mean())
        return raw * (tm / max(raw.mean(), 1e-9)), float(tm)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}

        trace_idx = options.get("trace_idx", int(rng.integers(len(self.traces))))
        name, raw = self.traces[trace_idx % len(self.traces)]
        mbps, target_mean = self._resolve_level(raw, options, rng)
        start_t = 0.0 if "trace_idx" in options else float(rng.uniform(0, len(mbps)))

        self.link = NetworkLink(mbps, start_t)
        self.bw = BandwidthEstimator()
        self.tp_history = deque(maxlen=TREND_WINDOW)
        self.step_count = 0

        startup = options.get("startup", bool(rng.random() < STARTUP_PROB))
        if startup:
            self.buffer = 0.0
            self.last_idx = 0
        else:
            self.last_idx = int(rng.integers(NUM_ACTIONS))
            self.buffer = float(rng.uniform(PANIC_THRESHOLD, BUFFER_CAP))
            for _ in range(WARMUP_SEGMENTS):
                self._download(self.last_idx)
        self.is_startup = startup

        return self._obs(), {"trace": name, "target_mean": target_mean}

    def step(self, action):
        target_idx = int(np.clip(np.asarray(action).item(), 0, NUM_ACTIONS - 1))
        prev_idx = self.last_idx
        buffer = self.buffer

        est_mbps = self._est_mbps()
        vol = self.bw.volatility()
        trend = compute_trend(self.tp_history)

        g = apply_gov_mode(self.gov_mode, buffer, target_idx, prev_idx, est_mbps, vol, trend)
        exec_idx = g["executed_idx"]
        panic = g["panic"]
        vetoed = g["is_vetoed"] and not panic
        violated = g["violated"]

        dt, seg_tp = self._download(exec_idx)

        stall = max(0.0, dt - buffer)
        new_buffer = max(0.0, buffer - dt) + SEGMENT_DURATION
        if new_buffer > BUFFER_CAP:
            self.link.idle(new_buffer - BUFFER_CAP)
            new_buffer = BUFFER_CAP
        counted_stall = 0.0 if self.is_startup else stall
        startup_delay = dt if self.is_startup else 0.0

        # ---------------- REWARD (identik V42) ----------------
        chosen = BITRATES[exec_idx]
        base_quality = np.log2(chosen / BITRATES[0])
        buffer_health = np.clip((new_buffer - 5.0) / 10.0, 0.0, 1.0)
        stability_health = max(0.1, 1.0 - vol)
        r_quality = base_quality * buffer_health * stability_health

        if new_buffer < 15.0:
            r_buffer = -1.5 * (15.0 - new_buffer)
        else:
            r_buffer = 1.0 + (new_buffer - 15.0) / 15.0

        drain = dt - SEGMENT_DURATION
        r_drain = -0.5 * drain if (drain > 0 and new_buffer < 25.0) else 0.0

        r_stall = -(15.0 + 20.0 * counted_stall ** 1.2) if counted_stall > 0 else 0.0
        r_smooth = -1.5 * abs(exec_idx - prev_idx)

        r_veto = -sum(VETO_PENALTY[k] for k in GATES if violated[k]) if vetoed else 0.0

        reward = r_quality + r_buffer + r_drain + r_stall + r_smooth + r_veto

        self.buffer = new_buffer
        self.last_idx = exec_idx
        self.is_startup = False
        self.step_count += 1
        truncated = self.step_count >= self.max_steps

        info = {
            "buffer": new_buffer,
            "buffer_before": buffer,
            "bitrate": chosen,
            "prev_idx": prev_idx,
            "target_idx": target_idx,
            "exec_idx": exec_idx,
            "is_vetoed": vetoed,
            "clamped": g["clamped"],
            "down_clamped": g["down_clamped"],
            "veto_margin": vetoed and violated["margin"],
            "veto_buffer": vetoed and violated["buffer"],
            "veto_trend": vetoed and violated["trend"],
            "buffer_req": g["buffer_req"],
            "panic": panic,
            "stalling": counted_stall,
            "startup_delay": startup_delay,
            "download_time": dt,
            "segment_tp": seg_tp,
            "estimate_mbps": self._est_mbps(),
            "volatility": vol,
            "trend": trend,
            "reward_breakdown": {
                "quality": r_quality, "buffer": r_buffer, "drain": r_drain,
                "stall": r_stall, "smooth": r_smooth, "veto": r_veto,
            },
        }
        return self._obs(), float(reward), False, truncated, info


# =============================================================================
# KONTRAK
# =============================================================================
def contract_dict(variant, seed, extra=None):
    c = {
        "model_version": run_name(variant, seed),
        "base_version": BASE_VERSION,
        "family": MODEL_VERSION,
        "variant": variant,
        "seed": seed,
        "deploy_governor": VARIANTS[variant],
        "training_trace_level": TRAIN_LEVEL,
        "training_trace_note": ("trace hasil convert_scaled_traces (peak 5.1 Mbps) dipakai apa adanya"
                                if TRAIN_LEVEL == "native"
                                else f"rescale mean U{TRACE_MEAN_RANGE}"),
        "bitrates_mbps": BITRATES,
        "num_actions": NUM_ACTIONS,
        "obs_order": OBS_ORDER,
        "obs_dim": OBS_DIM,
        "obs_normalization": "none",
        "segment_duration_s": SEGMENT_DURATION,
        "buffer_cap_s": BUFFER_CAP,
        "scale_target_mbps": SCALE_TARGET_MBPS,
        "safety_limit_s": SAFETY_LIMIT,
        "safety_range_s": SAFETY_RANGE,
        "trend": {"window": TREND_WINDOW, "range_mbps": TREND_RANGE},
        "ewma": {
            "fast_half_life_s": EWMA_FAST_HALFLIFE,
            "slow_half_life_s": EWMA_SLOW_HALFLIFE,
            "default_bps": EWMA_DEFAULT_BPS,
            "min_total_bytes": EWMA_MIN_TOTAL_BYTES,
            "min_bytes": EWMA_MIN_BYTES,
            "min_delay_ms": EWMA_MIN_DELAY_MS,
        },
        "governor": {
            "type": "adaptive_v41c",
            "panic_threshold_s": PANIC_THRESHOLD,
            "max_up_step": GOV_MAX_UP_STEP,
            "safety_factor": GOV_SAFETY_FACTOR,
            "vol_cap": GOV_VOL_CAP,
            "margin_ratio_min": GOV_MARGIN_RATIO_MIN,
            "margin_ratio_max": GOV_MARGIN_RATIO_MAX,
            "margin_buffer_lo_s": GOV_MARGIN_BUF_LO,
            "margin_buffer_hi_s": GOV_MARGIN_BUF_HI,
            "max_down_step": GOV_MAX_DOWN_STEP,
            "down_free_buffer_s": GOV_DOWN_FREE_BUFFER,
            "trend_rel_min": GOV_TREND_REL_MIN,
            "est_floor_mbps": GOV_EST_FLOOR,
        },
    }
    if extra:
        c.update(extra)
    return c


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# =============================================================================
# TRAINING
# =============================================================================
def make_env(traces, rank, log_dir, seed, gov_mode):
    def _init():
        env = AbrEnvV42b(traces, gov_mode=gov_mode)
        env = Monitor(env, os.path.join(log_dir, f"train_{rank}"))
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init


def train_one(variant, seed, force=False):
    rn = run_name(variant, seed)
    mdir = run_dir(variant, seed)
    final_path = os.path.join(mdir, "final")
    if os.path.exists(final_path + ".zip") and not force:
        print(f"⏭️  {rn} sudah ada, dilewati (pakai --force untuk melatih ulang).")
        return
    gov_mode = VARIANTS[variant]
    log_dir = os.path.join(LOG_ROOT, rn)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)
    set_random_seed(seed)

    all_train = load_traces(TRAIN_DIR, verbose=True)
    if len(all_train) < 2:
        raise RuntimeError(f"Trace training kurang di {TRAIN_DIR}")
    train_traces, val_traces = split_traces(all_train, VAL_FRACTION, SPLIT_SEED)

    venv = SubprocVecEnv([make_env(train_traces, i, log_dir, seed, gov_mode) for i in range(NUM_CPU)])
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=GAMMA)

    # Validasi juga di level native -> best_model dipilih untuk dunia emulasi
    eval_env = DummyVecEnv([lambda: Monitor(AbrEnvV42b(val_traces, gov_mode=gov_mode))])
    eval_env.seed(seed + 1000)
    eval_env = VecNormalize(eval_env, training=False, norm_obs=False, norm_reward=False)

    callbacks = [
        EvalCallback(eval_env, best_model_save_path=os.path.join(mdir, "best"),
                     log_path=os.path.join(log_dir, "eval"),
                     eval_freq=max(20_000 // NUM_CPU, 1), n_eval_episodes=30,
                     deterministic=True),
        CheckpointCallback(save_freq=max(200_000 // NUM_CPU, 1),
                           save_path=os.path.join(mdir, "ckpt")),
    ]

    print("=" * 64)
    print(f"  ABR PPO {MODEL_VERSION} | varian: {variant} (governor={gov_mode}) | seed {seed}")
    print(f"  Level   : {TRAIN_LEVEL} (tanpa rescale mean)" if TRAIN_LEVEL == "native"
          else f"  Level   : rescale mean U{TRACE_MEAN_RANGE}")
    print(f"  Trace   : {len(train_traces)} train | {len(val_traces)} validasi (split seed {SPLIT_SEED})")
    print(f"  Steps   : {TOTAL_STEPS:,} | env paralel: {NUM_CPU}")
    print("=" * 64)

    model = PPO(
        "MlpPolicy", venv,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=256,
        n_epochs=10,
        gamma=GAMMA,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        seed=seed,
        verbose=1,
        tensorboard_log=log_dir,
    )
    model.learn(total_timesteps=TOTAL_STEPS, callback=callbacks,
                tb_log_name=rn, progress_bar=True)

    model.save(final_path)
    venv.save(os.path.join(mdir, "vecnormalize.pkl"))
    write_json(os.path.join(mdir, "contract.json"), contract_dict(variant, seed))
    venv.close()
    eval_env.close()
    print(f"✅ {rn} selesai -> {final_path}.zip | dipakai: {resolve_model_path(variant, seed)}.zip")


# =============================================================================
# EVALUASI
# =============================================================================
def rate_based_policy(obs, env):
    est = env._est_mbps() * 0.9
    idx = 0
    for i, b in enumerate(BITRATES):
        if b <= est:
            idx = i
    return idx


def parse_spec(spec):
    """
    'gov'           -> ('gov', 'full', None)
    'gov@nogov'     -> ('gov', 'none', None)
    'rate@gov'      -> ('rate', 'full', None)
    'v42-gov'       -> ('gov', 'full', 'v42')   model referensi V42
    'v42-gov@nogov' -> ('gov', 'none', 'v42')
    Return: (variant/rate, eval_mode, ref_version atau None)
    """
    head, mode_part = (spec.split("@", 1) + [None])[:2]
    ref = None
    if head.startswith(REF_PREFIX):
        ref = REF_VERSION
        head = head[len(REF_PREFIX):]
    if head != "rate" and head not in VARIANTS:
        raise ValueError(f"Model '{head}' di spec '{spec}' tidak dikenal")
    if ref and head == "rate":
        raise ValueError("rate-based tidak punya versi referensi, pakai 'rate@gov'")
    if mode_part is not None:
        if mode_part not in EVAL_MODE_TOKENS:
            raise ValueError(f"Mode eval '{mode_part}' tidak dikenal (pilihan: {list(EVAL_MODE_TOKENS)})")
        eval_mode = EVAL_MODE_TOKENS[mode_part]
    else:
        if head == "rate":
            raise ValueError(f"Spec '{spec}' butuh '@mode' (mis. rate@gov)")
        eval_mode = VARIANTS[head]
    return head, eval_mode, ref


def model_label(model_part, ref, seed):
    if model_part == "rate":
        return "rate"
    if ref:
        return run_name(model_part, seed, ref)
    return run_name(model_part, seed)


def load_policy(model_part, ref, seed):
    if model_part == "rate":
        return rate_based_policy
    if ref:
        path = resolve_model_path(model_part, seed, root=REF_MODEL_ROOT, version=ref)
    else:
        path = resolve_model_path(model_part, seed)
    if path is None:
        return None
    model = PPO.load(path, device="cpu")
    return lambda obs, env: int(model.predict(obs, deterministic=True)[0])


def run_episode(env, policy, trace_idx, target_mean):
    obs, info0 = env.reset(seed=EVAL_RESET_SEED,
                           options={"trace_idx": trace_idx, "startup": True, "target_mean": target_mean})
    rows = []
    while True:
        action = policy(obs, env)
        obs, reward, term, trunc, info = env.step(action)
        rows.append({**{k: v for k, v in info.items() if k != "reward_breakdown"},
                     **{f"R_{k}": v for k, v in info["reward_breakdown"].items()},
                     "reward": reward})
        if term or trunc:
            break
    return pd.DataFrame(rows), info0["target_mean"]


def summarize(df):
    br = df["bitrate"]
    smooth = br.diff().abs().fillna(0.0)
    qoe = br - REBUF_PENALTY * df["stalling"] - SMOOTH_PENALTY * smooth
    upgrade_req = df["target_idx"] > df["prev_idx"]
    n_veto = int(df["is_vetoed"].sum())
    out = {
        "qoe": qoe.mean(),
        "avg_bitrate": br.mean(),
        "total_stall_s": df["stalling"].sum(),
        "stall_events": int((df["stalling"] > 0).sum()),
        "startup_delay_s": df["startup_delay"].sum(),
        "switches": int((df["exec_idx"].diff().abs() > 0).sum()),
        "upgrade_req_rate": upgrade_req.mean(),
        "veto_rate": df["is_vetoed"].mean(),
        "veto_of_upgrades": n_veto / max(int(upgrade_req.sum()), 1),
        "clamp_rate": df["clamped"].mean(),
        "down_clamp_rate": df["down_clamped"].mean(),
        "panic_steps": int(df["panic"].sum()),
        "mean_reward": df["reward"].mean(),
        "n_veto": n_veto,
    }
    for gname in GATES:
        col = df[f"veto_{gname}"]
        out[f"veto_{gname}_rate"] = col.mean()
        out[f"veto_{gname}_share"] = col.sum() / n_veto if n_veto else 0.0
    return out


def plot_compare(dfs, title, out_path):
    """dfs: {spec: DataFrame}. Bitrate & buffer semua spec di trace/skenario yang sama."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1]})
    first = next(iter(dfs.values()))

    ax = axes[0]
    ax.plot(first.index, first["segment_tp"], color="gray", alpha=0.35,
            label="Throughput segmen (spec pertama)")
    for spec, df in dfs.items():
        c = SPEC_COLORS.get(spec, None)
        ls = "--" if spec.startswith(REF_PREFIX) else "-"
        ax.step(df.index, df["bitrate"], where="post", color=c, linewidth=2.0,
                linestyle=ls, label=spec)
        vmask = df["is_vetoed"].astype(bool)
        if vmask.any():
            ax.scatter(df.index[vmask], df["bitrate"][vmask] + 0.1, color=c, marker="x", s=30, zorder=11)
    for br in BITRATES:
        ax.axhline(br, linestyle="--", linewidth=0.7, alpha=0.4)
    ax.set_ylim(0, max(BITRATES) * 1.6)
    ax.set_ylabel("Mbps")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper left", ncol=6, fontsize=8)

    ax = axes[1]
    for spec, df in dfs.items():
        c = SPEC_COLORS.get(spec, None)
        ls = "--" if spec.startswith(REF_PREFIX) else "-"
        ax.plot(df.index, df["buffer"], color=c, linewidth=1.6, linestyle=ls, label=f"Buffer {spec}")
        smask = df["stalling"] > 0
        if smask.any():
            ax.scatter(df.index[smask], np.zeros(int(smask.sum())) + 0.5, color=c, marker="|", s=200)
    ax.axhline(PANIC_THRESHOLD, color="red", linestyle="-.", label="Panic 5.1s")
    ax.set_ylim(0, BUFFER_CAP + 3)
    ax.set_ylabel("Detik (| = stall)")
    ax.set_xlabel("Segmen")
    ax.legend(loc="upper left", fontsize=8, ncol=3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close()


def plot_qoe_bars(agg, specs, out_path):
    scen = [s for s, _, _ in EVAL_SCENARIOS]
    x = np.arange(len(scen))
    w = 0.8 / max(len(specs), 1)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    for ax, metric, label in [(axes[0], "qoe", "QoE linear / segmen"),
                              (axes[1], "total_stall_s", "Total stall (s) / episode")]:
        for k, spec in enumerate(specs):
            means, stds = [], []
            for s in scen:
                key = (s, spec)
                if key in agg.index:
                    means.append(agg.loc[key, (metric, "mean")])
                    stds.append(agg.loc[key, (metric, "std")])
                else:
                    means.append(np.nan)
                    stds.append(0.0)
            hatch = "//" if spec.startswith(REF_PREFIX) else None
            ax.bar(x + (k - (len(specs) - 1) / 2) * w, means, w, yerr=stds, capsize=3,
                   color=SPEC_COLORS.get(spec), label=spec, edgecolor="black",
                   linewidth=0.4, hatch=hatch)
        ax.set_xticks(x)
        ax.set_xticklabels(scen, rotation=15)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_title(f"QoE {MODEL_VERSION} vs {REF_VERSION} (mean ± std antar seed)", fontweight="bold")
    axes[1].set_title("Stall (mean ± std antar seed)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def print_head_to_head(by_seed, used_specs, seeds):
    for a, b in H2H_PAIRS:
        if a not in used_specs or b not in used_specs:
            continue
        print(f"\n⚔️  {a} vs {b} (QoE, per seed):")
        for label, _, _ in EVAL_SCENARIOS:
            wins, n, deltas = 0, 0, []
            for seed in seeds:
                try:
                    qa = by_seed.loc[(label, a, seed), "qoe"]
                    qb = by_seed.loc[(label, b, seed), "qoe"]
                except KeyError:
                    continue
                n += 1
                wins += int(qa > qb)
                deltas.append(qa - qb)
            if n:
                print(f"   {label:12s} {a} menang {wins}/{n} seed | ΔQoE rata2 {np.mean(deltas):+.3f}")


def evaluate(specs, seeds):
    test_traces = load_traces(TEST_DIR, verbose=True)
    if not test_traces:
        print(f"⚠️  Test traces tidak ditemukan di {TEST_DIR}, evaluasi dilewati.")
        return
    os.makedirs(RESULT_DIR, exist_ok=True)
    plot_dir = os.path.join(RESULT_DIR, "eval_plots")
    os.makedirs(plot_dir, exist_ok=True)

    parsed = {spec: parse_spec(spec) for spec in specs}
    envs = {mode: AbrEnvV42b(test_traces, gov_mode=mode) for mode in GOV_MODES}

    records, step_logs = [], []
    plot_buffer = {}
    used_specs = []

    for seed in seeds:
        for spec, (model_part, eval_mode, ref) in parsed.items():
            policy = load_policy(model_part, ref, seed)
            if policy is None:
                root = REF_MODEL_ROOT if ref else MODEL_ROOT
                print(f"⚠️  Model {model_label(model_part, ref, seed)} belum ada di {root}, "
                      f"spec '{spec}' seed {seed} dilewati.")
                continue
            if spec not in used_specs:
                used_specs.append(spec)
            env = envs[eval_mode]
            for i, (name, _) in enumerate(test_traces):
                for label, m, stress in EVAL_SCENARIOS:
                    df, mean_used = run_episode(env, policy, i, m)
                    meta = {"spec": spec, "model": model_label(model_part, ref, seed),
                            "family": ref or (MODEL_VERSION if model_part != "rate" else "rate"),
                            "eval_governor": eval_mode, "seed": seed, "trace": name,
                            "scenario": label, "stress": stress, "mean_mbps": mean_used}
                    records.append({**meta, **summarize(df)})
                    step_logs.append(df.assign(**meta))
                    if seed == seeds[0] and label in PLOT_SCENARIOS:
                        plot_buffer.setdefault((name, label), {})[spec] = df
            print(f"   ✅ {spec:14s} seed {seed}")

    if not records:
        print("⚠️  Tidak ada yang dievaluasi.")
        return

    summary = pd.DataFrame(records)
    summary.to_csv(os.path.join(RESULT_DIR, "eval_summary.csv"), index=False)
    pd.concat(step_logs, ignore_index=True).to_csv(
        os.path.join(RESULT_DIR, "eval_steps.csv"), index=False)

    main_cols = ["qoe", "avg_bitrate", "total_stall_s", "stall_events", "switches", "startup_delay_s"]
    gov_cols = ["upgrade_req_rate", "veto_rate", "veto_of_upgrades", "clamp_rate", "down_clamp_rate",
                "veto_margin_rate", "veto_buffer_rate", "veto_trend_rate", "panic_steps"]
    cols = main_cols + gov_cols

    by_seed = summary.groupby(["scenario", "spec", "seed"], sort=False)[cols].mean()
    by_seed.to_csv(os.path.join(RESULT_DIR, "eval_by_seed.csv"))
    agg = by_seed.groupby(level=["scenario", "spec"], sort=False).agg(["mean", "std"]).fillna(0.0)
    agg.to_csv(os.path.join(RESULT_DIR, "eval_aggregate.csv"))

    native_means = summary.loc[summary["scenario"] == "native"].groupby("trace")["mean_mbps"].first()
    if not native_means.empty:
        print(f"\n📈 Skenario native: mean trace test {native_means.min():.2f}-{native_means.max():.2f} "
              f"Mbps (rata2 {native_means.mean():.2f})")

    table = pd.DataFrame(index=agg.index)
    for c in main_cols:
        table[c] = [f"{mu:.3f} ± {sd:.3f}" for mu, sd in zip(agg[(c, "mean")], agg[(c, "std")])]
    print(f"\n📊 Kualitas streaming (mean ± std antar {len(seeds)} seed):")
    print(table.to_string())

    gov_specs = [s for s in used_specs if parsed[s][1] == "full"]
    if gov_specs:
        print("\n🛡️ Intervensi governor (fraksi langkah, mean antar seed):")
        g = agg.loc[agg.index.get_level_values("spec").isin(gov_specs), [(c, "mean") for c in gov_cols]]
        g.columns = gov_cols
        print(g.round(3).to_string())

    print_head_to_head(by_seed, used_specs, seeds)

    plot_qoe_bars(agg, used_specs, os.path.join(RESULT_DIR, "qoe_bars.png"))
    for (name, label), dfs in plot_buffer.items():
        plot_compare(dfs, f"{name} @ {label} ({MODEL_VERSION} vs {REF_VERSION}, seed {seeds[0]})",
                     os.path.join(plot_dir, f"{name}_{label}.png"))

    print(f"\nFile di {RESULT_DIR}: eval_summary.csv, eval_by_seed.csv, eval_aggregate.csv, "
          f"eval_steps.csv, qoe_bars.png, eval_plots/")


# =============================================================================
# EXPORT ONNX
# =============================================================================
def _collect_verification_obs(model, variant, n_random=1000):
    """Obs realistis dari rollout test trace (native + beberapa level) + obs acak."""
    obs_list = []
    traces = load_traces(TEST_DIR) or load_traces(TRAIN_DIR)
    if traces:
        env = AbrEnvV42b(traces, gov_mode=VARIANTS[variant])
        for i in range(min(len(traces), 10)):
            for m in (None, 0.8, 2.5, 4.5):
                obs, _ = env.reset(seed=EVAL_RESET_SEED,
                                   options={"trace_idx": i, "startup": True, "target_mean": m})
                for _ in range(MAX_STEPS):
                    obs_list.append(obs)
                    a = int(model.predict(obs, deterministic=True)[0])
                    obs, _, term, trunc, _ = env.step(a)
                    if term or trunc:
                        break
    rng = np.random.default_rng(0)
    obs_list.extend(rng.random((n_random, OBS_DIM), dtype=np.float32))
    return np.asarray(obs_list, dtype=np.float32)


def export_onnx(variant, seed):
    import torch
    import torch.nn as nn

    rn = run_name(variant, seed)
    path = resolve_model_path(variant, seed)
    if path is None:
        print(f"⚠️  {rn} belum dilatih, export dilewati.")
        return

    class ActorOnly(nn.Module):
        """obs -> logits aksi. argmax(logits) == PPO.predict(deterministic=True)."""
        def __init__(self, policy):
            super().__init__()
            self.fx = policy.pi_features_extractor
            self.mlp = policy.mlp_extractor
            self.head = policy.action_net

        def forward(self, obs):
            return self.head(self.mlp.forward_actor(self.fx(obs)))

    model = PPO.load(path, device="cpu")
    wrapper = ActorOnly(model.policy).eval()
    dummy = torch.zeros(1, OBS_DIM, dtype=torch.float32)

    mdir = run_dir(variant, seed)
    onnx_path = os.path.join(mdir, f"{rn}.onnx")
    kwargs = dict(
        input_names=["observation"],
        output_names=["action_logits"],
        dynamic_axes={"observation": {0: "batch"}, "action_logits": {0: "batch"}},
        opset_version=17,
    )
    with torch.no_grad():
        try:
            torch.onnx.export(wrapper, (dummy,), onnx_path, dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy,), onnx_path, **kwargs)

    verification = {"status": "skipped (onnxruntime tidak terinstal)"}
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path)
        obs = _collect_verification_obs(model, variant)
        logits_onnx = sess.run(["action_logits"], {"observation": obs})[0]
        act_onnx = logits_onnx.argmax(axis=1)
        act_sb3 = np.array([int(model.predict(o, deterministic=True)[0]) for o in obs])
        with torch.no_grad():
            logits_torch = wrapper(torch.from_numpy(obs)).numpy()
        agree = float((act_onnx == act_sb3).mean())
        max_diff = float(np.abs(logits_onnx - logits_torch).max())
        verification = {"n_obs": int(len(obs)), "action_agreement": agree,
                        "max_logit_abs_diff": max_diff,
                        "status": "OK" if agree == 1.0 and max_diff < 1e-4 else "MISMATCH"}
        icon = "✅" if verification["status"] == "OK" else "❌"
        print(f"  {icon} Verifikasi {rn}: agreement {agree:.4%} | max |Δlogit| {max_diff:.2e} "
              f"({len(obs)} obs)")
    except ImportError:
        print("  ⚠️  onnxruntime tidak terinstal, verifikasi dilewati (pip install onnxruntime).")

    contract = contract_dict(variant, seed, extra={
        "source_model": os.path.basename(path) + ".zip",
        "onnx": {"file": f"{rn}.onnx", "input": "observation", "output": "action_logits",
                 "opset": 17, "decision": "argmax(action_logits)"},
        "verification": verification,
    })
    contract_path = os.path.join(mdir, f"{rn}_contract.json")
    write_json(contract_path, contract)

    os.makedirs(DEPLOY_DIR, exist_ok=True)
    shutil.copy2(onnx_path, os.path.join(DEPLOY_DIR, f"{rn}.onnx"))
    shutil.copy2(contract_path, os.path.join(DEPLOY_DIR, f"{rn}_contract.json"))
    print(f"  📦 {rn} -> {DEPLOY_DIR}/")


# =============================================================================
# CLI
# =============================================================================
def main():
    global TRAIN_DIR, TEST_DIR, REF_MODEL_ROOT

    p = argparse.ArgumentParser(
        description=f"ABR PPO {MODEL_VERSION} — training native (peak 5.1) + perbandingan vs {REF_VERSION}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp, variants=True, specs=False, force=False):
        if variants:
            sp.add_argument("--variants", nargs="+", default=DEFAULT_TRAIN_VARIANTS, choices=list(VARIANTS))
        if specs:
            sp.add_argument("--specs", nargs="+", default=DEFAULT_EVAL_SPECS)
        sp.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
        sp.add_argument("--train-dir", default=None, help=f"default: {TRAIN_DIR}")
        sp.add_argument("--test-dir", default=None, help=f"default: {TEST_DIR}")
        sp.add_argument("--ref-root", default=None, help=f"folder model {REF_VERSION}, default: {REF_MODEL_ROOT}")
        if force:
            sp.add_argument("--force", action="store_true", help="latih ulang walau model sudah ada")

    add_common(sub.add_parser("train", help="latih varian x seed"), force=True)
    add_common(sub.add_parser("eval", help="evaluasi spec x seed"), variants=False, specs=True)
    add_common(sub.add_parser("export", help="export ONNX + contract ke models/v42b/deploy"))
    add_common(sub.add_parser("all", help="train + eval + export"), specs=True, force=True)

    args = p.parse_args()
    if args.train_dir:
        TRAIN_DIR = args.train_dir
    if args.test_dir:
        TEST_DIR = args.test_dir
    if args.ref_root:
        REF_MODEL_ROOT = args.ref_root

    if args.cmd in ("train", "all"):
        for seed in args.seeds:
            for v in args.variants:
                train_one(v, seed, force=args.force)
    if args.cmd in ("eval", "all"):
        evaluate(args.specs, args.seeds)
    if args.cmd in ("export", "all"):
        for seed in args.seeds:
            for v in args.variants:
                export_onnx(v, seed)


if __name__ == "__main__":
    main()
