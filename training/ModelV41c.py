"""
ModelV41c — PPO ABR + Governor Adaptif: margin ikut buffer, turun bertahap, eval native
=============================================================================
Perubahan V41b -> V41c (berdasarkan hasil eval V41b, seed 42):

  1. GATE MARGIN IKUT BUFFER
     V41b: bitrate <= est  -> 720p butuh est >= 3.4 Mbps, jarang tercapai di
     range 2-5 Mbps walau buffer penuh 30s. Sekarang rasionya naik dengan buffer:
         rasio = 1.0 (buffer <= 15s)  ...linear...  1.3 (buffer >= 30s)
         bitrate <= est * rasio
     Contoh: buffer 30s, est 2.7 Mbps -> 720p boleh dicoba (cap 3.51).
     Gate buffer adaptif tetap jadi pengaman utama (cek waktu download pesimis).

  2. TURUN BERTAHAP (clamp -1)
     V41b sering turun 480p -> 240p sekaligus padahal buffer 20-30s.
     Sekarang turun maksimal 1 tingkat per keputusan, KECUALI buffer < 10s
     (boleh turun bebas). Panic (buffer <= 5.1s) tetap langsung ke 240p.
     Usulan turun yang dipotong dicatat sebagai "down_clamped" (tanpa penalti).

  3. SKENARIO EVALUASI
     - "native"  : trace dipakai dengan level aslinya (TANPA skala) -> kondisi realistis
     - 2.5 / 3.5 / 4.5 : hasil utama (range jaringan nyata 2-5 Mbps)
     - stress_1.5 / stress_0.8 : stress test (padanan uji Mahimahi kondisi buruk)
     Kolom "stress" di CSV menandai skenario stress test.

  Training TIDAK berubah (trace tetap di-skala acak 0.5-4.5 Mbps) supaya hasil
  tetap kebanding dengan V40/V41/V41b.

Cara jalan:
    python training/ModelV41c.py --seed 42
    python training/ModelV41c.py --seed 43
    python training/ModelV41c.py --seed 44

-----------------------------------------------------------------------------
Catatan V41b (tetap berlaku kecuali disebut di atas):
Perubahan V41 -> V41b (berdasarkan hasil eval V41, seed 42):
  - Gate margin V41 terlalu ketat ("hati-hati 3 lapis"):
        est sudah pesimis (min fast/slow) x 0.85 / (1 + vol)
    -> 720p butuh est >= ~4.4 Mbps, 480p >= ~2.16 Mbps (vol 0.1).
    -> Hampir 100% veto berasal dari margin; buffer penuh 30s tetap direm.
  - V41b: margin cukup "bitrate <= est" (GOV_MARGIN_RATIO = 1.0, tanpa /(1+vol)).
    Volatilitas sudah diperhitungkan di gate buffer (yang terbukti jalan),
    jadi tidak dihitung dua kali.
  - Gate buffer, gate trend, clamp +1, panic, dan penalti veto TIDAK berubah,
    supaya efek perubahan margin bisa diisolasi.
  - Tambahan: argumen --seed (default 42) untuk menjalankan 3 seed (42, 43, 44).
    Model, log, dan hasil eval disimpan terpisah per seed.

-----------------------------------------------------------------------------
Catatan V41 (tetap berlaku):
=============================================================================
Arsitektur tetap sama dengan V40 (training == deploy):

    obs (6 dim) --> [PPO policy] --> target_idx --> [GOVERNOR V41] --> executed_idx
                    (bridge/AI)                     (JS, rule-based)

Observasi, simulasi link, estimator EWMA, dan reward dasar IDENTIK dengan V40.
Yang berubah HANYA governor + penalti veto + logging per gate.

Hasil ablation V40 yang jadi dasar perubahan:
  - Governor V40 terlalu ketat: PPO-Murni menang QoE 3/3 seed di 2.5 & 3.5 Mbps,
    stall hampir sama. Governor cuma unggul di jumlah switch.
  - Veto rate PPO+Gov ~50% di 0.8 & 1.5 Mbps -> model belajar "spam minta naik,
    toh nanti di-veto" (penalti veto terlalu murah).
  - V40-NoGov hancur di 0.8 Mbps -> model bergantung ke governor.

Perubahan governor V40 -> V41:
  1. STEP CLAMP   : upgrade maksimal +1 tingkat per keputusan. Usulan lompat
                    (mis. 0->3) dipotong jadi 0->1, BUKAN ditolak.
  2. GATE BUFFER  : bukan lagi angka mati (15s + vol*10). Sekarang berbasis
                    risiko fisik: "kalau bandwidth turun sesuai volatilitas,
                    cukup gak buffer buat download segmen ini tanpa masuk panic?"
                        dl_pesimis = bitrate * SEG / (est * (1 - min(vol, VOL_CAP)))
                        buffer_req = PANIC + dl_pesimis * SAFETY_FACTOR
                    -> jalan tol kosong: syarat ringan; jalan rame: syarat naik sendiri.
  3. GATE MARGIN  : (V41b) bitrate_target <= est * MARGIN_RATIO
                    (V41 lama: est * 0.85 / (1 + vol) -> terlalu ketat)
  4. GATE TREND   : relatif terhadap estimasi, bukan -0.1 Mbps absolut.
                        trend / est >= TREND_REL_MIN   (turun maks 5%/segmen)
  5. PENALTI VETO : dinaikkan supaya model berhenti spam usulan upgrade.
  Tetap: panic mode (buffer <= 5.1s -> index 0), downgrade selalu diizinkan.

Logging baru:
  - info per step: veto_margin, veto_buffer, veto_trend, clamped, buffer_req
  - ringkasan evaluasi: veto rate per gate, clamp rate, upgrade request rate
  - plot: garis buffer_req + marker veto diwarnai sesuai gate pelakunya

Catatan: angka SAFETY_FACTOR, MARGIN_RATIO, TREND_REL_MIN, VOL_CAP dan
VETO_PENALTY masih titik awal. Tuning berdasarkan log per gate hasil run ini.
=============================================================================
"""

import os
import json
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
# KONTRAK SIM <-> JS
# Semua angka di blok ini WAJIB identik dengan abr-ndnv6.js (port V41) / config Shaka.
# Diekspor ke <model>_contract.json supaya gampang dicocokkan.
# =============================================================================
MODEL_VERSION = "v41c"

BITRATES = [0.55, 0.95, 1.67, 3.40]   # Mbps -> 240p, 360p, 480p, 720p
NUM_ACTIONS = len(BITRATES)

SEGMENT_DURATION = 5.0     # detik  -> SAMAKAN dengan durasi segmen di manifest
BUFFER_CAP = 30.0          # detik  -> streaming.bufferingGoal (Shaka)
SCALE_TARGET_MBPS = 5.1
SAFETY_LIMIT = 15.0        # detik  -> dipakai observasi safetyNorm (bukan governor lagi)
SAFETY_RANGE = 15.0

# Bandwidth estimator (logika EwmaBandwidthEstimator Shaka) — sama dengan V40
EWMA_FAST_HALFLIFE = 2.0
EWMA_SLOW_HALFLIFE = 5.0
EWMA_DEFAULT_BPS = 500_000
EWMA_MIN_TOTAL_BYTES = 128_000
EWMA_MIN_BYTES = 16_000
EWMA_MIN_DELAY_MS = 50

# Trend throughput per segmen — sama dengan V40
TREND_WINDOW = 10
TREND_RANGE = 0.5

# ---- Governor V41 -----------------------------------------------------------
PANIC_THRESHOLD = 5.1      # detik, rem darurat (tidak berubah)
GOV_MAX_UP_STEP = 1        # upgrade maksimal +1 tingkat per keputusan
GOV_SAFETY_FACTOR = 2.0    # buffer harus cukup untuk 2x waktu download pesimis
GOV_VOL_CAP = 0.8          # volatilitas maks yang dipakai memotong est (hindari bagi 0)
# V41c: rasio margin naik linear dengan buffer
GOV_MARGIN_RATIO_MIN = 1.0   # rasio saat buffer <= GOV_MARGIN_BUF_LO
GOV_MARGIN_RATIO_MAX = 1.3   # rasio saat buffer >= GOV_MARGIN_BUF_HI
GOV_MARGIN_BUF_LO = 15.0     # detik
GOV_MARGIN_BUF_HI = 30.0     # detik (= BUFFER_CAP)
# V41c: turun bertahap
GOV_MAX_DOWN_STEP = 1        # turun maksimal 1 tingkat per keputusan...
GOV_DOWN_FREE_BUFFER = 10.0  # ...kecuali buffer < 10s (boleh turun bebas)
GOV_TREND_REL_MIN = -0.05  # trend/est minimum (turun maks 5% per segmen)
GOV_EST_FLOOR = 0.1        # Mbps, lantai est pesimis

GATES = ["margin", "buffer", "trend"]

OBS_ORDER = ["bufferNorm", "tpNorm", "lastBrNorm", "safetyNorm", "volatility", "trendNorm"]
OBS_DIM = len(OBS_ORDER)

# =============================================================================
# PARAMETER SIMULASI JARINGAN (khusus Python) — sama dengan V40
# =============================================================================
PACKET_SIZE_BITS = 1500 * 8
LINK_EFFICIENCY = 0.95
REQUEST_RTT_S = 0.08
TP_FLOOR_MBPS = 0.1
TRACE_MEAN_RANGE = (0.5, 4.5)
STARTUP_PROB = 0.3
WARMUP_SEGMENTS = 3
MAX_STEPS = 100

# Penalti veto V41 (V40: margin 0.2, buffer 0.3, trend 0.1 -> terlalu murah)
VETO_PENALTY = {"margin": 0.5, "buffer": 0.7, "trend": 0.3}

# =============================================================================
# PARAMETER TRAINING — sama dengan V40 supaya hasilnya kebanding
# =============================================================================
SEED = 42
NUM_CPU = 4
TOTAL_STEPS = 2_000_000
VAL_FRACTION = 0.15
GAMMA = 0.99

TRAIN_DIR = "./traces_folder/mahimahi_traces/train_traces"
TEST_DIR = "./traces_folder/mahimahi_traces/test_traces"
LOG_DIR_BASE = "./logs/rl_logs_v41c"
MODEL_DIR = "./models/"
RUN_NAME_BASE = "hybrid_4bitrate_v41c_adaptive_governor"
LOG_DIR = f"{LOG_DIR_BASE}_seed{SEED}/"
RUN_NAME = f"{RUN_NAME_BASE}_seed{SEED}"

# (label, target_mean, stress). target_mean None = native (level asli trace)
EVAL_SCENARIOS = [
    ("native", None, False),
    ("2.5", 2.5, False),
    ("3.5", 3.5, False),
    ("4.5", 4.5, False),
    ("stress_1.5", 1.5, True),
    ("stress_0.8", 0.8, True),
]
PLOT_SCENARIOS = ["native", "3.5"]

# QoE linear (ala Pensieve) — metrik netral, sama dengan ablation V40
REBUF_PENALTY = max(BITRATES)
SMOOTH_PENALTY = 1.0


# =============================================================================
# BANDWIDTH ESTIMATOR — port dari EwmaBandwidthEstimator (Shaka / JS)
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
    """Trend Mbps/segmen dari riwayat throughput segmen (port 1:1 ke JS)."""
    if len(tp_history) < 2:
        return 0.0
    return (tp_history[-1] - tp_history[0]) / len(tp_history)


# =============================================================================
# GOVERNOR V41 — ACUAN PORT KE JS (fungsi murni, tanpa state)
# =============================================================================
def buffer_requirement(target_idx, est_mbps, volatility):
    """Buffer minimum (detik) supaya download segmen target aman walau bandwidth
    turun sesuai volatilitas, tanpa membuat buffer jatuh ke zona panic."""
    est_pessimistic = max(est_mbps * (1.0 - min(volatility, GOV_VOL_CAP)), GOV_EST_FLOOR)
    dl_pessimistic = BITRATES[target_idx] * SEGMENT_DURATION / est_pessimistic
    return PANIC_THRESHOLD + dl_pessimistic * GOV_SAFETY_FACTOR


def margin_ratio(buffer_s):
    """V41c: rasio margin naik linear dari 1.0 (buffer 15s) ke 1.3 (buffer 30s)."""
    t = (buffer_s - GOV_MARGIN_BUF_LO) / (GOV_MARGIN_BUF_HI - GOV_MARGIN_BUF_LO)
    t = min(max(t, 0.0), 1.0)
    return GOV_MARGIN_RATIO_MIN + t * (GOV_MARGIN_RATIO_MAX - GOV_MARGIN_RATIO_MIN)


def governor(buffer_s, target_idx, current_idx, est_mbps, volatility, trend):
    """
    Return dict:
      executed_idx : index yang benar-benar dieksekusi
      is_vetoed    : True kalau usulan upgrade ditolak (posisi tetap)
      clamped      : True kalau usulan upgrade dipotong ke +GOV_MAX_UP_STEP
      down_clamped : True kalau usulan turun dipotong ke -GOV_MAX_DOWN_STEP (V41c)
      violated     : {"margin", "buffer", "trend"} gate yang gagal (kalau veto)
      panic        : True kalau rem darurat aktif
      buffer_req   : syarat buffer untuk usulan yang dicek (-1.0 kalau tidak dicek)

    Urutan:
      1. Panic   : buffer <= 5.1s -> paksa index 0
      2. Turun   : maksimal -1 tingkat, kecuali buffer < 10s (turun bebas)  [V41c]
      3. Tetap   : selalu diizinkan
      4. Naik    : dipotong ke maksimal +1 tingkat, lalu dicek 3 gate
                   (margin: bitrate <= est * margin_ratio(buffer))         [V41c]
    """
    out = {
        "executed_idx": target_idx,
        "is_vetoed": False,
        "clamped": False,
        "down_clamped": False,
        "violated": {g: False for g in GATES},
        "panic": False,
        "buffer_req": -1.0,
    }

    if buffer_s <= PANIC_THRESHOLD:
        out.update(executed_idx=0, is_vetoed=target_idx > 0, panic=True)
        return out

    if target_idx < current_idx:
        if buffer_s < GOV_DOWN_FREE_BUFFER:
            return out  # buffer tipis: boleh turun berapa tingkat pun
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

    margin_cap = est_mbps * margin_ratio(buffer_s)
    margin_ok = BITRATES[proposed] <= margin_cap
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


# =============================================================================
# TRACE & LINK — sama dengan V40
# =============================================================================
def load_mahimahi_trace(path):
    """Mahimahi .log (timestamp ms per paket) -> array Mbps per detik (TANPA scaling)."""
    with open(path) as f:
        ts = np.array([float(line) for line in f if line.strip()])
    if ts.size == 0:
        return None
    seconds = (ts // 1000).astype(int)
    counts = np.bincount(seconds, minlength=seconds.max() + 1)
    return counts * PACKET_SIZE_BITS / 1e6


def load_traces(folder):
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
    return traces


def split_traces(traces, val_fraction, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(traces))
    n_val = max(1, int(len(traces) * val_fraction))
    val = [traces[i] for i in idx[:n_val]]
    train = [traces[i] for i in idx[n_val:]]
    return train, val


class NetworkLink:
    """Link berbasis trace per-detik dengan jam simulasi kontinu."""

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
class AbrEnvV41(gym.Env):
    """
    Observation (6 dim, [0,1]) — IDENTIK dengan V40 (JS buildObservations tidak berubah):
      bufferNorm  = clip(buffer / 30, 0, 1)^2
      tpNorm      = clip(ewma_estimate_mbps / 5.1, 0, 1)
      lastBrNorm  = last_executed_index / 3
      safetyNorm  = clip(max(0, buffer - 15) / 15, 0, 1)
      volatility  = clip(|fast - slow| / slow, 0, 1)
      trendNorm   = clip((trend + 0.5) / 1.0, 0, 1)

    Action: Discrete(4) -> usulan index BITRATES, lalu disaring governor() V41.
    """

    metadata = {"render_modes": []}

    def __init__(self, traces, max_steps=MAX_STEPS):
        super().__init__()
        assert traces, "List trace kosong"
        self.traces = traces
        self.max_steps = max_steps
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(NUM_ACTIONS)

    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}

        trace_idx = options.get("trace_idx", int(rng.integers(len(self.traces))))
        name, raw = self.traces[trace_idx % len(self.traces)]

        if options.get("native", False):
            # V41c: level asli trace, tanpa skala
            target_mean = float(raw.mean())
            mbps = raw.copy()
        else:
            target_mean = options.get("target_mean", float(rng.uniform(*TRACE_MEAN_RANGE)))
            mbps = raw * (target_mean / max(raw.mean(), 1e-9))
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

    # ------------------------------------------------------------------
    def step(self, action):
        target_idx = int(np.clip(np.asarray(action).item(), 0, NUM_ACTIONS - 1))
        prev_idx = self.last_idx
        buffer = self.buffer

        est_mbps = self._est_mbps()
        vol = self.bw.volatility()
        trend = compute_trend(self.tp_history)

        g = governor(buffer, target_idx, prev_idx, est_mbps, vol, trend)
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

        # ---------------- REWARD (sama dengan V40, kecuali besar penalti veto) ----------------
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

        # ---------------- UPDATE STATE ----------------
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
# TRAINING
# =============================================================================
def make_env(traces, rank, log_dir, seed):
    def _init():
        env = AbrEnvV41(traces)
        env = Monitor(env, os.path.join(log_dir, f"train_{rank}"))
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init


def export_contract(path):
    contract = {
        "model_version": MODEL_VERSION,
        "bitrates_mbps": BITRATES,
        "num_actions": NUM_ACTIONS,
        "obs_order": OBS_ORDER,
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
    with open(path, "w") as f:
        json.dump(contract, f, indent=2)


def train():
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    set_random_seed(SEED)

    all_train = load_traces(TRAIN_DIR)
    if len(all_train) < 2:
        raise RuntimeError(f"Trace training kurang di {TRAIN_DIR}")
    train_traces, val_traces = split_traces(all_train, VAL_FRACTION, SEED)
    print(f"Trace: {len(train_traces)} train | {len(val_traces)} validasi")

    venv = SubprocVecEnv([make_env(train_traces, i, LOG_DIR, SEED) for i in range(NUM_CPU)])
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=GAMMA)

    eval_env = DummyVecEnv([lambda: Monitor(AbrEnvV41(val_traces))])
    eval_env.seed(SEED + 1000)
    eval_env = VecNormalize(eval_env, training=False, norm_obs=False, norm_reward=False)

    best_dir = os.path.join(MODEL_DIR, f"{RUN_NAME}_best")
    callbacks = [
        EvalCallback(eval_env, best_model_save_path=best_dir,
                     log_path=os.path.join(LOG_DIR, "eval"),
                     eval_freq=max(20_000 // NUM_CPU, 1), n_eval_episodes=30,
                     deterministic=True),
        CheckpointCallback(save_freq=max(200_000 // NUM_CPU, 1),
                           save_path=os.path.join(MODEL_DIR, f"{RUN_NAME}_ckpt")),
    ]

    print("=" * 60)
    print(f"  ABR PPO V41c — margin ikut buffer + turun bertahap | seed {SEED}")
    print(f"  Obs     : {OBS_DIM} dim {OBS_ORDER}")
    print(f"  Bitrate : {BITRATES} Mbps | segmen {SEGMENT_DURATION}s | cap {BUFFER_CAP}s")
    print(f"  Governor: naik +{GOV_MAX_UP_STEP} / turun -{GOV_MAX_DOWN_STEP} (bebas jika buffer < {GOV_DOWN_FREE_BUFFER:.0f}s) | "
          f"safety x{GOV_SAFETY_FACTOR} | margin {GOV_MARGIN_RATIO_MIN}-{GOV_MARGIN_RATIO_MAX} "
          f"(buffer {GOV_MARGIN_BUF_LO:.0f}-{GOV_MARGIN_BUF_HI:.0f}s) | trend {GOV_TREND_REL_MIN:+.0%}/seg")
    print(f"  Veto    : {VETO_PENALTY}")
    print(f"  Steps   : {TOTAL_STEPS:,} | env paralel: {NUM_CPU}")
    print("=" * 60)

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
        seed=SEED,
        verbose=1,
        tensorboard_log=LOG_DIR,
    )
    model.learn(total_timesteps=TOTAL_STEPS, callback=callbacks,
                tb_log_name=RUN_NAME, progress_bar=True)

    final_path = os.path.join(MODEL_DIR, RUN_NAME)
    model.save(final_path)
    venv.save(os.path.join(MODEL_DIR, f"{RUN_NAME}_vecnormalize.pkl"))
    export_contract(os.path.join(MODEL_DIR, f"{RUN_NAME}_contract.json"))
    venv.close()
    best_path = os.path.join(best_dir, "best_model")
    if not os.path.exists(best_path + ".zip"):
        print("⚠️  Belum ada model terbaik dari validasi, pakai model final.")
        best_path = final_path
    print(f"✅ Model final: {final_path}.zip | dipakai untuk evaluasi: {best_path}.zip")
    return best_path


# =============================================================================
# EVALUASI (test traces, PPO+Gov V41 vs Rate-based+Gov V41)
# =============================================================================
def rate_based_policy(obs, env):
    est = env._est_mbps() * 0.9
    idx = 0
    for i, b in enumerate(BITRATES):
        if b <= est:
            idx = i
    return idx


def run_episode(env, policy, trace_idx, target_mean):
    """target_mean None = native (level asli trace)."""
    options = {"trace_idx": trace_idx, "startup": True}
    if target_mean is None:
        options["native"] = True
    else:
        options["target_mean"] = target_mean
    obs, _ = env.reset(seed=SEED, options=options)
    rows = []
    while True:
        action = policy(obs, env)
        obs, reward, term, trunc, info = env.step(action)
        rows.append({**{k: v for k, v in info.items() if k != "reward_breakdown"},
                     **{f"R_{k}": v for k, v in info["reward_breakdown"].items()},
                     "reward": reward})
        if term or trunc:
            break
    return pd.DataFrame(rows)


def summarize(df):
    br = df["bitrate"]
    smooth = br.diff().abs().fillna(0.0)
    qoe = br - REBUF_PENALTY * df["stalling"] - SMOOTH_PENALTY * smooth
    upgrade_req = df["target_idx"] > df["prev_idx"]
    n_veto = int(df["is_vetoed"].sum())
    out = {
        "avg_bitrate": br.mean(),
        "total_stall_s": df["stalling"].sum(),
        "stall_events": int((df["stalling"] > 0).sum()),
        "startup_delay_s": df["startup_delay"].sum(),
        "switches": int((df["exec_idx"].diff().abs() > 0).sum()),
        "upgrade_req_rate": upgrade_req.mean(),
        "veto_rate": df["is_vetoed"].mean(),
        # dari semua usulan upgrade, berapa persen yang ditolak
        "veto_of_upgrades": df["is_vetoed"].sum() / max(int(upgrade_req.sum()), 1),
        "clamp_rate": df["clamped"].mean(),
        "down_clamp_rate": df["down_clamped"].mean(),
        "panic_steps": int(df["panic"].sum()),
        "qoe": qoe.mean(),
        "mean_reward": df["reward"].mean(),
        "n_veto": n_veto,
    }
    # Per gate: rate per step + porsi dari total veto (bisa > 100% total karena gate overlap)
    for gname in GATES:
        col = df[f"veto_{gname}"]
        out[f"veto_{gname}_rate"] = col.mean()
        out[f"veto_{gname}_share"] = col.sum() / n_veto if n_veto else 0.0
    return out


GATE_COLORS = {"margin": "darkorange", "buffer": "crimson", "trend": "purple"}
GATE_MARKERS = {"margin": "x", "buffer": "v", "trend": "^"}


def plot_episode(df_ppo, df_base, title, out_path):
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True,
                             gridspec_kw={"height_ratios": [1.5, 1, 1]})

    # Panel 1: throughput vs bitrate + veto per gate
    ax = axes[0]
    ax.plot(df_ppo.index, df_ppo["segment_tp"], color="steelblue", alpha=0.4, label="Throughput segmen")
    ax.plot(df_ppo.index, df_ppo["estimate_mbps"], color="gray", linestyle=":", label="EWMA estimate")
    ax.step(df_ppo.index, df_ppo["bitrate"], where="post", color="black", linewidth=2.5, label="PPO V41c")
    ax.step(df_base.index, df_base["bitrate"], where="post", color="orange", linewidth=1.5,
            linestyle="--", label="Rate-based")
    for k, gname in enumerate(GATES):
        mask = df_ppo[f"veto_{gname}"].astype(bool)
        if mask.any():
            ax.scatter(df_ppo.index[mask], df_ppo["bitrate"][mask] + 0.12 + 0.12 * k,
                       color=GATE_COLORS[gname], marker=GATE_MARKERS[gname], s=45,
                       label=f"Veto {gname}", zorder=11)
    clamp = df_ppo["clamped"].astype(bool)
    if clamp.any():
        ax.scatter(df_ppo.index[clamp], df_ppo["bitrate"][clamp] - 0.12,
                   color="teal", marker="s", s=25, label="Clamp +1", zorder=11)
    dclamp = df_ppo["down_clamped"].astype(bool)
    if dclamp.any():
        ax.scatter(df_ppo.index[dclamp], df_ppo["bitrate"][dclamp] - 0.12,
                   color="royalblue", marker="D", s=25, label="Clamp -1", zorder=11)
    for br in BITRATES:
        ax.axhline(br, linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_ylabel("Mbps")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper left", ncol=4, fontsize=8)

    # Panel 2: buffer + syarat buffer governor
    ax = axes[1]
    ax.plot(df_ppo.index, df_ppo["buffer"], color="forestgreen", linewidth=2, label="Buffer PPO")
    ax.plot(df_base.index, df_base["buffer"], color="orange", linestyle="--", label="Buffer rate-based")
    req = df_ppo["buffer_req"]
    checked = req >= 0  # -1.0 = governor tidak mengecek gate di langkah itu
    ax.scatter(df_ppo.index[checked], req[checked], color="crimson", s=12, alpha=0.7,
               label="Syarat buffer upgrade (V41c)")
    ax.axhline(PANIC_THRESHOLD, color="red", linestyle="-.", label="Panic 5.1s")
    for i in df_ppo.index[df_ppo["stalling"] > 0]:
        ax.axvspan(i - 0.5, i + 0.5, color="red", alpha=0.3)
    ax.set_ylabel("Detik")
    ax.set_ylim(0, BUFFER_CAP + 3)
    ax.legend(loc="upper left", fontsize=8, ncol=2)

    # Panel 3: reward PPO
    ax = axes[2]
    for col, c in [("R_quality", "dodgerblue"), ("R_buffer", "orange"), ("R_stall", "crimson"),
                   ("R_smooth", "purple"), ("R_veto", "gray")]:
        ax.plot(df_ppo.index, df_ppo[col], color=c, label=col)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Reward PPO")
    ax.set_xlabel("Segmen")
    ax.legend(loc="lower left", ncol=5, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_gate_breakdown(agg, out_path):
    """Bar: berapa persen langkah yang di-veto oleh masing-masing gate, per skenario bandwidth."""
    ppo = agg.xs("PPO", level="policy")
    labels = list(ppo.index)
    x = np.arange(len(labels))
    w = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for k, gname in enumerate(GATES):
        ax.bar(x + (k - 1) * w, ppo[f"veto_{gname}_rate"] * 100, w,
               color=GATE_COLORS[gname], label=gname, edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("% langkah")
    ax.set_title(f"Veto per gate (PPO V41c, seed {SEED})", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1]
    ax.bar(x - w, ppo["upgrade_req_rate"] * 100, w, color="steelblue", label="Minta upgrade",
           edgecolor="black", linewidth=0.4)
    ax.bar(x, ppo["veto_rate"] * 100, w, color="crimson", label="Di-veto",
           edgecolor="black", linewidth=0.4)
    ax.bar(x + w, ppo["clamp_rate"] * 100, w, color="teal", label="Clamp naik",
           edgecolor="black", linewidth=0.4)
    ax.bar(x + 2 * w, ppo["down_clamp_rate"] * 100, w, color="royalblue", label="Clamp turun",
           edgecolor="black", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_ylabel("% langkah")
    ax.set_title("Usulan upgrade vs intervensi governor", fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def evaluate(model_path):
    test_traces = load_traces(TEST_DIR)
    if not test_traces:
        print(f"⚠️  Test traces tidak ditemukan di {TEST_DIR}, evaluasi dilewati.")
        return
    model = PPO.load(model_path)
    ppo_policy = lambda obs, env: int(model.predict(obs, deterministic=True)[0])

    env = AbrEnvV41(test_traces)
    plot_dir = os.path.join(LOG_DIR, "eval_plots")
    os.makedirs(plot_dir, exist_ok=True)

    records = []
    step_logs = []
    print("Rata-rata native trace test (Mbps):")
    for name, raw in test_traces:
        print(f"   {name:28s} {raw.mean():.2f}")

    for i, (name, raw) in enumerate(test_traces):
        for label, m, stress in EVAL_SCENARIOS:
            mean_used = float(raw.mean()) if m is None else m
            meta = {"trace": name, "scenario": label, "stress": stress, "mean_mbps": mean_used}
            df_ppo = run_episode(env, ppo_policy, i, m)
            df_base = run_episode(env, rate_based_policy, i, m)
            records.append({**meta, "policy": "PPO", **summarize(df_ppo)})
            records.append({**meta, "policy": "RateBased", **summarize(df_base)})
            step_logs.append(df_ppo.assign(**meta, policy="PPO"))
            if label in PLOT_SCENARIOS:
                title = f"{name} @ {label} ({mean_used:.2f} Mbps) (V41c, seed {SEED})"
                plot_episode(df_ppo, df_base, title,
                             os.path.join(plot_dir, f"{name}_{label}.png"))
        print(f"   ✅ {name}")

    summary = pd.DataFrame(records)
    summary.to_csv(os.path.join(LOG_DIR, "eval_summary.csv"), index=False)
    # Log per langkah PPO (buat analisis gate lebih dalam / tuning)
    pd.concat(step_logs, ignore_index=True).to_csv(
        os.path.join(LOG_DIR, "eval_steps_ppo.csv"), index=False)

    main_cols = ["avg_bitrate", "total_stall_s", "stall_events", "switches", "qoe"]
    gov_cols = ["upgrade_req_rate", "veto_rate", "veto_of_upgrades", "clamp_rate", "down_clamp_rate",
                "veto_margin_rate", "veto_buffer_rate", "veto_trend_rate"]
    agg = summary.groupby(["scenario", "policy"], sort=False)[main_cols + gov_cols].mean()
    agg.to_csv(os.path.join(LOG_DIR, "eval_aggregate.csv"))
    plot_gate_breakdown(agg, os.path.join(LOG_DIR, "gate_breakdown.png"))

    print("\n📊 Performa (rata-rata per trace) — native/2.5/3.5/4.5 = utama, stress_* = stress test:")
    print(agg[main_cols].round(3).to_string())
    print("\n🛡️ Intervensi governor (fraksi langkah):")
    print(agg[gov_cols].round(3).to_string())
    print(f"\nFile di {LOG_DIR}: eval_summary.csv, eval_aggregate.csv, "
          f"eval_steps_ppo.csv, gate_breakdown.png, eval_plots/")


def set_seed(seed):
    """Ganti seed global + folder log/model supaya tiap seed tersimpan terpisah."""
    global SEED, LOG_DIR, RUN_NAME
    SEED = seed
    LOG_DIR = f"{LOG_DIR_BASE}_seed{seed}/"
    RUN_NAME = f"{RUN_NAME_BASE}_seed{seed}"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train + eval PPO ABR V41c")
    parser.add_argument("--seed", type=int, default=SEED, help="seed training (mis. 42, 43, 44)")
    parser.add_argument("--eval-only", metavar="MODEL_PATH",
                        help="lewati training, langsung evaluasi model .zip ini (tanpa ekstensi)")
    args = parser.parse_args()

    set_seed(args.seed)
    if args.eval_only:
        evaluate(args.eval_only)
    else:
        best = train()
        evaluate(best)
