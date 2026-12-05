"""
ModelV40_ablation — Ablation study: PPO + Governor vs PPO Murni
=============================================================================
Pertanyaan yang dijawab:
  1. Governor-nya ngebantu gak?            -> PPO+Gov  vs  PPO-Murni
  2. Seberapa bergantung V40 ke governor?  -> PPO+Gov  vs  V40-NoGov
  3. AI ngalahin aturan simpel gak?        -> PPO+Gov  vs  RateBased+Gov

Skenario evaluasi:
  | Nama           | Model             | Training      | Evaluasi      |
  |----------------|-------------------|---------------|---------------|
  | PPO+Gov        | V40 (sudah ada)   | pakai gov     | pakai gov     |
  | PPO-Murni      | model baru        | TANPA gov     | TANPA gov     |
  | V40-NoGov      | V40 (sudah ada)   | pakai gov     | TANPA gov     |
  | RateBased+Gov  | aturan            | -             | pakai gov     |

"TANPA governor" = PPO 100% murni: tidak ada panic mode, tidak ada veto.
Usulan PPO langsung dieksekusi apa adanya.

Semua simulasi (link, estimator EWMA, observasi, reward) IDENTIK dengan
ModelV40.py. Bedanya cuma satu flag: `use_governor`.

Karena reward V40 mengandung penalti veto (yang tidak ada di mode murni),
`mean_reward` tidak adil untuk dibandingkan antar skenario. Pakai `qoe`
(QoE linear ala Pensieve) sebagai metrik netral:
    qoe/segmen = bitrate - REBUF_PENALTY * stall - SMOOTH_PENALTY * |Δbitrate|

MULTI-SEED (3 ronde):
  Tiap seed di SEEDS = satu "kocokan" training. Untuk tiap seed dilatih
  1 model PPO+Gov dan 1 model PPO-Murni, lalu semuanya dievaluasi dan
  dilaporkan sebagai rata-rata ± std antar seed.
  - Seed 42 memakai model yang SUDAH ADA (nama tanpa akhiran), tidak dilatih ulang.
  - Seed lain disimpan dengan akhiran _s43, _s44, dst.
  - Model yang sudah ada dilewati (aman kalau run terputus, tinggal jalankan lagi).
  - Pembagian train/validasi tetap pakai SEED=42 untuk semua ronde, jadi yang
    berubah antar ronde hanya keacakan training-nya.

Cara pakai:
  python training/ModelV40_ablation.py                           # train yang belum ada + evaluasi
  python training/ModelV40_ablation.py --seeds 42 43 44          # pilih seed sendiri
  python training/ModelV40_ablation.py --stage eval              # evaluasi saja
  python training/ModelV40_ablation.py --force                   # latih ulang semua seed
=============================================================================
"""

import os
import json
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
# KONTRAK SIM <-> JS  (identik ModelV40.py)
# =============================================================================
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

PANIC_THRESHOLD = 5.1
GOV_BUFFER_BASE = 15.0
GOV_BUFFER_VOL_K = 10.0
GOV_BUFFER_TREND_K = 5.0
GOV_SAFE_MARGIN = 0.3
GOV_TREND_MIN = -0.1

OBS_ORDER = ["bufferNorm", "tpNorm", "lastBrNorm", "safetyNorm", "volatility", "trendNorm"]
OBS_DIM = len(OBS_ORDER)

# =============================================================================
# PARAMETER SIMULASI (identik ModelV40.py)
# =============================================================================
PACKET_SIZE_BITS = 1500 * 8
LINK_EFFICIENCY = 0.95
REQUEST_RTT_S = 0.08
TP_FLOOR_MBPS = 0.1
TRACE_MEAN_RANGE = (0.5, 4.5)
STARTUP_PROB = 0.3
WARMUP_SEGMENTS = 3
MAX_STEPS = 100

VETO_PENALTY = {"margin": 0.2, "buffer": 0.3, "trend": 0.1}

# =============================================================================
# PARAMETER TRAINING (identik ModelV40.py supaya adil)
# =============================================================================
SEED = 42                 # seed TETAP untuk split train/validasi & reset evaluasi
SEEDS = [42, 43, 44]      # "ronde" training: tiap seed = 1 model PPO+Gov + 1 model PPO-Murni
NUM_CPU = 4
TOTAL_STEPS = 2_000_000
VAL_FRACTION = 0.15
GAMMA = 0.99

TRAIN_DIR = "./traces_folder/mahimahi_traces/train_traces"
TEST_DIR = "./traces_folder/mahimahi_traces/test_traces"
MODEL_DIR = "./models/"
LOG_DIR = "./logs/rl_logs_v40_ablation/"

RUN_V40 = "hybrid_4bitrate_v40_governor"     # nama run di ModelV40.py
RUN_PURE = "hybrid_4bitrate_v40_pure"

EVAL_MEANS = [0.8, 1.5, 2.5, 3.5]
PLOT_MEAN = 1.5

# Metrik netral QoE linear (ala Pensieve, penalti rebuffer = bitrate tertinggi)
REBUF_PENALTY = max(BITRATES)
SMOOTH_PENALTY = 1.0

SCENARIOS = [
    # nama,           sumber policy, use_governor
    ("PPO+Gov",       "v40",  True),
    ("PPO-Murni",     "pure", False),
    ("V40-NoGov",     "v40",  False),
    ("RateBased+Gov", "rate", True),
]
SCENARIO_COLORS = {
    "PPO+Gov": "black",
    "PPO-Murni": "crimson",
    "V40-NoGov": "darkorchid",
    "RateBased+Gov": "orange",
}
SCENARIO_STYLES = {
    "PPO+Gov": "-",
    "PPO-Murni": "-",
    "V40-NoGov": ":",
    "RateBased+Gov": "--",
}


# =============================================================================
# BANDWIDTH ESTIMATOR (identik ModelV40.py / JS)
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
# GOVERNOR (identik ModelV40.py)
# =============================================================================
def governor(buffer_s, target_idx, current_idx, est_mbps, volatility, trend):
    violated = {"margin": False, "buffer": False, "trend": False}

    if buffer_s <= PANIC_THRESHOLD:
        return 0, target_idx > 0, violated, True

    if target_idx <= current_idx:
        return target_idx, False, violated, False

    dynamic_buffer_req = GOV_BUFFER_BASE + volatility * GOV_BUFFER_VOL_K
    if trend < 0:
        dynamic_buffer_req += abs(trend) * GOV_BUFFER_TREND_K

    margin_ok = (est_mbps - BITRATES[target_idx]) > GOV_SAFE_MARGIN * (1.0 + volatility)
    buffer_ok = buffer_s > dynamic_buffer_req
    trend_ok = trend >= GOV_TREND_MIN

    if margin_ok and buffer_ok and trend_ok:
        return target_idx, False, violated, False

    violated = {"margin": not margin_ok, "buffer": not buffer_ok, "trend": not trend_ok}
    return current_idx, True, violated, False


def no_governor(target_idx):
    """Mode PPO murni: usulan langsung dieksekusi. Tanpa panic, tanpa veto."""
    return target_idx, False, {"margin": False, "buffer": False, "trend": False}, False


# =============================================================================
# TRACE & LINK (identik ModelV40.py)
# =============================================================================
def load_mahimahi_trace(path):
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
    # Seed sama dengan V40 -> pembagian train/validasi juga sama persis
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
# ENVIRONMENT — sama dengan AbrEnvV40, plus flag use_governor
# =============================================================================
class AbrEnvAblation(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, traces, use_governor=True, max_steps=MAX_STEPS):
        super().__init__()
        assert traces, "List trace kosong"
        self.traces = traces
        self.use_governor = use_governor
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

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        options = options or {}

        trace_idx = options.get("trace_idx", int(rng.integers(len(self.traces))))
        name, raw = self.traces[trace_idx % len(self.traces)]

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

    def step(self, action):
        target_idx = int(np.clip(np.asarray(action).item(), 0, NUM_ACTIONS - 1))
        prev_idx = self.last_idx
        buffer = self.buffer

        est_mbps = self._est_mbps()
        vol = self.bw.volatility()
        trend = compute_trend(self.tp_history)

        if self.use_governor:
            exec_idx, is_vetoed, violated, panic = governor(
                buffer, target_idx, prev_idx, est_mbps, vol, trend)
        else:
            exec_idx, is_vetoed, violated, panic = no_governor(target_idx)

        dt, seg_tp = self._download(exec_idx)

        stall = max(0.0, dt - buffer)
        new_buffer = max(0.0, buffer - dt) + SEGMENT_DURATION
        if new_buffer > BUFFER_CAP:
            self.link.idle(new_buffer - BUFFER_CAP)
            new_buffer = BUFFER_CAP
        counted_stall = 0.0 if self.is_startup else stall
        startup_delay = dt if self.is_startup else 0.0

        # ---------------- REWARD (identik V40) ----------------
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

        r_veto = 0.0
        if is_vetoed and not panic:
            r_veto = -sum(VETO_PENALTY[k] for k, v in violated.items() if v)

        reward = r_quality + r_buffer + r_drain + r_stall + r_smooth + r_veto

        self.buffer = new_buffer
        self.last_idx = exec_idx
        self.is_startup = False
        self.step_count += 1
        truncated = self.step_count >= self.max_steps

        info = {
            "buffer": new_buffer,
            "bitrate": chosen,
            "prev_idx": prev_idx,
            "target_idx": target_idx,
            "exec_idx": exec_idx,
            "is_vetoed": is_vetoed and not panic,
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
def make_env(traces, rank, log_dir, seed, use_governor):
    def _init():
        env = AbrEnvAblation(traces, use_governor=use_governor)
        env = Monitor(env, os.path.join(log_dir, f"train_{rank}"))
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        return env
    return _init


def export_contract(path, use_governor):
    contract = {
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
        # null = model ini dilatih TANPA governor dan TANPA panic mode
        "governor": None if not use_governor else {
            "panic_threshold_s": PANIC_THRESHOLD,
            "buffer_base_s": GOV_BUFFER_BASE,
            "buffer_vol_k": GOV_BUFFER_VOL_K,
            "buffer_trend_k": GOV_BUFFER_TREND_K,
            "safe_margin_mbps": GOV_SAFE_MARGIN,
            "trend_min": GOV_TREND_MIN,
        },
    }
    with open(path, "w") as f:
        json.dump(contract, f, indent=2)


def best_model_path(run_name):
    return os.path.join(MODEL_DIR, f"{run_name}_best", "best_model")


def run_name_for(base, seed):
    """Seed 42 = nama lama (model yang sudah dilatih), seed lain diberi akhiran _s<seed>."""
    return base if seed == 42 else f"{base}_s{seed}"


def resolve_model(run_name):
    """Path model terbaik dari validasi, fallback ke model final. None kalau belum ada."""
    for path in (best_model_path(run_name), os.path.join(MODEL_DIR, run_name)):
        if os.path.exists(path + ".zip"):
            return path
    return None


def train(run_name, use_governor, seed=SEED, total_steps=TOTAL_STEPS):
    log_dir = os.path.join(LOG_DIR, run_name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    set_random_seed(seed)

    all_train = load_traces(TRAIN_DIR)
    if len(all_train) < 2:
        raise RuntimeError(f"Trace training kurang di {TRAIN_DIR}")
    train_traces, val_traces = split_traces(all_train, VAL_FRACTION, SEED)
    print(f"Trace: {len(train_traces)} train | {len(val_traces)} validasi")

    venv = SubprocVecEnv([make_env(train_traces, i, log_dir, seed, use_governor)
                          for i in range(NUM_CPU)])
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=GAMMA)

    eval_env = DummyVecEnv([lambda: Monitor(AbrEnvAblation(val_traces, use_governor=use_governor))])
    eval_env.seed(seed + 1000)
    eval_env = VecNormalize(eval_env, training=False, norm_obs=False, norm_reward=False)

    best_dir = os.path.join(MODEL_DIR, f"{run_name}_best")
    callbacks = [
        EvalCallback(eval_env, best_model_save_path=best_dir,
                     log_path=os.path.join(log_dir, "eval"),
                     eval_freq=max(20_000 // NUM_CPU, 1), n_eval_episodes=30,
                     deterministic=True),
        CheckpointCallback(save_freq=max(200_000 // NUM_CPU, 1),
                           save_path=os.path.join(MODEL_DIR, f"{run_name}_ckpt")),
    ]

    mode = "PPO + Governor" if use_governor else "PPO MURNI (tanpa governor & panic)"
    print("=" * 60)
    print(f"  Ablation V40 — {mode}")
    print(f"  Run     : {run_name} | seed {seed}")
    print(f"  Steps   : {total_steps:,} | env paralel: {NUM_CPU}")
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
        seed=seed,
        verbose=1,
        tensorboard_log=LOG_DIR,
    )
    model.learn(total_timesteps=total_steps, callback=callbacks,
                tb_log_name=run_name, progress_bar=True)

    final_path = os.path.join(MODEL_DIR, run_name)
    model.save(final_path)
    venv.save(os.path.join(MODEL_DIR, f"{run_name}_vecnormalize.pkl"))
    export_contract(os.path.join(MODEL_DIR, f"{run_name}_contract.json"), use_governor)
    venv.close()

    best_path = best_model_path(run_name)
    if not os.path.exists(best_path + ".zip"):
        print("⚠️  Belum ada model terbaik dari validasi, pakai model final.")
        best_path = final_path
    print(f"✅ {run_name} selesai -> {best_path}.zip")
    return best_path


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


def ppo_policy(model):
    return lambda obs, env: int(model.predict(obs, deterministic=True)[0])


def run_episode(env, policy, trace_idx, target_mean):
    obs, _ = env.reset(seed=SEED, options={
        "trace_idx": trace_idx, "target_mean": target_mean, "startup": True})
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
    return {
        "avg_bitrate": br.mean(),
        "total_stall_s": df["stalling"].sum(),
        "stall_events": int((df["stalling"] > 0).sum()),
        "startup_delay_s": df["startup_delay"].sum(),
        "switches": int((df["exec_idx"].diff().abs() > 0).sum()),
        # seberapa sering policy MINTA naik (terlihat juga di mode murni)
        "upgrade_req_rate": (df["target_idx"] > df["prev_idx"]).mean(),
        "veto_rate": df["is_vetoed"].mean(),
        "panic_steps": int(df["panic"].sum()),
        "qoe": qoe.mean(),
        "mean_reward": df["reward"].mean(),
    }


def plot_trace(dfs, title, out_path):
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1]})

    ax = axes[0]
    ref = dfs["PPO+Gov"]
    ax.plot(ref.index, ref["segment_tp"], color="steelblue", alpha=0.3,
            label="Throughput segmen (PPO+Gov)")
    for name, df in dfs.items():
        ax.step(df.index, df["bitrate"], where="post",
                color=SCENARIO_COLORS[name], linestyle=SCENARIO_STYLES[name],
                linewidth=2.2 if name == "PPO+Gov" else 1.6, label=name)
    for br in BITRATES:
        ax.axhline(br, linestyle="--", linewidth=0.8, alpha=0.3)
    ax.set_ylabel("Mbps")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper left", ncol=5, fontsize=9)

    ax = axes[1]
    for name, df in dfs.items():
        ax.plot(df.index, df["buffer"], color=SCENARIO_COLORS[name],
                linestyle=SCENARIO_STYLES[name], linewidth=1.6, label=name)
        stall_idx = df.index[df["stalling"] > 0]
        if len(stall_idx):
            ax.scatter(stall_idx, np.full(len(stall_idx), 1.0), marker="v", s=70,
                       color=SCENARIO_COLORS[name], zorder=10)
    ax.axhline(SAFETY_LIMIT, color="orange", linestyle=":", linewidth=1)
    ax.axhline(PANIC_THRESHOLD, color="red", linestyle="-.", linewidth=1)
    ax.set_ylabel("Buffer (detik)  |  ▼ = stall")
    ax.set_xlabel("Segmen (catatan: tiap skenario punya jam simulasi sendiri)")
    ax.set_ylim(0, BUFFER_CAP + 3)
    ax.legend(loc="upper right", ncol=4, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


PLOT_METRICS = [
    ("avg_bitrate", "Rata-rata bitrate (Mbps)"),
    ("total_stall_s", "Total stall per episode (detik)"),
    ("switches", "Jumlah switch per episode"),
    ("qoe", "QoE linear per segmen"),
]
EVAL_COLS = ["avg_bitrate", "total_stall_s", "stall_events", "startup_delay_s",
             "switches", "upgrade_req_rate", "veto_rate", "qoe"]


def _sort_scenarios(df):
    order = {s[0]: k for k, s in enumerate(SCENARIOS)}
    return df.sort_index(key=lambda idx: idx.map(order) if idx.name == "scenario" else idx)


def plot_aggregate(agg_mean, agg_std, n_seeds, out_path):
    names = [s[0] for s in SCENARIOS]
    means = sorted(agg_mean.index.get_level_values("mean_mbps").unique())
    x = np.arange(len(means))
    w = 0.8 / len(names)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (col, label) in zip(axes.flat, PLOT_METRICS):
        for j, name in enumerate(names):
            vals = [agg_mean.loc[(m, name), col] if (m, name) in agg_mean.index else np.nan
                    for m in means]
            errs = [agg_std.loc[(m, name), col] if (m, name) in agg_std.index else 0.0
                    for m in means]
            ax.bar(x + (j - (len(names) - 1) / 2) * w, vals, w,
                   yerr=errs if n_seeds > 1 else None, capsize=3,
                   color=SCENARIO_COLORS[name], label=name,
                   alpha=0.85, edgecolor="black", linewidth=0.4,
                   error_kw={"elinewidth": 1, "ecolor": "black"})
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m} Mbps" for m in means])
        ax.set_title(label, fontweight="bold")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(fontsize=9)
    subtitle = f"{n_seeds} seed, error bar = std antar seed" if n_seeds > 1 else "1 seed"
    fig.suptitle(f"Ablation V40 — rata-rata di semua test trace ({subtitle})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def head_to_head(per_seed, a, b, metric="qoe", higher_is_better=True):
    """Berapa seed di mana skenario a mengalahkan b, per skenario bandwidth."""
    rows = []
    for m in sorted(per_seed.index.get_level_values("mean_mbps").unique()):
        sub = per_seed.xs(m, level="mean_mbps")[metric].unstack("scenario")
        if a not in sub or b not in sub:
            continue
        diff = (sub[a] - sub[b]) if higher_is_better else (sub[b] - sub[a])
        rows.append({
            "mean_mbps": m,
            "match": f"{a} vs {b}",
            "metric": metric,
            "wins": f"{int((diff > 1e-9).sum())}/{len(diff)}",
            "ties": int((diff.abs() <= 1e-9).sum()),
            "diff_mean": diff.mean(),
            "diff_std": diff.std(ddof=1) if len(diff) > 1 else 0.0,
        })
    return rows


def evaluate(seeds):
    test_traces = load_traces(TEST_DIR)
    if not test_traces:
        print(f"⚠️  Test traces tidak ditemukan di {TEST_DIR}, evaluasi dilewati.")
        return None

    env = AbrEnvAblation(test_traces)
    plot_dir = os.path.join(LOG_DIR, "eval_plots")
    os.makedirs(plot_dir, exist_ok=True)

    records = []
    used_seeds = []
    for seed in seeds:
        v40_path = resolve_model(run_name_for(RUN_V40, seed))
        pure_path = resolve_model(run_name_for(RUN_PURE, seed))
        if v40_path is None or pure_path is None:
            print(f"⚠️  Seed {seed} dilewati: model belum lengkap "
                  f"(PPO+Gov: {v40_path}, PPO-Murni: {pure_path}).")
            continue
        used_seeds.append(seed)
        print(f"\n🎲 Evaluasi seed {seed}")

        policies = {
            "v40": ppo_policy(PPO.load(v40_path)),
            "pure": ppo_policy(PPO.load(pure_path)),
            "rate": rate_based_policy,   # deterministik, hasilnya sama di semua seed
        }
        make_plots = seed == seeds[0]    # plot per trace cukup untuk seed pertama

        for i, (name, _) in enumerate(test_traces):
            for m in EVAL_MEANS:
                dfs = {}
                for scen, src, use_gov in SCENARIOS:
                    env.use_governor = use_gov
                    df = run_episode(env, policies[src], i, m)
                    dfs[scen] = df
                    records.append({"seed": seed, "trace": name, "mean_mbps": m,
                                    "scenario": scen, **summarize(df)})
                if make_plots and m == PLOT_MEAN:
                    plot_trace(dfs, f"{name} @ mean {m} Mbps (seed {seed})",
                               os.path.join(plot_dir, f"{name}_{m}.png"))
            print(f"   ✅ {name}")

    if not records:
        print("⚠️  Tidak ada seed yang bisa dievaluasi.")
        return None

    n_seeds = len(used_seeds)
    summary = pd.DataFrame(records)
    summary.to_csv(os.path.join(LOG_DIR, "ablation_summary.csv"), index=False)

    # 1) rata-rata per seed (di atas semua trace), 2) mean ± std antar seed
    per_seed = summary.groupby(["seed", "mean_mbps", "scenario"])[EVAL_COLS].mean()
    per_seed.to_csv(os.path.join(LOG_DIR, "ablation_per_seed.csv"))

    grouped = per_seed.groupby(["mean_mbps", "scenario"])
    agg_mean = _sort_scenarios(grouped.mean())
    agg_std = _sort_scenarios(grouped.std(ddof=1).fillna(0.0)) if n_seeds > 1 \
        else agg_mean * 0.0

    combined = agg_mean.add_suffix("_mean").join(agg_std.add_suffix("_std"))
    combined = combined[[f"{c}_{s}" for c in EVAL_COLS for s in ("mean", "std")]]
    combined.to_csv(os.path.join(LOG_DIR, "ablation_aggregate.csv"))
    plot_aggregate(agg_mean, agg_std, n_seeds, os.path.join(LOG_DIR, "ablation_aggregate.png"))

    # Head-to-head antar seed
    h2h = []
    h2h += head_to_head(per_seed, "PPO-Murni", "PPO+Gov", "qoe")
    h2h += head_to_head(per_seed, "PPO+Gov", "RateBased+Gov", "qoe")
    h2h += head_to_head(per_seed, "PPO-Murni", "RateBased+Gov", "qoe")
    h2h += head_to_head(per_seed, "PPO+Gov", "V40-NoGov", "qoe")
    h2h += head_to_head(per_seed, "PPO-Murni", "PPO+Gov", "total_stall_s", higher_is_better=False)
    h2h += head_to_head(per_seed, "PPO+Gov", "PPO-Murni", "switches", higher_is_better=False)
    h2h_df = pd.DataFrame(h2h)
    h2h_df.to_csv(os.path.join(LOG_DIR, "ablation_head_to_head.csv"), index=False)

    # ---------------- Cetak ringkasan ----------------
    pretty = pd.DataFrame(index=agg_mean.index)
    for col in ["avg_bitrate", "total_stall_s", "switches", "veto_rate", "qoe"]:
        pretty[col] = [f"{mu:.3f} ± {sd:.3f}" for mu, sd in
                       zip(agg_mean[col], agg_std[col])]
    print(f"\n📊 Ringkasan ablation — mean ± std dari {n_seeds} seed {used_seeds}:")
    print(pretty.to_string())

    if n_seeds > 1:
        print("\n🥊 Head-to-head (berapa seed skenario pertama menang):")
        for _, r in h2h_df.iterrows():
            print(f"   {r['mean_mbps']:>4} Mbps | {r['match']:<28} | {r['metric']:<13} | "
                  f"menang {r['wins']} (seri {r['ties']}) | "
                  f"selisih {r['diff_mean']:+.3f} ± {r['diff_std']:.3f}")
        print("   Catatan: menang di SEMUA seed + selisih > std -> beda nyata. "
              "Menang campur -> anggap seri.")

    print(f"\nFile di {LOG_DIR}: ablation_summary.csv, ablation_per_seed.csv, "
          f"ablation_aggregate.csv, ablation_head_to_head.csv, ablation_aggregate.png")
    return combined


# =============================================================================
# MAIN
# =============================================================================
def train_all(seeds, total_steps, force):
    for seed in seeds:
        for base, use_gov in [(RUN_V40, True), (RUN_PURE, False)]:
            name = run_name_for(base, seed)
            existing = resolve_model(name)
            # Model V40 seed 42 berasal dari ModelV40.py -> tidak pernah ditimpa
            protected = base == RUN_V40 and seed == 42
            if existing and (not force or protected):
                print(f"⏭️  {name} sudah ada ({existing}.zip), dilewati.")
                continue
            if protected and not existing:
                print(f"⚠️  Model V40 seed 42 ({name}) belum ada. Jalankan ModelV40.py dulu "
                      f"atau latih di sini sekarang.")
            train(name, use_governor=use_gov, seed=seed, total_steps=total_steps)


def main():
    p = argparse.ArgumentParser(description="Ablation V40 multi-seed: PPO+Governor vs PPO murni")
    p.add_argument("--stage", choices=["all", "train", "eval"], default="all",
                   help="all = latih model yang belum ada, lalu evaluasi")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS,
                   help="daftar seed (ronde), default: 42 43 44")
    p.add_argument("--steps", type=int, default=TOTAL_STEPS)
    p.add_argument("--force", action="store_true",
                   help="latih ulang walau model sudah ada (kecuali V40 seed 42)")
    args = p.parse_args()

    print(f"🎲 Seed: {args.seeds}")
    if args.stage in ("all", "train"):
        train_all(args.seeds, args.steps, args.force)
    if args.stage in ("all", "eval"):
        evaluate(args.seeds)


if __name__ == "__main__":
    main()