"""
config.py — satu sumber kebenaran konstanta V43.

Prinsip: algoritma governor, estimator, observation (6 fitur) dan hyperparameter PPO
SAMA dengan V42. Yang berubah hanya dunia tempat model belajar (aset video nyata)
dan reward (R0 / R1 / R2).
"""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASSET_DIR = os.path.join(REPO_ROOT, "assets")
MPD_FILE = os.path.join(ASSET_DIR, "playlist.mpd")
SEGMENT_SIZES_FILE = os.path.join(ASSET_DIR, "segment_sizes.json")
SEGMENT_DURATIONS_FILE = os.path.join(ASSET_DIR, "segment_durations.json")
# Opsional: {"bytes": [...]} ukuran segmen audio nyata. Kalau tidak ada -> estimasi dari bandwidth MPD.
AUDIO_SIZES_FILE = os.path.join(ASSET_DIR, "audio_sizes.json")

MODEL_VERSION = "v43"
BASE_VERSION = "v42"

# ---- Video / episode -----------------------------------------------------------
# Urutan aksi = urutan bandwidth MPD (BUKAN urutan XML). Label dipakai sebagai kunci segment_sizes.json.
LEVELS = ["240p", "360p", "480p", "720p"]
NUM_ACTIONS = len(LEVELS)
INCLUDE_AUDIO = True          # tambahkan beban audio ke tiap unduhan segmen (lihat media_assets)
BUFFER_CAP = 30.0
STARTUP_PROB = 0.3
WARMUP_SEGMENTS = 3
# Posisi awal non-startup (indeks segmen, [lo, hi) relatif N): minimal MID_START_MIN_REMAINING segmen tersisa
MID_START_MIN_SEGMENT = 3
MID_START_MIN_REMAINING = 5

# ---- Observation (identik V42) -------------------------------------------------
OBS_ORDER = ["bufferNorm", "tpNorm", "lastBrNorm", "safetyNorm", "volatility", "trendNorm"]
OBS_DIM = len(OBS_ORDER)
SCALE_TARGET_MBPS = 5.1
SAFETY_LIMIT = 15.0
SAFETY_RANGE = 15.0
TREND_WINDOW = 10
TREND_RANGE = 0.5

# ---- Estimator EWMA (identik V42) ----------------------------------------------
EWMA_FAST_HALFLIFE = 2.0
EWMA_SLOW_HALFLIFE = 5.0
EWMA_DEFAULT_BPS = 500_000
EWMA_MIN_TOTAL_BYTES = 128_000
EWMA_MIN_BYTES = 16_000
EWMA_MIN_DELAY_MS = 50

# ---- Governor V41c / V42 (algoritma & threshold DIBEKUKAN) ---------------------
PANIC_THRESHOLD = 5.1
GOV_MAX_UP_STEP = 1
GOV_MAX_DOWN_STEP = 1
GOV_DOWN_FREE_BUFFER = 10.0
GOV_SAFETY_FACTOR = 2.0
GOV_VOL_CAP = 0.8
GOV_MARGIN_RATIO_MIN = 1.0
GOV_MARGIN_RATIO_MAX = 1.3
GOV_MARGIN_BUF_LO = 15.0
GOV_MARGIN_BUF_HI = 30.0
GOV_TREND_REL_MIN = -0.05
GOV_EST_FLOOR = 0.1
GATES = ["margin", "buffer", "trend"]
VETO_PENALTY = {"margin": 0.5, "buffer": 0.7, "trend": 0.3}   # dipakai R0 (dan opsional R1/R2)

# ---- Heuristik baseline (identik V42; ladder = nominal MPD) --------------------
RATE_BASED_FACTOR = 0.9
BBA_RESERVOIR = 5.0
BBA_CUSHION = 15.0

# ---- Link ----------------------------------------------------------------------
PACKET_SIZE_BITS = 1500 * 8
LINK_EFFICIENCY = 0.95
REQUEST_RTT_S = 0.08
TP_FLOOR_MBPS = 0.1
TRACE_MEAN_RANGE = (0.5, 4.5)     # mode "scaled": rata-rata trace di-rescale per episode
SCALE_MODES = ("scaled", "native")

# ---- Reward --------------------------------------------------------------------
REWARD_MODES = ("r0", "r1", "r2")
# QoE linear. Nilai 3.4 = batas atas ladder V42 (kontinuitas dengan hasil V42), BUKAN max ladder MPD (2.9).
# Pensieve memakai 4.3; ubah lewat --rebuf-penalty. Wajib SAMA untuk reward R1/R2 dan metrik evaluasi.
REBUF_PENALTY = 3.4
SMOOTH_PENALTY = 1.0
# R2: penalti hinge ternormalisasi di bawah ambang buffer: lambda * max(0, thr - buffer) / thr  (maks = lambda)
R2_BUFFER_THRESHOLD = 10.0
R2_BUFFER_WEIGHT = 0.5

# ---- Training (identik V42) ----------------------------------------------------
NUM_CPU = 4
TOTAL_STEPS = 2_000_000
CHECKPOINT_EVERY = 100_000        # 100k/300k/500k/1M/2M semuanya kelipatan ini
GAMMA = 0.99
DEFAULT_SEEDS = [42, 43, 44]
EVAL_RESET_SEED = 1234
VARIANTS = {"gov": "full", "pure": "none"}      # varian -> mode governor saat training

# Dataset sudah di-split di luar kode (tidak ada validation split internal lagi):
#   traces_folder/split_traces/{train_traces, validation_traces, test_traces} + split_manifest.json
SPLIT_ROOT = os.path.join(REPO_ROOT, "traces_folder", "split_traces")
TRAIN_DIR = os.path.join(SPLIT_ROOT, "train_traces")        # training PPO
VAL_DIR = os.path.join(SPLIT_ROOT, "validation_traces")     # pemilihan best model + tuning aturan governor
TEST_DIR = os.path.join(SPLIT_ROOT, "test_traces")          # laporan akhir (sekali)
SPLIT_MANIFEST = os.path.join(SPLIT_ROOT, "split_manifest.json")
MODEL_ROOT = os.path.join(REPO_ROOT, "models", "v43")
LOG_ROOT = os.path.join(REPO_ROOT, "logs", "rl_logs_v43")

# (label, target_mean Mbps atau None = native, stress)
EVAL_SCENARIOS = [
    ("2.5", 2.5), ("3.5", 3.5), ("4.5", 4.5),
    ("stress_1.5", 1.5), ("stress_0.8", 0.8),
    ("native", None),
]


def run_name(variant, reward, seed):
    return f"{MODEL_VERSION}_{variant}_{reward}_s{seed}"
