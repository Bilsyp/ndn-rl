"""
Konfigurasi terpusat pensieve-ppo (satu sumber kebenaran untuk simulator, env, train, test, export).

Port dari Godka/Pensieve-PPO (branch torch). Semua konstanta yang di aslinya tersebar di
core.py / env.py / train.py / test.py dikumpulkan di sini.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
TRAIN_TRACES = os.path.join(DATA_DIR, "traces", "train")
TEST_TRACES = os.path.join(DATA_DIR, "traces", "test")
SEGMENT_SIZES_FILE = os.path.join(DATA_DIR, "segment_sizes.json")
SEGMENT_DURATIONS_FILE = os.path.join(DATA_DIR, "segment_durations.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")          # tidak di-commit

# ---- Video (video NDN sendiri; ukuran segmen ASLI dari segment_sizes.json) ----
LEVELS = ["240p", "360p", "480p", "720p"]            # urutan = indeks aksi
# Bitrate nominal dari playlist.mpd (bps -> Kbps). Dipakai untuk reward & state bitrate terakhir.
VIDEO_BIT_RATE = [400.643, 711.692, 1395.554, 2901.659]   # Kbps
A_DIM = len(LEVELS)

# ---- State Pensieve ----
S_INFO = 6          # bitrate terakhir, buffer, throughput, delay, ukuran chunk berikut, sisa chunk
S_LEN = 8           # riwayat 8 chunk terakhir
S_DIM = [S_INFO, S_LEN]
BUFFER_NORM_FACTOR = 10.0
M_IN_K = 1000.0
DEFAULT_QUALITY = 1  # kualitas chunk pertama (indeks level)

# ---- Reward (QoE linear Pensieve) ----
REBUF_PENALTY = 4.3
SMOOTH_PENALTY = 1.0

# ---- Simulator jaringan ----
MILLISECONDS_IN_SECOND = 1000.0
B_IN_MB = 1000000.0
BITS_IN_BYTE = 8.0
BUFFER_THRESH = 30.0 * MILLISECONDS_IN_SECOND   # ms. Samakan dengan buffer goal Shaka di client
DRAIN_BUFFER_SLEEP_TIME = 500.0                 # ms
PACKET_PAYLOAD_PORTION = 0.95
LINK_RTT = 80.0                                 # ms
NOISE_LOW = 0.9                                 # noise delay, hanya saat training
NOISE_HIGH = 1.1
TP_FLOOR_MBPS = 0.1                             # lantai throughput (hindari bagi nol)

# Trace di-skala ke rata-rata acak (training) atau tetap (evaluasi), sama seperti ndn-rl V42
TRACE_MEAN_RANGE = (0.5, 4.5)                   # Mbps
EVAL_SCENARIOS = [("2.5", 2.5), ("3.5", 3.5), ("4.5", 4.5),
                  ("stress_1.5", 1.5), ("stress_0.8", 0.8)]

# ---- Training (hyperparameter PPO ada di ppo2.py, TIDAK diubah) ----
NUM_AGENTS = 4                  # asli 16; sesuaikan dengan jumlah core
ACTOR_LR_RATE = 1e-4
TRAIN_SEQ_LEN = 1000
TRAIN_EPOCH = 500000
MODEL_SAVE_INTERVAL = 300
VAL_FRACTION = 0.15             # porsi trace train untuk memilih best.pth (trace test tidak disentuh)
SPLIT_SEED = 42                 # split tetap untuk semua seed training
RANDOM_SEED = 42
DEFAULT_SEEDS = [42, 43, 44]

# ---- Baseline heuristik (untuk test.py) ----
RATE_BASED_FACTOR = 0.9         # sama dengan ndn-rl
BBA_RESERVOIR = 5.0
BBA_CUSHION = 15.0
