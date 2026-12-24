"""
Simulator jaringan + video (adaptasi core.py + fixed_env.py + load_trace.py Pensieve-PPO).

Perbedaan dari aslinya:
  * Video = video NDN sendiri: ukuran segmen asli (data/segment_sizes.json) dan durasi per
    segmen (data/segment_durations.json), bukan envivio/video_size_N dan chunk 4 detik tetap.
  * Satu kelas `Environment` untuk training (acak + noise) dan evaluasi (`fixed=True`:
    deterministik, trace berurutan, mulai dari awal trace) menggantikan core.py + fixed_env.py.
  * Trace dibaca dari dua format: teks `detik<TAB>Mbps` (Pensieve) atau log Mahimahi
    (timestamp ms per paket, seperti ndn-rl). Trace di-skala ke rata-rata tertentu.
  * Throughput trace dikunci minimal TP_FLOOR_MBPS supaya tidak ada pembagian nol.
"""
import json
import os

import numpy as np

import config as cfg


# --------------------------------------------------------------------------- trace
def _parse_trace_file(path):
    """Return (time[s], bw[Mbps]) dengan time[0] = 0, format Pensieve."""
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if parts:
                rows.append([float(x) for x in parts])
    if not rows:
        return None
    if len(rows[0]) >= 2:                       # format Pensieve: detik Mbps
        arr = np.array([r[:2] for r in rows])
        return arr[:, 0], arr[:, 1]
    # format Mahimahi: satu timestamp (ms) per paket 1500 byte
    ts = np.array([r[0] for r in rows])
    seconds = (ts // 1000).astype(int)
    counts = np.bincount(seconds, minlength=seconds.max() + 1)
    mbps = counts * 1500 * 8 / 1e6
    time = np.arange(len(mbps) + 1, dtype=float)
    bw = np.concatenate([[mbps[0]], mbps])      # bw[i] berlaku untuk interval (time[i-1], time[i]]
    return time, bw


def load_trace(folder):
    """Return list [(nama, time, bw)] terurut nama (urutan reproducible)."""
    traces = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if name.startswith(".") or not os.path.isfile(path):
            continue
        parsed = _parse_trace_file(path)
        if parsed is None or len(parsed[0]) < 3 or np.mean(parsed[1][1:]) <= 0:
            continue
        traces.append((name, *parsed))
    if not traces:
        raise FileNotFoundError(f"Tidak ada trace valid di {folder}")
    return traces


def split_traces(traces, val_fraction=cfg.VAL_FRACTION, seed=cfg.SPLIT_SEED):
    """Return (train, val). Split tetap, sama polanya dengan ndn-rl V42."""
    if len(traces) < 2:
        raise ValueError("Butuh minimal 2 trace di folder train (untuk split train/validasi)")
    idx = np.random.default_rng(seed).permutation(len(traces))
    n_val = max(1, int(len(traces) * val_fraction))
    return [traces[i] for i in idx[n_val:]], [traces[i] for i in idx[:n_val]]


def load_video():
    """Return (sizes[level][segmen] dalam byte, durations[segmen] dalam detik)."""
    with open(cfg.SEGMENT_SIZES_FILE) as f:
        raw = json.load(f)
    with open(cfg.SEGMENT_DURATIONS_FILE) as f:
        durations = [float(x) for x in json.load(f)]
    sizes = [[int(x) for x in raw[label]] for label in cfg.LEVELS]
    assert all(len(row) == len(durations) for row in sizes), "jumlah segmen tidak konsisten"
    return sizes, durations


# --------------------------------------------------------------------------- simulator
class Environment:
    def __init__(self, traces, random_seed=cfg.RANDOM_SEED, fixed=False, target_mean=None):
        """
        traces      : keluaran load_trace()
        fixed       : True = evaluasi deterministik (tanpa noise, trace berurutan, mulai dari awal)
        target_mean : Mbps. Fixed: skala trace ke rata-rata ini (None = tanpa skala).
                      Training (fixed=False): diabaikan, rata-rata diacak dari TRACE_MEAN_RANGE.
        """
        self.traces = traces
        self.fixed = fixed
        self.target_mean = target_mean
        self.rng = np.random.RandomState(random_seed)
        self.video_size, self.durations = load_video()
        self.total_chunks = len(self.durations)

        self.video_chunk_counter = 0
        self.buffer_size = 0.0          # ms
        self.trace_idx = 0 if fixed else self.rng.randint(len(traces))
        self._load_trace()
        self.mahimahi_ptr = 1 if fixed else self.rng.randint(1, len(self.cooked_bw))
        self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr - 1]

    @property
    def trace_name(self):
        return self.traces[self.trace_idx][0]

    def _load_trace(self):
        _, time, bw = self.traces[self.trace_idx]
        if self.fixed:
            target = self.target_mean
        else:
            target = self.rng.uniform(*cfg.TRACE_MEAN_RANGE)
        bw = np.asarray(bw, dtype=float)
        if target is not None:
            bw = bw * (target / max(bw[1:].mean(), 1e-9))
        self.cooked_time = np.asarray(time, dtype=float)
        self.cooked_bw = np.maximum(bw, cfg.TP_FLOOR_MBPS)

    def _advance_ptr(self):
        self.mahimahi_ptr += 1
        if self.mahimahi_ptr >= len(self.cooked_bw):     # ulang dari awal trace
            self.mahimahi_ptr = 1
            self.last_mahimahi_time = 0.0

    def get_video_chunk(self, quality):
        assert 0 <= quality < cfg.A_DIM
        idx = self.video_chunk_counter
        chunk_len_ms = self.durations[idx] * cfg.MILLISECONDS_IN_SECOND
        video_chunk_size = self.video_size[quality][idx]

        delay = 0.0                 # detik (diubah ke ms di bawah)
        sent = 0.0                  # byte
        while True:
            throughput = self.cooked_bw[self.mahimahi_ptr] * cfg.B_IN_MB / cfg.BITS_IN_BYTE  # B/s
            duration = self.cooked_time[self.mahimahi_ptr] - self.last_mahimahi_time
            payload = throughput * duration * cfg.PACKET_PAYLOAD_PORTION
            if sent + payload > video_chunk_size:
                frac = (video_chunk_size - sent) / throughput / cfg.PACKET_PAYLOAD_PORTION
                delay += frac
                self.last_mahimahi_time += frac
                break
            sent += payload
            delay += duration
            self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr]
            self._advance_ptr()

        delay *= cfg.MILLISECONDS_IN_SECOND
        delay += cfg.LINK_RTT
        if not self.fixed:
            delay *= self.rng.uniform(cfg.NOISE_LOW, cfg.NOISE_HIGH)

        rebuf = max(delay - self.buffer_size, 0.0)
        self.buffer_size = max(self.buffer_size - delay, 0.0) + chunk_len_ms

        sleep_time = 0.0
        if self.buffer_size > cfg.BUFFER_THRESH:
            drain = self.buffer_size - cfg.BUFFER_THRESH
            sleep_time = np.ceil(drain / cfg.DRAIN_BUFFER_SLEEP_TIME) * cfg.DRAIN_BUFFER_SLEEP_TIME
            self.buffer_size -= sleep_time
            remaining = sleep_time
            while True:                                  # jaringan jalan terus selama idle
                duration = self.cooked_time[self.mahimahi_ptr] - self.last_mahimahi_time
                if duration > remaining / cfg.MILLISECONDS_IN_SECOND:
                    self.last_mahimahi_time += remaining / cfg.MILLISECONDS_IN_SECOND
                    break
                remaining -= duration * cfg.MILLISECONDS_IN_SECOND
                self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr]
                self._advance_ptr()

        return_buffer_size = self.buffer_size
        self.video_chunk_counter += 1
        video_chunk_remain = self.total_chunks - self.video_chunk_counter

        end_of_video = False
        if self.video_chunk_counter >= self.total_chunks:
            end_of_video = True
            self.buffer_size = 0.0
            self.video_chunk_counter = 0
            if self.fixed:
                self.trace_idx = (self.trace_idx + 1) % len(self.traces)
                self._load_trace()
                self.mahimahi_ptr = 1
            else:
                self.trace_idx = self.rng.randint(len(self.traces))
                self._load_trace()
                self.mahimahi_ptr = self.rng.randint(1, len(self.cooked_bw))
            self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr - 1]

        next_sizes = [self.video_size[i][self.video_chunk_counter] for i in range(cfg.A_DIM)]
        return (delay, sleep_time, return_buffer_size / cfg.MILLISECONDS_IN_SECOND,
                rebuf / cfg.MILLISECONDS_IN_SECOND, video_chunk_size, next_sizes,
                end_of_video, video_chunk_remain)
