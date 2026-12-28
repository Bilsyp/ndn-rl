"""network.py — trace Mahimahi + NetworkLink (model link identik V42) + dua mode skala."""
import os

import numpy as np

from . import config as cfg


def load_mahimahi_trace(path):
    with open(path) as f:
        ts = np.array([float(line) for line in f if line.strip()])
    if ts.size == 0:
        return None
    seconds = (ts // 1000).astype(int)
    counts = np.bincount(seconds, minlength=seconds.max() + 1)
    return counts * cfg.PACKET_SIZE_BITS / 1e6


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
        except Exception as e:  # noqa: BLE001
            print(f"Gagal memproses {name}: {e}")
    return traces


def split_traces(traces, val_fraction=cfg.VAL_FRACTION, seed=cfg.SPLIT_SEED):
    """Split train/val tetap (seed sama untuk SEMUA varian V43)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(traces))
    n_val = max(1, int(len(traces) * val_fraction))
    val = [traces[i] for i in idx[:n_val]]
    train = [traces[i] for i in idx[n_val:]]
    return train, val


def prepare_trace(raw_mbps, mode, target_mean=None):
    """
    mode "native": trace apa adanya (target_mean diabaikan).
    mode "scaled": rata-rata di-rescale ke target_mean (uji robustness pada rentang tertentu).
    """
    if mode == "native":
        return np.asarray(raw_mbps, dtype=float)
    if mode == "scaled":
        if target_mean is None:
            raise ValueError("mode 'scaled' butuh target_mean")
        return raw_mbps * (target_mean / max(float(np.mean(raw_mbps)), 1e-9))
    raise ValueError(f"mode skala harus salah satu {cfg.SCALE_MODES}")


class NetworkLink:
    """Identik V42: resolusi 1 dtk, efisiensi 0.95, RTT 0.08 dtk per request. Satu aliran sekuensial."""

    def __init__(self, mbps, start_t=0.0):
        self.mbps = mbps
        self.t = float(start_t)

    def _rate(self):
        raw = self.mbps[int(self.t) % len(self.mbps)]
        return max(cfg.TP_FLOOR_MBPS, raw) * cfg.LINK_EFFICIENCY

    def download(self, megabits):
        start = self.t
        self.t += cfg.REQUEST_RTT_S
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
