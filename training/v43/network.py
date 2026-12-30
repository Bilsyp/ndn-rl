"""network.py — trace Mahimahi + NetworkLink (model link identik V42) + dua mode skala."""
import hashlib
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


def _fingerprint(folder):
    """{nama file: sha1 isi} untuk semua *.log di folder (deteksi trace yang sama di dua split)."""
    out = {}
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".log"):
                with open(os.path.join(folder, name), "rb") as f:
                    out[name] = hashlib.sha1(f.read()).hexdigest()
    return out


def check_disjoint(dirs=None):
    """Pastikan train / validation / test tidak berbagi trace dengan ISI sama (sha1). Nama sama saja hanya peringatan."""
    dirs = dirs or {"train": cfg.TRAIN_DIR, "validation": cfg.VAL_DIR, "test": cfg.TEST_DIR}
    fp = {k: _fingerprint(d) for k, d in dirs.items()}
    names = list(fp)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            same_name = set(fp[a]) & set(fp[b])
            same_body = set(fp[a].values()) & set(fp[b].values())
            if same_body:
                dup = sorted(n for n, h in fp[a].items() if h in same_body)
                raise RuntimeError(f"Kebocoran split: {a} dan {b} berbagi {len(same_body)} trace dengan isi sama "
                                   f"(contoh di {a}: {dup[:3]})")
            if same_name:
                print(f"[peringatan] {a} dan {b} memakai {len(same_name)} nama file sama tetapi isi berbeda "
                      f"(bukan kebocoran; contoh: {sorted(same_name)[:3]})")
    return {k: len(v) for k, v in fp.items()}


def load_split(which):
    """which: train | validation (alias val) | test -> list (nama, mbps). Folder eksplisit, tanpa split internal."""
    key = {"train": cfg.TRAIN_DIR, "validation": cfg.VAL_DIR, "val": cfg.VAL_DIR, "test": cfg.TEST_DIR}[which]
    return load_traces(key)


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
