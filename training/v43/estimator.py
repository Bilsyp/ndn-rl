"""estimator.py — EWMA dual (identik V42 / abr-ndnv6.js)."""
import numpy as np

from . import config as cfg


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
        self.fast = Ewma(cfg.EWMA_FAST_HALFLIFE)
        self.slow = Ewma(cfg.EWMA_SLOW_HALFLIFE)
        self.bytes_sampled = 0

    def add_sample(self, duration_ms, num_bytes):
        if num_bytes < cfg.EWMA_MIN_BYTES:
            return
        duration_ms = max(duration_ms, cfg.EWMA_MIN_DELAY_MS)
        bandwidth_bps = 8000.0 * num_bytes / duration_ms
        weight = duration_ms / 1000.0
        self.bytes_sampled += num_bytes
        self.fast.sample(weight, bandwidth_bps)
        self.slow.sample(weight, bandwidth_bps)

    def get_estimate(self, default=cfg.EWMA_DEFAULT_BPS):
        if self.bytes_sampled < cfg.EWMA_MIN_TOTAL_BYTES:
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
