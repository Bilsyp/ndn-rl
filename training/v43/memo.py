"""
memo.py — simulasi memoization keputusan ABR + kuantisasi state yang bisa dikalibrasi.

Meniru jalur reuse di client (abr-ndnv6.js) + bridge:
  state (buffer, estimasi throughput, level terakhir) --kuantisasi--> kunci bucket
  kunci ada & segar  -> HIT : aksi dipakai ulang (tanpa inferensi PPO)
  kunci tidak ada    -> MISS: PPO jalan, aksinya disimpan untuk kunci itu (penulis pertama menang, seperti publish bridge)
  governor panic     -> BYPASS: client tidak menyentuh memo sama sekali (panic -> 240p langsung)

Kuantisasi client (bucketOf) memakai perbandingan yang TIDAK simetris, dan ini direplikasi persis:
  buffer    : <= batas  -> bin bawah   (5.1 itu "panic", bukan "low")
  throughput: <  batas  -> bin bawah   (1.2 itu "fair", bukan "critical")
Jumlah state = (len(buffer_bounds)+1) x (len(tp_bounds)+1) x NUM_ACTIONS. Q0..Q3 semuanya 64.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from . import config as cfg

BUFFER_LABELS = ("panic", "low", "safe", "abundant")
TP_LABELS = ("critical", "fair", "good", "excellent")


@dataclass(frozen=True)
class QuantConfig:
    name: str
    buffer_bounds: tuple            # detik, naik; bin = jumlah batas yang STRICT < buffer
    tp_bounds: tuple                # Mbps, naik; bin = jumlah batas yang <= estimasi

    def __post_init__(self):
        for b in (self.buffer_bounds, self.tp_bounds):
            if list(b) != sorted(set(b)) or len(b) == 0:
                raise ValueError(f"{self.name}: batas harus menaik, unik, dan tidak kosong: {b}")

    @property
    def n_states(self):
        return (len(self.buffer_bounds) + 1) * (len(self.tp_bounds) + 1) * cfg.NUM_ACTIONS

    def bins(self, buffer_s, est_mbps):
        return bisect_left(self.buffer_bounds, buffer_s), bisect_right(self.tp_bounds, est_mbps)

    def key(self, buffer_s, est_mbps, last_idx):
        bi, ti = self.bins(buffer_s, est_mbps)
        return (bi, ti, int(last_idx))

    def label(self, buffer_s, est_mbps, last_idx):
        """String seperti nama memo di client ('safe/good/br2') bila 4 bin per dimensi, selain itu numerik."""
        bi, ti = self.bins(buffer_s, est_mbps)
        b = BUFFER_LABELS[bi] if len(self.buffer_bounds) == 3 else f"b{bi}"
        t = TP_LABELS[ti] if len(self.tp_bounds) == 3 else f"t{ti}"
        return f"{b}/{t}/br{int(last_idx)}"

    def describe(self):
        return f"{self.name}: buf {list(self.buffer_bounds)} | tp {list(self.tp_bounds)} | {self.n_states} state"


# Kandidat awal (BUKAN terbukti optimal; Q0 = nilai yang dipakai abr-ndnv6.js sekarang).
QUANT_PRESETS = {
    "q0": QuantConfig("Q0", (5.1, 15.0, 25.0), (1.2, 2.3, 3.8)),
    "q1": QuantConfig("Q1", (5.0, 10.0, 20.0), (0.8, 1.5, 3.0)),
    "q2": QuantConfig("Q2", (5.0, 15.0, 25.0), (0.8, 1.5, 3.0)),
    "q3": QuantConfig("Q3", (5.0, 10.0, 20.0), (1.0, 1.8, 3.2)),
}


def parse_quant(text):
    """'q0' | 'nama=5,10,20/0.8,1.5,3.0' (buffer/tp) -> QuantConfig."""
    t = text.strip()
    if t.lower() in QUANT_PRESETS:
        return QUANT_PRESETS[t.lower()]
    name, eq, rest = t.partition("=")
    if not eq or "/" not in rest:
        raise ValueError(f"Kuantisasi '{text}' tidak dikenal (pakai q0..q3 atau nama=b1,b2,b3/t1,t2,t3)")
    b, tp = rest.split("/")
    return QuantConfig(name, tuple(float(x) for x in b.split(",")), tuple(float(x) for x in tp.split(",")))


class MemoCache:
    """
    Cache tanpa eviction (default) dan tanpa kedaluwarsa (ttl_s=None). Penulis pertama menang:
    put() pada kunci yang masih segar diabaikan, seperti bridge yang tidak menimpa memo segar.
    `clock` (detik simulasi) diatur pemanggil; ttl_s dipakai untuk fase berikutnya (freshness/TTL).
    """

    def __init__(self, ttl_s=None, capacity=None):
        self.ttl_s = ttl_s
        self.capacity = capacity
        self.clock = 0.0
        self._d = {}                       # key -> (action, t_written)
        self.evictions = 0

    def _fresh(self, entry):
        return self.ttl_s is None or (self.clock - entry[1]) < self.ttl_s

    def get(self, key):
        e = self._d.get(key)
        if e is None or not self._fresh(e):
            return None
        return e[0]

    def put(self, key, action):
        e = self._d.get(key)
        if e is not None and self._fresh(e):
            return
        if e is None and self.capacity is not None and len(self._d) >= self.capacity:
            oldest = min(self._d, key=lambda k: self._d[k][1])       # FIFO sederhana
            del self._d[oldest]
            self.evictions += 1
        self._d[key] = (int(action), self.clock)

    def __len__(self):
        return len(self._d)

    def clear(self):
        self._d.clear()
