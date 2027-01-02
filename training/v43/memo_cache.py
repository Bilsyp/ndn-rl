"""
memo_cache.py — cache keputusan dengan masa berlaku (Temporal Validity of Cached Decisions).

Tiap entri: kunci -> (aksi, created_at). Umur = clock - created_at. Status lookup:
  fresh   : umur < ttl_s (ttl_s=None -> selalu fresh)                       -> HIT, inferensi terhemat
  stale   : ttl_s <= umur < ttl_s + grace_s (hanya bila grace_s diberikan)  -> aksi cache dipakai. Dua mode (stale_mode):
            "revalidate" = stale-while-revalidate: aksi segar dihitung di belakang dan MENIMPA entri (inferensi tetap jalan, latensi terhemat)
            "serve"      = stale allowed: dipakai apa adanya, tanpa inferensi ulang dan tanpa refresh (entri menua terus sampai
                           lewat ttl+grace lalu expired); inferensi terhemat
  expired : entri ada tapi sudah lewat masa berlaku                          -> MISS, PPO jalan, entri ditimpa
  cold    : kunci belum pernah ada                                           -> MISS, PPO jalan, entri ditulis
Penulis pertama menang selama entri masih fresh (put() tidak menimpa entri fresh), seperti publish bridge.

Clock (detik simulasi) diatur pemanggil. Untuk cache shared, clock HARUS terus berjalan antar-episode (ditambah jarak
kedatangan klien berikutnya), kalau tidak, kedaluwarsa salah; lihat memo_eval.evaluate_memo(arrival_gap_s=...).
Kelas ini memperluas memo.MemoCache (perilaku lama tetap: ttl_s=None, tanpa grace).
"""
from .memo import MemoCache

AGE_BUCKETS = ((0.0, 5.0), (5.0, 10.0), (10.0, 30.0), (30.0, 60.0), (60.0, float("inf")))
AGE_LABELS = ("0-5s", "5-10s", "10-30s", "30-60s", ">60s")


def age_bucket(age_s):
    for i, (lo, hi) in enumerate(AGE_BUCKETS):
        if lo <= age_s < hi:
            return i
    return len(AGE_BUCKETS) - 1


class TemporalCache(MemoCache):
    def __init__(self, ttl_s=None, capacity=None, grace_s=None, stale_mode="revalidate"):
        super().__init__(ttl_s=ttl_s, capacity=capacity)
        if stale_mode not in ("revalidate", "serve"):
            raise ValueError("stale_mode harus 'revalidate' atau 'serve'")
        self.stale_mode = stale_mode
        if grace_s is not None and ttl_s is None:
            raise ValueError("grace_s hanya berarti bila ttl_s diberikan")
        self.grace_s = grace_s

    def lookup(self, key):
        """-> (status, action atau None, umur atau None). status: fresh | stale | expired | cold."""
        e = self._d.get(key)
        if e is None:
            return "cold", None, None
        age = self.clock - e[1]
        if self.ttl_s is None or age < self.ttl_s:
            return "fresh", e[0], age
        if self.grace_s is not None and age < self.ttl_s + self.grace_s:
            return "stale", e[0], age
        return "expired", None, age

    def refresh(self, key, action):
        """Revalidasi: timpa entri (juga yang stale) dengan aksi segar, umur dimulai ulang."""
        self._d[key] = (int(action), self.clock)

    def describe(self):
        ttl = "unlimited" if self.ttl_s is None else f"{self.ttl_s:g}s"
        g = "" if self.grace_s is None else f", stale<= +{self.grace_s:g}s ({self.stale_mode})"
        return f"ttl={ttl}{g}"
