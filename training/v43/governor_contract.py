"""
governor_contract.py — kontrak governor FINAL (G6, G3, C1) untuk port ke client + vektor uji emas.

    python training/ModelV43.py export-governor --out assets/governor_v43_final.json

Isi file:
  * constants  : konstanta yang dipakai (semua dari config.py; tidak ada yang baru kecuali K predstall).
  * governors  : untuk tiap nama (g6/g3/c1) aturan yang aktif dan opsinya.
  * algorithm  : langkah keputusan dalam kata-kata + rumus (acuan bagi implementasi JS).
  * loads      : cara menghitung beban segmen berikutnya per level (video + audio).
  * vectors    : kasus acak beserta keluaran Python (executed_idx dst.). Implementasi JS harus menghasilkan keluaran
                 yang SAMA pada semua vektor (tes kesetaraan).
Governor default V42 tidak termasuk dan tidak berubah.
"""
import json
import os

import numpy as np

from . import config as cfg
from .governor import FINAL_GOVERNORS, apply_gov_mode, final_opts, margin_ratio, predstall_ceiling
from .media_assets import MediaAssets

CONTRACT_VERSION = "v43-final-governor-1"


def _constants():
    return {
        "predstall_k": 1.0,
        "request_rtt_s": cfg.REQUEST_RTT_S,
        "est_floor_mbps": cfg.GOV_EST_FLOOR,
        "margin_ratio_min": cfg.GOV_MARGIN_RATIO_MIN, "margin_ratio_max": cfg.GOV_MARGIN_RATIO_MAX,
        "margin_buf_lo_s": cfg.GOV_MARGIN_BUF_LO, "margin_buf_hi_s": cfg.GOV_MARGIN_BUF_HI,
    }


ALGORITHM = [
    "Input per keputusan: target_idx (usulan PPO, 0..3 urut 240p,360p,480p,720p), current_idx (level terakhir), buffer_s, "
    "est_mbps (estimator EWMA V42), seg_duration_s, loads[4] (Mbps beban segmen BERIKUTNYA per level).",
    "loads[l] = (bytes_video[l][seg] + bytes_audio[seg]) * 8 / 1e6 / seg_duration_s  (audio ikut dihitung; lihat loads.*).",
    "margin_ratio(b) = 1.0 + clip((b - 15) / (30 - 15), 0, 1) * (1.3 - 1.0).",
    "predicted_download_s(l) = loads[l] * seg_duration_s / max(est_mbps, 0.1) + request_rtt_s.",
    "predstall_ceiling = level tertinggi l >= 1 dengan predicted_download_s(l) * K <= buffer_s; kalau tidak ada, 0.",
    "G6 (predstall): executed = min(target_idx, predstall_ceiling). Berlaku untuk tahan, naik, dan turun. Tanpa panic, tanpa clamp.",
    "G3 (margin aktual): jika target_idx > current_idx dan loads[target_idx] > est_mbps * margin_ratio(buffer_s): executed = "
    "current_idx (ditolak); selain itu executed = target_idx (boleh loncat lebih dari satu level). Turun/tahan dieksekusi apa adanya.",
    "C1 = G3 dulu (keputusan naik), lalu G6 membatasi hasilnya: executed = min(hasil G3, predstall_ceiling).",
    "Tidak ada aturan panic, buffer gate, trend gate, atau clamp 1-step pada ketiganya.",
]


def build_contract(assets=None, n_vectors=200, seed=7):
    assets = assets or MediaAssets()
    ladder = [float(x) for x in assets.nominal_mbps]
    rng = np.random.default_rng(seed)
    vectors = []
    for name in FINAL_GOVERNORS:
        for _ in range(n_vectors):
            seg = int(rng.integers(assets.num_segments))
            dur = float(assets.duration(seg))
            loads = [assets.segment_megabits(a, seg) / dur for a in range(cfg.NUM_ACTIONS)]
            case = {
                "governor": name, "segment": seg, "seg_duration_s": dur, "loads": [float(x) for x in loads],
                "buffer_s": float(rng.choice([rng.uniform(0, 5), rng.uniform(0, 40), rng.uniform(10, 30)])),
                "est_mbps": float(np.exp(rng.uniform(np.log(0.15), np.log(8.0)))),
                "volatility": float(rng.uniform(0, 0.9)), "trend": float(rng.normal(0, 0.3)),
                "target_idx": int(rng.integers(cfg.NUM_ACTIONS)), "current_idx": int(rng.integers(cfg.NUM_ACTIONS)),
            }
            out = apply_gov_mode("full", ladder, dur, case["buffer_s"], case["target_idx"], case["current_idx"],
                                 case["est_mbps"], case["volatility"], case["trend"], final_opts(name), loads, None)
            case["expected"] = {"executed_idx": int(out["executed_idx"]), "is_vetoed": bool(out["is_vetoed"]),
                                "predstall_capped": bool(out["predstall_capped"])}
            vectors.append(case)
    return {
        "contract_version": CONTRACT_VERSION, "base": "governor default V42 TIDAK berubah; ini governor opsional untuk model V43 pure",
        "ladder_mbps_nominal": ladder, "levels": cfg.LEVELS, "mpd_id_by_action": assets.id_by_action,
        "loads": {"include_audio": assets.include_audio, "source": "segment_sizes.json + audio sizes + segment_durations.json",
                  "formula": "(video_bytes + audio_bytes) * 8 / 1e6 / seg_duration_s"},
        "constants": _constants(),
        "governors": {n: {"title": g["title"], "role": g["role"],
                          "opts": {k: (list(v) if isinstance(v, tuple) else v) for k, v in g["opts"].items()}}
                      for n, g in FINAL_GOVERNORS.items()},
        "algorithm": ALGORITHM, "vectors": vectors,
    }


def export(path, **kw):
    c = build_contract(**kw)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(c, f, indent=1)
    return c


def reference_decide(name, case, k=1.0):
    """Implementasi ULANG sederhana (tanpa opsi generik) dari ALGORITHM; dipakai verify untuk mengunci kontrak."""
    loads, est, buf = case["loads"], case["est_mbps"], case["buffer_s"]
    t, cur = case["target_idx"], case["current_idx"]
    ex = t
    if name in ("g3", "c1") and t > cur:
        if loads[t] > est * margin_ratio(buf):
            ex = cur
    if name in ("g6", "c1"):
        ex = min(ex, predstall_ceiling(buf, est, case["seg_duration_s"], loads, k))
    return ex
