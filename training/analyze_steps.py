"""
analyze_steps.py — ringkas log per-step evaluasi V43 untuk menguji diagnosis governor.

    python training/ModelV43.py eval --specs v43_pure_r1_s42@nogov v43_pure_r1_s42@gov v43_gov_r1_s42@gov --dump-steps
    python training/analyze_steps.py logs/rl_logs_v43/results/eval_v43_steps.csv

Keluaran per (spec, scenario):
  * distribusi usulan policy (target) vs aksi tereksekusi (exec) -> apakah policy hampir selalu usul 720p?
  * override_rate, veto/clamp/panic, panic di 3 langkah pertama (artefak startup)
  * bitrate tereksekusi rata-rata 3 segmen pertama vs sisanya (biaya ramp-up)
  * tabel kerugian bitrate (exec - target) dan stall per penyebab override: panic (startup/tengah video), veto, clamp_up, clamp_down
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v43.media_assets import MediaAssets  # noqa: E402

CAUSES = ["panic_startup", "panic_midstream", "veto", "clamp_up", "clamp_down"]


def classify(df):
    """Satu penyebab per langkah yang di-override (target != exec). Prioritas: panic > veto > clamp_up > clamp_down.
    veto  = usulan naik ditolak gerbang (aksi tetap di level lama)
    clamp_up   = usulan naik dipotong ke +1 step (gerbang lolos)
    clamp_down = usulan turun >1 level dipotong ke -1 step (aksi tereksekusi LEBIH TINGGI dari usulan)
    """
    cause = np.full(len(df), "", dtype=object)
    over = (df["target_idx"] != df["exec_idx"]).to_numpy()
    panic, veto = df["panic"].to_numpy(bool), df["is_vetoed"].to_numpy(bool)
    cu, cd = df["clamped"].to_numpy(bool), df["down_clamped"].to_numpy(bool)
    early = (df["step"] < 3).to_numpy()
    cause[over & cd] = "clamp_down"
    cause[over & cu] = "clamp_up"
    cause[over & veto] = "veto"
    cause[over & panic & early] = "panic_startup"
    cause[over & panic & ~early] = "panic_midstream"
    return cause


def by_cause_table(df, ladder):
    """Per (spec, scenario, penyebab): frekuensi per episode, selisih bitrate nominal (exec - target) per episode
    dan per segmen, serta stall yang terjadi PADA langkah yang sama (bukan klaim kausal)."""
    df = df.copy()
    df["cause"] = classify(df)
    df["dq"] = ladder[df["exec_idx"].to_numpy()] - ladder[df["target_idx"].to_numpy()]
    rows = []
    for (spec, sc), g in df.groupby(["spec", "scenario"], sort=False):
        n_ep, n_steps = g["trace_idx"].nunique(), len(g)
        for c in CAUSES:
            x = g[g["cause"] == c]
            rows.append({"spec": spec, "scenario": sc, "cause": c,
                         "steps/ep": len(x) / n_ep,
                         "dq_Mbps_sum/ep": x["dq"].sum() / n_ep,
                         "dq_per_segment": x["dq"].sum() / n_steps,
                         "stall_s/ep_same_step": x["stalling"].sum() / n_ep})
        rows.append({"spec": spec, "scenario": sc, "cause": "TOTAL_override",
                     "steps/ep": (g["cause"] != "").sum() / n_ep,
                     "dq_Mbps_sum/ep": g["dq"].sum() / n_ep, "dq_per_segment": g["dq"].sum() / n_steps,
                     "stall_s/ep_same_step": g[g["cause"] != ""]["stalling"].sum() / n_ep})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steps_csv")
    ap.add_argument("--scenarios", nargs="*", default=None)
    a = ap.parse_args()
    df = pd.read_csv(a.steps_csv)
    if a.scenarios:
        df = df[df["scenario"].astype(str).isin(a.scenarios)]
    df["scenario"] = df["scenario"].astype(str)
    g = df.groupby(["spec", "scenario"], sort=False)
    out = pd.DataFrame({
        "target_mean": g["target_idx"].mean(),
        "target_frac_720p": g["target_idx"].apply(lambda x: (x == 3).mean()),
        "exec_mean": g["exec_idx"].mean(),
        "override": g.apply(lambda x: (x["target_idx"] != x["exec_idx"]).mean(), include_groups=False),
        "veto": g["is_vetoed"].mean(),
        "clamp_up": g["clamped"].mean(),
        "clamp_down": g["down_clamped"].mean(),
        "panic": g["panic"].mean(),
        "panic_first3/ep": g.apply(lambda x: x[x["step"] < 3]["panic"].sum() / x["trace_idx"].nunique(),
                                   include_groups=False),
        "br_first3": g.apply(lambda x: x[x["step"] < 3]["bitrate"].mean(), include_groups=False),
        "br_rest": g.apply(lambda x: x[x["step"] >= 3]["bitrate"].mean(), include_groups=False),
        "stall_s/ep": g.apply(lambda x: x["stalling"].sum() / x["trace_idx"].nunique(), include_groups=False),
    })
    pd.set_option("display.width", 220)
    print(out.round(2).to_string())

    # spec yang governornya aktif = ada langkah dengan target != exec (spec nogov / heuristik tidak punya override)
    active = [sp for sp, x in df.groupby("spec") if (x["target_idx"] != x["exec_idx"]).any()]
    gov = df[df["spec"].isin(active)]
    if len(gov):
        ladder = MediaAssets().nominal_mbps
        t = by_cause_table(gov, ladder)
        t = t[(t["steps/ep"] > 0) | (t["cause"] == "TOTAL_override")]
        print("\n=== Kerugian per penyebab override (spec dengan governor aktif) ===")
        print("dq = bitrate nominal tereksekusi - diusulkan (Mbps). Negatif = governor menurunkan/menahan; "
              "positif (clamp_down) = governor menahan penurunan.\n"
              "stall_s/ep_same_step = stall pada langkah yang sama, BUKAN efek kausal governor.")
        print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
