"""
analyze_steps.py — ringkas log per-step evaluasi V43 untuk menguji diagnosis governor.

    python training/ModelV43.py eval --specs v43_pure_r1_s42@nogov v43_pure_r1_s42@gov v43_gov_r1_s42@gov --dump-steps
    python training/analyze_steps.py logs/rl_logs_v43/results/eval_v43_steps.csv

Keluaran per (spec, scenario):
  * distribusi usulan policy (target) vs aksi tereksekusi (exec) -> apakah policy hampir selalu usul 720p?
  * override_rate, veto/clamp/panic, panic di 3 langkah pertama (artefak startup)
  * bitrate tereksekusi rata-rata 3 segmen pertama vs sisanya (biaya ramp-up) dan jumlah segmen yang
    "hilang" dibanding ceiling bitrate terbaik spec itu sendiri
"""
import argparse

import pandas as pd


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


if __name__ == "__main__":
    main()
