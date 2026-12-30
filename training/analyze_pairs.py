"""
analyze_pairs.py — selisih berpasangan antar spec dari CSV per-episode hasil `ModelV43.py eval`.

    python training/analyze_pairs.py logs/rl_logs_v43/results/eval_v43_episodes.csv \\
        --baseline v43_pure_r1_s42@nogov [--specs v43_pure_r1_s42@gov ...] [--metrics qoe total_stall_s]

Setiap baris: spec - baseline pada episode yang sama (scenario, trace, offset). `se` = standard error selisih,
`z` = mean_diff / se, `*` bila |z| > 2. Dengan satu seed, ini hanya mengukur derau episode/trace,
BUKAN derau antar seed training.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v43.evaluate import PAIRED_METRICS, paired_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes_csv")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--specs", nargs="*", default=None)
    ap.add_argument("--metrics", nargs="*", default=PAIRED_METRICS)
    ap.add_argument("--scenarios", nargs="*", default=None)
    a = ap.parse_args()
    eps = pd.read_csv(a.episodes_csv)
    eps["scenario"] = eps["scenario"].astype(str)
    if a.scenarios:
        eps = eps[eps["scenario"].isin(a.scenarios)]
    pd.set_option("display.width", 220)
    print(paired_table(eps, a.baseline, a.metrics, a.specs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
