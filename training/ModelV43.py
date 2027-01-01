"""
ModelV43 — entrypoint. Logika ada di training/v43/*.

V43 = V42 + environment berbasis aset video nyata (assets/: playlist.mpd, segment_sizes.json,
segment_durations.json). Observation, estimator, governor, dan hyperparameter PPO tetap V42.
Memoization BELUM termasuk (opsi A: standalone policy dulu, memoization dievaluasi sesudahnya).

    python training/verify_v43.py                                   # cek aset + environment (tanpa trace)
    python training/ModelV43.py train --variants pure --rewards r1 --seeds 42 --steps 1000000
    python training/ModelV43.py eval  --specs rate@nogov buffer@nogov v42_pure_s42@nogov v43_pure_r1_s42
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from v43 import config as cfg  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--variants", nargs="+", default=["pure"], choices=list(cfg.VARIANTS))
    t.add_argument("--rewards", nargs="+", default=["r1"], choices=list(cfg.REWARD_MODES))
    t.add_argument("--seeds", nargs="+", type=int, default=[42])
    t.add_argument("--steps", type=int, default=cfg.TOTAL_STEPS)
    t.add_argument("--rebuf-penalty", type=float, default=cfg.REBUF_PENALTY)
    t.add_argument("--r2-weight", type=float, default=cfg.R2_BUFFER_WEIGHT)
    t.add_argument("--veto-penalty", action="store_true", help="veto penalty juga di R1/R2 (R0 selalu)")
    t.add_argument("--force", action="store_true")

    x = sub.add_parser("export-governor", help="tulis kontrak governor final (g6/g3/c1) + vektor uji untuk port client")
    x.add_argument("--out", default=os.path.join(cfg.REPO_ROOT, "assets", "governor_v43_final.json"))
    x.add_argument("--n-vectors", type=int, default=200, help="vektor uji per governor")

    e = sub.add_parser("eval")
    e.add_argument("--specs", nargs="*", default=[])
    e.add_argument("--ablation", default=None, metavar="RUN",
                   help="bedah aturan governor: jalankan RUN@g0..g7 (mis. v43_pure_r1_s42); baseline otomatis g0")
    e.add_argument("--combos", default=None, metavar="RUN",
                   help="kombinasi governor: RUN@{g0,g6,c1,c2,c3,c4,g7}; baseline otomatis g0")
    e.add_argument("--rebuf-penalty", type=float, default=cfg.REBUF_PENALTY)
    e.add_argument("--out", default=os.path.join(cfg.LOG_ROOT, "results", "eval_v43.csv"))
    e.add_argument("--offsets", type=int, default=1,
                   help="titik awal per trace (default 1 = detik 0, sama seperti eval lama). "
                        "Pakai 10 untuk menekan derau: 10x episode, kolom *_sem = standard error")
    e.add_argument("--traces", default="val",
                   help="val (default, fase development) = split_traces/validation_traces | test (hanya konfirmasi akhir, eksplisit) | train | path folder. "
                        "Pilih/tuning aturan di val, konfirmasi sekali di test")
    e.add_argument("--baseline", default=None,
                   help="spec pembanding: cetak selisih berpasangan (episode sama) semua spec lain - baseline, dengan SE")
    e.add_argument("--dump-steps", nargs="?", const=os.path.join(cfg.LOG_ROOT, "results", "eval_v43_steps.csv"),
                   default=None, help="tulis log per-step (spec, scenario, trace, segmen, target/exec idx, buffer, "
                                      "stall, veto/clamp/panic, estimasi) ke CSV ini")

    a = ap.parse_args()
    if a.cmd == "export-governor":
        from v43.governor_contract import export
        c = export(a.out, n_vectors=a.n_vectors)
        print(f"Kontrak governor final -> {a.out} ({len(c['vectors'])} vektor, governor: {', '.join(c['governors'])})")
        return
    if a.cmd == "train":
        from v43.train import train_one
        for variant in a.variants:
            for reward in a.rewards:
                for seed in a.seeds:
                    train_one(variant, reward, seed, steps=a.steps, rebuf_penalty=a.rebuf_penalty,
                              veto_penalty=a.veto_penalty, r2_weight=a.r2_weight, force=a.force)
    else:
        import pandas as pd
        from v43.evaluate import evaluate
        pd.set_option("display.width", 200)
        if a.ablation:
            a.specs = list(a.specs) + [f"{a.ablation}@g{i}" for i in range(8)]
            a.baseline = a.baseline or f"{a.ablation}@g0"
        if a.combos:
            from v43.evaluate import COMBO_SPECS
            a.specs = list(a.specs) + [f"{a.combos}@{g}" for g in COMBO_SPECS]
            a.baseline = a.baseline or f"{a.combos}@g0"
        if not a.specs:
            ap.error("eval butuh --specs, --ablation, atau --combos")
        df = evaluate(a.specs, rebuf_penalty=a.rebuf_penalty, out_csv=a.out, steps_csv=a.dump_steps, offsets=a.offsets, trace_set=a.traces,
                      episodes_csv=a.out.replace(".csv", "_episodes.csv"))
        print(df.round(3).to_string(index=False))
        print(f"\nCSV: {a.out}")
        print(f"Per episode (untuk selisih berpasangan): {a.out.replace('.csv', '_episodes.csv')}")
        if a.dump_steps:
            print(f"Log per-step: {a.dump_steps}")
        if a.baseline:
            from v43.evaluate import paired_table
            eps = pd.read_csv(a.out.replace(".csv", "_episodes.csv"))
            print(f"\nSelisih berpasangan vs {a.baseline} (z>2 bertanda *):")
            print(paired_table(eps, a.baseline).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
