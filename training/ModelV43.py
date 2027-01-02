"""
ModelV43 — entrypoint. Logika ada di training/v43/*.

V43 = V42 + environment berbasis aset video nyata (assets/: playlist.mpd, segment_sizes.json,
segment_durations.json). Observation, estimator, governor, dan hyperparameter PPO tetap V42.
Memoization BELUM termasuk (opsi A: standalone policy dulu, memoization dievaluasi sesudahnya).

    python training/verify_v43.py                                   # cek aset + environment (tanpa trace)
    python training/ModelV43.py train --variants pure --rewards r1 --seeds 42 --steps 1000000
    python training/ModelV43.py eval  --specs rate@nogov buffer@nogov v42_pure_s42@nogov v43_pure_r1_s42
    python training/ModelV43.py memo-analyze --run v43_pure_r1_s42@g6                      # kalibrasi kuantisasi, trace TRAIN
    python training/ModelV43.py memo-eval --run v43_pure_r1_s42@g6 --quants q0 q1 q2 q3    # memoization di VAL (paired vs tanpa memo)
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

    m = sub.add_parser("memo-analyze", help="fase TRAIN: beban segmen nyata, distribusi state, kandidat kuantisasi (QL, QD)")
    m.add_argument("--run", required=True, help="policy+governor tanpa memo, mis. v43_pure_r1_s42@g6")
    m.add_argument("--traces", default="train", help="default train; jangan pakai val/test untuk membentuk kandidat")
    m.add_argument("--offsets", type=int, default=1)
    m.add_argument("--out-json", default=os.path.join(cfg.LOG_ROOT, "results", "quant_candidates.json"))

    v = sub.add_parser("memo-eval", help="fase VAL/TEST: memoization aktif per kuantisasi, paired vs tanpa memo")
    v.add_argument("--run", required=True, help="policy+governor, mis. v43_pure_r1_s42@g6")
    v.add_argument("--quants", nargs="+", default=["q0", "q1", "q2", "q3"],
                   help="q0..q3 | nama=b1,b2,b3/t1,t2,t3 | @file.json (keluaran memo-analyze)")
    v.add_argument("--traces", default="val")
    v.add_argument("--offsets", type=int, default=1)
    v.add_argument("--scope", choices=("shared", "episode"), default="shared",
                   help="shared = satu cache untuk semua episode (urutan berpengaruh) | episode = cache kosong tiap episode")
    v.add_argument("--ttl-s", type=float, default=None, help="default tanpa kedaluwarsa (tahap 1)")
    v.add_argument("--capacity", type=int, default=None, help="default tanpa eviction (tahap 1)")
    v.add_argument("--rebuf-penalty", type=float, default=cfg.REBUF_PENALTY)
    v.add_argument("--dump-steps", nargs="?", const=os.path.join(cfg.LOG_ROOT, "results", "memo_steps.csv"), default=None)
    v.add_argument("--out", default=os.path.join(cfg.LOG_ROOT, "results", "memo_eval.csv"))
    v.add_argument("--allow-test-sweep", action="store_true",
                   help="izinkan >2 kuantisasi di trace test (default ditolak: test hanya untuk konfigurasi yang sudah dibekukan)")

    t = sub.add_parser("memo-ttl", help="Temporal Validity: uji TTL / scope / stale reuse, paired vs tanpa memo")
    t.add_argument("--run", required=True, help="policy+governor, mis. v43_pure_r1_s42@g6")
    t.add_argument("--quants", nargs="+", default=["QD=12.5,18.5,23.5/1.0,1.7,2.5"],
                   help="default: QD dibekukan (seed 42, train). q0..q3 | nama=b1,b2,b3/t1,t2,t3")
    t.add_argument("--configs", nargs="*", default=None,
                   help="scope:ttl[:grace[:mode]] dengan ttl/grace dalam detik atau 'inf'. mode = revalidate (default, stale-while-revalidate: "
                        "aksi stale dipakai lalu direvalidasi dan menimpa entri) | serve (stale allowed: dipakai apa adanya, tanpa inferensi/refresh). "
                        "Contoh: episode:inf shared:30 shared:10:inf shared:10:inf:serve shared:10:30:serve. "
                        "Default = tabel eksperimen: episode:inf shared:inf {episode,shared}:{5,10,30} shared:10:inf shared:10:50:serve")
    t.add_argument("--sweep", nargs="*", type=float, default=[], metavar="TTL_S",
                   help="tambah konfigurasi episode:TTL dan shared:TTL untuk tiap nilai (pencarian TTL)")
    t.add_argument("--arrival-gap-s", type=float, default=0.0,
                   help="jeda (dtk simulasi) antara akhir satu episode dan kedatangan klien berikutnya di cache shared. "
                        "0 = klien berikutnya langsung mulai (optimistis). Sapu mis. 0, 30, 300")
    t.add_argument("--traces", default="val")
    t.add_argument("--offsets", type=int, default=1)
    t.add_argument("--rebuf-penalty", type=float, default=cfg.REBUF_PENALTY)
    t.add_argument("--out", default=os.path.join(cfg.LOG_ROOT, "results", "memo_ttl.csv"))
    t.add_argument("--allow-test-sweep", action="store_true")

    a = ap.parse_args()
    if a.cmd == "memo-ttl":
        import pandas as pd
        from v43.memo import parse_quant
        from v43.memo_eval import age_table, evaluate_memo_configs, memo_paired
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 40)
        inf = float("inf")
        num = lambda x: inf if x.lower() == "inf" else float(x)  # noqa: E731
        texts = a.configs if a.configs else (["episode:inf", "shared:inf"] + [f"{sc}:{t}" for t in (5, 10, 30) for sc in ("episode", "shared")]
                                              + ["shared:10:inf", "shared:10:50:serve"]) if a.configs is None else []
        texts += [f"{sc}:{t:g}" for t in a.sweep for sc in ("episode", "shared")]
        quants = [parse_quant(x) for x in a.quants]
        if a.traces == "test" and (len(quants) * len(texts) > 2) and not a.allow_test_sweep:
            ap.error("trace test hanya untuk konfigurasi yang sudah dibekukan (maks 2). Pilih TTL di val dulu, atau --allow-test-sweep.")
        configs, seen = [], set()
        for q in quants:
            for tx in texts:
                parts = tx.split(":")
                scope, ttl = parts[0], num(parts[1])
                grace = num(parts[2]) if len(parts) > 2 else None
                mode = parts[3] if len(parts) > 3 else "revalidate"
                if mode not in ("revalidate", "serve"):
                    ap.error(f"'{tx}': mode harus revalidate atau serve")
                ttl_s = None if ttl == inf else ttl
                if grace is not None and ttl_s is None:
                    ap.error(f"'{tx}': stale reuse butuh ttl hingga")
                label = f"memo[{q.name}|{scope}|ttl={'inf' if ttl_s is None else f'{ttl_s:g}'}" + \
                        ("" if grace is None else f"|stale+{'inf' if grace == inf else f'{grace:g}'}:{mode}") + "]"
                if label in seen:
                    continue
                seen.add(label)
                configs.append({"label": label, "quant": q, "scope": scope, "ttl_s": ttl_s, "grace_s": grace, "stale_mode": mode,
                                "capacity": None, "arrival_gap_s": a.arrival_gap_s})
        table, eps = evaluate_memo_configs(a.run, configs, trace_set=a.traces, offsets=a.offsets,
                                           rebuf_penalty=a.rebuf_penalty, out_csv=a.out)
        allr = table.groupby("spec", sort=False).mean(numeric_only=True).reset_index()
        cols = ["spec", "chr", "stale_ratio", "expired_rate", "cold_miss_rate", "decision_age_s", "inference_reduction", "post_gov_agree",
                "unsafe_up", "qoe", "total_stall_s", "switches"]
        print(f"\nRingkasan (rata-rata 6 skenario, arrival_gap={a.arrival_gap_s:g}s)\n{allr[cols].round(3).to_string(index=False)}")
        print("\nSelisih berpasangan vs tanpa memo (semua skenario digabung; z>2 bertanda *)")
        pt = memo_paired(eps)
        pt = pt[pt["metric"].isin(["qoe", "total_stall_s", "switches"])]
        allp = pt.pivot_table(index="spec", columns="metric", values="mean_diff", aggfunc="mean", sort=False)
        allp.columns = [f"d_{c}" for c in allp.columns]
        print(allp.round(3).to_string())
        print(f"\nAgreement menurut umur keputusan cache (per kondisi jaringan)\n{age_table(eps, by_network=True).round(3).to_string(index=False)}")
        print(f"\nCSV: {a.out} (+ _episodes.csv)")
        return
    if a.cmd == "memo-analyze":
        import json
        import pandas as pd
        from v43.memo_eval import analyze_quant
        pd.set_option("display.width", 200)
        if a.traces not in ("train",):
            print(f"[peringatan] kandidat dibentuk dari trace '{a.traces}', bukan train -> val/test tidak lagi independen")
        r = analyze_quant(a.run, trace_set=a.traces, offsets=a.offsets)
        print(f"\n1) Beban segmen NYATA per level (Mbps, video+audio) vs nominal MPD\n{r['loads'].round(3).to_string(index=False)}")
        print(f"\n2) Distribusi state pada {r['n_steps']} langkah (non-panic)\n{r['states'].round(2).to_string(index=False)}")
        print(f"\n3) Kemurnian aksi PPO per kuantisasi (train; batas atas raw agreement cache ideal)\n"
              f"{r['purity'].round(3).to_string(index=False)}")
        os.makedirs(os.path.dirname(a.out_json), exist_ok=True)
        with open(a.out_json, "w") as f:
            json.dump({q.name: {"buffer_bounds": list(q.buffer_bounds), "tp_bounds": list(q.tp_bounds)}
                       for q in r["candidates"].values()}, f, indent=1)
        print(f"\nKandidat -> {a.out_json}  (pakai: memo-eval --quants q0 @{a.out_json})")
        return
    if a.cmd == "memo-eval":
        import json
        import pandas as pd
        from v43.memo import parse_quant, QuantConfig
        from v43.memo_eval import evaluate_memo, memo_paired
        pd.set_option("display.width", 220)
        quants = []
        for t in a.quants:
            if t.startswith("@"):
                with open(t[1:]) as f:
                    quants += [QuantConfig(k, tuple(v["buffer_bounds"]), tuple(v["tp_bounds"])) for k, v in json.load(f).items()]
            else:
                quants.append(parse_quant(t))
        seen, uniq = set(), []
        for q in quants:                                   # q0 dari file + q0 preset tidak boleh ganda
            if q.name not in seen:
                seen.add(q.name)
                uniq.append(q)
        if a.traces == "test" and len(uniq) > 2 and not a.allow_test_sweep:
            ap.error("trace test hanya untuk konfigurasi yang sudah dibekukan (maks 2 kuantisasi). "
                     "Pilih di val dulu, atau --allow-test-sweep bila memang sengaja.")
        table, eps = evaluate_memo(a.run, uniq, trace_set=a.traces, offsets=a.offsets, scope=a.scope, ttl_s=a.ttl_s,
                                   capacity=a.capacity, rebuf_penalty=a.rebuf_penalty, out_csv=a.out,
                                   steps_csv=a.dump_steps)
        print(table.round(3).to_string(index=False))
        print(f"\nSelisih berpasangan vs tanpa memo (z>2 bertanda *):")
        print(memo_paired(eps).round(3).to_string(index=False))
        print(f"\nCSV: {a.out} (+ _episodes.csv)")
        return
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
