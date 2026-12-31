"""
plot_compare.py — perbandingan visual governor (G0/G3/G6/c1/...) dari file *_episodes.csv hasil `ModelV43.py eval`.

    python training/plot_compare.py logs/results/test_final_s*_episodes.csv --out plots/test_final
    python training/plot_compare.py logs/results/combo_val_s*_episodes.csv --out plots/combo_val --specs g0 g3 g6 c1

Setiap file boleh berisi seed berbeda (diambil dari nama run `v43_..._s<seed>@spec`). Selisih dihitung BERPASANGAN per
episode terhadap --baseline (default g0), lalu dirata-ratakan per seed; batang = rata-rata antar seed, garis = SE antar
seed, titik = tiap seed. Hasil: <out>_delta.png (empat metrik), <out>_stall_abs.png, <out>_seeds.png.
Butuh matplotlib (pip install matplotlib).
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

ORDER = ["2.5", "3.5", "4.5", "native", "stress_1.5", "stress_0.8"]
HIGH, STRESS = ["2.5", "3.5", "4.5", "native"], ["stress_1.5", "stress_0.8"]
COLORS = {"g0": "#888888", "g3": "#E69F00", "g6": "#0072B2", "c1": "#009E73", "g7": "#D55E00",
          "g1": "#CC79A7", "g4": "#56B4E9", "g5": "#999999", "c2": "#F0E442", "c3": "#8C564B", "c4": "#7F7F7F"}
KEY = ["seed", "scenario", "trace_idx", "offset"]


def load(files):
    parts = []
    for f in files:
        d = pd.read_csv(f)
        m = d["spec"].str.extract(r"_s(\d+)@(.+)$")
        d["seed"], d["g"] = m[0].astype(int), m[1]
        d["scenario"] = d["scenario"].astype(str)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def per_seed_delta(df, specs, base, metric):
    """-> DataFrame index=(g, seed), kolom=scenario: rata-rata selisih berpasangan vs base."""
    E = df.set_index(KEY)
    b = E[E.g == base][metric]
    rows = {}
    for g in specs:
        if g == base:
            continue
        d = (E[E.g == g][metric] - b).dropna().groupby(level=["seed", "scenario"]).mean().unstack("scenario")
        for s, r in d.iterrows():
            rows[(g, s)] = r
    out = pd.DataFrame(rows).T.reindex(columns=ORDER)
    out.index = pd.MultiIndex.from_tuples(out.index, names=["g", "seed"])
    return out


def grouped(ax, delta, specs, title, ylabel):
    xs = np.arange(len(ORDER))
    gs = [g for g in specs if g in delta.index.get_level_values(0)]
    w = 0.8 / max(len(gs), 1)
    for i, g in enumerate(gs):
        t = delta.loc[g]
        mu, se = t.mean(), t.std(ddof=1) / np.sqrt(len(t))
        pos = xs - 0.4 + w * (i + 0.5)
        ax.bar(pos, mu, w * 0.92, color=COLORS.get(g), label=g.upper(), alpha=0.9)
        ax.errorbar(pos, mu, yerr=se, fmt="none", ecolor="black", capsize=2, lw=1)
        for j, sc in enumerate(ORDER):
            ax.scatter(np.full(len(t), pos[j]), t[sc], s=7, color="black", alpha=0.45, zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(ORDER, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(axis="y", alpha=0.25)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="+", help="file *_episodes.csv (boleh glob)")
    ap.add_argument("--out", required=True, help="prefix file keluaran, mis. plots/test_final")
    ap.add_argument("--specs", nargs="+", default=["g0", "g3", "g6", "c1"])
    ap.add_argument("--baseline", default="g0")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    files = sorted({f for p in a.episodes for f in glob.glob(p)})
    df = load(files)
    df = df[df.g.isin(a.specs)]
    seeds = sorted(int(s) for s in df.seed.unique())
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    comp = [g for g in a.specs if g != a.baseline]
    head = f"{a.title} | seed {seeds} | selisih berpasangan vs {a.baseline.upper()}"

    # 1) empat metrik selisih
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    spec = [("qoe", "Δ QoE (naik = lebih baik)"),
            ("total_stall_s", "Δ stall (detik/episode; turun = lebih baik)"),
            ("switches", "Δ jumlah switching (turun = lebih stabil)"),
            ("avg_bitrate", "Δ bitrate rata-rata (Mbps)")]
    for ax, (m, t) in zip(axs.ravel(), spec):
        grouped(ax, per_seed_delta(df, a.specs, a.baseline, m), comp, t, "selisih vs " + a.baseline.upper())
    axs[0, 0].legend(fontsize=8, ncol=len(comp))
    fig.suptitle(head + "\nbatang = rata-rata antar seed, garis = SE antar seed, titik = tiap seed", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out + "_delta.png", dpi=130)
    plt.close(fig)

    # 2) stall absolut per skenario (termasuk baseline)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    xs = np.arange(len(ORDER))
    gs = a.specs
    w = 0.8 / len(gs)
    for i, g in enumerate(gs):
        t = df[df.g == g].groupby(["seed", "scenario"]).total_stall_s.mean().unstack("scenario").reindex(columns=ORDER)
        mu, se = t.mean(), t.std(ddof=1) / np.sqrt(len(t))
        pos = xs - 0.4 + w * (i + 0.5)
        ax.bar(pos, mu, w * 0.92, color=COLORS.get(g), label=g.upper(), alpha=0.9)
        ax.errorbar(pos, mu, yerr=se, fmt="none", ecolor="black", capsize=2, lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels(ORDER)
    ax.set_ylabel("stall (detik/episode)")
    ax.set_title("Stall absolut per skenario | seed " + str(seeds) + (" | " + a.title if a.title else ""), fontsize=10)
    ax.legend(fontsize=8, ncol=len(gs))
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(a.out + "_stall_abs.png", dpi=130)
    plt.close(fig)

    # 3) per seed: Δ QoE jaringan tinggi vs stress (satu titik per seed per spec)
    dq = per_seed_delta(df, a.specs, a.baseline, "qoe")
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for g in comp:
        t = dq.loc[g]
        ax.scatter(t[HIGH].mean(axis=1), t[STRESS].mean(axis=1), s=55, color=COLORS.get(g), label=g.upper(), alpha=0.9)
        for s, r in t.iterrows():
            ax.annotate(str(s), (r[HIGH].mean(), r[STRESS].mean()), fontsize=6, xytext=(3, 3),
                        textcoords="offset points")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Δ QoE jaringan tinggi (2.5, 3.5, 4.5, native)")
    ax.set_ylabel("Δ QoE stress (1.5, 0.8)")
    ax.set_title("Trade-off per seed (kanan-atas = menang di dua sisi)" + (f"\n{a.title}" if a.title else ""),
                 fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(a.out + "_seeds.png", dpi=130)
    plt.close(fig)
    print("tersimpan:", a.out + "_delta.png", a.out + "_stall_abs.png", a.out + "_seeds.png")


if __name__ == "__main__":
    main()
