"""
memo_ablation_report.py — ringkasan lintas seed + plot untuk ablasi memoization (5 konfigurasi, val).

    python training/memo_ablation_report.py <folder memo_val_s*_{episode,shared}_episodes.csv> --out plots_memo [--exclude-seeds 43]

Konfigurasi: No memo | Q0 Episode | QD Episode | Q0 Shared | QD Shared (PPO + G6). Baris No memo dicek IDENTIK antar
file episode/shared per seed (cek konsistensi environment, bukan hasil). Statistik dihitung per seed dulu (rata-rata
episode), lalu antar seed (mean +- sd antar seed, bukan SE antar episode yang terlalu optimistis karena offset trace yang sama).
"""
import argparse
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

CONFIGS = [("nomemo", "Tanpa memo"), ("Q0-episode", "Q0 · Episode"), ("QD-episode", "QD · Episode"),
           ("Q0-shared", "Q0 · Shared"), ("QD-shared", "QD · Shared")]
GROUPS = {"bagus": ["3.5", "4.5"], "sedang": ["2.5"], "buruk": ["stress_1.5", "stress_0.8"], "native": ["native"]}
KEY = ["scenario", "trace_idx", "offset"]
CHECK_COLS = ["qoe", "avg_bitrate", "total_stall_s", "stall_events", "switches", "steps"]


def load(folder):
    frames, seeds = [], set()
    for f in sorted(glob.glob(os.path.join(folder, "memo_val_s*_*_episodes.csv"))):
        m = re.search(r"memo_val_s(\d+)_(episode|shared)_episodes\.csv$", f)
        if not m:
            continue
        seed, scope = int(m.group(1)), m.group(2)
        d = pd.read_csv(f)
        d["seed"], d["scope"], d["scenario"] = seed, scope, d["scenario"].astype(str)
        d["cfg"] = np.where(d["quant"] == "none", "nomemo", d["quant"] + "-" + scope)
        frames.append(d)
        seeds.add(seed)
    return pd.concat(frames, ignore_index=True), sorted(seeds)


def check_nomemo(d):
    """No memo di file episode vs shared harus sama persis (deterministik). Mengembalikan DataFrame selisih per seed."""
    rows = []
    for s, g in d[d.cfg == "nomemo"].groupby("seed"):
        a = g[g.scope == "episode"].set_index(KEY).sort_index()
        b = g[g.scope == "shared"].set_index(KEY).sort_index()
        same_idx = a.index.equals(b.index)
        diff = float((a[CHECK_COLS] - b[CHECK_COLS]).abs().to_numpy().max()) if same_idx else np.nan
        rows.append({"seed": s, "n_episode_file": len(a), "n_shared_file": len(b), "same_index": same_idx, "max_abs_diff": diff})
    return pd.DataFrame(rows)


def per_seed(d):
    """Satu baris per (seed, cfg, kelompok jaringan): rata-rata episode + rasio memo dari jumlah."""
    d = d[~((d.cfg == "nomemo") & (d.scope == "shared"))]           # nomemo cukup sekali per seed
    rows = []
    for gname, scs in GROUPS.items():
        g = d[d.scenario.isin(scs)]
        for (s, c), x in g.groupby(["seed", "cfg"]):
            h, n = x.memo_hits.sum(), x.memo_decisions.sum()
            rows.append({"seed": s, "cfg": c, "group": gname, "qoe": x.qoe.mean(), "avg_bitrate": x.avg_bitrate.mean(),
                         "stall": x.total_stall_s.mean(), "switches": x.switches.mean(),
                         "chr": h / n if n else np.nan, "raw_agree": x.raw_agree_hits.sum() / h if h else np.nan,
                         "post_agree": x.post_agree_hits.sum() / h if h else np.nan,
                         "unsafe_up": x.unsafe_up_hits.sum() / h if h else np.nan})
    allg = d.groupby(["seed", "cfg"]).apply(lambda x: pd.Series({
        "qoe": x.qoe.mean(), "avg_bitrate": x.avg_bitrate.mean(), "stall": x.total_stall_s.mean(),
        "switches": x.switches.mean(), "chr": x.memo_hits.sum() / max(x.memo_decisions.sum(), 1) if x.memo_decisions.sum() else np.nan,
        "raw_agree": x.raw_agree_hits.sum() / x.memo_hits.sum() if x.memo_hits.sum() else np.nan,
        "post_agree": x.post_agree_hits.sum() / x.memo_hits.sum() if x.memo_hits.sum() else np.nan,
        "unsafe_up": x.unsafe_up_hits.sum() / x.memo_hits.sum() if x.memo_hits.sum() else np.nan}), include_groups=False).reset_index()
    allg["group"] = "semua"
    return pd.concat([pd.DataFrame(rows), allg], ignore_index=True)


def cross_seed(ps, seeds):
    """mean dan sd antar seed per (cfg, group) + selisih berpasangan-per-seed vs nomemo (mean, sd, jumlah seed yang lebih baik)."""
    base = ps[ps.cfg == "nomemo"].set_index(["seed", "group"])
    out = []
    for (c, g), x in ps.groupby(["cfg", "group"]):
        x = x.set_index("seed")
        r = {"cfg": c, "group": g, "n_seeds": len(x)}
        for m in ["qoe", "avg_bitrate", "stall", "switches", "chr", "raw_agree", "post_agree", "unsafe_up"]:
            r[m], r[m + "_sd"] = x[m].mean(), x[m].std(ddof=1) if len(x) > 1 else np.nan
        if c != "nomemo":
            for m, better in [("qoe", 1), ("stall", -1), ("switches", -1), ("avg_bitrate", 1)]:
                b = base.xs(g, level="group")[m].reindex(x.index)
                d = x[m] - b
                r["d_" + m], r["d_" + m + "_sd"] = d.mean(), d.std(ddof=1) if len(d) > 1 else np.nan
                r["d_" + m + "_better_seeds"] = int((d * better > 1e-9).sum())
        out.append(r)
    return pd.DataFrame(out)


# ------------------------------------------------------------------ plot
def scoreboard(cs, path, title, n_seeds):
    """Papan skor awam: baris = 5 konfigurasi, kolom = (bagus/sedang/buruk) x (macet, tajam, loncat) + reuse. Warna = dibanding tanpa memo."""
    cols = [("macet", "stall", "Macet\n(detik)", "{:.2f}", -1, 0.05), ("tajam", "avg_bitrate", "Tajam\n(Mbps)", "{:.2f}", +1, 0.03),
            ("loncat", "switches", "Loncat\n(kali)", "{:.1f}", -1, 0.3)]
    groups = [("bagus", "BAGUS\n3.5 & 4.5 Mbps"), ("sedang", "SEDANG\n2.5 Mbps"), ("buruk", "BURUK\n1.5 & 0.8 Mbps")]
    fig, ax = plt.subplots(figsize=(15, 5.6))
    ax.axis("off")
    ncol = len(groups) * len(cols) + 2
    x0, cw, rh = 3.3, 1.0, 1.0
    for gi, (g, gl) in enumerate(groups):
        ax.text(x0 + gi * 3 * cw + 1.5 * cw, 0.0, gl, ha="center", va="center", fontsize=10.5, fontweight="bold")
        for ci, (_, _, cl, *_r) in enumerate(cols):
            ax.text(x0 + (gi * 3 + ci + 0.5) * cw, 1.0, cl, ha="center", va="center", fontsize=8.5)
    rx = x0 + 9 * cw + 0.2
    ax.text(rx + 0.5, 0.5, "Inferensi\nterhemat", ha="center", va="center", fontsize=8.5)
    ax.text(rx + 1.7, 0.5, "Aksi sama\ndg tanpa cache", ha="center", va="center", fontsize=8.5)
    for ri, (key, name) in enumerate(CONFIGS):
        y = 2.2 + ri * rh
        ax.text(0.0, y, name, ha="left", va="center", fontsize=10, fontweight="bold" if key == "QD-shared" else "normal")
        for gi, (g, _) in enumerate(groups):
            row = cs[(cs.cfg == key) & (cs.group == g)].iloc[0]
            base = cs[(cs.cfg == "nomemo") & (cs.group == g)].iloc[0]
            for ci, (_, m, _, fmt, better, floor) in enumerate(cols):
                v, b = row[m], base[m]
                d = (v - b) * better
                if key == "nomemo" or abs(d) < floor:
                    color = "#f2f2f2"
                else:
                    a = min(abs(d) / (floor * 6), 1.0) * 0.55 + 0.2
                    color = (0.2, 0.62, 0.3, a) if d > 0 else (0.85, 0.25, 0.2, a)
                xx = x0 + (gi * 3 + ci) * cw
                ax.add_patch(plt.Rectangle((xx, y - 0.45), cw * 0.96, 0.9, color=color))
                ax.text(xx + cw * 0.48, y, fmt.format(v), ha="center", va="center", fontsize=9.5)
        if key != "nomemo":
            allr = cs[(cs.cfg == key) & (cs.group == "semua")].iloc[0]
            ax.text(rx + 0.5, y, f"{allr['chr'] * 100:.0f}%", ha="center", va="center", fontsize=10)
            ax.text(rx + 1.7, y, f"{allr['post_agree'] * 100:.0f}%", ha="center", va="center", fontsize=10)
        else:
            ax.text(rx + 0.5, y, "-", ha="center", va="center")
            ax.text(rx + 1.7, y, "-", ha="center", va="center")
    ax.set_xlim(-0.1, rx + 2.6)
    ax.set_ylim(2.2 + len(CONFIGS) * rh + 0.2, -0.6)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012, f"Rata-rata {n_seeds} seed (data VAL). Hijau = lebih baik dari 'Tanpa memo', merah = lebih buruk, abu = selisih derau. "
             "Shared = satu cache beku tanpa TTL: batas atas reuse, bergantung urutan episode.", ha="center", fontsize=8.2, color="#444")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def seeds_plot(ps, path, title):
    """Selisih vs tanpa memo per seed (semua skenario): QoE, stall, loncat, dan reuse/agreement."""
    base = ps[(ps.cfg == "nomemo") & (ps.group == "semua")].set_index("seed")
    mets = [("qoe", "Δ QoE (lebih tinggi = baik)", +1), ("stall", "Δ macet, detik/episode (lebih rendah = baik)", -1),
            ("switches", "Δ loncat/episode (lebih rendah = baik)", -1), ("post_agree", "Aksi sama setelah governor", 0)]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.4))
    colors = {"Q0-episode": "#7aa6d6", "QD-episode": "#1f5fa6", "Q0-shared": "#e8a87c", "QD-shared": "#c4541a"}
    cfgs = [c for c in colors]
    seeds = sorted(ps.seed.unique())
    w = 0.2
    for ax, (m, lab, sign) in zip(axs, mets):
        for i, c in enumerate(cfgs):
            x = ps[(ps.cfg == c) & (ps.group == "semua")].set_index("seed")
            vals = [x.loc[s, m] - (base.loc[s, m] if sign != 0 else 0) for s in seeds]
            ax.bar(np.arange(len(seeds)) + (i - 1.5) * w, vals, w, color=colors[c], label=dict(CONFIGS)[c] if m == "qoe" else None)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(seeds)))
        ax.set_xticklabels([f"s{s}" for s in seeds])
        ax.set_title(lab, fontsize=9.5)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude-seeds", nargs="*", type=int, default=[])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d, seeds = load(a.folder)
    chk = check_nomemo(d)
    print("Cek No memo identik (episode vs shared) per seed:\n", chk.to_string(index=False))
    ok = bool(chk.same_index.all() and (chk.max_abs_diff < 1e-12).all())
    print("NOMEMO IDENTIK:", ok)
    for label, excl in (("semua_seed", []), ("tanpa_s" + "_".join(map(str, a.exclude_seeds)), a.exclude_seeds)) if a.exclude_seeds else (("semua_seed", []),):
        x = d[~d.seed.isin(excl)]
        ps = per_seed(x)
        cs = cross_seed(ps, sorted(x.seed.unique()))
        ps.to_csv(os.path.join(a.out, f"memo_per_seed_{label}.csv"), index=False)
        cs.to_csv(os.path.join(a.out, f"memo_cross_seed_{label}.csv"), index=False)
        ttl = f"Memoization: {len(x.seed.unique())} seed" + (f" (tanpa seed {', '.join(map(str, excl))})" if excl else "")
        scoreboard(cs, os.path.join(a.out, f"memo_papan_skor_{label}.png"), ttl + " · PPO + G6", len(x.seed.unique()))
        seeds_plot(ps, os.path.join(a.out, f"memo_per_seed_{label}.png"), ttl + " — selisih vs tanpa memo per seed")
        print(f"\n=== {ttl} ===")
        pd.set_option("display.width", 250)
        cols = ["cfg", "group", "n_seeds", "qoe", "stall", "switches", "chr", "post_agree", "unsafe_up", "d_qoe", "d_qoe_sd",
                "d_qoe_better_seeds", "d_stall", "d_stall_sd", "d_stall_better_seeds", "d_switches", "d_switches_better_seeds"]
        print(cs[cs.group.isin(["semua", "bagus", "sedang", "buruk"])][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
