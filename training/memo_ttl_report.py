"""
memo_ttl_report.py — ringkasan + plot hasil `ModelV43.py memo-ttl` (TTL vs reuse, agreement, biaya stall/QoE/loncat).

    python training/memo_ttl_report.py ttl_s42_episodes.csv [ttl_s43_episodes.csv ...] --out plots_memo/ttl

Input: file *_episodes.csv (satu atau banyak seed; seed dibaca dari nama spec '..._s<seed>@g6'). Statistik dihitung per seed
(rata-rata episode, selisih BERPASANGAN vs +nomemo pada episode yang sama), lalu dirata-rata antar seed. Hanya konfigurasi
tanpa stale (grace kosong) yang diplot sebagai kurva TTL; konfigurasi stale dilaporkan di CSV ringkasan.
"""
import argparse
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

NET = {"3.5": "bagus", "4.5": "bagus", "2.5": "sedang", "stress_1.5": "buruk", "stress_0.8": "buruk", "native": "native"}
KEY = ["scenario", "trace_idx", "offset"]
AGE_L = ["0-5 dtk", "5-10", "10-30", "30-60", ">60"]
COL = {"bagus": "#2a9d8f", "sedang": "#e9a23b", "buruk": "#d1495b", "semua": "#222222"}


def summarize(path):
    e = pd.read_csv(path)
    seed = int(re.search(r"_s(\d+)@", e["spec"].iloc[0]).group(1))
    e["net"] = e["scenario"].astype(str).map(NET)
    if "grace_s" not in e:
        e["grace_s"] = np.nan
    base = e[e["quant"] == "none"].set_index(KEY)
    rows = []
    for (sc, ttl, gr), g in e[e["quant"] != "none"].groupby(["scope", "ttl_s", "grace_s"], dropna=False):
        d, h, st = g.memo_decisions.sum(), g.memo_hits.sum(), g.memo_stale.sum() + g.memo_stale_nr.sum()
        sv = h + st
        gi = g.set_index(KEY)
        b = base.loc[gi.index]
        r = {"seed": seed, "scope": sc, "ttl_s": ttl, "grace_s": gr, "spec": g.spec.iloc[0],
             "chr": h / d, "inference_reduction": 1 - g.policy_calls.sum() / d, "decision_age_s": g.age_sum_served.sum() / sv if sv else np.nan,
             "post_agree": g.post_agree_hits.sum() / sv if sv else np.nan, "unsafe_up": g.unsafe_up_hits.sum() / sv if sv else np.nan,
             "n_served": int(sv)}
        for name, mask in (("semua", np.ones(len(gi), bool)), *[(n, (g.set_index(KEY)["net"] == n).to_numpy()) for n in ("bagus", "sedang", "buruk")]):
            r[f"d_qoe_{name}"] = float((gi.qoe - b.qoe)[mask].mean())
            r[f"d_stall_{name}"] = float((gi.total_stall_s - b.total_stall_s)[mask].mean())
            r[f"d_switch_{name}"] = float((gi.switches - b.switches)[mask].mean())
        dq = gi.qoe - b.qoe
        r["z_qoe"] = float(dq.mean() / (dq.std(ddof=1) / np.sqrt(len(dq)))) if dq.std(ddof=1) > 0 else np.nan
        rows.append(r)
    age = []
    for (sc, ttl), g in e[(e["quant"] != "none") & e["grace_s"].isna()].groupby(["scope", "ttl_s"]):
        for n, gg in list(g.groupby("net")) + [("semua", g)]:
            for i, lab in enumerate(AGE_L):
                k = gg[f"age{i}_n"].sum()
                if k:
                    age.append({"seed": seed, "scope": sc, "ttl_s": ttl, "net": n, "age": lab, "n": int(k),
                                "post_agree": gg[f"age{i}_post_agree"].sum() / k, "unsafe_up": gg[f"age{i}_unsafe_up"].sum() / k})
    nb = {"qoe": base.qoe.mean(), "stall": base.total_stall_s.mean(), "switches": base.switches.mean(), "seed": seed}
    return pd.DataFrame(rows), pd.DataFrame(age), nb


def xpos(ttl):
    return np.where(np.isinf(ttl), 300.0, ttl)


def curves(ps, path, title):
    fin = ps[ps.grace_s.isna()]
    m = fin.groupby(["scope", "ttl_s"]).mean(numeric_only=True).reset_index()
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    ticks = [1, 2.5, 5, 10, 20, 30, 60, 120, 300]
    for ax in axs.flat:
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels(["1", "2.5", "5", "10", "20", "30", "60", "120", "∞"])
        ax.minorticks_off()
        ax.set_xlabel("TTL (detik)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25)
    sty = {"episode": dict(ls="-", marker="o"), "shared": dict(ls="--", marker="s", alpha=0.75)}

    def line(ax, col, scale=1, color="#1f5fa6", scopes=("episode", "shared")):
        for sc in scopes:
            x = m[m.scope == sc]
            ax.plot(xpos(x.ttl_s.to_numpy()), x[col] * scale, color=color, label=sc, **sty[sc])
    ax = axs[0, 0]
    line(ax, "inference_reduction", 100)
    ax.set_ylabel("% keputusan tanpa panggil PPO")
    ax.set_title("Berapa inferensi yang bisa dihemat", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, title="scope")
    ax = axs[0, 1]
    line(ax, "post_agree", 100, "#2a9d8f")
    ax.set_ylim(70, 100)
    ax.set_ylabel("% aksi sama dgn PPO segar (setelah governor)")
    ax.set_title("Seberapa benar aksi cache", fontsize=11, fontweight="bold")
    ax2 = ax.twinx()
    x = m[m.scope == "episode"]
    ax2.plot(xpos(x.ttl_s.to_numpy()), x.unsafe_up * 100, color="#d1495b", ls=":", marker="^")
    ax2.set_ylabel("% 'unsafe up' (cache lebih tinggi dari segar)", color="#d1495b")
    ax2.spines[["top"]].set_visible(False)
    ax = axs[0, 2]
    for n in ("bagus", "sedang", "buruk", "semua"):
        x = m[m.scope == "episode"]
        ax.plot(xpos(x.ttl_s.to_numpy()), x[f"d_stall_{n}"], color=COL[n], marker="o", lw=2.4 if n == "semua" else 1.4, label=n)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel("Δ macet vs tanpa memo (dtk/episode)")
    ax.set_title("Harga: tambahan macet (scope episode)", fontsize=11, fontweight="bold")
    ax.legend(frameon=False, title="jaringan")
    ax = axs[1, 0]
    line(ax, "d_switch_semua")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel("Δ loncat kualitas (kali/episode)")
    ax.set_title("Loncat kualitas (negatif = lebih stabil)", fontsize=11, fontweight="bold")
    ax = axs[1, 1]
    line(ax, "d_qoe_semua", color="#7b4fa6")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylabel("Δ QoE vs tanpa memo")
    ax.set_title("QoE (sangat kecil, |Δ| < 0,015)", fontsize=11, fontweight="bold")
    ax = axs[1, 2]
    x = m[m.scope == "episode"].sort_values("ttl_s")
    x = x[x.inference_reduction > 0]
    ax.plot(x.inference_reduction * 100, x.d_stall_semua, color="#555", lw=1, zorder=1)
    sc = ax.scatter(x.inference_reduction * 100, x.d_stall_semua, c=np.log10(np.minimum(x.ttl_s, 300)), cmap="viridis", s=90, zorder=2)
    for _, r in x.iterrows():
        ax.annotate("∞" if np.isinf(r.ttl_s) else f"{r.ttl_s:g}s", (r.inference_reduction * 100, r.d_stall_semua), textcoords="offset points",
                    xytext=(6, 5), fontsize=9)
    ax.set_xlabel("% inferensi terhemat")
    ax.set_ylabel("Δ macet (dtk/episode)")
    ax.set_title("Kompromi: hemat lebih banyak = macet lebih banyak", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_formatter(plt.FormatStrFormatter("%d"))
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def age_plot(age, path, title):
    x = age[(age.scope == "episode") & np.isinf(age.ttl_s)]
    g = x.groupby(["net", "age"]).apply(lambda d: pd.Series({"n": d.n.sum(), "agree": (d.post_agree * d.n).sum() / d.n.sum(),
                                                             "unsafe": (d.unsafe_up * d.n).sum() / d.n.sum()}), include_groups=False).reset_index()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for n in ("bagus", "sedang", "buruk"):
        d = g[g.net == n].set_index("age").reindex(AGE_L)
        axs[0].plot(range(5), d.agree * 100, marker="o", color=COL[n], label=n)
        axs[1].plot(range(5), d.unsafe * 100, marker="o", color=COL[n], label=n)
    for a, t, yl in zip(axs, ("Aksi cache = aksi PPO segar (%)", "'Unsafe up' (%)"), ("%", "%")):
        a.set_xticks(range(5))
        a.set_xticklabels(AGE_L)
        a.set_xlabel("umur keputusan cache saat dipakai")
        a.set_title(t, fontsize=11, fontweight="bold")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.25)
    axs[0].legend(frameon=False, title="jaringan")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def scoreboard(ps, nb, path, title, ttls=None):
    fin = ps[ps.grace_s.isna() & (ps.scope == "episode")].groupby("ttl_s").mean(numeric_only=True)
    ttls = ttls or [t for t in fin.index if t >= 5]                 # TTL < 5 dtk praktis tanpa hit; tidak ditampilkan
    cols = [("Inferensi\nterhemat", "inference_reduction", "{:.0%}", +1, 0.03), ("Aksi sama\ndg PPO segar", "post_agree", "{:.0%}", +1, 0.01),
            ("Macet Δ\nBAGUS (dtk)", "d_stall_bagus", "{:+.2f}", -1, 0.02), ("Macet Δ\nSEDANG (dtk)", "d_stall_sedang", "{:+.2f}", -1, 0.02),
            ("Macet Δ\nBURUK (dtk)", "d_stall_buruk", "{:+.2f}", -1, 0.05), ("Loncat Δ\n(kali)", "d_switch_semua", "{:+.2f}", -1, 0.1),
            ("QoE Δ", "d_qoe_semua", "{:+.3f}", +1, 0.004)]
    fig, ax = plt.subplots(figsize=(13.5, 4.6))
    ax.axis("off")
    x0, cw = 1.6, 1.25
    for ci, (lab, *_r) in enumerate(cols):
        ax.text(x0 + (ci + 0.5) * cw, 0.2, lab, ha="center", va="center", fontsize=9)
    for ri, t in enumerate(ttls):
        y = 1.3 + ri
        r = fin.loc[t]
        ax.text(0.0, y, "TTL ∞ (tanpa batas)" if np.isinf(t) else f"TTL {t:g} detik", va="center", fontsize=10.5)
        for ci, (_, c, fmt, good, floor) in enumerate(cols):
            v = r[c]
            if c in ("inference_reduction", "post_agree"):
                color = "#f2f2f2"
            else:
                dgood = v * good
                color = "#f2f2f2" if abs(v) < floor else ((0.2, 0.62, 0.3, min(abs(v) / (floor * 8), 1) * 0.5 + 0.2) if dgood > 0 else (0.85, 0.25, 0.2, min(abs(v) / (floor * 8), 1) * 0.5 + 0.2))
            ax.add_patch(plt.Rectangle((x0 + ci * cw, y - 0.45), cw * 0.95, 0.9, color=color))
            ax.text(x0 + (ci + 0.475) * cw, y, fmt.format(v), ha="center", va="center", fontsize=10)
    ax.set_xlim(-0.1, x0 + len(cols) * cw)
    ax.set_ylim(1.3 + len(ttls), -0.3)
    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    fig.text(0.5, 0.01, f"Selisih vs TANPA memo (macet {nb['stall'].mean():.2f} dtk, loncat {nb['switches'].mean():.1f}, QoE {nb['qoe'].mean():.2f} per episode). "
             "Hijau = lebih baik, merah = lebih buruk, abu = derau. Scope episode, jeda kedatangan 0.", ha="center", fontsize=8.3, color="#444")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    parts = [summarize(p) for p in a.episodes]
    ps, age = pd.concat([p[0] for p in parts]), pd.concat([p[1] for p in parts])
    nb = pd.DataFrame([p[2] for p in parts])
    seeds = sorted(ps.seed.unique())
    ps.to_csv(os.path.join(a.out, "ttl_per_seed.csv"), index=False)
    ps.groupby(["scope", "ttl_s", "grace_s"], dropna=False).mean(numeric_only=True).reset_index().to_csv(os.path.join(a.out, "ttl_cross_seed.csv"), index=False)
    age.to_csv(os.path.join(a.out, "ttl_age.csv"), index=False)
    t = f"TTL cache keputusan · PPO + G6 + QD · seed {', '.join(map(str, seeds))} (val)"
    curves(ps, os.path.join(a.out, "ttl_kurva.png"), t)
    age_plot(age, os.path.join(a.out, "ttl_umur_agreement.png"), "Agreement menurut umur keputusan (TTL ∞, scope episode) — " + t.split("·")[-1].strip())
    scoreboard(ps, nb, os.path.join(a.out, "ttl_papan_skor.png"), t)
    pd.set_option("display.width", 250)
    print(ps[ps.grace_s.isna() & (ps.scope == "episode")][["ttl_s", "chr", "inference_reduction", "decision_age_s", "post_agree", "unsafe_up",
                                                           "d_qoe_semua", "z_qoe", "d_stall_semua", "d_stall_buruk", "d_switch_semua"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
