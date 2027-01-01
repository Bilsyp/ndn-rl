"""
plot_simple.py — infografis sederhana untuk orang awam: Tanpa aturan vs G6 vs G3 vs C1 per kondisi jaringan.

    python training/plot_simple.py logs/results/test_final_s*_episodes.csv --out plots/ringkasan_test \
        --title "Hasil uji akhir (data test)" --exclude-seeds 43

Tiga panel, angka ABSOLUT (bukan selisih): berapa detik video macet, kualitas gambar, seberapa sering kualitas loncat.
Kondisi jaringan: Bagus = 3.5 & 4.5 Mbps, Sedang = 2.5 Mbps, Buruk = 1.5 & 0.8 Mbps (skenario 'native' tidak dipakai).
Setiap batang = rata-rata antar model terlatih (seed) dari rata-rata episode.
"""
import argparse
import glob
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

GROUPS = [("Jaringan BAGUS\n(3.5 dan 4.5 Mbps)", ["3.5", "4.5"]),
          ("Jaringan SEDANG\n(2.5 Mbps)", ["2.5"]),
          ("Jaringan BURUK\n(1.5 dan 0.8 Mbps)", ["stress_1.5", "stress_0.8"])]
SPECS = [("g0", "Tanpa aturan", "#9AA0A6"), ("g6", "G6 · Prediksi macet", "#0072B2"),
         ("g3", "G3 · Cek kecepatan", "#E69F00"), ("c1", "C1 · Gabungan G6 + G3", "#009E73")]
CARDS = [
    ("Tanpa aturan", "#9AA0A6", "Model AI memilih kualitas\nsendiri, tanpa pengaman."),
    ("G6 · Prediksi macet", "#0072B2",
     "Sebelum mengunduh, hitung dulu:\n\"apakah video akan macet?\"\nKalau ya, turunkan kualitas."),
    ("G3 · Cek kecepatan", "#E69F00",
     "Kualitas hanya dinaikkan kalau\nkecepatan internet cukup untuk\nfile berikutnya. Kalau tidak, tahan."),
    ("C1 · Gabungan", "#009E73", "Pakai dua pengaman sekaligus:\nprediksi macet + cek kecepatan."),
]


def load(files, exclude):
    parts = []
    for f in files:
        d = pd.read_csv(f)
        m = d["spec"].str.extract(r"_s(\d+)@(.+)$")
        d["seed"], d["g"] = m[0].astype(int), m[1]
        d["scenario"] = d["scenario"].astype(str)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    return df[~df.seed.isin(exclude)]


def value(df, g, scs, col):
    d = df[(df.g == g) & (df.scenario.isin(scs))]
    return d.groupby("seed")[col].mean().mean()      # rata-rata episode per seed, lalu rata-rata antar seed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--out", required=True, help="path file PNG (tanpa ekstensi)")
    ap.add_argument("--title", default="Perbandingan pengaman kualitas video")
    ap.add_argument("--exclude-seeds", type=int, nargs="*", default=[], help="seed yang dikecualikan (mis. 43)")
    a = ap.parse_args()
    files = sorted({f for p in a.episodes for f in glob.glob(p)})
    df = load(files, set(a.exclude_seeds))
    n_models = df.seed.nunique()

    fig = plt.figure(figsize=(16, 10.5), facecolor="white")
    fig.text(0.5, 0.965, a.title, ha="center", va="center", fontsize=22, fontweight="bold")
    fig.text(0.5, 0.932, "Video berdurasi ±4 menit diputar di tiga kondisi internet. Batang lebih pendek = lebih baik "
             "(panel 1 dan 3), batang lebih tinggi = lebih baik (panel 2).", ha="center", va="center", fontsize=11, color="#444")

    # kartu penjelasan aturan
    for i, (name, col, text) in enumerate(CARDS):
        x0 = 0.04 + i * 0.235
        ax = fig.add_axes([x0, 0.775, 0.215, 0.125])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=col, alpha=0.13, lw=0))
        ax.add_patch(plt.Rectangle((0, 0), 0.025, 1, color=col, lw=0))
        ax.text(0.06, 0.80, name, fontsize=13, fontweight="bold", va="center", color="#222")
        ax.text(0.06, 0.37, text, fontsize=10.5, va="center", color="#333", linespacing=1.35)

    panels = [("1. Berapa detik video MACET?", "total_stall_s", "detik macet per tontonan", "{:.2f}", False),
              ("2. Seberapa TAJAM gambarnya?", "avg_bitrate", "kualitas gambar rata-rata (Mbps)", "{:.2f}", True),
              ("3. Berapa kali kualitas LONCAT?", "switches", "perubahan kualitas per tontonan", "{:.1f}", False)]
    for k, (title, col, ylabel, fmt, higher) in enumerate(panels):
        ax = fig.add_axes([0.055 + k * 0.325, 0.18, 0.28, 0.5])
        xs = np.arange(len(GROUPS))
        w = 0.19
        ymax = 0
        for i, (g, label, color) in enumerate(SPECS):
            vals = [value(df, g, scs, col) for _, scs in GROUPS]
            pos = xs - 0.4 + w * (i + 0.5) + 0.02 * i
            ax.bar(pos, vals, w, color=color, label=label)
            for p, v in zip(pos, vals):
                ax.text(p, v, fmt.format(v), ha="center", va="bottom", fontsize=8.5, rotation=0)
            ymax = max(ymax, max(vals))
        ax.set_ylim(0, ymax * 1.18)
        ax.set_xticks(xs)
        ax.set_xticklabels([g for g, _ in GROUPS], fontsize=10)
        ax.set_title(title, fontsize=14, fontweight="bold", loc="left")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.annotate("lebih tinggi = lebih baik" if higher else "lebih rendah = lebih baik", xy=(0.99, 0.985),
                    xycoords="axes fraction", ha="right", va="top", fontsize=9, color="#2E7D32", fontweight="bold")
    h, l = fig.axes[-1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 0.085))

    foot = (f"Rata-rata dari {n_models} model AI yang dilatih terpisah, tiap model diuji pada banyak titik awal dan beberapa "
            "rekaman jaringan. Yang dibandingkan: MODEL YANG SAMA dengan dan tanpa pengaman. "
            + (f"Model seed {', '.join(map(str, a.exclude_seeds))} dikecualikan karena gagal belajar memilih kualitas tertinggi. "
               if a.exclude_seeds else "")
            + "Jaringan 'native' tidak ditampilkan.")
    fig.text(0.5, 0.035, "\n".join(textwrap.wrap(foot, 170)), ha="center", va="center", fontsize=9, color="#555")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out + ".png", dpi=130)
    print("tersimpan:", a.out + ".png")

    # ringkasan angka (untuk dicek)
    rows = []
    for gl, scs in GROUPS:
        for g, label, _ in SPECS:
            rows.append({"jaringan": gl.split("\n")[0], "aturan": label, "macet_s": value(df, g, scs, "total_stall_s"),
                         "bitrate": value(df, g, scs, "avg_bitrate"), "loncat": value(df, g, scs, "switches")})
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
