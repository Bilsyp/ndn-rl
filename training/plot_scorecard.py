"""
plot_scorecard.py — papan skor sederhana untuk SEMUA konfigurasi governor (G0-G7 dan c1-c4) per kondisi jaringan.

    python training/plot_scorecard.py logs/results/ablation_val.csv logs/results/combo_val.csv \
        --out plots/papan_skor_val --title "Semua aturan (data VAL, model seed 42)" --tested-on-test g0 g3 g6 c1

Input: file RINGKASAN *.csv hasil `ModelV43.py eval` (bukan *_episodes.csv). Satu baris per konfigurasi, tiga kondisi jaringan
(bagus = 3.5 & 4.5 Mbps, sedang = 2.5, buruk = 1.5 & 0.8), tiga angka absolut (detik macet, ketajaman gambar, seberapa
sering kualitas loncat). Warna sel = lebih baik (hijau) / lebih buruk (merah) dibanding "Tanpa aturan" (G0).
Kolom kanan menandai konfigurasi yang SUDAH diuji di test set (--tested-on-test); yang lain hanya punya data val.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

GROUPS = [("BAGUS\n3.5 & 4.5 Mbps", ["3.5", "4.5"]), ("SEDANG\n2.5 Mbps", ["2.5"]), ("BURUK\n1.5 & 0.8 Mbps", ["stress_1.5", "stress_0.8"])]
METRICS = [("total_stall_s", "Macet\n(detik)", "{:.2f}", -1), ("avg_bitrate", "Tajam\n(Mbps)", "{:.2f}", +1),
           ("switches", "Loncat\n(kali)", "{:.1f}", -1)]
FLOOR = {"total_stall_s": 0.3, "avg_bitrate": 0.15, "switches": 1.5}   # selisih sekecil ini dianggap derau (warna pucat)
ROWS = [  # (kode, nama awam, penjelasan singkat, kelompok)
    ("g0", "Tanpa aturan", "model AI jalan sendiri", "Pembanding"),
    ("g1", "G1 · Rem darurat", "stok video hampir habis → langsung ke kualitas terendah", "Satu pengaman"),
    ("g2", "G2 · Batas langkah", "kualitas hanya boleh naik/turun satu tingkat", "Satu pengaman"),
    ("g3", "G3 · Cek kecepatan", "naik hanya kalau kecepatan cukup untuk file berikutnya", "Satu pengaman"),
    ("g4", "G4 · Cek stok video", "naik hanya kalau stok video di buffer cukup", "Satu pengaman"),
    ("g5", "G5 · Cek tren", "jangan naik saat kecepatan sedang menurun", "Satu pengaman"),
    ("g6", "G6 · Prediksi macet", "hitung dulu apakah akan macet; kalau ya, turunkan", "Satu pengaman"),
    ("g7", "G7 · Aturan lama lengkap", "semua aturan governor asli sekaligus", "Satu pengaman"),
    ("c1", "C1 · G6 + G3", "prediksi macet + cek kecepatan", "Gabungan"),
    ("c2", "C2 · G6 + G1", "prediksi macet + rem darurat", "Gabungan"),
    ("c3", "C3 · G6 + G3 + G1", "prediksi macet + cek kecepatan + rem darurat", "Gabungan"),
    ("c4", "C4 · G6 + G3 + G4", "prediksi macet + cek kecepatan + cek stok", "Gabungan"),
]


def load(files, exclude=()):
    """Gabungkan banyak file ringkasan (boleh beda seed / tumpang tindih): satu baris per (seed, konfigurasi, skenario)."""
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    m = d["spec"].str.extract(r"_s(\d+)@(.+)$")
    d["seed"], d["g"] = m[0].astype(int), m[1]
    d["scenario"] = d["scenario"].astype(str)
    d = d.drop_duplicates(["seed", "g", "scenario"])
    return d[~d.seed.isin(set(exclude))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summaries", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Papan skor semua pengaman")
    ap.add_argument("--tested-on-test", nargs="*", default=["g0", "g3", "g6", "c1"])
    ap.add_argument("--data-set", choices=["val", "test"], default="val", help="set data asal file input (untuk teks di gambar)")
    ap.add_argument("--descriptive", action="store_true",
                    help="tandai sebagai laporan DESKRIPTIF (bukan dasar pemilihan); dipakai untuk ablasi lengkap di test")
    ap.add_argument("--locked", nargs="*", default=["g0", "g3", "g6", "c1"],
                    help="konfigurasi yang sudah dikunci sebelum test (ditandai beda dari tambahan deskriptif)")
    ap.add_argument("--exclude-seeds", type=int, nargs="*", default=[], help="seed yang dikecualikan (mis. 43 yang degeneratif)")
    a = ap.parse_args()
    d = load(a.summaries, a.exclude_seeds)
    rows = [r for r in ROWS if r[0] in set(d.g)]
    # bandingkan HANYA pada seed yang punya SEMUA konfigurasi (supaya tiap baris vs G0 memakai model yang sama)
    common = set.intersection(*[set(d[d.g == r[0]].seed) for r in rows])
    if not common:
        raise SystemExit("Tidak ada seed yang punya semua konfigurasi; jalankan eval lengkap per seed.")
    dropped = sorted(set(d.seed) - common)
    d = d[d.seed.isin(common)]
    if dropped:
        print(f"[peringatan] seed {dropped} dilewati: tidak punya semua konfigurasi. Dipakai: {sorted(common)}")
    seeds = sorted(common)

    def val(g, scs, col):      # rata-rata skenario per seed, lalu rata-rata antar seed
        x = d[(d.g == g) & (d.scenario.isin(scs))]
        return x.groupby("seed")[col].mean().mean()

    n_r, n_c = len(rows), len(GROUPS) * len(METRICS)
    fig = plt.figure(figsize=(17, 9.6), facecolor="white")
    ax = fig.add_axes([0.285, 0.10, 0.60, 0.70])
    ax.set_xlim(0, n_c)
    ax.set_ylim(n_r + 0.0, 0)
    cmap = plt.get_cmap("RdYlGn")
    # skala warna per kolom: selisih terhadap G0 dinormalkan oleh selisih terbesar di kolom itu (min. ambang agar derau kecil tidak berwarna)
    for ci, (gl, scs) in enumerate(GROUPS):
        for mi, (col, ml, fmt, sign) in enumerate(METRICS):
            x = ci * len(METRICS) + mi
            base = val("g0", scs, col)
            diffs = np.array([(val(r[0], scs, col) - base) * sign for r in rows])
            scale = max(np.abs(diffs).max(), FLOOR[col])
            for ri, r in enumerate(rows):
                v = val(r[0], scs, col)
                t = np.clip(diffs[ri] / scale, -1, 1)
                color = cmap(0.5 + 0.5 * t * 0.9)
                ax.add_patch(plt.Rectangle((x, ri), 1, 1, facecolor=color, edgecolor="white", lw=1.5))
                ax.text(x + 0.5, ri + 0.5, fmt.format(v), ha="center", va="center", fontsize=10.5,
                        fontweight="bold" if r[0] == "g0" else "normal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    # header kolom
    for ci, (gl, _) in enumerate(GROUPS):
        x0 = ci * len(METRICS)
        fig.text(0.285 + 0.60 * (x0 + 1.5) / n_c, 0.865, "JARINGAN " + gl, ha="center", va="center", fontsize=12, fontweight="bold")
        for mi, (_, ml, _, _) in enumerate(METRICS):
            fig.text(0.285 + 0.60 * (x0 + mi + 0.5) / n_c, 0.815, ml, ha="center", va="center", fontsize=9.5, color="#333")
    # label baris
    for ri, (g, name, expl, grp) in enumerate(rows):
        yy = 0.10 + 0.70 * (1 - (ri + 0.5) / n_r)
        fig.text(0.275, yy + 0.008, name, ha="right", va="center", fontsize=11.5, fontweight="bold")
        fig.text(0.275, yy - 0.014, expl, ha="right", va="center", fontsize=8.3, color="#555")
        if a.descriptive:
            locked = g in a.locked
            fig.text(0.895, yy, "dikunci sebelum test" if locked else "tambahan, deskriptif", ha="left", va="center",
                     fontsize=9.5, color="#1B5E20" if locked else "#B26A00", fontweight="bold" if locked else "normal")
        else:
            tested = g in a.tested_on_test
            fig.text(0.895, yy, "sudah diuji di test" if tested else "hanya data val", ha="left", va="center", fontsize=9.5,
                     color="#1B5E20" if tested else "#999", fontweight="bold" if tested else "normal")
    # pemisah kelompok
    prev = None
    for ri, r in enumerate(rows):
        if prev is not None and r[3] != prev:
            ax.axhline(ri, color="black", lw=1.8)
            fig.text(0.012, 0.10 + 0.70 * (1 - ri / n_r) - 0.005, "", fontsize=8)
        prev = r[3]
    fig.text(0.5, 0.955, a.title, ha="center", va="center", fontsize=21, fontweight="bold")
    fig.text(0.5, 0.923, "Video ±4 menit di tiga kondisi internet. Hijau = lebih baik dari 'Tanpa aturan', merah = lebih buruk; "
             "makin pekat makin besar bedanya (selisih kecil sengaja dibuat pucat).", ha="center", va="center", fontsize=11, color="#444")
    if a.descriptive:
        fig.text(0.02, 0.865, "UJI TEST · DESKRIPTIF\nBUKAN DASAR PEMILIHAN", ha="left", va="center", fontsize=12.5,
                 fontweight="bold", color="#B26A00", linespacing=1.4)
    fig.text(0.895, 0.865, "Status data", ha="left", va="center", fontsize=11, fontweight="bold")
    # keterangan kelompok kiri
    for grp, (ya, yb) in {g: (min(i for i, r in enumerate(rows) if r[3] == g), max(i for i, r in enumerate(rows) if r[3] == g))
                          for g in dict.fromkeys(r[3] for r in rows)}.items():
        ymid = 0.10 + 0.70 * (1 - ((ya + yb + 1) / 2) / n_r)
        fig.text(0.012, ymid, grp, rotation=90, ha="center", va="center", fontsize=11, color="#777", fontweight="bold")
    n = len(seeds)
    per = {g: d[d.g == g].seed.nunique() for g, *_ in rows}
    partial = [g for g, k in per.items() if k < n]
    src = (f"SATU model AI (seed {seeds[0]})" if n == 1 else f"rata-rata {n} model AI (seed {', '.join(map(str, seeds))})")
    dname, ntr = ("data test", 8) if a.data_set == "test" else ("data validasi", 4)
    if a.descriptive:
        foot = (f"LAPORAN DESKRIPTIF: angka dari {src} pada {dname}, {ntr} rekaman jaringan. Hanya menjelaskan apa yang dilakukan tiap "
                "aturan; TIDAK dipakai untuk memilih atau mengubah kandidat. Pilihan (G6 default, C1 untuk jaringan buruk) sudah "
                "dikunci dari data validasi sebelum test dibuka. Selisih kecil (warna pucat) bisa hanya derau.")
    else:
      foot = (f"Catatan: angka di papan ini dari {src} pada {dname}, {ntr} rekaman jaringan, jadi bersifat arah, "
            "bukan kepastian. " + (f"Konfigurasi {', '.join(x.upper() for x in partial)} tidak tersedia di semua seed. " if partial else "")
            + "Hanya Tanpa aturan, G3, G6, dan C1 yang sudah diuji di data test dengan 6 model; konfigurasi lain "
            "belum diuji di sana. Perbedaan kecil (warna pucat) bisa hanya derau.")
    import textwrap
    fig.text(0.5, 0.04, "\n".join(textwrap.wrap(foot, 190)), ha="center", va="center", fontsize=9, color="#555")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out + ".png", dpi=130)
    print("tersimpan:", a.out + ".png")


if __name__ == "__main__":
    main()
