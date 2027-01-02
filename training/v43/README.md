# Model V43 (opsi A: standalone policy, tanpa memoization)

V43 = V42 + environment berbasis aset video nyata. Observation 6 fitur, estimator EWMA, algoritma governor,
dan hyperparameter PPO **tidak diubah**. Memoization sengaja belum masuk: policy standalone diuji dulu,
memoization dievaluasi sesudahnya (Phase 8).

## Yang berubah dari V42
| Komponen | V42 | V43 |
| --- | --- | --- |
| Ukuran unduhan | `BITRATE x 5 dtk` | ukuran segmen nyata `segment_sizes.json` (+ audio) |
| Durasi segmen | 5 dtk tetap | `segment_durations.json` (4.835–5.035) |
| Ladder (governor, reward, baseline) | 0.55/0.95/1.67/3.40 | nominal MPD 0.40/0.71/1.40/2.90 |
| Episode | 100 langkah, truncation | 47 segmen, akhir video = `terminated` |
| Posisi awal | selalu mulai segmen ke-0 | startup di segmen 0, atau mid-start dengan indeks segmen konsisten + warmup dari segmen sebelumnya |
| Trace | rescale tiap episode | `scaled` (default training) atau `native` |
| Reward | V41c | `r0` (legacy), `r1` (QoE linear), `r2` (QoE + hinge buffer) |
| Evaluasi | custom | QoE linear bersama (`reward.qoe_linear`), semua model dievaluasi di environment yang sama |

## Catatan desain (hasil analisis plan)
* Aksi diurutkan menurut bandwidth MPD: 240p=id 1, 360p=id 4, 480p=id 3, 720p=id 2. Ukuran dicari lewat label, bukan urutan XML.
* Beban V42 vs nyata (rata-rata video): 240p 2.0x, 360p 1.74x, 480p 1.6x, 720p 1.54x.
* Audio (130155 bps) ditambahkan ke tiap unduhan sebagai estimasi `bps x durasi` (47% beban 240p, 6% beban 720p).
  Taruh `assets/audio_sizes.json` (`{"bytes": [...]}`, satu per segmen video) untuk memakai ukuran nyata.
  Timeline audio MPD sebenarnya 48 segmen, jadi pemetaan 1:1 ke segmen video hanya aproksimasi.
* Segmen terakhir bernilai ~0.4x ukuran segmen normal padahal durasinya tercatat 4.835 dtk (kemungkinan anomali aset; cek dengan ffprobe).
* `REBUF_PENALTY = 3.4` (kontinuitas dengan QoE V42; max ladder MPD hanya 2.9, Pensieve memakai 4.3). Ubah via `--rebuf-penalty`.
  Rasio stall:kualitas R1 jauh lebih rendah dari R0 (~1.2:1 vs ~13:1), jadi stall pada varian pure kemungkinan naik.
* R2: `-w * max(0, 10 - buffer) / 10` (maks = `w`, default 0.5), nilai `w` belum final.
* Veto penalty: selalu di R0; di R1/R2 hanya dengan `--veto-penalty`.
* Governor: threshold identik, tapi ladder/durasi dioper sebagai argumen. Gerbang margin/buffer jadi ~15% lebih permisif
  di 720p, jadi hasil gate tidak langsung sebanding dengan V42.
* Best model dipilih dengan QoE linear di validasi (bukan reward training masing-masing kandidat).

## Pakai
```
python training/verify_v43.py                                      # aset + environment, tanpa trace
python training/ModelV43.py train --variants pure --rewards r0 r1 r2 --seeds 42 --steps 1000000
python training/ModelV43.py eval  --specs rate@nogov buffer@nogov v42_pure_s42@nogov v43_pure_r1_s42
```
Tambahkan `--dump-steps` ke `eval` untuk log per-step (target vs exec idx, veto/clamp/panic, buffer, stall), lalu
`python training/analyze_steps.py logs/rl_logs_v43/results/eval_v43_steps.csv` meringkas override, panic saat startup, dan biaya ramp-up.
`eval --offsets 10` menjalankan 10 titik awal berjarak sama per trace (10x episode; default 1 = detik 0 seperti eval lama), dan
CSV ringkasan memuat `n_episodes` serta `qoe_sem`/`total_stall_s_sem` (standard error antar episode) supaya terlihat derau.
`analyze_steps.py` juga memecah veto per gerbang (margin/buffer/trend) dan stall di langkah tanpa override (hold/naik/turun).
CSV ringkasan juga memuat `clamp_rate`, `panic_first3`, `target_frac_*`, `exec_frac_*`, `override_rate`.

### Evaluasi lanjutan (tanpa training ulang)
* **Selisih berpasangan:** `eval --offsets 10 --baseline v43_pure_r1_s42@nogov` (atau `python training/analyze_pairs.py
  logs/rl_logs_v43/results/eval_v43_episodes.csv --baseline <spec>`) membandingkan spec pada episode yang sama, dengan SE dan z.
  Ini hanya derau episode/trace, bukan derau antar seed training.
* **Kontrafaktual 240p:** log per-step punya `stall_if_240p` (stall pada langkah yang sama seandainya level 0 dipilih; simulasi
  link yang sama dari titik waktu yang sama). `analyze_steps.py` menampilkan stall yang "avoidable" per jenis keputusan.
* **Ablasi governor** lewat sufiks spec, hanya mode gov, default governor tidak berubah:
  `v43_pure_r1_s42@gov:margin=actual` (margin memakai beban nyata segmen berikutnya, bukan bitrate nominal),
  `:buffer=actual`, `:no-margin`, `:no-buffer`, `:no-trend`, atau gabungan `:margin=actual,no-trend`.
  `:hold-check` (eksperimen) juga mengecek aksi "tahan level" dengan syarat buffer yang sama seperti gerbang buffer untuk naik,
  dan turun multi-step ke level tertinggi yang lolos.
  `:cooldown=N` (butuh hold-check): N keputusan setelah turun paksa hold-check, NAIK diblok; turun/tahan tetap boleh dan unduhan
  tidak pernah ditunda. `:hyst=G` (butuh hold-check): setelah turun paksa, naik ke level u hanya bila buffer > buffer_requirement(u) +
  G x durasi segmen; kondisi hilang begitu satu kenaikan lolos. Hanya turun paksa hold-check yang memicu keduanya (bukan panic/veto/clamp).
  `analyze_steps.py` menampilkan tabel siklus turun-paksa -> naik lagi (`bounce<=k_%`, `never_up_%`, `median_delay`). `analyze_steps.py` mengukur dulu secara offline (recall/false alarm)
  apakah stall di langkah hold sudah terlihat dari estimasi sebelum unduh (`warned`) atau karena kapasitas anjlok (`drop_big`).

`v42_pure_s4x` bisa langsung dievaluasi di environment V43 (obs & aksi identik) tanpa training ulang.

## Belum ada
Export ONNX + contract per-family untuk client (`shared/contract.js` masih hardcode ladder V42), audio nyata,
kalibrasi sim↔real (concurrency 4 di client NDN belum dimodelkan), dan hasil training (trace Mahimahi di-gitignore).

## Ablasi governor aturan-per-aturan (G0–G7)

Satu model (mis. `v43_pure_r1_s42`) dievaluasi dengan tiap aturan governor berdiri sendiri:

| preset | isi |
|---|---|
| `@g0` | Pure PPO (tanpa governor) + log bayangan (`shadow_*`) |
| `@g1` | hanya panic |
| `@g2` | hanya clamp ±1 step |
| `@g3` | hanya gerbang margin (beban aktual, tanpa clamp) |
| `@g4` | hanya gerbang buffer |
| `@g5` | hanya gerbang trend |
| `@g6` | hanya plafon prediksi stall (`predstall=K`, default 1.0) |
| `@g7` | governor asli penuh |

    python training/ModelV43.py eval --ablation v43_pure_r1_s42 --offsets 10 --dump-steps steps.csv
    python training/analyze_steps.py steps.csv      # tabel "aturan satu per satu" memakai lintasan @g0
    python training/analyze_pairs.py ...            # selisih berpasangan vs G0 / G7

Suffix dapat menimpa preset (mis. `@g6:predstall=1.5`). Default governor tidak berubah (hash rollout identik).

Tambahan setelah review PR 4:
- `--traces val|test|train|<path>` (default `val`). `val` = `traces_folder/split_traces/validation_traces`. Pilih/tuning aturan di `val`, konfirmasi sekali di `test`.
- `@g2a` = hanya clamp naik, `@g2b` = hanya clamp turun (`@g2` = keduanya). Opsi `no-clamp-up` / `no-clamp-down`.
- `@g6:skipstartup` melewati plafon predstall saat buffer 0 (langkah startup). Tanpa itu predstall selalu memilih 240p di segmen pertama; startup tidak dihitung rebuffering, jadi biayanya hanya kualitas/startup delay.
- Tabel shadow: `recall_potential_%` adalah BATAS ATAS (stall - stall_if_240p di langkah yang ditandai), bukan stall yang pasti tercegah. `net_proxy` bukan QoE aktual (tanpa smoothness/efek buffer, dan kontrafaktual 240p belum tentu tercapai). Ukuran sebenarnya: selisih closed-loop G1-G7 vs G0 (`analyze_pairs.py`).

## Dataset split eksplisit
V43 tidak lagi memotong validasi dari train. `config.py` menunjuk tiga folder: `traces_folder/split_traces/{train_traces, validation_traces, test_traces}` (+ `split_manifest.json`, hanya dilaporkan keberadaannya).
- `train.py`: PPO dilatih di `train_traces`; best model dipilih oleh `FixedGridEval` di `validation_traces`: grid TETAP semua trace x skenario (3.5, stress_1.5, stress_0.8) x 2 offset, tiap 50k langkah, metrik QoE linear; skor per checkpoint ke `logs/rl_logs_v43/<run>/val_grid.csv`. (EvalCallback bawaan memilih trace/skala acak dengan urutan acak yang terus berjalan, sehingga skor antar checkpoint tidak sebanding.)
- `evaluate.py`: default `--traces val` (fase development); test hanya dengan `--traces test` eksplisit, sekali untuk konfirmasi. Output mencetak set trace yang dipakai.
- `check_disjoint()` dijalankan di training dan eval: gagal bila ada trace dengan isi sama (sha1) di dua split; nama file sama dengan isi berbeda hanya peringatan.
- Model lama (V43 dengan validasi internal 15% dari train lama di `mahimahi_traces/`) tidak sebanding; latih ulang.

## Kombinasi governor (`--combos`)
Dari ablasi G0–G7 (val): G6 (predstall) memangkas stall tanpa mengorbankan QoE, G3 (margin aktual) menekan switching, G7 (governor asli) menurunkan QoE di jaringan >= 2.5 Mbps. Kombinasi yang diuji (clamp mati, predstall K=1.0):

| preset | isi |
|---|---|
| `@c1` | G6 + G3 (predstall + margin aktual) |
| `@c2` | G6 + panic |
| `@c3` | G6 + G3 + panic |
| `@c4` | G6 + G3 + gerbang buffer |

    python training/ModelV43.py eval --combos v43_pure_r1_s42 --traces val --offsets 10 --dump-steps logs/steps_combo_val.csv
    # sapuan K untuk G6/C1: tambah spec, mis. --specs v43_pure_r1_s42@c1:predstall=0.8 v43_pure_r1_s42@c1:predstall=1.25
Governor default tidak berubah.

## Plot perbandingan
    python training/plot_compare.py logs/results/test_final_s*_episodes.csv --out plots/test_final --title "TEST set"
    python training/plot_compare.py logs/results/combo_val_s*_episodes.csv --out plots/combo_val --title "VAL set"
Menghasilkan `_delta.png` (Δ QoE, stall, switching, bitrate vs G0 per skenario), `_stall_abs.png`, dan `_seeds.png` (trade-off jaringan tinggi vs stress per seed). Butuh `pip install matplotlib`. Opsi: `--specs g0 g3 g6 c1`, `--baseline g0`.

## Infografis untuk orang awam
    python training/plot_simple.py logs/results/test_final_s*_episodes.csv --out plots/ringkasan_test --title "Hasil uji akhir" --exclude-seeds 43
Satu gambar: kartu penjelasan aturan + tiga panel angka absolut (detik macet, kualitas gambar, seberapa sering kualitas loncat) untuk jaringan bagus / sedang / buruk.

## Papan skor semua konfigurasi (awam)
    python training/plot_scorecard.py logs/results/ablation_val.csv logs/results/combo_val.csv --out plots/papan_skor_val --tested-on-test g0 g3 g6 c1
Satu tabel berwarna G0-G7 dan c1-c4 x (jaringan bagus/sedang/buruk) x (macet, tajam, loncat). Input = file ringkasan (bukan episodes). Konfigurasi yang belum punya data test ditandai "hanya data val".

## Governor final: G6, G3, C1
`FINAL_GOVERNORS` di `governor.py` adalah sumber tunggal (preset `@g3/@g6/@c1`, kontrak JSON, dan port client). Tanpa panic, tanpa clamp 1-step, tanpa gerbang buffer/trend.
- **G6** prediksi macet (default aman): `executed = min(target, plafon_predstall)`.
- **G3** margin beban segmen nyata (pembanding).
- **C1** G3 lalu dibatasi G6 (kandidat jaringan buruk).
Kontrak + 600 vektor uji untuk port JS: `python training/ModelV43.py export-governor` -> `assets/governor_v43_final.json`. `verify_v43.py` mengunci bahwa implementasi referensi sederhana di `governor_contract.py` sama dengan governor Python pada semua vektor. Governor default V42 tidak berubah.

## Memoization & kalibrasi state quantization (`memo.py`, `memo_eval.py`)

Meniru jalur reuse client (`abr-ndnv6.js`) + bridge di simulator: state → bucket → HIT (pakai aksi cache, tanpa inferensi) /
MISS (PPO jalan, hasil disimpan, penulis pertama menang) / BYPASS (governor panic, memo tidak disentuh). Model PPO dan
governor TIDAK diubah; yang diuji hanya nilai kuantisasi (batas buffer & throughput). Jumlah state dikunci 64 agar yang
terukur adalah *posisi* batas, bukan kapasitas state space.

Q0 = nilai client sekarang (buffer 5.1/15/25, tp 1.2/2.3/3.8). Perbandingan batas direplikasi persis (`buffer <=`, `tp <`);
`assets/memo_q0_bucket_vectors.json` adalah 564 vektor keluaran `bucketOf()` asli (dijalankan di node), dicek oleh
`training/test_memo.py`.

```bash
# 1) TRAIN: beban segmen nyata, distribusi state, kandidat QL (tp di antara beban aktual) & QD (kemurnian aksi tertinggi)
python training/ModelV43.py memo-analyze --run v43_pure_r1_s42@g6
# 2) VAL: tiap kuantisasi vs tanpa memo di episode yang sama (paired)
python training/ModelV43.py memo-eval --run v43_pure_r1_s42@g6 --quants q0 q1 q2 q3 @logs/rl_logs_v43/results/quant_candidates.json --offsets 10
python training/ModelV43.py memo-eval --run v43_pure_r1_s42@g6 --scope episode --quants q0 q1 q2 q3   # batas bawah CHR (1 klien)
# 3) bekukan satu konfigurasi, 4) TEST sekali (maks 2 kuantisasi; sweep ditolak kecuali --allow-test-sweep)
python training/ModelV43.py memo-eval --run v43_pure_r1_s42@g6 --quants q0 <pilihan> --traces test
python -m pytest training/test_memo.py -q
```

Metrik: `chr` (HIT/keputusan), `inference_saved` (HIT/semua langkah), `raw_agree` (aksi cache = aksi segar),
`post_gov_agree` (aksi ter-eksekusi setelah governor sama), `unsafe_up` (aksi cache lebih tinggi dari aksi segar setelah
governor = risiko stall), plus selisih berpasangan QoE/stall/bitrate/switch vs `+nomemo`.

Batasan tahap 1 (jangan dibaca berlebihan): cache tanpa eviction & tanpa kedaluwarsa (`--ttl-s`, `--capacity` untuk tahap 4);
`shared` = optimistis dan bergantung urutan episode, `episode` = pesimistis; satu PPO seed; latensi NDN/bridge tidak
disimulasikan; QoE memo yang naik tidak otomatis berarti memo "bagus" (cache beku bisa bertindak sebagai peredam switching).
Karena trace test sudah dilihat untuk governor, klaim final yang independen butuh holdout trace tambahan.

### Temporal Validity (TTL) — `memo_cache.py`, subcommand `memo-ttl`

Satu variabel baru: umur cache keputusan. Env, reward, dan PPO tidak berubah; `TemporalCache` dipanggil dari evaluator.
Status lookup: `fresh` (umur < TTL, HIT, inferensi terhemat) | `stale` (lewat TTL tapi masih dalam `grace`) | `expired` (MISS, ditimpa) |
`cold` (belum pernah ada). Tiga mekanisme: *strict freshness* (tanpa grace: expired = inferensi ulang + refresh), *stale allowed*
(`:serve`, stale dipakai apa adanya: tanpa inferensi dan tanpa refresh, entri menua sampai ttl+grace) dan *stale-while-revalidate*
(`:revalidate`, default: stale dipakai, inferensi tetap jalan dan menimpa entri; hemat latensi, bukan inferensi).
Catatan: `serve` dengan grace `inf` identik dengan TTL tak terbatas; pakai grace hingga (mis. `shared:10:50:serve`).
Episode dihitung sampai playback habis (sisa buffer setelah segmen terakhir ikut), jadi `--arrival-gap-s` = jarak sejak playback selesai.
`inference_saved`/`inference_reduction` adalah PERKIRAAN deployment: simulator tetap memanggil PPO tiap step (perlu aksi segar untuk
agreement); yang dihitung adalah panggilan yang TIDAK diperlukan (`policy_calls` = miss + expired + stale yang direvalidasi).
Clock simulasi berjalan terus antar-episode (umur = waktu simulasi nyata, termasuk idle buffer penuh) + `--arrival-gap-s`
(jeda sampai klien berikutnya di cache shared). Scope `episode` mengosongkan cache dan clock tiap episode.

```bash
# tabel eksperimen: episode/shared unlimited, TTL 5/10/30 (episode & shared), shared TTL 10 + stale reuse
python training/ModelV43.py memo-ttl --run v43_pure_r1_s42@g6 --traces val --offsets 10 \
  --out logs/rl_logs_v43/results/memo_ablation/memo_ttl_s42_gap0.csv
# pencarian TTL: tambah 5 10 20 30 60 120 untuk kedua scope; sapu jeda kedatangan (0 = optimistis)
python training/ModelV43.py memo-ttl --run v43_pure_r1_s42@g6 --configs --sweep 5 10 20 30 60 120 --arrival-gap-s 60
# konfigurasi bebas: scope:ttl[:grace]  (inf = tanpa batas)
python training/ModelV43.py memo-ttl --run v43_pure_r1_s42@g6 --configs shared:20 shared:10:30 episode:inf
```

Metrik baru (per spec): `chr` (hit fresh), `stale_ratio`, `expired_rate`, `cold_miss_rate`, `decision_age_s` (umur rata-rata
aksi cache yang dieksekusi), dan tabel agreement/unsafe_up per bucket umur (0-5, 5-10, 10-30, 30-60, >60 dtk).
Keterbatasan: klien disimulasikan BERURUTAN, bukan bersamaan; CHR shared di sini bergantung `--arrival-gap-s` dan bukan
estimasi trafik nyata (itu butuh simulasi klien konkuren). Interval keputusan ~ durasi segmen (4.8-5.0 dtk) saat buffer penuh, jadi
TTL <= 5 dtk praktis hanya bisa HIT di fase startup atau dari klien lain.
