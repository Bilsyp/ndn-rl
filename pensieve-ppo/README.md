# pensieve-ppo

Port [godka/Pensieve-PPO](https://github.com/godka/Pensieve-PPO/tree/torch) (branch `torch`) untuk video NDN sendiri.
Versi **pure**: tanpa governor. `ppo2.py` disalin tanpa perubahan (lisensi: `LICENSE-Pensieve-PPO`).

| File | Isi |
|---|---|
| `config.py` | Semua konstanta |
| `core.py` | Pembaca trace, data video, simulator (`fixed=True` = pengganti `fixed_env.py`) |
| `env.py` | State 6x8 dan reward Pensieve |
| `ppo2.py` | Actor, Critic, Dual-Clip PPO asli |
| `train.py` | Training multi-proses |
| `test.py` | Evaluasi argmax + baseline rate-based dan buffer-based |
| `export_onnx.py` | ONNX + kontrak + verifikasi onnxruntime |

## Data

- `data/segment_sizes.json`: byte asli per segmen (47 segmen, 4 level). `data/segment_durations.json`: detik per segmen.
- `data/traces/train` dan `data/traces/test`: isi sendiri, tidak di-commit. Format dikenali otomatis dari isi file:
  log Mahimahi (satu timestamp ms per baris, seperti ndn-rl) atau `detik<TAB>Mbps` (Pensieve).

```bash
# dari root repo, kalau trace ndn-rl sudah ada
cp traces_folder/mahimahi_traces/train_traces/*.log pensieve-ppo/data/traces/train/
cp traces_folder/mahimahi_traces/test_traces/*.log  pensieve-ppo/data/traces/test/
```

## Jalankan

Dependency sama dengan `requirements.txt` di root.

```bash
cd pensieve-ppo
python train.py --seed 42 --epochs 600 --save-interval 100   # percobaan singkat
python train.py --seed 42                                    # penuh (hentikan kapan saja, best.pth tersimpan)
python test.py models/pensieve_s42/best.pth --baselines
python export_onnx.py --seeds 42                             # -> models/deploy/
```

Menjalankan ulang seed yang sama menimpa `models/pensieve_s<seed>/`.

## Beda dari aslinya

- 4 level, 47 segmen, durasi per segmen (bukan 4 detik tetap), buffer cap 30 detik (asli 60).
- Trace di-skala ke rata-rata acak 0.5-4.5 Mbps saat training, dan ke 5 skenario tetap saat evaluasi (seperti V42).
- Evaluasi memakai argmax, bukan sampling, supaya sama dengan deploy.
- `best.pth` dipilih dari 15% trace train (validasi), bukan dari trace test.

## Membaca hasil

- QoE = bitrate (Mbps) - 4.3 x stall (detik) - |perubahan bitrate|, rata-rata per chunk tanpa chunk pertama.
  V42 memakai penalti stall 3.4 dan bitrate lain, jadi angka QoE-nya **tidak bisa dibandingkan langsung**.
- `rate` di sini memakai harmonic mean 5 chunk, bukan EWMA seperti `rate@nogov` V42.
- Model dilatih untuk satu video. State berisi ukuran segmen dan sisa chunk, jadi jangan klaim generalisasi ke video lain.
- Model ini butuh state 6x8, belum cocok dengan client, bridge, dan server yang memakai 6 observasi V42.
