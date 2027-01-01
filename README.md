# ndn-rl

Model ABR berbasis PPO (+ governor) untuk streaming video over NDN, beserta inference
server yang dipanggil oleh `ndn-bridge-server`.

## Struktur

```
ndn-rl/
├── server/
│   └── inference_server.py   # FastAPI: /health, /models, /predict, /predict_all
├── training/                 # satu file = satu generasi model (simulasi + train + eval)
│   ├── ModelV40.py           # PPO + governor (Option A)
│   ├── ModelV40_ablation.py  # PPO + governor vs PPO murni, di atas V40
│   ├── ModelV41.py           # governor adaptif
│   ├── ModelV41b.py          # gate margin dilonggarkan
│   ├── ModelV41c.py          # margin ikut buffer, turun bertahap
│   ├── ModelV42.py           # harness ablation di atas V41c + export ONNX  ← yang di-deploy
│   ├── ModelV42b.py          # V42 dilatih di level trace native
│   ├── ModelV43.py           # entrypoint V43 (logika di training/v43/, lihat README di sana)
│   ├── verify_v43.py         # verifikasi aset video + environment V43 (tanpa trace)
│   └── v43/
├── assets/                   # playlist.mpd, segment_sizes.json, segment_durations.json (dipakai V43)
├── models/
│   └── v42/
│       ├── deploy/           # <model>.onnx + <model>_contract.json  ← dibaca server
│       └── v42_<variant>_s<seed>/   # final.zip, best/, ckpt/, vecnormalize.pkl
└── archive/
    └── ModelV42_snapshot_lama.py   # versi ModelV42 sebelum spec R/BB/RG ditambahkan
```

Folder yang dibuat script saat jalan dan **tidak** di-commit: `logs/` (log training,
hasil eval, log inference) dan `traces_folder/` (trace Mahimahi untuk training/eval).

## Dependency

Python **3.11** (lihat `.python-version`; `pandas` 3 dan `numpy` 2.4 butuh >= 3.11).

| File | Isi | Dipakai untuk |
|---|---|---|
| `requirements.txt` | `pip freeze` lengkap dari mesin training, termasuk `torch==2.14.1+cpu` (lewat `--extra-index-url` PyTorch) | Training, eval, export ONNX; mereproduksi lingkungan persis |
| `requirements-server.txt` | `fastapi`, `uvicorn`, `onnxruntime`, `numpy`, `pydantic`, `starlette` dengan versi yang sama | VM inference server saja |

`requirements.txt` juga memuat paket yang tidak di-import kode repo ini (mis. `playwright`,
`opencv-python`, `pygame-ce`, `ale-py`) karena berasal dari freeze lingkungan yang sama.

## Inference server

```bash
pip install -r requirements-server.txt   # ringan: tanpa torch / stable-baselines3
python server/inference_server.py
```

Default di port `8000`, memuat `v42_gov_s42` dan `v42_pure_s42` dari `models/v42/deploy`.
Path dihitung dari lokasi file, jadi server boleh dijalankan dari folder mana saja.

| Variabel | Default | Keterangan |
|---|---|---|
| `PORT` | `8000` | Port HTTP. Bridge memanggilnya lewat `AI_SERVER_URL`. |
| `NDN_RL_MODELS_DIR` | `models/v42/deploy` | Folder `<model>.onnx` + `<model>_contract.json`. |
| `NDN_RL_MODELS` | `v42_gov_s42,v42_pure_s42` | Model yang dimuat (dipisah koma). |
| `NDN_RL_DEFAULT` | model pertama | Model untuk request tanpa `model_version`. |
| `NDN_RL_LOG_DIR` | `logs/inference` | Log JSONL per request. |
| `NDN_RL_ALLOW_UNVERIFIED` | `0` | `1` = tetap muat model yang verifikasi ONNX-nya mismatch. |

## Training

Script training memakai path **relatif terhadap folder kerja** (`./traces_folder`,
`./models`, `./logs`), jadi jalankan dari root repo:

```bash
pip install -r requirements.txt   # lingkungan lengkap (torch CPU dari index PyTorch)
python training/ModelV42.py all --variants gov pure --seeds 42 43 44
```

Trace yang dibutuhkan:

- `traces_folder/mahimahi_traces/{train_traces,test_traces}` (V40–V42)
- `traces_folder/split_traces/{train_traces,validation_traces,test_traces}` + `split_manifest.json` (V43, split eksplisit, tanpa validation split internal)
- `traces_folder/scaled_traces/{train_traces,test_traces}` (V42b)

Contoh perintah lain ada di docstring bagian atas tiap file.
