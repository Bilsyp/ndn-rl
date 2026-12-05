"""
NDN-RL Inference Server — multi-model (V42) + kontrak
=====================================================
Pengganti server single-model lama. Yang berubah:

  S1  Error tidak lagi dibalas `bitrate_index: 0`. Error = HTTP 4xx/5xx tanpa aksi,
      supaya bridge tidak meng-cache keputusan palsu.
  S2  Registry multi-model: semua `<model>_contract.json` + `<model>.onnx` di MODELS_DIR
      dimuat, request memilih lewat `model_version`.
  S3  Endpoint `def` biasa (bukan async) -> FastAPI menjalankannya di threadpool,
      event loop tidak ke-block oleh session.run.
  S4  Validasi obs: panjang == obs_dim kontrak, tidak NaN/inf, di luar [0,1] di-clip + ditandai.
  S5  Balasan berisi probs, confidence, margin top1-top2, inference_ms.

Plus:
  - /predict_all : satu obs dijalankan ke semua model (shadow / agreement gov vs pure).
  - /models, /models/{mv}/contract : JS (abr-ndnv6) bisa cek kontrak sebelum mulai.
  - Log JSONL per keputusan di LOG_DIR (satu baris = satu inferensi).

Konfigurasi lewat environment variable:
  NDN_RL_MODELS_DIR    default <ndn-rl>/models/v42/deploy
  NDN_RL_MODELS        daftar model yang boleh dimuat, pisah koma
                       default "v42_gov_s42,v42_pure_s42"  ("*" = semua di folder)
  NDN_RL_DEFAULT       model kalau request tidak menyebut model_version
                       default v39-legacy kalau file lama ada (abr-ndnv4 belum kirim
                       model_version & obs ke-6-nya masih CWND), selain itu model pertama
  NDN_RL_LEGACY_ONNX   path model lama (V39, salah nama v15). Kosongkan untuk mematikan.
  NDN_RL_LOG_DIR       default <ndn-rl>/logs/inference
  NDN_RL_ALLOW_UNVERIFIED=1  tetap muat model yang verifikasi ONNX-nya MISMATCH

Jalan:
  python server/inference_server.py        # dari root repo
"""

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# =============================================================================
# PATH & KONFIG
# =============================================================================
# server/inference_server.py -> root repo = satu level di atas folder server/
ROOT_DIR = Path(__file__).resolve().parents[1]

MODELS_DIR = Path(os.getenv("NDN_RL_MODELS_DIR", ROOT_DIR / "models" / "v42" / "deploy"))
MODEL_ALLOWLIST = [m.strip() for m in os.getenv("NDN_RL_MODELS", "v42_gov_s42,v42_pure_s42").split(",") if m.strip()]
LEGACY_ONNX = os.getenv(
    "NDN_RL_LEGACY_ONNX",
    str(ROOT_DIR / "models" / "model-onnx" / "hybrid_14bitrate_ndn_model_v15.onnx"),
)
LOG_DIR = Path(os.getenv("NDN_RL_LOG_DIR", ROOT_DIR / "logs" / "inference"))
ALLOW_UNVERIFIED = os.getenv("NDN_RL_ALLOW_UNVERIFIED", "0") == "1"
LEGACY_NAME = "v39-legacy"

# Kontrak minimal untuk model lama (V39) yang tidak punya contract.json
LEGACY_CONTRACT = {
    "model_version": LEGACY_NAME,
    "family": "v39",
    "variant": "gov",
    "deploy_governor": "none",   # abr-ndnv4 memang tidak menjalankan governor
    "bitrates_mbps": [0.55, 0.95, 1.67, 3.40],
    "num_actions": 4,
    "obs_order": ["bufferNorm", "tpNorm", "lastBrNorm", "safetyNorm", "volatility", "cwndNorm"],
    "obs_dim": 6,
    "obs_normalization": "none",
    "onnx": {"input": "observation", "output": "action_logits", "decision": "argmax(action_logits)"},
    "note": "File hybrid_14bitrate_ndn_model_v15.onnx = ModelV39 (salah nama). Obs ke-6 = CWND/100.",
}


# =============================================================================
# REGISTRY
# =============================================================================
class LoadedModel:
    def __init__(self, name: str, onnx_path: Path, contract: dict):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1   # model kecil; 1 thread per run lebih stabil latensinya
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self.name = name
        self.path = onnx_path
        self.contract = contract
        self.obs_dim = int(contract["obs_dim"])
        self.num_actions = int(contract["num_actions"])
        self.input_name = contract.get("onnx", {}).get("input") or self.session.get_inputs()[0].name
        self.output_name = contract.get("onnx", {}).get("output") or self.session.get_outputs()[0].name

        shape = self.session.get_inputs()[0].shape
        if isinstance(shape[-1], int) and shape[-1] != self.obs_dim:
            raise ValueError(f"{name}: input ONNX {shape} != obs_dim kontrak {self.obs_dim}")
        # warmup + cek jumlah aksi
        out = self.run(np.zeros((1, self.obs_dim), dtype=np.float32))
        if out.shape[-1] != self.num_actions:
            raise ValueError(f"{name}: output ONNX {out.shape} != num_actions {self.num_actions}")

    def run(self, obs: np.ndarray) -> np.ndarray:
        return self.session.run([self.output_name], {self.input_name: obs})[0]

    def summary(self) -> dict:
        c = self.contract
        return {
            "model_version": self.name,
            "family": c.get("family"),
            "variant": c.get("variant"),
            "seed": c.get("seed"),
            "deploy_governor": c.get("deploy_governor"),
            "obs_order": c.get("obs_order"),
            "verification": (c.get("verification") or {}).get("status", "n/a"),
        }


def load_registry() -> dict:
    models = {}

    if MODELS_DIR.is_dir():
        for cpath in sorted(MODELS_DIR.glob("*_contract.json")):
            name = cpath.name[: -len("_contract.json")]
            if "*" not in MODEL_ALLOWLIST and name not in MODEL_ALLOWLIST:
                continue
            try:
                contract = json.loads(cpath.read_text())
                ver = (contract.get("verification") or {}).get("status", "n/a")
                if ver == "MISMATCH" and not ALLOW_UNVERIFIED:
                    print(f"⛔ {name}: verifikasi ONNX MISMATCH, tidak dimuat (NDN_RL_ALLOW_UNVERIFIED=1 untuk paksa)")
                    continue
                onnx_file = MODELS_DIR / contract.get("onnx", {}).get("file", f"{name}.onnx")
                models[name] = LoadedModel(name, onnx_file, contract)
                print(f"✅ {name:16s} governor={contract.get('deploy_governor')} verifikasi={ver}")
            except Exception as e:
                print(f"❌ Gagal memuat {name}: {e}")
    else:
        print(f"⚠️  Folder model tidak ada: {MODELS_DIR}")

    missing = [m for m in MODEL_ALLOWLIST if m != "*" and m not in models]
    if missing:
        print(f"⚠️  Model di allowlist tapi tidak ditemukan: {missing}")

    # if LEGACY_ONNX and Path(LEGACY_ONNX).is_file():
    #     try:
    #         models[LEGACY_NAME] = LoadedModel(LEGACY_NAME, Path(LEGACY_ONNX), LEGACY_CONTRACT)
    #         print(f"✅ {LEGACY_NAME:16s} (abr-ndnv4, obs ke-6 = CWND)")
    #     except Exception as e:
    #         print(f"❌ Gagal memuat model legacy: {e}")

    return models


MODELS = load_registry()
DEFAULT_MODEL = os.getenv("NDN_RL_DEFAULT") or (
    LEGACY_NAME if LEGACY_NAME in MODELS else next(iter(MODELS), None)
)
print(f"🎯 Default model: {DEFAULT_MODEL} | total {len(MODELS)} model")


# =============================================================================
# LOG JSONL
# =============================================================================
class DecisionLog:
    def __init__(self, folder: Path):
        self.folder = folder
        self.lock = threading.Lock()
        folder.mkdir(parents=True, exist_ok=True)

    def write(self, rec: dict):
        day = datetime.now(timezone.utc).strftime("%Y%m%d")
        line = json.dumps(rec, separators=(",", ":"))
        with self.lock, open(self.folder / f"inference_{day}.jsonl", "a") as f:
            f.write(line + "\n")


LOG = DecisionLog(LOG_DIR)


# =============================================================================
# INFERENSI
# =============================================================================
def softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def prepare_obs(raw: List[Optional[float]], model: LoadedModel):
    arr = np.asarray([np.nan if v is None else v for v in raw], dtype=np.float64)
    if arr.ndim != 1 or arr.size != model.obs_dim:
        raise HTTPException(422, f"obs harus {model.obs_dim} angka "
                                 f"({', '.join(model.contract['obs_order'])}), dapat {arr.size}")
    if not np.all(np.isfinite(arr)):
        bad = [model.contract["obs_order"][i] for i in np.where(~np.isfinite(arr))[0]]
        raise HTTPException(422, f"obs mengandung NaN/null/inf di: {bad}")
    clipped = bool(np.any((arr < 0.0) | (arr > 1.0)))
    arr = np.clip(arr, 0.0, 1.0)   # env training juga meng-clip ke [0,1]
    return arr.astype(np.float32).reshape(1, -1), clipped


def infer(model: LoadedModel, obs: np.ndarray) -> dict:
    t0 = time.perf_counter()
    logits = model.run(obs)[0]
    inference_ms = (time.perf_counter() - t0) * 1000.0
    probs = softmax(logits.astype(np.float64))
    order = np.argsort(probs)[::-1]
    return {
        "bitrate_index": int(order[0]),
        "probs": [round(float(p), 6) for p in probs],
        "confidence": round(float(probs[order[0]]), 6),
        "margin": round(float(probs[order[0]] - probs[order[1]]), 6),
        "inference_ms": round(inference_ms, 4),
    }


def get_model(name: Optional[str]) -> LoadedModel:
    name = name or DEFAULT_MODEL
    if name is None or name not in MODELS:
        raise HTTPException(404, f"Model '{name}' tidak dimuat. Tersedia: {list(MODELS)}")
    return MODELS[name]


# =============================================================================
# API
# =============================================================================
app = FastAPI(title="NDN-RL Inference Server (multi-model)")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class PredictionRequest(BaseModel):
    observations: List[Optional[float]]   # null = NaN dari JS (JSON.stringify(NaN) -> null)
    model_version: Optional[str] = None
    request_id: Optional[str] = None
    run_id: Optional[str] = None
    source: Optional[str] = Field(None, description="ai | shadow | ... (dari bridge, hanya untuk log)")


class PredictAllRequest(BaseModel):
    observations: List[Optional[float]]
    models: Optional[List[str]] = None   # default: semua model ber-obs_order sama dengan model pertama
    request_id: Optional[str] = None
    run_id: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "OK" if MODELS else "NO_MODEL", "default_model": DEFAULT_MODEL,
            "models": list(MODELS)}


@app.get("/models")
def list_models():
    return {"default_model": DEFAULT_MODEL, "models": [m.summary() for m in MODELS.values()]}


@app.get("/models/{model_version}/contract")
def model_contract(model_version: str):
    return get_model(model_version).contract


@app.post("/predict")
def predict(req: PredictionRequest):
    """Sengaja `def` (bukan async): FastAPI menjalankannya di threadpool."""
    model = get_model(req.model_version)
    obs, clipped = prepare_obs(req.observations, model)
    try:
        out = infer(model, obs)
    except Exception as e:
        # S1: tidak ada bitrate_index di jalur error -> bridge tidak boleh publish memo
        raise HTTPException(500, f"Inferensi gagal: {e}")

    resp = {"status": "SUCCESS", "model_version": model.name,
            "deploy_governor": model.contract.get("deploy_governor"),
            "obs_clipped": clipped, **out}
    LOG.write({"ts": time.time(), "endpoint": "predict", "request_id": req.request_id,
               "run_id": req.run_id, "source": req.source,
               "obs": [float(x) for x in obs[0]], **resp})
    return resp


@app.post("/predict_all")
def predict_all(req: PredictAllRequest):
    """Satu obs ke beberapa model sekaligus (shadow / agreement gov vs pure)."""
    names = req.models or [n for n in MODELS if n != LEGACY_NAME]
    chosen = [get_model(n) for n in names]
    orders = {tuple(m.contract["obs_order"]) for m in chosen}
    if len(orders) > 1:
        raise HTTPException(422, "Model yang dipilih punya obs_order berbeda, tidak bisa satu obs")
    obs, clipped = prepare_obs(req.observations, chosen[0])

    results = {}
    for m in chosen:
        try:
            results[m.name] = infer(m, obs)
        except Exception as e:
            results[m.name] = {"error": str(e)}
    actions = {r["bitrate_index"] for r in results.values() if "bitrate_index" in r}
    resp = {"status": "SUCCESS", "obs_clipped": clipped, "agree": len(actions) == 1,
            "results": results}
    LOG.write({"ts": time.time(), "endpoint": "predict_all", "request_id": req.request_id,
               "run_id": req.run_id, "obs": [float(x) for x in obs[0]], **resp})
    return resp


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
