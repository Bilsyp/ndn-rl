"""
Export actor Pensieve-PPO ke ONNX untuk browser + file kontrak + verifikasi onnxruntime.

Input  : "state"      float32 [batch, 6, 8]  (state Pensieve, sudah ternormalisasi; lihat contract)
Output : "action_prob" float32 [batch, 4]    (softmax actor); keputusan = argmax(action_prob)

Pakai:
    python export_onnx.py --seeds 42 43 44            # memakai models/pensieve_s<seed>/best.pth
    python export_onnx.py --model models/x/best.pth --name pensieve_s42
Hasil: models/deploy/<name>.onnx + <name>_contract.json
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn

import config as cfg
import core
import ppo2 as network

DEPLOY_DIR = os.path.join(cfg.MODELS_DIR, "deploy")


def contract(name, source, verification):
    sizes, durations = core.load_video()
    return {
        "model_version": name,
        "family": "pensieve-ppo",
        "levels": cfg.LEVELS,
        "bitrates_kbps": cfg.VIDEO_BIT_RATE,
        "num_actions": cfg.A_DIM,
        "state_shape": cfg.S_DIM,
        "state_rows": ["last_bitrate", "buffer", "throughput", "delay", "next_chunk_sizes", "chunks_remaining"],
        "normalization": {
            "last_bitrate": "bitrate_kbps / max(bitrates_kbps)",
            "buffer": "buffer_s / 10",
            "throughput": "chunk_bytes / download_ms / 1000   (KB per ms)",
            "delay": "download_ms / 1000 / 10",
            "next_chunk_sizes": "bytes / 1e6, mengisi kolom 0..3 baris 4",
            "chunks_remaining": f"min(remaining, {len(durations)}) / {len(durations)}",
        },
        "history": "kolom terakhir = chunk terbaru; riwayat digeser kiri tiap chunk; awal sesi semua 0",
        "first_chunk_level": cfg.DEFAULT_QUALITY,
        "download_time_includes": "RTT permintaan (sim: 80 ms)",
        "buffer_cap_s": cfg.BUFFER_THRESH / cfg.MILLISECONDS_IN_SECOND,
        "total_segments": len(durations),
        "reward": {"rebuf_penalty": cfg.REBUF_PENALTY, "smooth_penalty": cfg.SMOOTH_PENALTY},
        "onnx": {"input": "state", "output": "action_prob", "decision": "argmax(action_prob)"},
        "source_model": source,
        "verification": verification,
    }


def export(model_path, name):
    actor = network.Network(state_dim=cfg.S_DIM, action_dim=cfg.A_DIM, learning_rate=cfg.ACTOR_LR_RATE)
    actor.load_model(model_path)
    net = actor.actor.eval()

    os.makedirs(DEPLOY_DIR, exist_ok=True)
    onnx_path = os.path.join(DEPLOY_DIR, f"{name}.onnx")
    dummy = torch.zeros(1, cfg.S_INFO, cfg.S_LEN, dtype=torch.float32)
    kwargs = dict(input_names=["state"], output_names=["action_prob"],
                  dynamic_axes={"state": {0: "batch"}, "action_prob": {0: "batch"}}, opset_version=17)
    with torch.no_grad():
        try:
            torch.onnx.export(net, (dummy,), onnx_path, dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(net, (dummy,), onnx_path, **kwargs)

    verification = {"status": "skipped (onnxruntime tidak terpasang)"}
    try:
        import onnxruntime as ort
        rng = np.random.RandomState(0)
        x = np.zeros((1000, cfg.S_INFO, cfg.S_LEN), dtype=np.float32)
        x[:, 0, :] = rng.randint(0, 4, size=(1000, cfg.S_LEN)) / 3.0
        x[:, 1, :] = rng.uniform(0, 3, size=(1000, cfg.S_LEN))
        x[:, 2, :] = rng.uniform(0, 1.2, size=(1000, cfg.S_LEN))
        x[:, 3, :] = rng.uniform(0, 1.5, size=(1000, cfg.S_LEN))
        x[:, 4, :cfg.A_DIM] = rng.uniform(0.05, 1.0, size=(1000, cfg.A_DIM))
        x[:, 5, :] = rng.uniform(0, 1, size=(1000, cfg.S_LEN))
        with torch.no_grad():
            ref = net(torch.from_numpy(x)).numpy()
        got = ort.InferenceSession(onnx_path).run(["action_prob"], {"state": x})[0]
        agree = float((ref.argmax(1) == got.argmax(1)).mean())
        diff = float(np.abs(ref - got).max())
        verification = {"n_states": 1000, "action_agreement": agree, "max_prob_abs_diff": diff,
                        "status": "OK" if agree == 1.0 and diff < 1e-4 else "MISMATCH"}
    except ImportError:
        pass
    print(f"{name}: verifikasi {verification['status']}")

    with open(os.path.join(DEPLOY_DIR, f"{name}_contract.json"), "w") as f:
        json.dump(contract(name, os.path.relpath(model_path, cfg.BASE_DIR), verification), f, indent=2)
    return verification["status"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--model", help="path .pth tunggal")
    ap.add_argument("--name", help="model_version untuk --model")
    args = ap.parse_args()
    jobs = [(os.path.join(cfg.MODELS_DIR, f"pensieve_s{s}", "best.pth"), f"pensieve_s{s}") for s in args.seeds]
    if args.model:
        jobs.append((args.model, args.name or os.path.splitext(os.path.basename(args.model))[0]))
    if not jobs:
        ap.error("beri --seeds atau --model")
    for path, name in jobs:
        if os.path.exists(path):
            export(path, name)
        else:
            print(f"lewati {name}: {path} tidak ada")


if __name__ == "__main__":
    main()
