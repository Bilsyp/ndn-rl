"""
Evaluasi (adaptasi test.py Pensieve-PPO).

Beda dari aslinya:
  * Aksi = argmax (deterministik). Aslinya memakai Gumbel sampling saat test, yang membuat skor
    bising dan berbeda dari deploy ONNX (argmax).
  * Dijalankan di lima skenario ndn-rl (rata-rata trace 2.5/3.5/4.5 Mbps + stress 1.5/0.8).
  * Bisa membandingkan dengan baseline rate-based dan buffer-based di simulator yang sama.

Pakai:
    python test.py models/pensieve_s42/best.pth
    python test.py models/pensieve_s42/best.pth --baselines
    python test.py --baselines-only
"""
import argparse
import json
import os

import numpy as np

import config as cfg
import core
from env import build_state, reward_fn


# ------------------------------------------------------------------ policy
def rate_based_policy(state, last_bit_rate):
    """Bitrate tertinggi <= 0.9 x harmonic mean throughput 5 chunk terakhir (0 jika belum ada)."""
    tp = state[2, -5:]                    # KB/ms == MB/s
    tp = tp[tp > 0]
    if len(tp) == 0:
        return 0
    est_mbps = len(tp) / np.sum(1.0 / tp) * 8.0 * cfg.RATE_BASED_FACTOR
    idx = 0
    for i, kbps in enumerate(cfg.VIDEO_BIT_RATE):
        if kbps / cfg.M_IN_K <= est_mbps:
            idx = i
    return idx


def buffer_based_policy(state, last_bit_rate):
    b = state[1, -1] * cfg.BUFFER_NORM_FACTOR
    if b <= cfg.BBA_RESERVOIR:
        return 0
    if b >= cfg.BBA_RESERVOIR + cfg.BBA_CUSHION:
        return cfg.A_DIM - 1
    return int(np.floor((b - cfg.BBA_RESERVOIR) / cfg.BBA_CUSHION * (cfg.A_DIM - 1)))


BASELINES = {"rate": rate_based_policy, "buffer": buffer_based_policy}


def model_policy(nn_model):
    import ppo2 as network
    actor = network.Network(state_dim=cfg.S_DIM, action_dim=cfg.A_DIM, learning_rate=cfg.ACTOR_LR_RATE)
    actor.load_model(nn_model)

    def policy(state, last_bit_rate):
        prob = actor.predict(np.reshape(state, (1, cfg.S_INFO, cfg.S_LEN)))
        return int(np.argmax(prob))
    return policy


# ------------------------------------------------------------------ simulasi
def run_policy(policy, traces, target_mean):
    """Satu video per trace (deterministik). Return list dict metrik per video."""
    net = core.Environment(traces, fixed=True, target_mean=target_mean)
    results = []
    for _ in range(len(traces)):
        name = net.trace_name
        state = np.zeros((cfg.S_INFO, cfg.S_LEN))
        bit_rate = last_bit_rate = cfg.DEFAULT_QUALITY
        rewards, rebufs, bitrates = [], [], []
        while True:
            (delay, _sleep, buffer_s, rebuf, size, next_sizes, end, remain) = net.get_video_chunk(bit_rate)
            rewards.append(reward_fn(bit_rate, last_bit_rate, rebuf))
            rebufs.append(rebuf)
            bitrates.append(cfg.VIDEO_BIT_RATE[bit_rate] / cfg.M_IN_K)
            state = build_state(state, bit_rate, buffer_s, size, delay, next_sizes, remain,
                                net.total_chunks)
            last_bit_rate = bit_rate
            if end:
                break
            bit_rate = policy(state, last_bit_rate)
        # Chunk pertama = startup (buffer kosong, level tetap): dipisah dari QoE dan stall,
        # sama seperti Pensieve asli (reward[1:]) dan ndn-rl (startup_delay).
        startup, rebufs = rebufs[0], rebufs[1:]
        results.append({"trace": name, "qoe": float(np.mean(rewards[1:])),
                        "avg_bitrate_mbps": float(np.mean(bitrates)),
                        "startup_s": float(startup),
                        "rebuffer_s": float(np.sum(rebufs)),
                        "stall_events": int(np.sum(np.array(rebufs) > 0)),
                        "switches": int(np.sum(np.diff(bitrates) != 0))})
    return results


def summarize(results):
    keys = ["qoe", "avg_bitrate_mbps", "startup_s", "rebuffer_s", "stall_events", "switches"]
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


def evaluate(policies, traces=None, scenarios=None):
    """policies: {nama: fn}. Return {skenario: {nama: ringkasan}}."""
    traces = traces if traces is not None else core.load_trace(cfg.TEST_TRACES)
    scenarios = scenarios or cfg.EVAL_SCENARIOS
    out = {}
    for label, mean in scenarios:
        out[label] = {name: summarize(run_policy(fn, traces, mean)) for name, fn in policies.items()}
    return out


def evaluate_model(nn_model, traces=None, scenarios=None):
    """Rata-rata QoE model (argmax) di semua skenario. Dipanggil train.py dengan trace validasi."""
    res = evaluate({"model": model_policy(nn_model)}, traces, scenarios)
    return float(np.mean([v["model"]["qoe"] for v in res.values()])), res


def print_table(res):
    for label, by_policy in res.items():
        print(f"\n[{label} Mbps]  {'policy':10s} {'QoE':>8s} {'bitrate':>8s} {'rebuf_s':>8s} {'stall#':>7s} {'switch':>7s}")
        for name, m in by_policy.items():
            print(f"{'':16s}{name:10s} {m['qoe']:8.3f} {m['avg_bitrate_mbps']:8.3f} "
                  f"{m['rebuffer_s']:8.2f} {m['stall_events']:7.1f} {m['switches']:7.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", nargs="?", help="path .pth")
    p.add_argument("--baselines", action="store_true", help="tambah rate-based dan buffer-based")
    p.add_argument("--baselines-only", action="store_true")
    p.add_argument("--traces", default=cfg.TEST_TRACES)
    p.add_argument("--json", help="simpan hasil ke file json")
    args = p.parse_args()

    policies = {}
    if args.model and not args.baselines_only:
        policies["pensieve"] = model_policy(args.model)
    if args.baselines or args.baselines_only:
        policies.update({k: fn for k, fn in BASELINES.items()})
    if not policies:
        p.error("beri path model atau --baselines-only")

    res = evaluate(policies, core.load_trace(args.traces))
    print_table(res)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
