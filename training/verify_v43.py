"""
verify_v43.py — verifikasi aset & environment V43 (Phase 0 + Phase 2). Tanpa trace nyata, tanpa training.

    python training/verify_v43.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from v43 import config as cfg                      # noqa: E402
from v43.environment import AbrEnvV43              # noqa: E402
from v43.governor import governor                  # noqa: E402
from v43.media_assets import MediaAssets           # noqa: E402
from v43.reward import compute_reward, qoe_linear  # noqa: E402

OK = 0


def check(name, cond, detail=""):
    global OK
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")
    if not cond:
        OK = 1


def const_trace(mbps, n=2000):
    return [("const", np.full(n, float(mbps)))]


def main():
    a = MediaAssets()

    # ---- Phase 0: aset ------------------------------------------------------------
    check("47 segmen", a.num_segments == 47)
    check("durasi 235.035 dtk", abs(a.durations.sum() - 235.035) < 1e-3 and abs(a.duration_s - 235.035) < 1e-3,
          f"(json {a.durations.sum():.3f}, mpd {a.duration_s:.3f})")
    check("durasi segmen 4.835-5.035", a.durations.min() == 4.835 and a.durations.max() == 5.035)
    check("ladder nominal terurut naik", bool(np.all(np.diff(a.nominal_mbps) > 0)), str(a.nominal_mbps.round(3)))
    check("mapping action->MPD id = [1,4,3,2]", a.id_by_action == [1, 4, 3, 2], str(a.id_by_action))
    check("rata-rata 720p ~2.21 Mbps", abs(a.avg_video_mbps()[3] - 2.2095) < 1e-3, f"({a.avg_video_mbps().round(3)})")
    check("audio 130155 bps", a.audio_bps == 130155.0)
    check("ukuran naik per level (tiap segmen)", bool(np.all(np.diff(a.sizes_bytes, axis=0) > 0)))
    a_noaudio = MediaAssets(include_audio=False)
    check("flag audio mati -> 0 byte", float(a_noaudio.audio_bytes.sum()) == 0.0)

    # ---- Phase 2: akuntansi download / buffer ------------------------------------------
    rate = 10.0
    env = AbrEnvV43(const_trace(rate), gov_mode="none", reward_mode="r1", episode_mode="full")
    env.reset(options={"trace_idx": 0, "scale_mode": "native"})
    _, _, term, trunc, info = env.step(3)
    expected_dt = a.segment_megabits(3, 0) / (rate * cfg.LINK_EFFICIENCY) + cfg.REQUEST_RTT_S
    check("download time segmen 0 @720p sesuai ukuran nyata", abs(info["download_time"] - expected_dt) < 0.02,
          f"({info['download_time']:.3f} vs {expected_dt:.3f})")
    check("startup: stall tidak dihitung, delay dicatat", info["stalling"] == 0 and info["startup_delay"] > 0)
    check("buffer += durasi nyata segmen 0 (5.0)", abs(info["buffer"] - 5.0) < 1e-6)

    # playback penuh: 47 langkah, terminal (bukan truncated), buffer <= cap
    env.reset(options={"trace_idx": 0, "scale_mode": "native"})
    n, bufs, ends = 0, [], None
    while True:
        _, _, term, trunc, info = env.step(0)
        n += 1
        bufs.append(info["buffer"])
        if term or trunc:
            ends = (term, trunc)
            break
    check("episode penuh = 47 langkah", n == 47, f"({n})")
    check("akhir video = terminated, bukan truncated", ends == (True, False))
    check("buffer tidak melewati cap", max(bufs) <= cfg.BUFFER_CAP + 1e-9, f"(maks {max(bufs):.2f})")

    # stall nyata di link lambat setelah startup (non-startup, buffer kecil)
    slow = AbrEnvV43(const_trace(0.4), gov_mode="none", reward_mode="r1", episode_mode="train")
    slow.reset(options={"trace_idx": 0, "scale_mode": "native", "startup": False, "start_segment": 10})
    slow.buffer = 1.0
    _, r, _, _, info = slow.step(3)
    check("link lambat + 720p -> stall > 0", info["stalling"] > 0, f"(stall {info['stalling']:.1f}s)")

    # ---- reward ---------------------------------------------------------------------------
    ladder = a.nominal_mbps
    rw, _ = compute_reward("r1", ladder=ladder, exec_idx=3, prev_idx=2, new_buffer=20, dt=2.0,
                           seg_duration=5.0, stall_s=0.5, volatility=0.0)
    expect = qoe_linear(ladder[3], ladder[2], 0.5)
    check("R1 == QoE linear", abs(rw - expect) < 1e-9, f"({rw:.4f})")
    r2, p2 = compute_reward("r2", ladder=ladder, exec_idx=3, prev_idx=3, new_buffer=4.0, dt=2.0,
                            seg_duration=5.0, stall_s=0.0, volatility=0.0)
    check("R2 penalti hanya di bawah ambang 10 dtk", abs(p2["buffer_safety"] + 0.5 * 6 / 10) < 1e-9)
    r2b, p2b = compute_reward("r2", ladder=ladder, exec_idx=3, prev_idx=3, new_buffer=12.0, dt=2.0,
                              seg_duration=5.0, stall_s=0.0, volatility=0.0)
    check("R2 tanpa penalti di atas ambang", p2b["buffer_safety"] == 0.0)

    # ---- governor (algoritma beku, ladder baru) -------------------------------------------
    g = governor(ladder, 5.0, 4.0, 3, 1, 5.0, 0.0, 0.0)
    check("governor panic -> 240p", g["panic"] and g["executed_idx"] == 0)
    g = governor(ladder, 5.0, 25.0, 3, 1, 5.0, 0.0, 0.0)
    check("governor clamp naik maks 1 step", g["executed_idx"] == 2 and g["clamped"])

    # ---- fuzz --------------------------------------------------------------------------------
    rng = np.random.default_rng(0)
    traces = [(f"t{i}", np.abs(rng.normal(2.5, 1.5, 300)) + 0.05) for i in range(6)]
    bad = 0
    for mode in cfg.REWARD_MODES:
        for gm in ("full", "none"):
            e = AbrEnvV43(traces, gov_mode=gm, reward_mode=mode)
            for ep in range(60):
                obs, _ = e.reset(seed=ep)
                for _ in range(60):
                    obs, r, term, trunc, info = e.step(int(rng.integers(4)))
                    if not (np.all(np.isfinite(obs)) and np.isfinite(r) and obs.min() >= 0 and obs.max() <= 1
                            and info["buffer"] <= cfg.BUFFER_CAP + 1e-9 and info["download_time"] > 0):
                        bad += 1
                    if term or trunc:
                        break
                else:
                    bad += 1   # episode tidak pernah berakhir
    check("fuzz 360 episode: obs di [0,1], tanpa NaN, selalu terminal", bad == 0, f"(pelanggaran {bad})")
    sys.exit(OK)


if __name__ == "__main__":
    main()
