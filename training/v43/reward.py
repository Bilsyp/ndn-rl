"""
reward.py — kandidat reward V43 + metrik QoE bersama.

  r0  V42 legacy: struktur sama persis dengan V42 (quality log2 x buffer/stability health, buffer target 15 dtk,
      drain, stall -(15+20 s^1.2), smooth, veto). Hanya ladder (nominal MPD) dan durasi segmen yang diganti.
  r1  QoE linear: q - REBUF*stall - SMOOTH*|q - q_prev|, q = bitrate NOMINAL (Mbps), bukan ukuran segmen efektif.
  r2  r1 - lambda * max(0, thr - buffer)/thr  (hinge ternormalisasi, maks = lambda; buffer SETELAH segmen masuk).

`qoe_linear` adalah metrik evaluasi bersama: rumus yang sama persis dengan r1, jadi nilai reward r1 == QoE.
"""
import numpy as np

from . import config as cfg


def qoe_linear(q, q_prev, stall_s, rebuf_penalty=cfg.REBUF_PENALTY, smooth_penalty=cfg.SMOOTH_PENALTY):
    return q - rebuf_penalty * stall_s - smooth_penalty * abs(q - q_prev)


def compute_reward(mode, *, ladder, exec_idx, prev_idx, new_buffer, dt, seg_duration, stall_s,
                   volatility, vetoed=False, violated=None, rebuf_penalty=cfg.REBUF_PENALTY,
                   veto_penalty=False, r2_weight=cfg.R2_BUFFER_WEIGHT,
                   r2_threshold=cfg.R2_BUFFER_THRESHOLD):
    """Kembalikan (reward, breakdown dict). `stall_s` sudah mengecualikan stall saat startup."""
    violated = violated or {}
    r_veto = 0.0
    if (mode == "r0" or veto_penalty) and vetoed:
        r_veto = -sum(cfg.VETO_PENALTY[k] for k in cfg.GATES if violated.get(k))

    if mode == "r0":
        base_quality = np.log2(ladder[exec_idx] / ladder[0])
        buffer_health = np.clip((new_buffer - 5.0) / 10.0, 0.0, 1.0)
        stability_health = max(0.1, 1.0 - volatility)
        r_quality = base_quality * buffer_health * stability_health
        r_buffer = (-1.5 * (15.0 - new_buffer) if new_buffer < 15.0 else 1.0 + (new_buffer - 15.0) / 15.0)
        drain = dt - seg_duration
        r_drain = -0.5 * drain if (drain > 0 and new_buffer < 25.0) else 0.0
        r_stall = -(15.0 + 20.0 * stall_s ** 1.2) if stall_s > 0 else 0.0
        r_smooth = -1.5 * abs(exec_idx - prev_idx)
        parts = {"quality": r_quality, "buffer": r_buffer, "drain": r_drain,
                 "stall": r_stall, "smooth": r_smooth, "veto": r_veto}
        return float(sum(parts.values())), parts

    if mode in ("r1", "r2"):
        q, q_prev = ladder[exec_idx], ladder[prev_idx]
        parts = {"quality": q, "stall": -rebuf_penalty * stall_s,
                 "smooth": -cfg.SMOOTH_PENALTY * abs(q - q_prev), "veto": r_veto, "buffer_safety": 0.0}
        if mode == "r2":
            parts["buffer_safety"] = -r2_weight * max(0.0, r2_threshold - new_buffer) / r2_threshold
        return float(sum(parts.values())), parts

    raise ValueError(f"mode reward harus salah satu {cfg.REWARD_MODES}")
