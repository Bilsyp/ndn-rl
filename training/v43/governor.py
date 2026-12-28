"""
governor.py — governor V41c/V42. Algoritma & threshold TIDAK diubah.

Perbedaan satu-satunya dari V42: referensi bitrate (ladder) dan durasi segmen dioper sebagai argumen
(ladder = bitrate nominal MPD, durasi = durasi segmen yang akan diunduh) alih-alih konstanta
BITRATES/SEGMENT_DURATION. Efeknya: gerbang margin/buffer ~15% lebih permisif di 720p (2.90 vs 3.40 Mbps),
jadi hasil gate V43 tidak langsung sebanding dengan V42 meskipun logikanya sama.
"""
from . import config as cfg


def buffer_requirement(ladder, target_idx, est_mbps, volatility, seg_duration):
    est_pessimistic = max(est_mbps * (1.0 - min(volatility, cfg.GOV_VOL_CAP)), cfg.GOV_EST_FLOOR)
    dl_pessimistic = ladder[target_idx] * seg_duration / est_pessimistic
    return cfg.PANIC_THRESHOLD + dl_pessimistic * cfg.GOV_SAFETY_FACTOR


def margin_ratio(buffer_s):
    t = (buffer_s - cfg.GOV_MARGIN_BUF_LO) / (cfg.GOV_MARGIN_BUF_HI - cfg.GOV_MARGIN_BUF_LO)
    t = min(max(t, 0.0), 1.0)
    return cfg.GOV_MARGIN_RATIO_MIN + t * (cfg.GOV_MARGIN_RATIO_MAX - cfg.GOV_MARGIN_RATIO_MIN)


def passthrough(target_idx):
    return {"executed_idx": target_idx, "is_vetoed": False, "clamped": False, "down_clamped": False,
            "violated": {g: False for g in cfg.GATES}, "panic": False, "buffer_req": -1.0}


def governor(ladder, seg_duration, buffer_s, target_idx, current_idx, est_mbps, volatility, trend):
    out = passthrough(target_idx)

    if buffer_s <= cfg.PANIC_THRESHOLD:
        out.update(executed_idx=0, is_vetoed=target_idx > 0, panic=True)
        return out

    if target_idx < current_idx:
        if buffer_s < cfg.GOV_DOWN_FREE_BUFFER:
            return out
        lowest = current_idx - cfg.GOV_MAX_DOWN_STEP
        if target_idx < lowest:
            out.update(executed_idx=lowest, down_clamped=True)
        return out

    if target_idx == current_idx:
        return out

    proposed = min(target_idx, current_idx + cfg.GOV_MAX_UP_STEP)
    out["clamped"] = proposed != target_idx

    buffer_req = buffer_requirement(ladder, proposed, est_mbps, volatility, seg_duration)
    out["buffer_req"] = buffer_req

    margin_ok = ladder[proposed] <= est_mbps * margin_ratio(buffer_s)
    buffer_ok = buffer_s > buffer_req
    trend_ok = (trend / max(est_mbps, cfg.GOV_EST_FLOOR)) >= cfg.GOV_TREND_REL_MIN

    if margin_ok and buffer_ok and trend_ok:
        out["executed_idx"] = proposed
        return out

    out.update(executed_idx=current_idx, is_vetoed=True,
               violated={"margin": not margin_ok, "buffer": not buffer_ok, "trend": not trend_ok})
    return out


def apply_gov_mode(mode, ladder, seg_duration, buffer_s, target_idx, current_idx, est_mbps, volatility, trend):
    """full = governor V41c | panic = hanya rem darurat | none = usulan dieksekusi apa adanya."""
    if mode == "full":
        return governor(ladder, seg_duration, buffer_s, target_idx, current_idx, est_mbps, volatility, trend)
    out = passthrough(target_idx)
    if mode == "panic" and buffer_s <= cfg.PANIC_THRESHOLD:
        out.update(executed_idx=0, panic=True)
    return out
