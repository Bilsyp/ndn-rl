"""
governor.py — governor V41c/V42. Algoritma & threshold TIDAK diubah.

Perbedaan satu-satunya dari V42: referensi bitrate (ladder) dan durasi segmen dioper sebagai argumen
(ladder = bitrate nominal MPD, durasi = durasi segmen yang akan diunduh) alih-alih konstanta
BITRATES/SEGMENT_DURATION. Efeknya: gerbang margin/buffer ~15% lebih permisif di 720p (2.90 vs 3.40 Mbps),
jadi hasil gate V43 tidak langsung sebanding dengan V42 meskipun logikanya sama.
"""
from . import config as cfg


def buffer_requirement(ladder, target_idx, est_mbps, volatility, seg_duration, load_mbps=None):
    est_pessimistic = max(est_mbps * (1.0 - min(volatility, cfg.GOV_VOL_CAP)), cfg.GOV_EST_FLOOR)
    load = ladder[target_idx] if load_mbps is None else load_mbps
    dl_pessimistic = load * seg_duration / est_pessimistic
    return cfg.PANIC_THRESHOLD + dl_pessimistic * cfg.GOV_SAFETY_FACTOR


def margin_ratio(buffer_s):
    t = (buffer_s - cfg.GOV_MARGIN_BUF_LO) / (cfg.GOV_MARGIN_BUF_HI - cfg.GOV_MARGIN_BUF_LO)
    t = min(max(t, 0.0), 1.0)
    return cfg.GOV_MARGIN_RATIO_MIN + t * (cfg.GOV_MARGIN_RATIO_MAX - cfg.GOV_MARGIN_RATIO_MIN)


def passthrough(target_idx):
    return {"executed_idx": target_idx, "is_vetoed": False, "clamped": False, "down_clamped": False,
            "violated": {g: False for g in cfg.GATES}, "panic": False, "buffer_req": -1.0,
            "hold_checked": False}


GOV_OPTION_KEYS = {"disable", "margin_load", "buffer_load", "hold_check"}


def governor(ladder, seg_duration, buffer_s, target_idx, current_idx, est_mbps, volatility, trend,
             opts=None, loads=None):
    """
    opts (HANYA untuk ablasi evaluasi; default None = governor V42 persis):
      disable     : subset {"margin","buffer","trend"} -> gerbang itu selalu lolos
      margin_load : "nominal" (default, ladder MPD) | "actual" (beban segmen berikutnya = byte video+audio / durasi)
      buffer_load : idem, untuk estimasi waktu unduh di gerbang buffer
      hold_check  : True -> aksi "tahan level" (target == current) juga dicek dengan syarat buffer yang SAMA seperti
                    gerbang buffer untuk naik (buffer > buffer_requirement(level)); kalau gagal, turun ke level tertinggi
                    yang lolos (boleh >1 step, tanpa batas turun). EKSPERIMEN, default mati.
    loads: beban aktual (Mbps) tiap level untuk segmen berikutnya; wajib kalau ada *_load == "actual".
    """
    opts = opts or {}
    disable = set(opts.get("disable", ()))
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
        if opts.get("hold_check") and current_idx > 0:
            use_actual = opts.get("buffer_load", "nominal") == "actual"

            def req(level):
                return buffer_requirement(ladder, level, est_mbps, volatility, seg_duration,
                                          loads[level] if use_actual else None)
            out["buffer_req"] = req(current_idx)
            if buffer_s <= out["buffer_req"]:
                level = current_idx - 1
                while level > 0 and buffer_s <= req(level):
                    level -= 1
                out.update(executed_idx=level, hold_checked=True)
        return out

    proposed = min(target_idx, current_idx + cfg.GOV_MAX_UP_STEP)
    out["clamped"] = proposed != target_idx

    buffer_load = loads[proposed] if opts.get("buffer_load", "nominal") == "actual" else None
    buffer_req = buffer_requirement(ladder, proposed, est_mbps, volatility, seg_duration, buffer_load)
    out["buffer_req"] = buffer_req

    margin_ref = loads[proposed] if opts.get("margin_load", "nominal") == "actual" else ladder[proposed]
    margin_ok = margin_ref <= est_mbps * margin_ratio(buffer_s) or "margin" in disable
    buffer_ok = buffer_s > buffer_req or "buffer" in disable
    trend_ok = (trend / max(est_mbps, cfg.GOV_EST_FLOOR)) >= cfg.GOV_TREND_REL_MIN or "trend" in disable

    if margin_ok and buffer_ok and trend_ok:
        out["executed_idx"] = proposed
        return out

    out.update(executed_idx=current_idx, is_vetoed=True,
               violated={"margin": not margin_ok, "buffer": not buffer_ok, "trend": not trend_ok})
    return out


def apply_gov_mode(mode, ladder, seg_duration, buffer_s, target_idx, current_idx, est_mbps, volatility, trend,
                   opts=None, loads=None):
    """full = governor V41c | panic = hanya rem darurat | none = usulan dieksekusi apa adanya."""
    if mode == "full":
        return governor(ladder, seg_duration, buffer_s, target_idx, current_idx, est_mbps, volatility, trend,
                        opts, loads)
    out = passthrough(target_idx)
    if mode == "panic" and buffer_s <= cfg.PANIC_THRESHOLD:
        out.update(executed_idx=0, panic=True)
    return out
