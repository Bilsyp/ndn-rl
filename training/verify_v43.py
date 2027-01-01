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

    # ---- ablasi governor & kontrafaktual ---------------------------------------------------------
    from v43.evaluate import paired_table, parse_spec
    import pandas as pd
    check("parse_spec ablasi", parse_spec("v43_pure_r1_s42@gov:margin=actual,no-trend")[2]
          == {"margin_load": "actual", "disable": ("trend",)})
    try:
        parse_spec("v43_pure_r1_s42@nogov:no-margin")
        check("ablasi tanpa governor ditolak", False)
    except ValueError:
        check("ablasi tanpa governor ditolak", True)
    est, buf = 2.0, 18.0
    g0 = governor(ladder, 5.0, buf, 3, 2, est, 0.0, 0.0)
    g1 = governor(ladder, 5.0, buf, 3, 2, est, 0.0, 0.0, {"disable": ("margin",)})
    check("default: margin memveto 720p (est 2.0)", g0["is_vetoed"] and g0["violated"]["margin"])
    check("no-margin: gerbang margin dilewati", not g1["violated"]["margin"])
    loads = np.array([0.3, 0.6, 1.2, 1.9])     # beban nyata < nominal
    g2 = governor(ladder, 5.0, buf, 3, 2, est, 0.0, 0.0, {"margin_load": "actual"}, loads)
    check("margin=actual: beban 1.9 <= est*ratio -> margin lolos", not g2["violated"]["margin"])
    # hold-check: tahan 720p dengan buffer 10 dtk & est 2.0 Mbps -> tidak aman, turun ke level 1 (480p tidak lolos)
    gh0 = governor(ladder, 5.0, 10.0, 3, 3, 2.0, 0.0, 0.0)
    gh1 = governor(ladder, 5.0, 10.0, 3, 3, 2.0, 0.0, 0.0, {"hold_check": True})
    check("default: tahan level tidak dicek", gh0["executed_idx"] == 3 and not gh0["hold_checked"])
    check("hold-check: turun multi-step ke level yang lolos", gh1["executed_idx"] == 1 and gh1["hold_checked"],
          f"(exec {gh1['executed_idx']})")
    gh2 = governor(ladder, 5.0, 29.0, 3, 3, 4.0, 0.0, 0.0, {"hold_check": True})
    check("hold-check: buffer & estimasi cukup -> tetap tahan", gh2["executed_idx"] == 3 and not gh2["hold_checked"])
    # cooldown: turun paksa -> N keputusan berikutnya naik diblok, lalu boleh
    st = {"cooldown_left": 0, "held_down": False}
    o = {"hold_check": True, "cooldown": 2}
    f0 = governor(ladder, 5.0, 10.0, 3, 3, 2.0, 0.0, 0.0, o, None, st)
    check("cooldown: turun paksa mengaktifkan cooldown", f0["hold_checked"] and st["cooldown_left"] == 2)
    f1 = governor(ladder, 5.0, 29.0, 3, 1, 5.0, 0.0, 0.0, o, None, st)
    f2 = governor(ladder, 5.0, 29.0, 3, 1, 5.0, 0.0, 0.0, o, None, st)
    f3 = governor(ladder, 5.0, 29.0, 3, 1, 5.0, 0.0, 0.0, o, None, st)
    check("cooldown: naik diblok 2 keputusan", f1["cooldown_blocked"] and f2["cooldown_blocked"]
          and f1["executed_idx"] == 1 and f2["executed_idx"] == 1)
    check("cooldown: setelah N keputusan naik boleh lagi", not f3["cooldown_blocked"] and f3["executed_idx"] == 2)
    st = {"cooldown_left": 0, "held_down": False}
    governor(ladder, 5.0, 10.0, 3, 3, 2.0, 0.0, 0.0, o, None, st)
    g_dn = governor(ladder, 5.0, 29.0, 0, 1, 5.0, 0.0, 0.0, o, None, st)
    check("cooldown: turun tetap boleh", g_dn["executed_idx"] == 0 and not g_dn["cooldown_blocked"])
    # hysteresis: naik diblok sampai buffer > req(u) + G*durasi; kondisi hilang setelah satu kenaikan lolos
    oh = {"hold_check": True, "hyst": 2.0}
    st = {"cooldown_left": 0, "held_down": False}
    governor(ladder, 5.0, 10.0, 3, 3, 2.0, 0.0, 0.0, oh, None, st)
    req2 = 5.1 + ladder[2] * 5.0 / 5.0 * 2.0
    h1 = governor(ladder, 5.0, req2 + 5.0, 3, 1, 5.0, 0.0, 0.0, oh, None, st)      # di dalam celah 10 dtk
    h2 = governor(ladder, 5.0, req2 + 10.5, 3, 1, 5.0, 0.0, 0.0, oh, None, st)     # di atas celah
    h3 = governor(ladder, 5.0, req2 + 5.0, 3, 2, 5.0, 0.0, 0.0, oh, None, st)      # sudah lepas dari held_down
    check("hyst: naik diblok di dalam celah", h1["hyst_blocked"] and h1["executed_idx"] == 1)
    check("hyst: naik boleh di atas celah", h2["executed_idx"] == 2 and not h2["hyst_blocked"])
    check("hyst: kondisi hilang setelah satu kenaikan", not h3["hyst_blocked"])
    try:
        parse_spec("v43_pure_r1_s42@gov:cooldown=3")
        check("cooldown tanpa hold-check ditolak", False)
    except ValueError:
        check("cooldown tanpa hold-check ditolak", True)
    check("parse_spec cooldown/hyst", parse_spec("v43_pure_r1_s42@gov:hold-check,margin=actual,cooldown=3")[2]
          == {"hold_check": True, "margin_load": "actual", "cooldown": 3})
    cfe = AbrEnvV43(const_trace(2.0), gov_mode="none", reward_mode="r1", episode_mode="train",
                    log_counterfactual=True)
    cfe.reset(options={"trace_idx": 0, "scale_mode": "native", "startup": False, "start_segment": 10})
    cfe.buffer = 3.0
    _, _, _, _, inf = cfe.step(3)
    check("kontrafaktual: 720p stall, 240p tidak", inf["stalling"] > 0 and inf["stall_if_240p"] == 0.0,
          f"(stall {inf['stalling']:.2f}, cf {inf['stall_if_240p']:.2f})")
    cfe.reset(options={"trace_idx": 0, "scale_mode": "native", "startup": False, "start_segment": 10})
    cfe.buffer = 3.0
    _, _, _, _, inf0 = cfe.step(0)
    check("kontrafaktual untuk level 0 = stall sebenarnya", abs(inf0["stalling"] - inf0["stall_if_240p"]) < 1e-9)
    ep = pd.DataFrame([{"spec": sp, "scenario": "s", "trace_idx": t, "offset": 0, "qoe": q + (0.5 if sp == "B" else 0)}
                       for sp in ("A", "B") for t, q in enumerate([1.0, 2.0, 3.0, 4.0])])
    pt = paired_table(ep, "A", metrics=["qoe"])
    check("paired_table: selisih berpasangan", abs(pt["mean_diff"].iloc[0] - 0.5) < 1e-9 and pt["n"].iloc[0] == 4)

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

    # --- preset ablasi G0-G7 (governor aturan satu per satu) ---
    from v43.evaluate import ABLATION_PRESETS, parse_spec   # noqa: E402
    from v43.governor import predstall_ceiling              # noqa: E402
    lad = ladder
    sd = 5.0
    loads = lad.copy()
    def gv(opts, buf, tgt, cur, est, vol=0.0, tr=0.0):
        return governor(lad, sd, buf, tgt, cur, est, vol, tr, opts=opts, loads=loads, state={})
    o = {g: parse_spec(f"v43_pure_r1_s42@{g}")[2] for g in ("g2", "g3", "g4", "g5", "g6")}
    check("G0 = tanpa governor; G1 = mode panic", parse_spec("v43_pure_r1_s42@g0")[1] == "none" and parse_spec("v43_pure_r1_s42@g1")[1] == "panic")
    check("G2: tanpa panic (buffer rendah tidak memaksa 240p)", gv(o["g2"], 2.0, 0, 0, 0.1)["panic"] is False)
    r = gv(o["g2"], 30.0, 3, 0, 0.1)
    check("G2: clamp +1 step tetap aktif, gerbang mati", r["executed_idx"] == 1)
    r = gv(o["g3"], 30.0, 3, 0, 0.1)
    check("G3: tanpa clamp (loncat), margin aktual menolak di est rendah", r["executed_idx"] == 0)
    r = gv(o["g3"], 30.0, 3, 0, 50.0)
    check("G3: est tinggi -> boleh loncat 0->3 tanpa clamp", r["executed_idx"] == 3)
    r = gv(o["g6"], 4.0, 3, 0, 1.0)
    check("G6: plafon prediksi stall memotong target", r["executed_idx"] == predstall_ceiling(4.0, 1.0, sd, loads, 1.0) and r["executed_idx"] < 3)
    r = gv(o["g6"], 30.0, 3, 0, 50.0)
    check("G6: tanpa clamp + buffer/est besar -> target lolos", r["executed_idx"] == 3)
    check("G7 = governor penuh asli", parse_spec("v43_pure_r1_s42@g7")[1] == "full" and not (parse_spec("v43_pure_r1_s42@g7")[2] or {}).get("no_clamp"))
    # G4 / G5 / G2a / G2b / skipstartup
    o4 = parse_spec("v43_pure_r1_s42@g4")[2]; o5 = parse_spec("v43_pure_r1_s42@g5")[2]
    o2a = parse_spec("v43_pure_r1_s42@g2a")[2]; o2b = parse_spec("v43_pure_r1_s42@g2b")[2]
    r = gv(o4, 6.0, 3, 0, 0.5)
    check("G4: gerbang buffer menolak naik saat buffer tipis (estimasi rendah, margin mati)", r["executed_idx"] == 0 and r["is_vetoed"])
    r = gv(o4, 40.0, 3, 0, 5.0)
    check("G4: buffer besar -> lolos saat est cukup (margin & trend mati), tanpa clamp", r["executed_idx"] == 3)
    r = gv(o5, 40.0, 3, 0, 0.1, tr=-1.0)
    check("G5: trend negatif memveto naik (margin/buffer mati)", r["executed_idx"] == 0 and r["is_vetoed"])
    r = gv(o5, 2.0, 3, 0, 0.1, tr=0.0)
    check("G5: trend datar -> lolos walau buffer tipis & est rendah", r["executed_idx"] == 3)
    check("G2a: clamp naik aktif, turun bebas", gv(o2a, 30.0, 3, 0, 9.0)["executed_idx"] == 1 and gv(o2a, 30.0, 0, 3, 9.0)["executed_idx"] == 0)
    check("G2b: naik bebas, clamp turun aktif", gv(o2b, 30.0, 3, 0, 9.0)["executed_idx"] == 3 and gv(o2b, 30.0, 0, 3, 9.0)["executed_idx"] == 2)
    o6s = parse_spec("v43_pure_r1_s42@g6:skipstartup")[2]
    check("G6 skipstartup: buffer 0 tidak dipaksa 240p; buffer>0 tetap dibatasi",
          gv(o6s, 0.0, 3, 0, 5.0)["executed_idx"] == 3 and gv(o["g6"], 0.0, 3, 0, 5.0)["executed_idx"] == 0)
    oc = {c: parse_spec(f"v43_pure_r1_s42@{c}")[2] for c in ("c1", "c2", "c3", "c4")}
    check("C1 = G6 + G3: tanpa panic/clamp, margin aktual + predstall",
          gv(oc["c1"], 2.0, 3, 0, 50.0)["executed_idx"] <= predstall_ceiling(2.0, 50.0, sd, loads, 1.0)
          and gv(oc["c1"], 30.0, 3, 0, 0.1)["executed_idx"] == 0 and gv(oc["c1"], 30.0, 3, 0, 50.0)["executed_idx"] == 3)
    check("C2/C3: panic aktif (buffer rendah -> 240p)", gv(oc["c2"], 2.0, 3, 1, 50.0)["panic"] and gv(oc["c3"], 2.0, 3, 1, 50.0)["panic"])
    check("C1: panic mati", gv(oc["c1"], 2.0, 3, 1, 50.0)["panic"] is False)
    r1c, r4c = gv(oc["c1"], 5.5, 2, 0, 6.0), gv(oc["c4"], 5.5, 2, 0, 6.0)
    check("C4 mengisolasi gerbang buffer: C1 mengizinkan naik (margin & predstall lolos), C4 menolak HANYA karena buffer",
          r1c["executed_idx"] == 2 and r4c["executed_idx"] == 0 and r4c["violated"]["buffer"]
          and not r4c["violated"]["margin"] and not r4c["violated"]["trend"],
          f"(c1={r1c['executed_idx']} c4={r4c['executed_idx']} {r4c['violated']})")
    # --- governor final (g6/g3/c1): sumber tunggal + kontrak + vektor uji ---
    from v43.governor import FINAL_GOVERNORS, final_opts             # noqa: E402
    from v43.governor_contract import build_contract, reference_decide  # noqa: E402
    check("preset @g3/@g6/@c1 = FINAL_GOVERNORS (sumber tunggal)",
          all(parse_spec(f"v43_pure_r1_s42@{n}")[2] == dict(FINAL_GOVERNORS[n]["opts"]) for n in FINAL_GOVERNORS))
    ctr = build_contract(n_vectors=150, seed=11)
    mism = [v for v in ctr["vectors"] if reference_decide(v["governor"], v) != v["expected"]["executed_idx"]]
    check("kontrak: implementasi referensi sederhana == governor Python pada semua vektor", not mism, f"({len(mism)} beda dari {len(ctr['vectors'])})")
    per = {g: [v["expected"]["executed_idx"] != v["target_idx"] for v in ctr["vectors"] if v["governor"] == g] for g in FINAL_GOVERNORS}
    check("kontrak: vektor mencakup kasus campur tangan dan tanpa campur tangan",
          all(0 < sum(x) < len(x) for x in per.values()), str({g: f"{sum(x)}/{len(x)}" for g, x in per.items()}))
    check("kontrak: tanpa panic/clamp/gerbang buffer-trend pada ketiganya",
          all(final_opts(n).get("no_panic") and final_opts(n).get("no_clamp") and set(final_opts(n)["disable"]) >= {"buffer", "trend"}
              for n in FINAL_GOVERNORS))
    check("fuzz 360 episode: obs di [0,1], tanpa NaN, selalu terminal", bad == 0, f"(pelanggaran {bad})")
    sys.exit(OK)


if __name__ == "__main__":
    main()
