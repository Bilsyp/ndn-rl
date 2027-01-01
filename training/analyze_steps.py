"""
analyze_steps.py — ringkas log per-step evaluasi V43 untuk menguji diagnosis governor.

    python training/ModelV43.py eval --specs v43_pure_r1_s42@nogov v43_pure_r1_s42@gov v43_gov_r1_s42@gov --dump-steps
    python training/analyze_steps.py logs/rl_logs_v43/results/eval_v43_steps.csv

Keluaran per (spec, scenario):
  * distribusi usulan policy (target) vs aksi tereksekusi (exec) -> apakah policy hampir selalu usul 720p?
  * override_rate, veto/clamp/panic, panic di 3 langkah pertama (artefak startup)
  * bitrate tereksekusi rata-rata 3 segmen pertama vs sisanya (biaya ramp-up)
  * tabel kerugian bitrate (exec - target) dan stall per penyebab override: panic (startup/tengah video), veto, clamp_up, clamp_down
  * stall di langkah ber-stall dibandingkan kontrafaktual "seandainya 240p" (berapa yang bisa dihindari level bitrate)
  * (lintasan tanpa governor) aturan satu per satu: fires, recall/precision terhadap stall yang bisa dihindari, cost, net_proxy
  * siklus turun paksa -> naik lagi (bounce), dan penyebab override cooldown/hysteresis/hold_check
  * hold: stall yang bisa dihindari vs peringatan estimasi (warned/drop_big/drop_mild) dan recall/false alarm aturan hold-check
  * veto dipecah per gerbang (margin/buffer/trend) dan stall di langkah pass-through (hold/naik/turun)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v43.media_assets import MediaAssets  # noqa: E402

def n_episodes(g):
    cols = ["trace_idx", "offset"] if "offset" in g.columns else ["trace_idx"]
    return len(g[cols].drop_duplicates())


CAUSES = ["panic_startup", "panic_midstream", "hold_check", "cooldown", "hysteresis", "predstall", "veto", "clamp_up", "clamp_down"]


def classify(df):
    """Satu penyebab per langkah yang di-override (target != exec). Prioritas: panic > veto > clamp_up > clamp_down.
    veto  = usulan naik ditolak gerbang (aksi tetap di level lama)
    clamp_up   = usulan naik dipotong ke +1 step (gerbang lolos)
    clamp_down = usulan turun >1 level dipotong ke -1 step (aksi tereksekusi LEBIH TINGGI dari usulan)
    """
    cause = np.full(len(df), "", dtype=object)
    over = (df["target_idx"] != df["exec_idx"]).to_numpy()
    panic, veto = df["panic"].to_numpy(bool), df["is_vetoed"].to_numpy(bool)
    cu, cd = df["clamped"].to_numpy(bool), df["down_clamped"].to_numpy(bool)
    early = (df["step"] < 3).to_numpy()
    def flag(col):
        return df[col].to_numpy(bool) if col in df.columns else np.zeros(len(df), dtype=bool)
    cause[over & cd] = "clamp_down"
    cause[over & cu] = "clamp_up"
    cause[over & veto] = "veto"
    cause[over & flag("hold_checked")] = "hold_check"
    cause[over & flag("predstall_capped")] = "predstall"
    cause[over & flag("hyst_blocked")] = "hysteresis"
    cause[over & flag("cooldown_blocked")] = "cooldown"
    cause[over & panic & early] = "panic_startup"
    cause[over & panic & ~early] = "panic_midstream"
    return cause


def veto_by_gate_table(df, ladder):
    """Veto (bukan panic) dipecah menurut gerbang yang dilanggar. `sole_*` = hanya gerbang itu yang melanggar
    (kandidat utama kalau gerbang itu dilonggarkan); `any_*` = gerbang itu ikut melanggar."""
    v = df[df["is_vetoed"].astype(bool) & ~df["panic"].astype(bool)].copy()
    v["dq"] = ladder[v["exec_idx"].to_numpy()] - ladder[v["target_idx"].to_numpy()]
    flags = {"margin": v["veto_margin"].astype(bool), "buffer": v["veto_buffer"].astype(bool),
             "trend": v["veto_trend"].astype(bool)}
    v["combo"] = ["+".join(k for k in flags if flags[k].iloc[i]) or "none" for i in range(len(v))]
    rows = []
    for (spec, sc), g in df.groupby(["spec", "scenario"], sort=False):
        n_ep, n_steps = n_episodes(g), len(g)
        x = v[(v["spec"] == spec) & (v["scenario"] == sc)]
        r = {"spec": spec, "scenario": sc, "veto_steps/ep": len(x) / n_ep}
        for combo in ["margin", "buffer", "trend", "margin+buffer", "margin+trend", "buffer+trend",
                      "margin+buffer+trend"]:
            r[combo] = (x["combo"] == combo).sum() / n_ep
        for gate in flags:
            r[f"any_{gate}%"] = 100.0 * x["combo"].str.contains(gate).mean() if len(x) else 0.0
        r["dq_per_segment"] = x["dq"].sum() / n_steps
        rows.append(r)
    return pd.DataFrame(rows)


def passthrough_stall_table(df):
    """Stall pada langkah yang TIDAK di-override (target == exec, bukan panic), menurut jenis keputusan
    terhadap level sebelumnya: hold (sama), naik, turun. Plus konteks di langkah ber-stall."""
    d = df.copy()
    d["pass"] = (d["target_idx"] == d["exec_idx"]) & ~d["panic"].astype(bool)
    d["kind"] = np.where(d["exec_idx"] == d["prev_idx"], "hold",
                         np.where(d["exec_idx"] > d["prev_idx"], "up", "down"))
    rows = []
    for (spec, sc), g in d.groupby(["spec", "scenario"], sort=False):
        n_ep = n_episodes(g)
        total = g["stalling"].sum() / n_ep
        over = g[~g["pass"]]["stalling"].sum() / n_ep
        r = {"spec": spec, "scenario": sc, "stall_total/ep": total, "stall_override/ep": over,
             "stall_passthrough/ep": total - over}
        for k in ("hold", "up", "down"):
            x = g[g["pass"] & (g["kind"] == k)]
            r[f"{k}_steps/ep"] = len(x) / n_ep
            r[f"{k}_stall/ep"] = x["stalling"].sum() / n_ep
        st = g[g["pass"] & (g["stalling"] > 0)]
        r["buf_before@stall"] = st["buffer_before"].mean() if len(st) else np.nan
        r["dl_time@stall"] = st["download_time"].mean() if len(st) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def counterfactual_table(df):
    """Stall nyata vs stall seandainya langkah yang sama memilih 240p (simulasi link yang sama dari titik waktu
    yang sama; hanya memperhitungkan langkah itu, tidak efek buffer ke langkah berikutnya).
    avoidable = sum max(0, stall - stall_if_240p). Kalau avoidable kecil, stall itu bukan soal level bitrate
    (kapasitas anjlok/outage) dan tidak bisa dihindari ceiling jenis apa pun di langkah itu."""
    d = df[df["stalling"] > 0].copy()
    d["kind"] = np.where(d["panic"].astype(bool), "panic",
                np.where(d["target_idx"] != d["exec_idx"], "override",
                np.where(d["exec_idx"] == d["prev_idx"], "hold",
                         np.where(d["exec_idx"] > d["prev_idx"], "up", "down"))))
    d["avoidable"] = (d["stalling"] - d["stall_if_240p"]).clip(lower=0)
    d["at_240p"] = d["exec_idx"] == 0
    rows = []
    for (spec, sc), g in df.groupby(["spec", "scenario"], sort=False):
        n_ep = n_episodes(g)
        x = d[(d["spec"] == spec) & (d["scenario"] == sc)]
        for kind, y in x.groupby("kind"):
            rows.append({"spec": spec, "scenario": sc, "kind": kind, "stall_steps/ep": len(y) / n_ep,
                         "stall_s/ep": y["stalling"].sum() / n_ep,
                         "stall_if_240p_s/ep": y["stall_if_240p"].sum() / n_ep,
                         "avoidable_s/ep": y["avoidable"].sum() / n_ep,
                         "avoidable_%": 100.0 * y["avoidable"].sum() / y["stalling"].sum(),
                         "already_240p_%": 100.0 * y["at_240p"].mean(),
                         "buf_before": y["buffer_before"].mean(), "dl_time": y["download_time"].mean()})
    return pd.DataFrame(rows)


def _decision_estimates(df):
    """Estimasi bandwidth yang dipakai governor SAAT KEPUTUSAN. Pakai kolom estimate_before kalau ada
    (log baru); kalau tidak, estimasi pasca-unduhan langkah sebelumnya di episode yang sama (log lama)."""
    if "estimate_before" in df.columns:
        return df["estimate_before"]
    keys = ["spec", "scenario", "trace_idx"] + (["offset"] if "offset" in df.columns else [])
    return df.groupby(keys, sort=False)["estimate_mbps"].shift(1).fillna(cfg_default_est())


def cfg_default_est():
    from v43 import config as cfg
    return cfg.EWMA_DEFAULT_BPS / 1e6


def hold_diagnostics(df, assets):
    """
    Dua tabel untuk langkah HOLD (aksi sama dengan level sebelumnya, tanpa override, bukan panic):

    1) Apakah stall yang bisa dihindari (stall > stall_if_240p) sudah terlihat dari estimasi sebelum unduh?
       warned     : unduhan segmen itu dengan estimasi saat keputusan SUDAH diprediksi melebihi buffer
                    (megabits / estimasi + RTT > buffer_before) -> pengecekan berbasis estimasi bisa menangkapnya
       drop_big   : tidak diperingatkan estimasi, throughput nyata < 50% estimasi (kapasitas anjlok saat unduh)
       drop_mild  : tidak diperingatkan, throughput nyata >= 50% estimasi (estimasi sedikit terlalu optimis)
    2) Aturan hold-check OFFLINE (syarat buffer yang sama dengan gerbang buffer untuk naik): berapa langkah hold
       yang akan ditandai, berapa detik stall yang bisa dihindari ikut tertangkap (recall), dan berapa tanda palsu.
    """
    from v43 import config as cfg
    d = df.copy()
    d["est_before"] = _decision_estimates(d).clip(lower=cfg.GOV_EST_FLOOR)
    d["megabits"] = [assets.segment_megabits(a, int(sg)) for a, sg in zip(d["exec_idx"], d["segment"])]
    d["load_nom"] = assets.nominal_mbps[d["exec_idx"].to_numpy()]
    d["load_act"] = d["megabits"] / d["seg_duration"]
    hold = (d["target_idx"] == d["exec_idx"]) & (d["exec_idx"] == d["prev_idx"]) & ~d["panic"].astype(bool)
    d = d[hold].copy()
    d["avoidable"] = (d["stalling"] - d.get("stall_if_240p", 0.0)).clip(lower=0)
    d["pred_dt"] = d["megabits"] / d["est_before"] + cfg.REQUEST_RTT_S
    d["warned"] = d["pred_dt"] > d["buffer_before"]
    d["tp_ratio"] = d["segment_tp"] / d["est_before"]
    vol = d["volatility"].clip(upper=cfg.GOV_VOL_CAP)
    est_p = (d["est_before"] * (1.0 - vol)).clip(lower=cfg.GOV_EST_FLOOR)
    for tag in ("nom", "act"):
        req = cfg.PANIC_THRESHOLD + d[f"load_{tag}"] * d["seg_duration"] / est_p * cfg.GOV_SAFETY_FACTOR
        d[f"flag_{tag}"] = (d["buffer_before"] <= req) & (d["exec_idx"] > 0)

    rows1, rows2 = [], []
    full = df.copy()
    for (spec, sc), g in d.groupby(["spec", "scenario"], sort=False):
        n_ep = n_episodes(full[(full["spec"] == spec) & (full["scenario"] == sc)])
        av = g[g["avoidable"] > 0]
        classes = {"warned": av["warned"],
                   "drop_big": ~av["warned"] & (av["tp_ratio"] < 0.5),
                   "drop_mild": ~av["warned"] & (av["tp_ratio"] >= 0.5)}
        tot_av = av["avoidable"].sum()
        for name, m in classes.items():
            x = av[m]
            rows1.append({"spec": spec, "scenario": sc, "class": name, "steps/ep": len(x) / n_ep,
                          "avoidable_s/ep": x["avoidable"].sum() / n_ep,
                          "share_%": 100.0 * x["avoidable"].sum() / tot_av if tot_av > 0 else np.nan,
                          "est_before": x["est_before"].median(), "tp_actual": x["segment_tp"].median(),
                          "tp/est": x["tp_ratio"].median(), "vol": x["volatility"].median(),
                          "buf_before": x["buffer_before"].median(), "pred_dt": x["pred_dt"].median(),
                          "dl_time": x["download_time"].median()})
        for tag in ("nom", "act"):
            fl = g[g[f"flag_{tag}"]]
            rows2.append({"spec": spec, "scenario": sc, "load": tag,
                          "hold_steps/ep": len(g) / n_ep, "flagged/ep": len(fl) / n_ep,
                          "flagged_%": 100.0 * len(fl) / max(len(g), 1),
                          "avoidable_hold_s/ep": tot_av / n_ep,
                          "caught_s/ep": fl["avoidable"].sum() / n_ep,
                          "recall_%": 100.0 * fl["avoidable"].sum() / tot_av if tot_av > 0 else np.nan,
                          "false_alarm_%": 100.0 * (fl["stalling"] == 0).mean() if len(fl) else np.nan})
    return pd.DataFrame(rows1), pd.DataFrame(rows2)


def bounce_table(df):
    """Siklus turun-paksa (hold-check) -> naik lagi. Untuk tiap turun paksa: apakah ada kenaikan tereksekusi dalam k
    segmen berikutnya (bounce-back), dan berapa segmen sampai kenaikan berikutnya. bounce tinggi = hold-check dan
    permintaan naik PPO saling tarik (switching naik tanpa manfaat)."""
    if "hold_checked" not in df.columns or not df["hold_checked"].astype(bool).any():
        return pd.DataFrame()
    keys = ["spec", "scenario", "trace_idx"] + (["offset"] if "offset" in df.columns else [])
    rows = []
    for (spec, sc), g in df.groupby(["spec", "scenario"], sort=False):
        n_ep = n_episodes(g)
        delays, n_forced = [], 0
        for _, ep in g.groupby(keys[2:], sort=False):
            ep = ep.sort_values("step")
            forced = ep["hold_checked"].to_numpy(bool)
            up = (ep["exec_idx"] > ep["prev_idx"]).to_numpy(bool)
            for t in np.flatnonzero(forced):
                n_forced += 1
                nxt = np.flatnonzero(up[t + 1:])
                delays.append(int(nxt[0]) + 1 if len(nxt) else np.inf)
        if not n_forced:
            continue
        d = np.asarray(delays, dtype=float)
        r = {"spec": spec, "scenario": sc, "forced_down/ep": n_forced / n_ep,
             "upgrades/ep": float((g["exec_idx"] > g["prev_idx"]).sum() / n_ep)}
        for k in (1, 2, 3, 5):
            r[f"bounce<={k}_%"] = 100.0 * float((d <= k).mean())
        r["never_up_%"] = 100.0 * float(np.isinf(d).mean())
        r["median_delay"] = float(np.median(d[np.isfinite(d)])) if np.isfinite(d).any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


SHADOW_RULES = ["panic", "clamp_up", "clamp_down", "margin_nom", "margin_act", "buffer", "trend", "predstall"]


def shadow_rule_table(df, ladder, rebuf_penalty=3.4):
    """
    Evaluasi tiap aturan governor SECARA TERPISAH pada lintasan tanpa governor (spec tanpa override, mis. @g0):
    pada tiap langkah, apakah aturan itu AKAN campur tangan (kolom shadow_*), dibandingkan dengan stall yang bisa
    dihindari (stall - stall_if_240p) di langkah yang sama.
      recall_potential_%  porsi detik stall-yang-bisa-dihindari (stall - stall_if_240p) yang jatuh di langkah yang ditandai
                   aturan itu. BATAS ATAS: aturan yang hanya turun satu level belum tentu mencapai 240p, dan hasil
                   ini bukan stall yang pasti tercegah. Ukuran sebenarnya = selisih closed-loop G1-G7 vs G0.
      precision_%  porsi langkah yang ditandai yang memang punya stall yang bisa dihindari
      cost_dq/ep   bitrate nominal yang dikorbankan (target - level setelah aturan) dijumlah per episode
      net_proxy    (rebuf x stall tertangkap - cost_dq) / langkah per episode = taksiran QoE per segmen,
                   TANPA efek smoothness/buffer ke langkah berikutnya, dan memakai kontrafaktual 240p yang belum
                   tentu tercapai. BUKAN QoE aktual; hanya penunjuk urutan aturan.
    Lintasan tanpa governor memberi evaluasi bersih tanpa umpan balik antar aturan; hasil closed-loop (G1–G7) tetap
    pembanding akhir.
    """
    rows = []
    d0 = df.reset_index(drop=True).copy()
    d0["av"] = (d0["stalling"] - d0["stall_if_240p"]).clip(lower=0)
    cur, tgt = d0["prev_idx"].to_numpy(), d0["target_idx"].to_numpy()
    after = {
        "panic": np.zeros(len(d0), dtype=int),
        "clamp_up": np.minimum(tgt, cur + 1),
        "clamp_down": np.maximum(tgt, cur - 1),
        "margin_nom": cur, "margin_act": cur, "buffer": cur, "trend": cur,
        "predstall": d0["shadow_cap_level"].to_numpy(int),
    }
    for (spec, sc), g in d0.groupby(["spec", "scenario"], sort=False):
        if (g["target_idx"] != g["exec_idx"]).any():
            continue                                         # hanya lintasan tanpa governor
        n_ep, n_steps = n_episodes(g), len(g)
        tot_av = g["av"].sum()
        idx = g.index
        for rule in SHADOW_RULES:
            f = g[f"shadow_{rule}"].astype(bool)
            fl = g[f]
            dq = ladder[tgt[idx[f.to_numpy()]]] - ladder[after[rule][idx[f.to_numpy()]]]
            caught = fl["av"].sum()
            rows.append({"spec": spec, "scenario": sc, "rule": rule, "fires/ep": len(fl) / n_ep,
                         "fire_%": 100.0 * len(fl) / n_steps,
                         "recall_potential_%": 100.0 * caught / tot_av if tot_av > 0 else np.nan,
                         "precision_%": 100.0 * (fl["av"] > 0).mean() if len(fl) else np.nan,
                         "caught_s/ep": caught / n_ep, "cost_dq/ep": dq.sum() / n_ep,
                         "net_proxy": (rebuf_penalty * caught / n_ep - dq.sum() / n_ep) / (n_steps / n_ep)})
    return pd.DataFrame(rows)


def by_cause_table(df, ladder):
    """Per (spec, scenario, penyebab): frekuensi per episode, selisih bitrate nominal (exec - target) per episode
    dan per segmen, serta stall yang terjadi PADA langkah yang sama (bukan klaim kausal)."""
    df = df.copy()
    df["cause"] = classify(df)
    df["dq"] = ladder[df["exec_idx"].to_numpy()] - ladder[df["target_idx"].to_numpy()]
    rows = []
    for (spec, sc), g in df.groupby(["spec", "scenario"], sort=False):
        n_ep, n_steps = n_episodes(g), len(g)
        for c in CAUSES:
            x = g[g["cause"] == c]
            rows.append({"spec": spec, "scenario": sc, "cause": c,
                         "steps/ep": len(x) / n_ep,
                         "dq_Mbps_sum/ep": x["dq"].sum() / n_ep,
                         "dq_per_segment": x["dq"].sum() / n_steps,
                         "stall_s/ep_same_step": x["stalling"].sum() / n_ep})
        rows.append({"spec": spec, "scenario": sc, "cause": "TOTAL_override",
                     "steps/ep": (g["cause"] != "").sum() / n_ep,
                     "dq_Mbps_sum/ep": g["dq"].sum() / n_ep, "dq_per_segment": g["dq"].sum() / n_steps,
                     "stall_s/ep_same_step": g[g["cause"] != ""]["stalling"].sum() / n_ep})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steps_csv")
    ap.add_argument("--scenarios", nargs="*", default=None)
    a = ap.parse_args()
    df = pd.read_csv(a.steps_csv)
    if a.scenarios:
        df = df[df["scenario"].astype(str).isin(a.scenarios)]
    df["scenario"] = df["scenario"].astype(str)
    g = df.groupby(["spec", "scenario"], sort=False)
    out = pd.DataFrame({
        "target_mean": g["target_idx"].mean(),
        "target_frac_720p": g["target_idx"].apply(lambda x: (x == 3).mean()),
        "exec_mean": g["exec_idx"].mean(),
        "override": g.apply(lambda x: (x["target_idx"] != x["exec_idx"]).mean(), include_groups=False),
        "veto": g["is_vetoed"].mean(),
        "clamp_up": g["clamped"].mean(),
        "clamp_down": g["down_clamped"].mean(),
        "panic": g["panic"].mean(),
        "panic_first3/ep": g.apply(lambda x: x[x["step"] < 3]["panic"].sum() / n_episodes(x),
                                   include_groups=False),
        "br_first3": g.apply(lambda x: x[x["step"] < 3]["bitrate"].mean(), include_groups=False),
        "br_rest": g.apply(lambda x: x[x["step"] >= 3]["bitrate"].mean(), include_groups=False),
        "stall_s/ep": g.apply(lambda x: x["stalling"].sum() / n_episodes(x), include_groups=False),
    })
    pd.set_option("display.width", 220)
    print(out.round(2).to_string())

    if "stall_if_240p" in df.columns:
        cf = counterfactual_table(df)
        if len(cf):
            print("\n=== Stall vs kontrafaktual 240p (semua spec, per jenis keputusan di langkah ber-stall) ===")
            print("avoidable = stall yang hilang seandainya langkah itu memilih 240p (hanya langkah itu). "
                  "already_240p_% = porsi langkah ber-stall yang memang sudah 240p.")
            print(cf.round(3).to_string(index=False))
    if "stall_if_240p" in df.columns:
        t1, t2 = hold_diagnostics(df, MediaAssets())
        print("\n=== Hold: apakah stall yang bisa dihindari sudah terlihat dari estimasi sebelum unduh? ===")
        print("warned = prediksi waktu unduh dari estimasi saat keputusan sudah > buffer_before; drop_big = tidak "
              "diperingatkan & throughput nyata < 50% estimasi (kapasitas anjlok); drop_mild = tidak diperingatkan, "
              "throughput nyata >= 50% estimasi. Kolom median: est_before/tp_actual (Mbps), tp/est, vol, buf_before (dtk).")
        print(t1.round(2).to_string(index=False))
        print("\n=== Aturan hold-check OFFLINE (buffer_before <= buffer_requirement(level), sama seperti gerbang buffer naik) ===")
        print("load nom = bitrate nominal, act = beban segmen nyata. recall_% = porsi stall yang bisa dihindari yang "
              "ikut tertangkap; false_alarm_% = langkah ditandai yang sebenarnya tidak stall.")
        print(t2.round(2).to_string(index=False))
    if "shadow_panic" in df.columns and "stall_if_240p" in df.columns:
        st = shadow_rule_table(df, MediaAssets().nominal_mbps)
        if len(st):
            print("\n=== Aturan governor satu per satu pada lintasan TANPA governor (shadow) ===")
            print("fires = berapa kali aturan akan campur tangan; recall_potential (batas atas, bukan stall yang pasti tercegah)/precision terhadap stall yang bisa dihindari "
                  "(vs 240p); cost_dq = bitrate nominal yang dikorbankan; net_proxy = taksiran QoE/segmen (tanpa efek lanjutan).")
            print(st.round(3).to_string(index=False))
    bt = bounce_table(df)
    if len(bt):
        print("\n=== Siklus turun paksa (hold-check) -> naik lagi ===")
        print("bounce<=k_% = porsi turun paksa yang diikuti kenaikan tereksekusi dalam k segmen; never_up_% = tidak "
              "naik lagi sampai episode selesai; median_delay = segmen sampai kenaikan berikutnya.")
        print(bt.round(2).to_string(index=False))
    # spec yang governornya aktif = ada langkah dengan target != exec (spec nogov / heuristik tidak punya override)
    active = [sp for sp, x in df.groupby("spec") if (x["target_idx"] != x["exec_idx"]).any()]
    gov = df[df["spec"].isin(active)]
    if len(gov):
        ladder = MediaAssets().nominal_mbps
        t = by_cause_table(gov, ladder)
        t = t[(t["steps/ep"] > 0) | (t["cause"] == "TOTAL_override")]
        print("\n=== Kerugian per penyebab override (spec dengan governor aktif) ===")
        print("dq = bitrate nominal tereksekusi - diusulkan (Mbps). Negatif = governor menurunkan/menahan; "
              "positif (clamp_down) = governor menahan penurunan.\n"
              "stall_s/ep_same_step = stall pada langkah yang sama, BUKAN efek kausal governor.")
        print(t.round(3).to_string(index=False))

        print("\n=== Veto per gerbang (spec dengan governor aktif) ===")
        print("kolom margin/buffer/trend = langkah/episode yang HANYA melanggar gerbang itu; kolom a+b = gabungan; any_*% = porsi veto "
              "yang melibatkan gerbang itu; dq_per_segment = bitrate yang hilang karena veto (Mbps)")
        print(veto_by_gate_table(gov, ladder).round(3).to_string(index=False))

        print("\n=== Stall pada langkah TANPA override (pass-through), menurut jenis keputusan ===")
        print("hold = aksi sama dengan sebelumnya; up/down = naik/turun yang diizinkan governor. "
              "Stall yang tidak tertangkap governor ada di sini.")
        print(passthrough_stall_table(gov).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
