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


CAUSES = ["panic_startup", "panic_midstream", "veto", "clamp_up", "clamp_down"]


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
    cause[over & cd] = "clamp_down"
    cause[over & cu] = "clamp_up"
    cause[over & veto] = "veto"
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
