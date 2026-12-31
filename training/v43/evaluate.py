"""
evaluate.py — evaluasi bersama semua policy di environment V43 dengan QoE linear yang sama.

Spec: <nama>@<mode>[:<opsi>,<opsi>...]
  nama : rate | buffer | nama run (mis. v43_gov_r1_s42, v42_pure_s42)  -> model dicari di models/<family>/<run>/
  mode : gov | nogov | panic (default: sesuai varian pada nama run; heuristik wajib eksplisit)
  opsi : ABLASI governor, hanya untuk evaluasi, tanpa training ulang (governor default tidak berubah):
         no-margin | no-buffer | no-trend   gerbang itu selalu lolos
         margin=actual                      gerbang margin memakai beban segmen berikutnya (byte video+audio / durasi),
                                            bukan bitrate nominal MPD
         buffer=actual                      idem untuk estimasi waktu unduh di gerbang buffer
         hold-check                         EKSPERIMEN: aksi "tahan level" juga dicek syarat buffer yang sama seperti
                                            untuk naik; gagal -> turun ke level tertinggi yang lolos (multi-step)
         cooldown=N                         EKSPERIMEN (butuh hold-check): N keputusan setelah turun paksa, NAIK diblok
                                            (turun/tahan tetap boleh; unduhan tidak ditunda)
         hyst=G                             EKSPERIMEN (butuh hold-check): setelah turun paksa, naik ke level u hanya bila
                                            buffer > buffer_requirement(u) + G x durasi segmen (G dalam segmen, mis. 1)
Preset bedah aturan (mode = g0..g7, satu aturan governor per konfigurasi, model sama):
  g0 Pure PPO | g1 Panic only | g2 Clamp only | g3 Actual margin only | g4 Buffer gate only | g5 Trend only
  g6 Predicted stall only (plafon prediksi-stall, opsi predstall=K) | g7 Governor original
  mis. v43_pure_r1_s42@g6  atau  v43_pure_r1_s42@g6:predstall=1.5  (opsi sufiks menimpa/menambah preset)
  opsi tambahan: no-panic | no-clamp | predstall=K
Contoh: rate@nogov  v42_pure_s42@nogov  v43_pure_r1_s42  v43_pure_r1_s42@gov  v43_gov_r1_s42@nogov
        v43_pure_r1_s42@gov:margin=actual  v43_pure_r1_s42@gov:no-margin  v43_pure_r1_s42@gov:margin=actual,no-trend

Model V42 aman dievaluasi di sini: observation 6 fitur & indeks aksi identik, hanya dunia & ladder yang beda.
"""
import os
import re

import numpy as np
import pandas as pd

from . import config as cfg
from .environment import AbrEnvV43
from .heuristics import HEURISTIC_POLICIES
from .media_assets import MediaAssets
from .network import check_disjoint, load_split, load_traces, prepare_trace
from .reward import qoe_linear

MODE_TOKENS = {"gov": "full", "nogov": "none", "panic": "panic"}

_ALL_GATES = ("buffer", "margin", "trend")
# Preset bedah aturan governor, satu aturan per konfigurasi (semua tanpa aturan lain; ladder/estimator sama).
#   g0 Pure PPO | g1 Panic only | g2 Clamp only | g3 Actual margin only | g4 Buffer gate only | g5 Trend only
#   g6 Predicted stall only (plafon prediksi-stall) | g7 Governor original
ABLATION_PRESETS = {
    "g0": ("none", None),
    "g1": ("panic", None),
    "g2": ("full", {"no_panic": True, "disable": _ALL_GATES}),
    "g2a": ("full", {"no_panic": True, "no_clamp_down": True, "disable": _ALL_GATES}),   # hanya clamp naik
    "g2b": ("full", {"no_panic": True, "no_clamp_up": True, "disable": _ALL_GATES}),     # hanya clamp turun
    "g3": ("full", {"no_panic": True, "no_clamp": True, "disable": ("buffer", "trend"), "margin_load": "actual"}),
    "g4": ("full", {"no_panic": True, "no_clamp": True, "disable": ("margin", "trend")}),
    "g5": ("full", {"no_panic": True, "no_clamp": True, "disable": ("buffer", "margin")}),
    "g6": ("full", {"no_panic": True, "no_clamp": True, "disable": _ALL_GATES, "predstall": 1.0}),
    "g7": ("full", None),
    # --- kombinasi (semua dengan clamp mati kecuali dinyatakan; predstall K=1.0 sebagai basis) ---
    "c1": ("full", {"no_panic": True, "no_clamp": True, "disable": ("buffer", "trend"),
                    "margin_load": "actual", "predstall": 1.0}),                         # G6 + G3
    "c2": ("full", {"no_clamp": True, "disable": _ALL_GATES, "predstall": 1.0}),         # G6 + panic (G1)
    "c3": ("full", {"no_clamp": True, "disable": ("buffer", "trend"),
                    "margin_load": "actual", "predstall": 1.0}),                         # G6 + G3 + panic
    "c4": ("full", {"no_panic": True, "no_clamp": True, "disable": ("trend",),
                    "margin_load": "actual", "predstall": 1.0}),                         # G6 + G3 + buffer gate (G4)
}
COMBO_SPECS = ("g0", "g6", "c1", "c2", "c3", "c4", "g7")


def _model_path(run):
    family = run.split("_")[0]
    base = os.path.join(cfg.REPO_ROOT, "models", family, run)
    for p in (os.path.join(base, "best", "best_model"), os.path.join(base, "final")):
        if os.path.exists(p + ".zip"):
            return p
    return None


def parse_gov_opts(text):
    """'margin=actual,no-trend' -> {"margin_load": "actual", "disable": ("trend",)}; '' -> None."""
    if not text:
        return None
    opts, disable = {}, []
    for tok in text.split(","):
        tok = tok.strip()
        if tok in ("no-margin", "no-buffer", "no-trend"):
            disable.append(tok[3:])
        elif tok == "hold-check":
            opts["hold_check"] = True
        elif tok.startswith("cooldown="):
            opts["cooldown"] = int(tok.split("=")[1])
            if opts["cooldown"] < 1:
                raise ValueError("cooldown harus >= 1")
        elif tok.startswith("hyst="):
            opts["hyst"] = float(tok.split("=")[1])
            if opts["hyst"] < 0:
                raise ValueError("hyst harus >= 0")
        elif tok == "skipstartup":
            opts["predstall_skip0"] = True
        elif tok in ("no-panic", "no-clamp", "no-clamp-up", "no-clamp-down"):
            opts[tok.replace("-", "_")] = True
        elif tok.startswith("predstall="):
            opts["predstall"] = float(tok.split("=")[1])
            if opts["predstall"] <= 0:
                raise ValueError("predstall harus > 0")
        elif tok in ("margin=actual", "buffer=actual"):
            opts[tok.split("=")[0] + "_load"] = "actual"
        else:
            raise ValueError(f"Opsi governor '{tok}' tidak dikenal")
    if disable:
        opts["disable"] = tuple(sorted(set(disable)))
    if ("cooldown" in opts or "hyst" in opts) and not opts.get("hold_check"):
        raise ValueError("cooldown/hyst hanya berarti bersama hold-check (tidak ada turun paksa tanpa itu)")
    return opts


def parse_spec(spec):
    """-> (nama, mode governor env, opsi ablasi atau None)."""
    head, _, opt_text = spec.partition(":")
    name, _, mode = head.partition("@")
    extra = parse_gov_opts(opt_text) if mode.lower() not in ABLATION_PRESETS or opt_text else None
    preset = ABLATION_PRESETS.get(mode.lower())
    if preset:                                    # @g0 .. @g7, @c1 .. @c4 (+ sufiks opsi menimpa/menambah preset)
        mode = {"none": "nogov", "panic": "panic", "full": "gov"}[preset[0]]
        opts = dict(preset[1]) if preset[1] else None
        if extra:
            opts = {**(opts or {}), **extra}
    else:
        opts = extra
    if name in HEURISTIC_POLICIES:
        if not mode:
            raise ValueError(f"'{spec}': heuristik butuh @mode (mis. {name}@nogov)")
        gov_mode = MODE_TOKENS[mode]
    else:
        m = re.match(r"^v\d+_(gov|pure)_", name)
        if not m:
            raise ValueError(f"Spec '{spec}' tidak dikenal")
        gov_mode = MODE_TOKENS[mode] if mode else cfg.VARIANTS[m.group(1)]
    if opts and gov_mode != "full":
        raise ValueError(f"'{spec}': opsi ablasi hanya berarti untuk mode gov (governor penuh)")
    return name, gov_mode, opts


def load_policy(name):
    if name in HEURISTIC_POLICIES:
        return HEURISTIC_POLICIES[name]
    from stable_baselines3 import PPO
    path = _model_path(name)
    if path is None:
        return None
    model = PPO.load(path, device="cpu")
    return lambda obs, env: int(model.predict(obs, deterministic=True)[0])


def run_episode(env, policy, trace_idx, target_mean, scale_mode, start_t=None):
    options = {"trace_idx": trace_idx, "startup": True, "target_mean": target_mean, "scale_mode": scale_mode}
    if start_t is not None:
        options["start_t"] = start_t
    obs, _ = env.reset(seed=cfg.EVAL_RESET_SEED, options=options)
    rows = []
    while True:
        obs, _, term, trunc, info = env.step(policy(obs, env))
        rows.append({k: v for k, v in info.items() if k != "reward_breakdown"})
        if term or trunc:
            return pd.DataFrame(rows)


def summarize(df, rebuf_penalty):
    q = df["bitrate"].to_numpy()
    q_prev = np.concatenate([[q[0]], q[:-1]])
    qoe = np.mean([qoe_linear(a, b, s, rebuf_penalty) for a, b, s in zip(q, q_prev, df["stalling"])])
    cf = {}
    if "stall_if_240p" in df:      # kontrafaktual: stall pada langkah yang sama seandainya 240p dipilih
        cf = {"stall_if_240p_s": df["stall_if_240p"].sum(),
              "stall_avoidable_s": float((df["stalling"] - df["stall_if_240p"]).clip(lower=0).sum())}
    return {
        **cf,
        "qoe": qoe, "avg_bitrate": q.mean(), "total_stall_s": df["stalling"].sum(),
        "stall_events": int((df["stalling"] > 0).sum()), "startup_delay_s": df["startup_delay"].sum(),
        "switches": int((df["exec_idx"].diff().abs() > 0).sum()),
        "veto_rate": df["is_vetoed"].mean(), "panic_steps": int(df["panic"].sum()),
        "avg_buffer": df["buffer"].mean(), "min_buffer": df["buffer"].min(),
        # diagnostik governor (untuk memisahkan veto, clamp naik/turun, dan panic saat startup)
        "clamp_rate": df["clamped"].mean(), "down_clamp_rate": df["down_clamped"].mean(),
        "panic_first3": int(df["panic"].iloc[:3].sum()),
        "target_mean_idx": df["target_idx"].mean(),
        **{f"target_frac_{i}": float((df["target_idx"] == i).mean()) for i in range(cfg.NUM_ACTIONS)},
        **{f"exec_frac_{i}": float((df["exec_idx"] == i).mean()) for i in range(cfg.NUM_ACTIONS)},
        "override_rate": float((df["target_idx"] != df["exec_idx"]).mean()),
        "predstall_cap_rate": float(df["predstall_capped"].mean()) if "predstall_capped" in df else 0.0,
        "hold_check_rate": float(df["hold_checked"].mean()) if "hold_checked" in df else 0.0,
        "forced_downs": int(df["hold_checked"].sum()) if "hold_checked" in df else 0,
        "cooldown_block_rate": float(df["cooldown_blocked"].mean()) if "cooldown_blocked" in df else 0.0,
        "hyst_block_rate": float(df["hyst_blocked"].mean()) if "hyst_blocked" in df else 0.0,
        "upgrades": int((df["exec_idx"] > df["prev_idx"]).sum()),
    }


def trace_offsets(trace_len, n_offsets):
    """n_offsets titik awal berjarak sama sepanjang trace (detik). n=1 -> [0.0] (perilaku lama)."""
    return [trace_len * k / n_offsets for k in range(n_offsets)]


def load_trace_set(which="val"):
    """val (default) | test | train | path folder trace. Folder split eksplisit (config.py)."""
    if which in ("test", "val", "validation", "train"):
        check_disjoint()
        return load_split(which)
    return load_traces(which)


def evaluate(specs, traces=None, rebuf_penalty=cfg.REBUF_PENALTY, scenarios=None, out_csv=None,
             steps_csv=None, offsets=1, episodes_csv=None, trace_set="val"):
    """
    steps_csv : kalau diisi, tulis log PER-STEP (satu baris per segmen per episode) ke file ini.
    offsets   : jumlah titik awal per trace. 1 = mulai dari detik 0 (sama seperti sebelumnya, 8 episode/sel untuk
                8 trace). N>1 = N titik awal berjarak sama -> N x lebih banyak episode, derau lebih kecil.
                Kolom `n_episodes` dan `*_sem` (standard error antar episode) ikut dilaporkan.
    trace_set : "val" (default; fase development) | "test" (konfirmasi akhir, eksplisit) | "train" | path (folder validation_traces/test_traces eksplisit). Pilih/tuning aturan di "val", konfirmasi sekali di "test".
    episodes_csv : tulis satu baris per episode (spec, scenario, trace_idx, offset + metrik) untuk selisih berpasangan
                (lihat paired_table / training/analyze_pairs.py).
    """
    traces = traces or load_trace_set(trace_set)
    if not traces:
        raise RuntimeError(f"Trace kosong untuk '{trace_set}'")
    print(f"[evaluate] set trace: {trace_set} ({len(traces)} trace)")
    assets = MediaAssets()
    scenarios = scenarios or cfg.EVAL_SCENARIOS
    rows, step_frames, ep_rows = [], [], []
    for spec in specs:
        name, gov_mode, gov_opts = parse_spec(spec)
        policy = load_policy(name)
        if policy is None:
            print(f"Model {name} tidak ditemukan, dilewati")
            continue
        env = AbrEnvV43(traces, gov_mode=gov_mode, reward_mode="r1", episode_mode="full",
                        rebuf_penalty=rebuf_penalty, assets=assets, gov_opts=gov_opts, log_counterfactual=True,
                        log_shadow=True)
        for label, mean in scenarios:
            scale = "native" if mean is None else "scaled"
            per_ep = []
            for i in range(len(traces)):
                trace_len = len(prepare_trace(traces[i][1], scale, mean))
                for k, t0 in enumerate(trace_offsets(trace_len, offsets)):
                    ep = run_episode(env, policy, i, mean, scale, start_t=t0 if offsets > 1 else None)
                    summ = summarize(ep, rebuf_penalty)
                    per_ep.append(summ)
                    ep_rows.append({"spec": spec, "scenario": label, "trace_idx": i, "offset": k, **summ})
                    if steps_csv:
                        step_frames.append(ep.assign(spec=spec, scenario=label, trace_idx=i, offset=k,
                                                     trace=traces[i][0], step=range(len(ep))))
            pe = pd.DataFrame(per_ep)
            sem = pe.std(ddof=1) / np.sqrt(len(pe)) if len(pe) > 1 else pe.iloc[0] * 0.0
            rows.append({"spec": spec, "scenario": label, "n_episodes": len(pe), **pe.mean().to_dict(),
                         "qoe_sem": sem["qoe"], "total_stall_s_sem": sem["total_stall_s"],
                         "avg_bitrate_sem": sem["avg_bitrate"]})
    df = pd.DataFrame(rows)
    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        df.to_csv(out_csv, index=False)
    if episodes_csv and ep_rows:
        os.makedirs(os.path.dirname(episodes_csv) or ".", exist_ok=True)
        pd.DataFrame(ep_rows).to_csv(episodes_csv, index=False)
    if steps_csv and step_frames:
        os.makedirs(os.path.dirname(steps_csv) or ".", exist_ok=True)
        pd.concat(step_frames, ignore_index=True).to_csv(steps_csv, index=False)
    return df


PAIRED_METRICS = ["qoe", "avg_bitrate", "total_stall_s", "stall_events", "switches", "override_rate"]


def paired_table(episodes, baseline, metrics=PAIRED_METRICS, specs=None):
    """
    Selisih berpasangan spec - baseline pada episode yang SAMA (scenario, trace_idx, offset).
    Kolom: mean_diff, se (standard error selisih), z = mean_diff / se, n. `*` bila |z| > 2.
    Lebih tajam dari membandingkan dua rata-rata terpisah karena derau trace/offset saling meniadakan.
    """
    key = ["scenario", "trace_idx", "offset"]
    base = episodes[episodes["spec"] == baseline].set_index(key)
    if base.empty:
        raise ValueError(f"Baseline '{baseline}' tidak ada di episodes")
    metrics = [m for m in metrics if m in episodes.columns]
    rows = []
    for spec in (specs or [s for s in episodes["spec"].unique() if s != baseline]):
        cur = episodes[episodes["spec"] == spec].set_index(key)
        joined = cur[metrics].join(base[metrics], rsuffix="_base", how="inner")
        for sc, g in joined.groupby(level="scenario", sort=False):
            for m in metrics:
                d = g[m] - g[m + "_base"]
                n = len(d)
                se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
                mean = float(d.mean())
                z = mean / se if se and se > 0 else float("nan")
                rows.append({"scenario": sc, "spec": spec, "baseline": baseline, "metric": m, "n": n,
                             "base_mean": float(g[m + "_base"].mean()), "mean_diff": mean, "se": se, "z": z,
                             "sig": "*" if abs(z) > 2 else ""})
    return pd.DataFrame(rows)
