"""
memo_eval.py — evaluasi memoization di simulator V43 + analisis kalibrasi kuantisasi state.

  analyze_quant(...)   : FASE TRAIN. Distribusi beban segmen nyata, distribusi state, pola keputusan PPO ->
                         kandidat kuantisasi (QL, QD) + kemurnian aksi (purity) Q0..Q3. Tidak menyentuh val/test.
  evaluate_memo(...)   : FASE VAL/TEST. Jalankan policy + governor dengan memo aktif untuk tiap kuantisasi dan
                         pembanding tanpa memo di episode yang SAMA -> selisih berpasangan (paired_table).

Definisi metrik (per keputusan; langkah BYPASS-panic tidak dihitung sebagai keputusan):
  chr              = HIT / (HIT+MISS)                        cache hit ratio
  inference_saved  = HIT / semua langkah                     inferensi PPO yang terhindar (panic ikut di penyebut)
  raw_agree        = aksi cache == aksi segar di state yang sama (hanya di HIT)
  post_gov_agree   = aksi TER-EKSEKUSI setelah governor sama (hanya di HIT)
  unsafe_up        = HIT dengan aksi eksekusi cache > aksi eksekusi segar (risiko stall, bukan sekadar beda)
"""
import numpy as np
import pandas as pd

from . import config as cfg
from .environment import AbrEnvV43
from .evaluate import load_policy, load_trace_set, parse_spec, paired_table, summarize, trace_offsets
from .media_assets import MediaAssets
from .memo import QuantConfig, QUANT_PRESETS
from .memo_cache import AGE_LABELS, TemporalCache, age_bucket
from .network import prepare_trace

MEMO_PAIRED_METRICS = ["qoe", "avg_bitrate", "total_stall_s", "stall_events", "switches", "override_rate"]


# ================================================================================ episode
def run_memo_episode(env, policy, options, quant, cache, clock_base=0.0):
    """Satu episode penuh. quant=None -> tanpa memo (baseline). Mengembalikan (DataFrame per-step, durasi link)."""
    obs, _ = env.reset(seed=cfg.EVAL_RESET_SEED, options=options)
    t0 = env.link.t
    rows = []
    while True:
        buf, est, last = env.buffer, env._est_mbps(), env.last_idx
        fresh = int(policy(obs, env))
        memo = {"memo_state": "off", "fresh_idx": fresh, "cached_idx": -1, "raw_agree": np.nan,
                "post_agree": np.nan, "unsafe_up": np.nan, "state": "", "age_s": np.nan}
        proposed = fresh
        if quant is not None:
            g_fresh = env.preview_governor(fresh)
            memo["state"] = quant.label(buf, est, last)
            if g_fresh["panic"]:
                memo["memo_state"] = "bypass"                     # client: panic -> 240p, memo tidak disentuh
            else:
                cache.clock = clock_base + (env.link.t - t0)
                key = quant.key(buf, est, last)
                status, cached, age = cache.lookup(key)
                if status in ("fresh", "stale"):
                    g_cached = env.preview_governor(cached)
                    memo.update(memo_state="hit" if status == "fresh" else "stale", cached_idx=cached, age_s=age,
                                raw_agree=float(cached == fresh),
                                post_agree=float(g_cached["executed_idx"] == g_fresh["executed_idx"]),
                                unsafe_up=float(g_cached["executed_idx"] > g_fresh["executed_idx"]))
                    proposed = cached
                    if status == "stale":
                        if cache.stale_mode == "revalidate":
                            cache.refresh(key, fresh)             # stale-while-revalidate: inferensi jalan, entri diperbarui
                        else:
                            memo["memo_state"] = "stale_nr"       # stale allowed: dipakai apa adanya, tanpa inferensi/refresh
                else:
                    memo.update(memo_state="expired" if status == "expired" else "miss", age_s=age if age is not None else np.nan)
                    cache.put(key, fresh)
        obs, _, term, trunc, info = env.step(proposed)
        rows.append({**{k: v for k, v in info.items() if k != "reward_breakdown"}, **memo})
        if term or trunc:
            # durasi = unduhan + idle + SISA BUFFER yang masih diputar setelah segmen terakhir selesai diunduh
            # (klien masih aktif sampai playback habis; arrival_gap_s dihitung sejak saat itu)
            return pd.DataFrame(rows), env.link.t - t0 + env.buffer


def summarize_memo(df, rebuf_penalty):
    s = summarize(df, rebuf_penalty)
    st = df["memo_state"]
    hit, stale, stale_nr, expired, miss = (st == "hit"), (st == "stale"), (st == "stale_nr"), (st == "expired"), (st == "miss")
    served = hit | stale | stale_nr                            # aksi cache benar-benar dieksekusi
    s.update({
        "steps": len(df), "memo_decisions": int((served | expired | miss).sum()), "memo_hits": int(hit.sum()),
        "memo_stale": int(stale.sum()), "memo_stale_nr": int(stale_nr.sum()),
        # panggilan PPO yang BENAR-BENAR perlu di deployment: MISS, expired, dan stale yang direvalidasi (panic/bypass & hit tidak)
        "policy_calls": int((miss | expired | stale).sum()), "memo_expired": int(expired.sum()), "memo_cold": int(miss.sum()),
        "memo_bypass": int((st == "bypass").sum()),
        "raw_agree_hits": float(df.loc[served, "raw_agree"].sum()),
        "post_agree_hits": float(df.loc[served, "post_agree"].sum()),
        "unsafe_up_hits": float(df.loc[served, "unsafe_up"].sum()),
        "age_sum_served": float(df.loc[served, "age_s"].sum()),
        "states_seen": int(df.loc[served | expired | miss, "state"].nunique()),
    })
    ab = df.loc[served, "age_s"].map(age_bucket)
    for i in range(len(AGE_LABELS)):
        m = ab == i
        s[f"age{i}_n"] = int(m.sum())
        s[f"age{i}_post_agree"] = float(df.loc[served][m.values]["post_agree"].sum())
        s[f"age{i}_unsafe_up"] = float(df.loc[served][m.values]["unsafe_up"].sum())
    return s


# ================================================================================ evaluasi
def evaluate_memo(run_spec, quants, trace_set="val", offsets=1, scope="shared", ttl_s=None, capacity=None,
                  rebuf_penalty=cfg.REBUF_PENALTY, out_csv=None, policy=None, traces=None, scenarios=None,
                  steps_csv=None, grace_s=None, arrival_gap_s=0.0):
    """
    run_spec : spec seperti evaluate.py, mis. 'v43_pure_r1_s42@g6' (policy + governor; TANPA memo).
    quants   : list QuantConfig. Selalu ditambah baseline tanpa memo '<spec>+nomemo'.
    scope    : 'shared'  = satu cache dipakai semua episode dalam run (seperti bridge yang dipakai banyak sesi;
                           bergantung urutan episode: yang pertama mengisi).
               'episode' = cache kosong tiap episode (batas bawah CHR: satu klien, tanpa berbagi).
    ttl_s/capacity : None = tanpa kedaluwarsa / tanpa eviction (tahap 1: efek kuantisasi terisolasi).
    grace_s / arrival_gap_s : lihat evaluate_memo_configs.
    Mengembalikan (tabel agregat per spec x scenario, DataFrame per-episode).
    """
    configs = [{"label": f"memo[{q.name}]", "quant": q, "scope": scope, "ttl_s": ttl_s, "grace_s": grace_s,
                "capacity": capacity, "arrival_gap_s": arrival_gap_s} for q in quants]
    return evaluate_memo_configs(run_spec, configs, trace_set=trace_set, offsets=offsets, rebuf_penalty=rebuf_penalty,
                                 out_csv=out_csv, policy=policy, traces=traces, scenarios=scenarios, steps_csv=steps_csv)


def evaluate_memo_configs(run_spec, configs, trace_set="val", offsets=1, rebuf_penalty=cfg.REBUF_PENALTY, out_csv=None,
                          policy=None, traces=None, scenarios=None, steps_csv=None):
    """
    configs : list dict {label, quant, scope ('shared'|'episode'), ttl_s (None = tanpa kedaluwarsa), grace_s (None = tanpa
              stale reuse; angka/inf = aksi kedaluwarsa tetap dipakai selama ttl+grace lalu direvalidasi), capacity,
              arrival_gap_s}. Semua konfigurasi + baseline '<run>+nomemo' berjalan di episode yang SAMA (paired).
    Clock simulasi: dalam satu run berjalan terus antar-episode (umur entri = waktu simulasi nyata, termasuk
    idle buffer penuh), ditambah `arrival_gap_s` (jeda sampai klien berikutnya mulai) setelah tiap episode. Scope
    'episode' mengosongkan cache dan clock di awal tiap episode, jadi arrival_gap_s tidak berpengaruh di sana.
    """
    for c in configs:
        if c["scope"] not in ("shared", "episode"):
            raise ValueError("scope harus 'shared' atau 'episode'")
    name, gov_mode, gov_opts = parse_spec(run_spec)
    if policy is None:
        policy = load_policy(name)
        if policy is None:
            raise RuntimeError(f"Model {name} tidak ditemukan")
    traces = traces or load_trace_set(trace_set)
    if not traces:
        raise RuntimeError(f"Trace kosong untuk '{trace_set}'")
    scenarios = scenarios or cfg.EVAL_SCENARIOS
    print(f"[memo-eval] {run_spec} | trace: {trace_set} ({len(traces)}) | {len(configs)} konfigurasi + nomemo")
    assets = MediaAssets()
    env = AbrEnvV43(traces, gov_mode=gov_mode, reward_mode="r1", episode_mode="full", rebuf_penalty=rebuf_penalty,
                    assets=assets, gov_opts=gov_opts)

    def new_cache(c):
        return TemporalCache(c.get("ttl_s"), c.get("capacity"), c.get("grace_s"), c.get("stale_mode", "revalidate"))

    ep_rows, step_frames = [], []
    for c in [None] + list(configs):
        quant = None if c is None else c["quant"]
        spec = f"{run_spec}+nomemo" if c is None else f"{run_spec}+{c['label']}"
        cache, clock = (None, 0.0) if c is None else (new_cache(c), 0.0)
        for label, mean in scenarios:
            scale = "native" if mean is None else "scaled"
            for i in range(len(traces)):
                trace_len = len(prepare_trace(traces[i][1], scale, mean))
                for k, t0 in enumerate(trace_offsets(trace_len, offsets)):
                    if c is not None and c["scope"] == "episode":
                        cache, clock = new_cache(c), 0.0
                    opts = {"trace_idx": i, "startup": True, "target_mean": mean, "scale_mode": scale}
                    if offsets > 1:
                        opts["start_t"] = t0
                    ep, dur = run_memo_episode(env, policy, opts, quant, cache, clock)
                    clock += dur + (0.0 if c is None else float(c.get("arrival_gap_s") or 0.0))
                    meta = {} if c is None else {"scope": c["scope"], "ttl_s": c.get("ttl_s") if c.get("ttl_s") is not None else np.inf,
                                                 "grace_s": c.get("grace_s") if c.get("grace_s") is not None else np.nan,
                                                 "stale_mode": c.get("stale_mode", "revalidate"),
                                                 "arrival_gap_s": c.get("arrival_gap_s") or 0.0}
                    ep_rows.append({"spec": spec, "scenario": label, "trace_idx": i, "offset": k,
                                    "quant": "none" if quant is None else quant.name, **meta,
                                    **summarize_memo(ep, rebuf_penalty)})
                    if steps_csv:
                        step_frames.append(ep.assign(spec=spec, scenario=label, trace_idx=i, offset=k, step=range(len(ep))))
    eps = pd.DataFrame(ep_rows)
    table = aggregate_memo(eps)
    if out_csv:
        import os
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        table.to_csv(out_csv, index=False)
        eps.to_csv(out_csv.replace(".csv", "_episodes.csv"), index=False)
    if steps_csv and step_frames:
        pd.concat(step_frames, ignore_index=True).to_csv(steps_csv, index=False)
    return table, eps


def aggregate_memo(eps):
    """Rasio memo dihitung dari JUMLAH (bukan rata-rata rasio per episode) supaya episode pendek tak bias.
    chr = HIT FRESH / keputusan (inferensi terhemat). stale_ratio = dipakai walau kedaluwarsa (direvalidasi, tidak
    menghemat inferensi). agree/unsafe dihitung atas semua aksi cache yang dieksekusi (fresh + stale)."""
    rows = []
    for (spec, sc), g in eps.groupby(["spec", "scenario"], sort=False):
        d, h, st_r, st_n = g["memo_decisions"].sum(), g["memo_hits"].sum(), g["memo_stale"].sum(), g["memo_stale_nr"].sum()
        st = st_r + st_n
        sv = h + st
        sem = lambda c: g[c].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0.0  # noqa: E731
        rows.append({
            "spec": spec, "scenario": sc, "n_episodes": len(g),
            "chr": h / d if d else np.nan,
            "stale_ratio": st / d if d else np.nan,
            "expired_rate": g["memo_expired"].sum() / d if d else np.nan,
            "cold_miss_rate": g["memo_cold"].sum() / d if d else np.nan,
            "decision_age_s": g["age_sum_served"].sum() / sv if sv else np.nan,
            # PERKIRAAN: simulator tetap memanggil PPO di tiap step (perlu aksi segar untuk menghitung agreement).
            # inference_saved = langkah yang TIDAK memerlukan PPO di deployment / semua langkah;
            # inference_reduction = 1 - panggilan PPO yang diperlukan / keputusan non-panic (panic tak memanggil PPO di kedua sisi).
            "inference_saved": (h + st_n) / g["steps"].sum(),
            "inference_reduction": 1.0 - g["policy_calls"].sum() / d if d else np.nan,
            "raw_agree": g["raw_agree_hits"].sum() / sv if sv else np.nan,
            "post_gov_agree": g["post_agree_hits"].sum() / sv if sv else np.nan,
            "unsafe_up": g["unsafe_up_hits"].sum() / sv if sv else np.nan,
            "bypass_steps": int(g["memo_bypass"].sum()),
            "states_seen_mean": g["states_seen"].mean(),
            "qoe": g["qoe"].mean(), "qoe_sem": sem("qoe"),
            "avg_bitrate": g["avg_bitrate"].mean(),
            "total_stall_s": g["total_stall_s"].mean(), "total_stall_s_sem": sem("total_stall_s"),
            "stall_events": g["stall_events"].mean(), "switches": g["switches"].mean(),
        })
    return pd.DataFrame(rows)


NETWORK_GROUP = {"3.5": "bagus", "4.5": "bagus", "2.5": "sedang", "stress_1.5": "buruk", "stress_0.8": "buruk", "native": "native"}


def age_table(eps, by_network=False):
    """Agreement menurut UMUR keputusan cache saat dipakai, per spec dan bucket umur. by_network=True memisahkan juga
    per kondisi jaringan (bagus/sedang/buruk/native) supaya efek umur tidak tercampur dengan beda jaringan."""
    rows = []
    e = eps.assign(network=eps["scenario"].astype(str).map(NETWORK_GROUP).fillna("lain"))
    keys = ["spec", "network"] if by_network else ["spec"]
    for k, g in e.groupby(keys, sort=False):
        if "age0_n" not in g:
            continue
        k = k if isinstance(k, tuple) else (k,)
        for i, lab in enumerate(AGE_LABELS):
            n = g[f"age{i}_n"].sum()
            if n:
                rows.append({**dict(zip(keys, k)), "age": lab, "n_served": int(n),
                             "post_gov_agree": g[f"age{i}_post_agree"].sum() / n,
                             "unsafe_up": g[f"age{i}_unsafe_up"].sum() / n})
    return pd.DataFrame(rows)


def memo_paired(eps, baseline_suffix="+nomemo", metrics=MEMO_PAIRED_METRICS):
    """Selisih berpasangan tiap spec memo vs '+nomemo' (episode sama). Kolom sama dengan evaluate.paired_table."""
    base = [s for s in eps["spec"].unique() if s.endswith(baseline_suffix)]
    if len(base) != 1:
        raise ValueError("butuh tepat satu baseline +nomemo")
    return paired_table(eps, base[0], metrics=metrics)


# ================================================================================ analisis (train)
def _collect_states(run_spec, policy, trace_set, offsets, rebuf_penalty, traces=None, scenarios=None):
    name, gov_mode, gov_opts = parse_spec(run_spec)
    policy = policy or load_policy(name)
    if policy is None:
        raise RuntimeError(f"Model {name} tidak ditemukan")
    traces = traces or load_trace_set(trace_set)
    env = AbrEnvV43(traces, gov_mode=gov_mode, reward_mode="r1", episode_mode="full", rebuf_penalty=rebuf_penalty,
                    assets=MediaAssets(), gov_opts=gov_opts)
    rows = []
    for label, mean in scenarios or cfg.EVAL_SCENARIOS:
        scale = "native" if mean is None else "scaled"
        for i in range(len(traces)):
            for t0 in trace_offsets(len(prepare_trace(traces[i][1], scale, mean)), offsets):
                opts = {"trace_idx": i, "startup": True, "target_mean": mean, "scale_mode": scale}
                if offsets > 1:
                    opts["start_t"] = t0
                ep, _ = run_memo_episode(env, policy, opts, None, None)
                rows.append(ep.assign(scenario=label))
    df = pd.concat(rows, ignore_index=True)
    return df.rename(columns={"buffer_before": "buf", "estimate_before": "est", "prev_idx": "last"})


def purity(buf, est, last, target, q_buf, q_tp, n_act=cfg.NUM_ACTIONS):
    """Fraksi langkah yang aksinya sama dengan aksi modus selnya = batas atas raw_agree untuk cache 'ideal'."""
    bi = np.searchsorted(q_buf, buf, side="left")
    ti = np.searchsorted(q_tp, est, side="right")
    n_t = len(q_tp) + 1
    cell = (bi * n_t + ti) * n_act + last
    cnt = np.bincount(cell * n_act + target, minlength=((len(q_buf) + 1) * n_t * n_act) * n_act)
    cnt = cnt.reshape(-1, n_act)
    return float(cnt.max(axis=1).sum() / len(target))


def optimize_bounds(buf, est, last, target, start_buf, start_tp, buf_grid, tp_grid, max_iter=20):
    """Coordinate descent pada 6 batas (kemurnian aksi tertinggi, batas tetap menaik). Deterministik."""
    b, t = list(start_buf), list(start_tp)
    best = purity(buf, est, last, target, b, t)
    for _ in range(max_iter):
        improved = False
        for arr, grid in ((b, buf_grid), (t, tp_grid)):
            for j in range(len(arr)):
                lo = arr[j - 1] if j > 0 else -np.inf
                hi = arr[j + 1] if j < len(arr) - 1 else np.inf
                cur = arr[j]
                for v in grid:
                    if not (lo < v < hi) or v == cur:
                        continue
                    arr[j] = v
                    p = purity(buf, est, last, target, b, t)
                    if p > best + 1e-12:
                        best, cur, improved = p, v, True
                arr[j] = cur
        if not improved:
            break
    return tuple(b), tuple(t), best


def analyze_quant(run_spec, trace_set="train", offsets=1, rebuf_penalty=cfg.REBUF_PENALTY, policy=None,
                  traces=None, scenarios=None, presets=None):
    """
    Fase TRAIN. Mengembalikan dict:
      loads      : DataFrame distribusi beban aktual per level (Mbps, video+audio) vs nominal MPD
      states     : DataFrame persentil buffer/estimasi (langkah non-panic)
      purity     : DataFrame kemurnian aksi + sebaran hunian per kuantisasi (Q0..Q3 + kandidat)
      candidates : {nama: QuantConfig} (QL = tp di tengah beban aktual, QD = kemurnian aksi tertinggi)
    """
    assets = MediaAssets()
    mbps = np.array([[assets.segment_megabits(a, s) / assets.duration(s) for s in range(assets.num_segments)]
                     for a in range(cfg.NUM_ACTIONS)])
    loads = pd.DataFrame({
        "level": cfg.LEVELS, "nominal_mbps": assets.nominal_mbps,
        "load_min": mbps.min(1), "load_p25": np.percentile(mbps, 25, axis=1), "load_median": np.median(mbps, axis=1),
        "load_p75": np.percentile(mbps, 75, axis=1), "load_max": mbps.max(1)})

    df = _collect_states(run_spec, policy, trace_set, offsets, rebuf_penalty, traces, scenarios)
    name, gov_mode, gov_opts = parse_spec(run_spec)
    df = df[~df["panic"]] if gov_mode != "none" else df       # panic tidak pernah menyentuh memo
    buf, est = df["buf"].to_numpy(), df["est"].to_numpy()
    last, tgt = df["last"].to_numpy().astype(int), df["target_idx"].to_numpy().astype(int)

    qs = [5, 10, 25, 50, 75, 90, 95]
    states = pd.DataFrame({"pctl": qs, "buffer_s": np.percentile(buf, qs), "estimate_mbps": np.percentile(est, qs)})

    cands = dict(presets or {k: v for k, v in QUANT_PRESETS.items()})
    med = np.median(mbps, axis=1)
    mids = tuple(round(float(np.sqrt(med[i] * med[i + 1])), 2) for i in range(cfg.NUM_ACTIONS - 1))
    cands["QL"] = QuantConfig("QL", QUANT_PRESETS["q0"].buffer_bounds, mids)          # tp di antara beban aktual
    b_grid = np.round(np.arange(3.0, 29.01, 0.5), 2)
    t_grid = np.round(np.arange(0.3, 4.51, 0.1), 2)
    start = QUANT_PRESETS["q0"]
    ob, ot, _ = optimize_bounds(buf, est, last, tgt, start.buffer_bounds, start.tp_bounds, b_grid, t_grid)
    cands["QD"] = QuantConfig("QD", tuple(float(x) for x in ob), tuple(float(x) for x in ot))

    rows = []
    for q in cands.values():
        key = [q.key(b_, e_, l_) for b_, e_, l_ in zip(buf, est, last)]
        occ = pd.Series(key).value_counts(normalize=True)
        rows.append({"quant": q.name, "buffer_bounds": list(q.buffer_bounds), "tp_bounds": list(q.tp_bounds),
                     "n_states": q.n_states, "states_visited": len(occ),
                     "purity_train": purity(buf, est, last, tgt, q.buffer_bounds, q.tp_bounds),
                     "top_state_share": float(occ.iloc[0]),
                     "occupancy_entropy_bits": float(-(occ * np.log2(occ)).sum())})
    return {"loads": loads, "states": states, "purity": pd.DataFrame(rows), "candidates": cands, "n_steps": len(df)}
