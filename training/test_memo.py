"""
test_memo.py — tes memoization & kuantisasi state (tanpa trace nyata, tanpa SB3).

    python -m pytest training/test_memo.py -q      # atau: python training/test_memo.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from v43 import config as cfg                                                        # noqa: E402
from v43.environment import AbrEnvV43                                                # noqa: E402
from v43.memo import MemoCache, QuantConfig, QUANT_PRESETS, parse_quant             # noqa: E402
from v43.memo_eval import analyze_quant, evaluate_memo, memo_paired, purity        # noqa: E402

VECTORS = os.path.join(cfg.ASSET_DIR, "memo_q0_bucket_vectors.json")


def synth_traces():
    rng = np.random.default_rng(0)
    return [("flat2", np.full(600, 2.0)),
            ("rand", np.clip(rng.normal(2.5, 1.5, 600), 0.2, None)),
            ("drops", np.tile(np.r_[np.full(40, 4.0), np.full(20, 0.4)], 10))]


SCEN = [("2.5", 2.5), ("stress_0.8", 0.8)]


def policy_by_last(obs, env):            # hanya bergantung pada level terakhir -> bucket (memuat last_idx) selalu konsisten
    return min(env.last_idx + 1, 3) if env.last_idx < 2 else 1


def policy_by_est(obs, env):             # bergantung pada estimasi kontinu -> cache bisa beda dari aksi segar
    return int(np.clip(env._est_mbps() // 1.0, 0, 3))


def test_q0_bucket_parity_with_client_js():
    """Q0 harus menghasilkan label yang SAMA dengan bucketOf() di abr-ndnv6.js, termasuk tepat di batas."""
    q0 = QUANT_PRESETS["q0"]
    vec = json.load(open(VECTORS))["vectors"]
    assert len(vec) > 500
    for b, e, last, label in vec:
        assert q0.label(b, e, last) == label, (b, e, last, label, q0.label(b, e, last))


def test_quant_boundary_semantics():
    q = QuantConfig("t", (5.0, 10.0, 20.0), (1.0, 2.0, 3.0))
    assert q.bins(5.0, 1.0) == (0, 1)          # buffer <= batas -> bawah ; tp == batas -> atas
    assert q.bins(5.0001, 0.9999) == (1, 0)
    assert q.n_states == 64
    assert parse_quant("x=1,2/0.5,1.5").n_states == 3 * 3 * 4


def test_cache_first_writer_wins_and_ttl():
    c = MemoCache()
    c.put("k", 2)
    c.put("k", 0)
    assert c.get("k") == 2
    c = MemoCache(ttl_s=5.0)
    c.clock = 0.0
    c.put("k", 1)
    c.clock = 4.9
    assert c.get("k") == 1
    c.clock = 5.0
    assert c.get("k") is None
    c.put("k", 3)                                # kedaluwarsa -> boleh ditimpa
    assert c.get("k") == 3
    c = MemoCache(capacity=2)
    for i, k in enumerate("abc"):
        c.clock = i
        c.put(k, i)
    assert c.get("a") is None and c.evictions == 1


def test_preview_governor_is_pure():
    env = AbrEnvV43(synth_traces(), gov_mode="full", episode_mode="full",
                    gov_opts={"hold_check": True, "cooldown": 2})
    env.reset(options={"trace_idx": 0, "startup": True, "target_mean": 2.5, "scale_mode": "scaled"})
    for _ in range(6):
        env.step(2)
    before = dict(env.gov_state), env.buffer, env.last_idx
    g = env.preview_governor(3)
    assert (dict(env.gov_state), env.buffer, env.last_idx) == before
    obs_exec = env.step(3)[4]["exec_idx"]
    assert g["executed_idx"] == obs_exec


def _run(policy, quants, spec="v43_pure_r1_s42@g6", **kw):
    return evaluate_memo(spec, quants, policy=policy, traces=synth_traces(), scenarios=SCEN, **kw)


def test_consistent_policy_gives_identical_trajectory():
    """Policy murni fungsi bucket -> cache == segar selalu -> memo tidak boleh mengubah satu pun keputusan."""
    table, eps = _run(policy_by_last, [QUANT_PRESETS["q0"]], scope="shared")
    d = memo_paired(eps)
    assert (d["mean_diff"].abs() < 1e-12).all(), d
    m = table[table["spec"].str.contains("memo\\[")]
    assert (m["raw_agree"].dropna() == 1.0).all() and (m["post_gov_agree"].dropna() == 1.0).all()
    assert (m["chr"] > 0.3).all()


def test_ttl_zero_never_hits_and_matches_baseline():
    table, eps = _run(policy_by_est, [QUANT_PRESETS["q0"]], ttl_s=0.0)
    m = eps[eps["quant"] == "Q0"]
    assert m["memo_hits"].sum() == 0
    assert (memo_paired(eps)["mean_diff"].abs() < 1e-12).all()


def test_coarse_quant_increases_hits_but_can_disagree():
    fine = QuantConfig("fine", (5.0, 10.0, 15.0, 20.0, 25.0), (0.5, 1.0, 1.5, 2.0, 3.0, 4.0))
    coarse = QuantConfig("coarse", (10.0,), (2.0,))
    table, eps = _run(policy_by_est, [fine, coarse], scope="episode")
    t = table.groupby("spec")[["chr", "raw_agree"]].mean()
    assert t.loc["v43_pure_r1_s42@g6+memo[coarse]", "chr"] > t.loc["v43_pure_r1_s42@g6+memo[fine]", "chr"]
    assert t.loc["v43_pure_r1_s42@g6+memo[coarse]", "raw_agree"] < 1.0
    assert (eps["memo_hits"] <= eps["memo_decisions"]).all()


def test_panic_bypass_excluded_from_decisions():
    table, eps = _run(policy_by_est, [QUANT_PRESETS["q0"]], spec="v43_pure_r1_s42@gov")   # governor asli: ada panic
    m = eps[eps["quant"] == "Q0"]
    assert m["memo_bypass"].sum() > 0
    assert (m["memo_decisions"] + m["memo_bypass"] == m["steps"]).all()


def test_analyze_quant_runs_and_purity_bounds():
    r = analyze_quant("v43_pure_r1_s42@g6", policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    assert set(r["candidates"]) >= {"q0", "q1", "q2", "q3", "QL", "QD"}
    p = r["purity"].set_index("quant")["purity_train"]
    assert (p > 0).all() and (p <= 1).all()
    assert p["QD"] >= p["Q0"] - 1e-12                        # QD dioptimalkan mulai dari Q0
    assert len(r["loads"]) == 4 and (r["loads"]["load_median"].diff().dropna() > 0).all()


def test_purity_is_one_for_function_of_cell():
    rng = np.random.default_rng(1)
    buf, est = rng.uniform(0, 30, 2000), rng.uniform(0, 5, 2000)
    last = rng.integers(0, 4, 2000)
    q = QUANT_PRESETS["q0"]
    tgt = np.array([q.key(b, e, l)[0] for b, e, l in zip(buf, est, last)])     # aksi = fungsi bin buffer
    assert purity(buf, est, last, tgt, q.buffer_bounds, q.tp_bounds) == 1.0


def test_temporal_cache_statuses():
    from v43.memo_cache import TemporalCache
    c = TemporalCache(ttl_s=10.0, grace_s=5.0)
    assert c.lookup("k")[0] == "cold"
    c.clock = 0.0
    c.put("k", 2)
    c.clock = 9.9
    assert c.lookup("k")[0] == "fresh"
    c.clock = 10.0
    st, a, age = c.lookup("k")
    assert (st, a) == ("stale", 2) and abs(age - 10.0) < 1e-9
    c.clock = 15.0
    assert c.lookup("k")[0] == "expired"
    c.clock = 12.0
    c.refresh("k", 3)                                   # revalidasi: umur mulai ulang
    c.clock = 13.0
    assert c.lookup("k")[:2] == ("fresh", 3)
    c2 = TemporalCache(ttl_s=5.0)                       # tanpa grace: tidak pernah stale
    c2.put("k", 1)
    c2.clock = 6.0
    assert c2.lookup("k")[0] == "expired"


def test_huge_ttl_equals_unlimited():
    t0, _ = _run(policy_by_est, [QUANT_PRESETS["q0"]], scope="shared", ttl_s=None)
    t1, _ = _run(policy_by_est, [QUANT_PRESETS["q0"]], scope="shared", ttl_s=1e12)
    for c in ("chr", "raw_agree", "qoe", "total_stall_s", "switches"):
        assert np.allclose(t0[c].fillna(-1), t1[c].fillna(-1)), c


def test_shared_clock_runs_across_episodes_and_gap_expires():
    """Shared dengan jeda kedatangan sangat besar + TTL pendek harus = perilaku scope episode (cache selalu basi di awal)."""
    from v43.memo_eval import evaluate_memo_configs
    q = QUANT_PRESETS["q0"]
    def cfgs(scope, gap):
        return [{"label": "m", "quant": q, "scope": scope, "ttl_s": 30.0, "grace_s": None, "capacity": None, "arrival_gap_s": gap}]
    _, ep = evaluate_memo_configs("v43_pure_r1_s42@g6", cfgs("episode", 0.0), policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    _, sh_gap = evaluate_memo_configs("v43_pure_r1_s42@g6", cfgs("shared", 1e9), policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    _, sh_0 = evaluate_memo_configs("v43_pure_r1_s42@g6", cfgs("shared", 0.0), policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    a = ep[ep.quant == "Q0"].qoe.to_numpy()
    assert np.allclose(a, sh_gap[sh_gap.quant == "Q0"].qoe.to_numpy())
    assert sh_0[sh_0.quant == "Q0"].memo_hits.sum() >= ep[ep.quant == "Q0"].memo_hits.sum()


def test_short_ttl_kills_hits_and_stale_recovers_them():
    from v43.memo_eval import evaluate_memo_configs, age_table
    q = QUANT_PRESETS["q0"]
    def c(ttl, grace):
        return [{"label": "m", "quant": q, "scope": "episode", "ttl_s": ttl, "grace_s": grace, "capacity": None, "arrival_gap_s": 0.0}]
    _, unl = evaluate_memo_configs("v43_pure_r1_s42@g6", c(None, None), policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    _, short = evaluate_memo_configs("v43_pure_r1_s42@g6", c(2.0, None), policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    _, stale = evaluate_memo_configs("v43_pure_r1_s42@g6", c(2.0, float("inf")), policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    g = lambda e: e[e.quant == "Q0"]  # noqa: E731
    assert g(short).memo_hits.sum() < 0.2 * g(unl).memo_hits.sum()      # TTL 2 dtk < interval keputusan ~5 dtk
    assert g(short).memo_expired.sum() > 0 and g(short).memo_stale.sum() == 0
    assert g(stale).memo_stale.sum() > 0
    dec = g(stale)[["memo_hits", "memo_stale", "memo_expired", "memo_cold"]].sum().sum()
    assert dec == g(stale).memo_decisions.sum()
    assert not age_table(stale).empty


def test_stale_serve_no_refresh_vs_revalidate():
    from v43.memo_cache import TemporalCache
    from v43.memo_eval import age_table, evaluate_memo_configs
    c = TemporalCache(ttl_s=10.0, grace_s=50.0, stale_mode="serve")
    c.put("k", 1)
    c.clock = 20.0
    assert c.lookup("k")[0] == "stale"
    c.clock = 61.0
    assert c.lookup("k")[0] == "expired"               # tanpa refresh, entri menua sampai ttl+grace
    q = QUANT_PRESETS["q0"]
    def cf(mode):
        return [{"label": "m", "quant": q, "scope": "episode", "ttl_s": 2.0, "grace_s": float("inf"), "stale_mode": mode,
                 "capacity": None, "arrival_gap_s": 0.0}]
    _, rv = evaluate_memo_configs("v43_pure_r1_s42@g6", cf("revalidate"), policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    _, sv = evaluate_memo_configs("v43_pure_r1_s42@g6", cf("serve"), policy=policy_by_est, traces=synth_traces(), scenarios=SCEN)
    from v43.memo_eval import aggregate_memo
    rv, sv = rv[rv.quant == "Q0"], sv[sv.quant == "Q0"]
    assert rv.memo_stale_nr.sum() == 0 and rv.memo_stale.sum() > 0
    assert sv.memo_stale.sum() == 0 and sv.memo_stale_nr.sum() > 0
    # serve menghemat lebih banyak panggilan PPO daripada revalidate (yang tetap memanggil PPO di tiap stale)
    assert sv.policy_calls.sum() < rv.policy_calls.sum()
    assert (rv.policy_calls == rv.memo_cold + rv.memo_expired + rv.memo_stale).all()
    t = age_table(pd_concat(rv, sv), by_network=True)
    assert set(t["network"]) <= {"bagus", "sedang", "buruk", "native"}


def pd_concat(*a):
    import pandas as pd
    return pd.concat(a, ignore_index=True)


def test_terminal_buffer_counts_in_episode_duration():
    from v43.memo_eval import run_memo_episode
    env = AbrEnvV43(synth_traces(), gov_mode="none", episode_mode="full")
    opts = {"trace_idx": 0, "startup": True, "target_mean": 2.5, "scale_mode": "scaled"}
    df, dur = run_memo_episode(env, policy_by_est, opts, None, None)
    assert abs(dur - (env.link.t - 0.0 + env.buffer)) < 1e-9 and env.buffer > 0


if __name__ == "__main__":
    fails = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f()
                print("PASS", n)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", n, repr(e))
    sys.exit(1 if fails else 0)
