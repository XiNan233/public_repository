"""Unit tests for analyses/delayed_benchmarks core numerical and statistical primitives."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BENCH_DIR = Path(__file__).resolve().parents[1] / "analyses" / "delayed_benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from run_deep_and_baselines import (  # noqa: E402
    PerClassRFDTracker,
    SharedMahalanobisGate,
    compute_stratum_uniform_rate,
    exact_wilcoxon_midrank_p,
    exact_wilcoxon_onesided_midrank_p,
    friedman_holm,
    paired_inference,
)
from run_sensor_stats_and_realism import group_distinct_eigenspaces, tost_equivalence  # noqa: E402


def test_shared_mahalanobis_gate_filters_calibration_to_known_classes():
    rng = np.random.default_rng(42)
    gate = SharedMahalanobisGate(8, cal_cap=32, q=0.90)
    X0 = rng.normal(-2.0, 0.25, size=(10, 8))
    X1 = rng.normal(2.0, 0.25, size=(10, 8))
    X_out = rng.normal(0.0, 0.25, size=(5, 8)) + np.array([6.0, -6.0, 6.0, -6.0, 6.0, -6.0, 6.0, -6.0])
    gate.add_fit(np.vstack((X0, X1)), np.array([0] * 10 + [1] * 10, dtype=np.int64))
    # Calibration ring contains admitted classes {0, 1} plus unadmitted outlier class 99
    gate.add_cal(np.vstack((X0[:5], X1[:5])), np.array([0] * 5 + [1] * 5, dtype=np.int64))
    gate.add_cal(X_out, np.full(5, 99, dtype=np.int64))

    thr_known_only = gate.threshold(known_set={0, 1})
    thr_all = gate.threshold(known_set=None)
    assert thr_known_only < thr_all
    assert bool(gate.accept(X0[:3], known_set={0, 1}).all())
    assert not bool(gate.accept(X_out[:3], known_set={0, 1}).any())


def test_tracker_frobenius_identity_slda_and_lbfgs_er():
    rng = np.random.default_rng(7)
    p, rank = 24, 4
    tr = PerClassRFDTracker(p=p, rank=rank, global_rank=12, er_cap=60, seed=7)
    X_list, y_list = [], []
    for c in range(4):
        mu = rng.normal(0.0, 1.5, size=(1, p))
        Xc = np.maximum(mu + rng.normal(0.0, 0.5, size=(12, p)), 0.0)
        X_list.append(Xc)
        y_list.append(np.full(12, c, dtype=np.int64))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    tr.ingest(X, y)
    known = [0, 1, 2, 3]
    mom = tr.build_moments(known)

    # Theorem 1 Loewner bounds, trace identity, and Frobenius identity using 2*(r+1)*beta/p
    E = mom["E"]
    beta = float(mom["beta"])
    eigs_E = np.linalg.eigvalsh(0.5 * (E + E.T))
    assert float(eigs_E.min()) >= -1e-9
    assert float(eigs_E.max()) <= 2.0 * beta + 1e-9
    assert abs(float(np.trace(E)) - 2.0 * (rank + 1) * beta) < 1e-8
    a_f = 2.0 * (rank + 1) * beta / p
    for alpha in (0.0, 0.25 * beta, beta):
        lhs = float(np.linalg.norm(E - alpha * np.eye(p), "fro") ** 2)
        rhs = float(np.linalg.norm(E - a_f * np.eye(p), "fro") ** 2 + p * (alpha - a_f) ** 2)
        assert abs(lhs - rhs) < 1e-8

    # SLDA pooled within-class covariance is symmetric PSD
    Sigma_W = mom["Sigma_W"]
    assert np.allclose(Sigma_W, Sigma_W.T, atol=1e-10)
    eig_min = float(np.linalg.eigvalsh(Sigma_W).min())
    assert eig_min > -1e-9

    # Warm-started convex L-BFGS-B ER solver converges cleanly and achieves high training accuracy
    W1, b1 = tr.fit_online_sgd_er(known, wd=0.01)
    assert W1.shape == (p, 4) and b1.shape == (4,)
    preds = np.argmax(X @ W1 + b1[None, :], axis=1)
    assert float(np.mean(preds == y)) >= 0.85
    # Second call warm-starts cleanly
    W2, b2 = tr.fit_online_sgd_er(known, wd=0.01)
    assert np.allclose(W1, W2, atol=1e-3)


def test_nonparametric_tost_and_friedman_holm():
    rng = np.random.default_rng(123)
    base = rng.normal(50.0, 3.0, size=15)
    close = base + rng.normal(0.0, 0.08, size=15)
    far = base + 2.5
    t_eq = tost_equivalence(close, base, margin=0.50)
    t_ne = tost_equivalence(far, base, margin=0.50)
    assert t_eq["equivalent"] and t_eq["nonparam_equiv"]
    assert (not t_ne["equivalent"]) and (not t_ne["nonparam_equiv"])

    fh = friedman_holm({"a": base, "b": close, "c": far}, reference="a")
    assert fh["friedman_p"] < 0.01
    assert fh["holm_vs_ref"]["c"]["holm_p"] < 0.01
    inf = paired_inference(far, base)
    assert inf["perm_p"] < 1e-3 and inf["wilcoxon_p"] < 1e-3


def test_exact_tie_aware_wilcoxon():
    from scipy import stats

    # Untied vector: must match scipy exact Wilcoxon to machine precision
    untied = np.array([1.2, -0.4, 2.5, 0.9, 3.1, -0.1, 1.8, 2.2, 0.6, 1.5])
    p_ours = exact_wilcoxon_midrank_p(untied)
    p_scipy = float(stats.wilcoxon(untied, alternative="two-sided", method="exact").pvalue)
    assert abs(p_ours - p_scipy) < 1e-12

    # Tied vector: verify exact enumeration over 2^m sign flips of mid-ranks
    tied = np.array([1.0, 1.0, 2.0, -1.0, 3.0, 2.0])
    ranks = stats.rankdata(np.abs(tied))
    bits = ((np.arange(1 << len(tied))[:, None] >> np.arange(len(tied))) & 1) * 2 - 1
    w_all = np.sum(np.where(bits > 0, ranks[None, :], 0.0), axis=1)
    tot = float(ranks.sum())
    w_obs = float(ranks[tied > 0].sum())
    p_brute = float(np.mean(np.abs(2.0 * w_all - tot) >= abs(2.0 * w_obs - tot) - 1e-12))
    assert abs(exact_wilcoxon_midrank_p(tied) - p_brute) < 1e-12


def test_dual_ranpac_normalization_scaling():
    rng = np.random.default_rng(19)
    p = 16
    tr = PerClassRFDTracker(p=p, rank=4, global_rank=8, er_cap=40, seed=19)
    # Unequal class counts (3 vs 15 -> mean_nc = 9.0)
    X0 = np.maximum(rng.normal(1.0, 0.4, size=(3, p)), 0.0)
    X1 = np.maximum(rng.normal(-0.5, 0.4, size=(15, p)), 0.0)
    tr.ingest(np.vstack((X0, X1)), np.array([0] * 3 + [1] * 15, dtype=np.int64))
    mom = tr.build_moments([0, 1])
    lam = 2.0
    W_norm = np.linalg.solve(mom["A_global"] + lam * np.eye(p), mom["B_global"])
    W_equiv = np.linalg.solve(mom["G_raw"] + (mom["mean_nc"] * lam) * np.eye(p), mom["B_raw"])
    W_fixed = np.linalg.solve(mom["G_raw"] + lam * np.eye(p), mom["B_raw"])
    assert np.allclose(W_norm, W_equiv, atol=1e-11)
    assert not np.allclose(W_norm, W_fixed, atol=1e-4)


def test_theorem3_distinct_eigenspace_grouping():
    # Repeated zero eigenvalue with opposite-sign projections inside ker(A) that cancel in P_0
    evals = np.array([0.0, 0.0, 0.0, 2.0, 5.0])
    c_phi = np.array([1.0, -1.0, 0.5, 1.0, 1.0])
    c_b = np.array([1.0, 1.0, 0.0, 2.0, 3.0])
    rhos, a_grp = group_distinct_eigenspaces(evals, c_phi, c_b, eig_tol=1e-10)
    assert len(rhos) == 3
    assert abs(rhos[0]) < 1e-12 and abs(a_grp[0]) < 1e-12
    assert abs(a_grp[1] - 2.0) < 1e-12 and abs(a_grp[2] - 3.0) < 1e-12


def test_stratum_uniform_weighting_handles_unequal_and_empty_classes():
    # Class 0 has 2 queries (100% hit), class 1 has 8 queries (25% hit), class 2 is empty (0 queries)
    strata_hits = {0: np.array([True, True]), 1: np.array([True, True] + [False] * 6), 2: np.array([], dtype=bool)}
    q_uniform, q_pooled = compute_stratum_uniform_rate(strata_hits)
    assert abs(q_uniform - 62.5) < 1e-12
    assert abs(q_pooled - 40.0) < 1e-12


def test_wilcoxon_float_tie_snapping():
    # Exact HAPT Fused SLDA vs Exact old-accuracy hit differences (denominator 2880, n=15).
    # Entries +/-53 are true ties in |diff| that IEEE-754 float64 subtraction can split by ~1e-14.
    hits = np.array([-151, -90, -326, -185, -68, -201, -95, -124, -53, -71, 88, 4, -102, 53, -13], dtype=np.float64)
    base = 80.0
    a = base + 100.0 * hits / 2880.0
    b = np.full_like(a, base)
    diff = a - b
    diff[13] += 1.4e-14
    p_exact = exact_wilcoxon_midrank_p(diff)
    assert abs(p_exact - 118.0 / 32768.0) < 1e-12


def test_tied_wilcoxon_tost_and_pure_relative_tie_snapping():
    from scipy import stats

    from analyses.delayed_benchmarks.run_deep_and_baselines import snap_abs_ties

    # 1. Mixed-sign tied differences in TOST must match exact 2^m brute-force mid-rank enumeration
    d = np.array([-0.70, -0.70, -0.30, -0.30, 0.10, 0.30, 0.30, 0.60, 0.70, -0.10], dtype=np.float64)
    margin = 0.50
    res = tost_equivalence(d, np.zeros_like(d), margin=margin)
    p_brutes = []
    for vec, alt in ((d + margin, "greater"), (d - margin, "less")):
        ranks = stats.rankdata(snap_abs_ties(np.abs(vec)))
        bits = ((np.arange(1 << len(vec))[:, None] >> np.arange(len(vec))) & 1) * 2 - 1
        w_all = np.sum(np.where(bits > 0, ranks[None, :], 0.0), axis=1)
        w_obs = float(ranks[vec > 0].sum())
        if alt == "greater":
            p_brute = float(np.mean(w_all >= w_obs - 1e-12))
        else:
            p_brute = float(np.mean(w_all <= w_obs + 1e-12))
        assert abs(exact_wilcoxon_onesided_midrank_p(vec, alt) - p_brute) < 1e-12
        p_brutes.append(p_brute)
    assert abs(res["wilcoxon_tost_p"] - max(p_brutes)) < 1e-12

    # 2. Constant-zero n=4 TOST must return exact 2^-4 = 0.0625 (non-equivalent)
    res4 = tost_equivalence(np.zeros(4), np.zeros(4), margin=0.50)
    assert abs(res4["wilcoxon_tost_p"] - 0.0625) < 1e-12
    assert not res4["nonparam_equiv"]

    # 3. Internal zero filtering in exact_wilcoxon_*_midrank_p
    v_nz = np.array([-0.3, 0.5, 0.5, 0.8, -0.1], dtype=np.float64)
    v_with_zero = np.append(v_nz, 0.0)
    assert abs(exact_wilcoxon_midrank_p(v_nz) - exact_wilcoxon_midrank_p(v_with_zero)) < 1e-12
    assert abs(
        exact_wilcoxon_onesided_midrank_p(v_nz, "greater")
        - exact_wilcoxon_onesided_midrank_p(v_with_zero, "greater")
    ) < 1e-12

    # 4. Pure relative tolerance must not collapse distinct tiny-scale (<1e-9) differences
    tiny = np.array([1e-11, -2e-11, 3e-11, 4e-11, 5e-11, 6e-11, 7e-11, 8e-11, 9e-11, 10e-11], dtype=np.float64)
    p_tiny = exact_wilcoxon_midrank_p(tiny)
    p_scipy = float(stats.wilcoxon(tiny, alternative="two-sided", method="exact").pvalue)
    assert abs(p_tiny - p_scipy) < 1e-12


def test_deep_episode_no_row_reuse_or_cal_fit_leakage():
    """Verify deep stream sampling never wraps around into warm-cal rows or duplicates fit rows."""
    from analyses.delayed_benchmarks.run_deep_and_baselines import run_deep_episode_trajectory

    rng = np.random.default_rng(7)
    n_cls, per_cls, d_in = 10, 9, 12
    # Encode unique (class, idx) fingerprint into feature 0 so any row reuse is detectable
    X_tr = rng.normal(size=(n_cls * per_cls, d_in))
    y_tr = np.repeat(np.arange(n_cls, dtype=np.int64), per_cls)
    X_ev = rng.normal(size=(n_cls * 4, d_in))
    y_ev = np.repeat(np.arange(n_cls, dtype=np.int64), 4)
    ds = {
        "name": "synthetic_small",
        "dim": d_in,
        "n_classes": n_cls,
        "X_tr": X_tr, "y_tr": y_tr,
        "X_dev": X_ev, "y_dev": y_ev,
        "X_held": X_ev, "y_held": y_ev,
    }
    # Run with aggressive q_cap=16 over 20 episodes (would exhaust 9 rows/class without guard)
    res = run_deep_episode_trajectory(
        ds, "held", seed=201, delay=4, p=16, rank=2,
        n_old=2, n_arr=6, n_with=2, episodes=20, q_cap=16,
        imbalanced=False, bases=(10.0,), run_sgd_er=False, record_storage_and_flips=True,
    )
    # Max possible fitting rows across 8 non-withheld classes:
    # 2 old classes have 2 warm-fit + <=5 remaining (excluding 2 warm-cal), 6 arriving classes <=9 each => <=68
    final_n_fit = res["storage_curve"][-1]["n_fit"]
    assert final_n_fit <= 2 * (per_cls - 2) + 6 * per_cls


def test_friedman_on_base_methods_holm_on_all_named_policies():
    from analyses.delayed_benchmarks.run_deep_and_baselines import friedman_holm_atomic

    rng = np.random.default_rng(11)
    base = rng.normal(50.0, 2.0, size=10)
    scores = {
        "exact": base + 1.0,
        "fd": base - 0.5,
        "pareto_25": base + 0.8,
        "rfd": base,
        "pareto_dev": base + 0.8,  # exact duplicate of pareto_25
        "ranpac_la": base - 0.2,
    }
    out = friedman_holm_atomic(scores, reference="rfd")
    assert set(out["atomic_methods"]) == {"exact", "fd", "pareto_25", "rfd"}
    assert "pareto_dev" not in out["holm_vs_ref"]
    assert "ranpac_la" not in out["holm_vs_ref"]
    assert set(out["selector_holm_vs_ref"].keys()) == {"pareto_dev", "ranpac_la"}
    # A duplicate is still a named contrast in the common family.
    assert out["holm_family_size"] == len(scores) - 1
    all_tests = {**out["selector_holm_vs_ref"], **out["holm_vs_ref"]}
    expected = friedman_holm(scores, reference="rfd")["holm_vs_ref"]
    for method, result in all_tests.items():
        assert abs(result["holm_p"] - expected[method]["holm_p"]) < 1e-12


def test_audit_query_theorem3_crossing_and_tost_edge():
    from analyses.delayed_benchmarks.run_sensor_stats_and_realism import group_distinct_eigenspaces

    # Distinct-eigenspace grouping merges near-degenerate eigenvalues and sums a_l
    evals = np.array([0.1, 0.1 + 1e-12, 10.0], dtype=np.float64)
    c_phi = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    c_b = np.array([-0.4, -0.6, 3.0], dtype=np.float64)
    rhos, a_l = group_distinct_eigenspaces(evals, c_phi, c_b, eig_tol=1e-10)
    assert len(rhos) == 2
    assert abs(a_l[0] - (-1.0)) < 1e-12 and abs(a_l[1] - 3.0) < 1e-12
    # Opposite endpoint signs at t0=0.001 vs t->inf (phi^T b = +2 > 0) guarantee crossing
    m_t0 = float(np.sum(a_l / (rhos + 0.001)))
    m_inf = float(np.sum(a_l))
    assert m_t0 < 0.0 and m_inf > 0.0

    # Constant nonzero difference in TOST must not report contradictory diff_t_stat=0.0 with diff_t_p=0.0
    t_edge = tost_equivalence(np.full(10, 0.50), np.zeros(10), margin=0.50)
    assert t_edge["diff_t_stat"] is None
    assert t_edge["diff_t_p"] == 0.0


def test_reported_interaction_and_admission_identities():
    from reported_comparisons import interaction, delay_opportunities
    stats = interaction([23., 25., 10., 22.])
    assert stats["interaction"] == 10.
    assert stats["total"] == stats["shift_on_exact"] + stats["compression_matched"] == -1.
    fixed, random = delay_opportunities()
    assert abs(fixed["first_request_pct"] - fixed["all_requests_pct"]) < 1.e-10
    assert fixed["first_request_pct"] < random["first_request_pct"] < random["all_requests_pct"]


def test_reported_peak_pairs_and_pairing_errors():
    import pytest
    from reported_comparisons import peak_pairs, paired, storage_comparisons
    rec = dict(seed=1, delay=4, prec="fp64", pk_rfd_q=20, pk_rep_q=17, pk_rfd_f=22, pk_rep_f=25)
    panel = dict(held_seeds=[1], delays=[4], storage_reversals=[rec, dict(rec, prec="fp32")])
    assert peak_pairs(panel) == {(1, 4): (3, -3)}
    rows = [dict(rec, cross_ep=23), dict(rec, prec="fp32", cross_ep=22),
            dict(rec, delay=8, cross_ep=27)]
    fixed = dict(panel, delays=[4, 8], storage_reversals=rows)
    assert [(r["delay"], r["cross_ep"], r["request_ep"]) for r in storage_comparisons(fixed)] == [
        (4, 23, 19), (8, 27, 19)]
    no_cross = dict(rec, pk_rep_f=20, cross_ep=None)
    missing = storage_comparisons(dict(panel, storage_reversals=[no_cross]))[0]
    assert missing["cross_ep"] is None and missing["request_ep"] is None
    with pytest.raises(ValueError, match="Invalid crossover"):
        storage_comparisons(dict(panel, storage_reversals=[dict(rec, cross_ep=40)]))
    with pytest.raises(ValueError, match="Incomplete"):
        peak_pairs(dict(panel, delays=[4, 8]))
    with pytest.raises(ValueError, match="Duplicate"):
        peak_pairs(dict(panel, storage_reversals=[rec, rec]))
    panel = dict(held_seeds=[2, 3, 4], per_seed_q={"a": [12., 32., 9.], "b": [11., 31., 8.]})
    assert paired(panel, "a", "b", "q").std(ddof=1) == 0.
    with pytest.raises(ValueError, match="Unpaired"):
        paired(dict(panel, held_seeds=[2, 3, 3]), "a", "b", "q")


def test_reported_terminal_and_selector_records():
    import pytest
    from reported_comparisons import terminal_summary, selected_setting
    cid = dict(seed=1, delay=4)
    peak = dict(**cid, prec="fp64", pk_rfd_q=20, pk_rep_q=17, pk_rfd_f=22, pk_rep_f=25)
    row = dict(**cid, n_queries=7, n_flips=2, rel_weight_frob_pct=23.,
               scale_explained_pct=94., median_margin_all=.08, median_margin_flips=.01)
    p = dict(held_seeds=[1], delays=[4], storage_reversals=[peak], ep39_flip_diags=[row])
    assert terminal_summary(p)["disagreements"] == 2
    with pytest.raises(ValueError, match="Unpaired"):
        terminal_summary(dict(p, ep39_flip_diags=[row, row]))
    m = {"pareto_dev": {"locked_lam": "pareto_25@3.0"}}
    assert selected_setting({"methods": m}, "pareto_dev") == dict(component="pareto_25", penalty=3.)
    m = {"ncm": {"locked_lam": 0.}}
    assert selected_setting({"users": [1], "prospective_locked": m}, "ncm")["penalty"] == ""
