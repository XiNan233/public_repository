"""Comprehensive sensor statistical inference, locked-from-development held-out audits,
15-schedule HAPT stability test, clean HAPT width-vs-ridge scaling, Theorem 1/2/3
empirical audits, stochastic/bursty delay realism + insertion-order variance, and
multi-rank Woodbury vs dense CPU wall-clock + FP64/FP32/FP16 storage scaling.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1]
OUT = HERE
OUT.mkdir(parents=True, exist_ok=True)
if str(PUB) not in sys.path:
    sys.path.insert(0, str(PUB))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from analyses.hapt_multimodal import hapt_readouts as hapt
from factorial_readouts.density import Moments
from factorial_readouts.numerics import new_projection
from factorial_readouts.runtime import State, novelty_scores

from run_deep_and_baselines import (
    PerClassRFDTracker,
    SharedMahalanobisGate,
    exact_wilcoxon_onesided_midrank_p,
    friedman_holm,
    friedman_holm_atomic,
    load_clean_deep_dataset,
    make_projection,
    paired_inference,
    project_relu,
    snap_abs_ties,
)

HAPT_BASES = (0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
SLDA_SENSOR_EXTRA = (100.0, 300.0, 1000.0)
SLDA_SENSOR_BASES = HAPT_BASES + SLDA_SENSOR_EXTRA
RANPAC_FIXED_SENSOR_EXTRA = (100.0, 300.0, 1000.0, 3000.0, 10000.0)
RANPAC_FIXED_SENSOR_BASES = HAPT_BASES + RANPAC_FIXED_SENSOR_EXTRA
THM2_LAMS = HAPT_BASES + (100.0, 300.0, 1000.0)


def tost_equivalence(a: np.ndarray, b: np.ndarray, margin: float = 0.50, n_boot: int = 10000) -> dict:
    """Parametric paired-t and nonparametric Wilcoxon/bootstrap TOST for equivalence within [-margin, +margin] pp."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    mean_d = float(d.mean())
    se_d = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    # Nonparametric exact tie-aware one-sided Wilcoxon TOST over mid-ranks:
    # H01: median <= -margin (d + margin <= 0) vs H02: median >= +margin (d - margin >= 0)
    d_gt = d + margin
    d_lt = d - margin
    nz_gt = d_gt[np.abs(d_gt) > 1e-12]
    nz_lt = d_lt[np.abs(d_lt) > 1e-12]
    if len(nz_gt) == 0 or np.all(nz_gt <= 0):
        p_w1 = 1.0
    elif len(nz_gt) <= 20:
        p_w1 = exact_wilcoxon_onesided_midrank_p(nz_gt, "greater")
    else:
        snapped_gt = np.sign(nz_gt) * snap_abs_ties(np.abs(nz_gt))
        p_w1 = float(stats.wilcoxon(snapped_gt, alternative="greater", method="approx").pvalue)
    if len(nz_lt) == 0 or np.all(nz_lt >= 0):
        p_w2 = 1.0
    elif len(nz_lt) <= 20:
        p_w2 = exact_wilcoxon_onesided_midrank_p(nz_lt, "less")
    else:
        snapped_lt = np.sign(nz_lt) * snap_abs_ties(np.abs(nz_lt))
        p_w2 = float(stats.wilcoxon(snapped_lt, alternative="less", method="approx").pvalue)
    w_tost_p = max(p_w1, p_w2)

    if se_d < 1e-15:
        equiv = (n >= 2) and (abs(mean_d) < margin)
        return {
            "mean_diff": mean_d,
            "se": 0.0,
            "margin": margin,
            "tost_p": 0.0 if equiv else 1.0,
            "ci90": [mean_d, mean_d],
            "equivalent": equiv,
            "shapiro_p": 1.0,
            "wilcoxon_tost_p": w_tost_p,
            "boot_ci90": [mean_d, mean_d],
            "nonparam_equiv": bool(w_tost_p < 0.05),
            "diff_t_stat": 0.0 if (n < 2 or abs(mean_d) <= 1e-12) else None,
            "diff_t_p": 1.0 if (n < 2 or abs(mean_d) <= 1e-12) else 0.0,
            "diff_t_ci95": [mean_d, mean_d],
        }
    df = n - 1
    t1 = (mean_d - (-margin)) / se_d
    p1 = float(1.0 - stats.t.cdf(t1, df))
    t2 = (mean_d - margin) / se_d
    p2 = float(stats.t.cdf(t2, df))
    tcrit90 = float(stats.t.ppf(0.95, df))
    ci90 = [mean_d - tcrit90 * se_d, mean_d + tcrit90 * se_d]
    diff_t_stat = float(mean_d / se_d)
    diff_t_p = float(2.0 * stats.t.sf(abs(diff_t_stat), df))
    tcrit95 = float(stats.t.ppf(0.975, df))
    diff_t_ci95 = [mean_d - tcrit95 * se_d, mean_d + tcrit95 * se_d]

    shapiro_p = float(stats.shapiro(d).pvalue) if (n >= 3 and np.ptp(d) > 1e-12) else 1.0

    rng = np.random.default_rng(20260401)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_means = d[idx].mean(axis=1)
    boot_ci90 = [float(np.quantile(b_means, 0.05)), float(np.quantile(b_means, 0.95))]

    return {
        "mean_diff": mean_d,
        "se": se_d,
        "margin": margin,
        "tost_p": max(p1, p2),
        "ci90": ci90,
        "equivalent": bool(max(p1, p2) < 0.05),
        "shapiro_p": shapiro_p,
        "wilcoxon_tost_p": w_tost_p,
        "boot_ci90": boot_ci90,
        "nonparam_equiv": bool(w_tost_p < 0.05),
        "diff_t_stat": diff_t_stat,
        "diff_t_p": diff_t_p,
        "diff_t_ci95": diff_t_ci95,
    }


# ---------------------------------------------------------------------------
# 1. Exact formal stats on HAPT Confirmation (n=15) & WISDM Held (n=20)
# ---------------------------------------------------------------------------

def run_hapt_confirm_and_prospective_audit() -> dict:
    """Computes:
    (a) Exact Wilcoxon, exact 2^15 permutation, BCa 95% CI, TOST equivalence for
        HAPT confirmation (n=15) Accel, Gyro, AND Fused 18-D.
    (b) Locked-from-dev prospective audit on HAPT confirmation (n=15) comparing
        Exact, FD, Frob-RFD, Pareto 0.25b, Pareto 0.50b, RFD, FD+diag(E), NCM,
        Cosine NCM, RanPAC Global Gram, and Ward.
    (c) 15-schedule HAPT development stability test for the 8-base FD vs RFD grid reversal.
    (d) Clean HAPT width-vs-ridge scaling ablation (p=128->256 vs lambda 10->20).
    """
    proto = json.loads((PUB / "analyses" / "hapt_multimodal" / "protocol.json").read_text(encoding="utf-8"))
    X_tr = np.load(PUB / "data" / "hapt" / "train" / "features.npy")
    y_tr = np.load(PUB / "data" / "hapt" / "train" / "labels.npy")
    X_dev = np.load(PUB / "data" / "hapt" / "development" / "features.npy")
    y_dev = np.load(PUB / "data" / "hapt" / "development" / "labels.npy")
    s_dev = np.load(PUB / "data" / "hapt" / "development" / "subject_ids.npy")
    X_conf = np.load(PUB / "data" / "hapt" / "confirmation" / "features.npy")
    y_conf = np.load(PUB / "data" / "hapt" / "confirmation" / "labels.npy")
    s_conf = np.load(PUB / "data" / "hapt" / "confirmation" / "subject_ids.npy")

    dev_users = sorted(int(u) for u in np.unique(s_dev))
    conf_users = sorted(int(u) for u in np.unique(s_conf))
    seeds3 = tuple(proto["design"]["seeds"])
    delays = tuple(proto["design"]["delays"])

    def eval_hapt_split(cols, X_ev, y_ev, s_ev, users, seeds, p=128, bases=HAPT_BASES, run_baselines=True):
        Xtr_v = X_tr[:, cols]
        Xev_v = X_ev[:, cols]
        d_in = len(cols)
        I_p = np.eye(p, dtype=np.float64)
        alpha_f_ratio = 10.0 / p

        ridge_m = [
            "exact", "exact_beta", "fd", "frob_rfd", "pareto_25", "pareto_50", "rfd",
            "diag_fd", "ranpac_global", "ranpac_fixed", "ranpac_bal_rhs", "slda", "ranpac_wa",
            "ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100", "ward",
        ] if run_baselines else ["exact", "exact_beta", "fd", "rfd"]
        pf_m = ["ncm", "cos_ncm"] if run_baselines else []

        def sensor_grid(m_name):
            if not run_baselines:
                return bases
            if m_name == "slda":
                return bases + SLDA_SENSOR_EXTRA
            if m_name == "ranpac_fixed":
                return bases + RANPAC_FIXED_SENSOR_EXTRA
            return bases

        # per-user, per-seed, per-delay counts
        # store: per_user[u][(m, lam)] -> [arr_c, arr_n, old_c, old_n]
        per_user = {u: {} for u in users}
        per_seed = {sd: {} for sd in seeds}
        for u in users:
            for m in ridge_m:
                for lam in sensor_grid(m):
                    per_user[u][(m, lam)] = [0, 0, 0, 0]
            for m in pf_m:
                per_user[u][(m, 0.0)] = [0, 0, 0, 0]
        for sd in seeds:
            for m in ridge_m:
                for lam in sensor_grid(m):
                    per_seed[sd][(m, lam)] = [0, 0, 0, 0]
            for m in pf_m:
                per_seed[sd][(m, 0.0)] = [0, 0, 0, 0]

        for sd in seeds:
            des = dict(proto["design"])
            des["width"] = p
            plan = hapt.schedule(y_tr, y_ev, s_ev, des, sd)
            warm, warm_cal, offers, eval_ids, old_set, new_set, permanent, arrival = plan
            P = make_projection(sd, p, d_in)
            for d in delays:
                area = Xtr_v[warm]
                mu0 = area.mean(axis=0).astype(np.float32)
                sd0 = area.std(axis=0).astype(np.float32)
                sd0[sd0 < 1e-6] = 1.0
                moments = Moments.empty(d_in, 0.1, 1e-6, class_capacity=len(old_set) + len(new_set))
                slots, cap = des["queries_cap"] * d, des["calibration_capacity"]
                state = State(
                    mu0, sd0, 6.0, moments, None,
                    np.zeros((slots, d_in), np.float32),
                    np.full(slots, -1, np.int64),
                    np.full(slots, -1, np.int64),
                    np.zeros(slots, np.uint8),
                    np.zeros((cap, d_in), np.float32),
                    np.full(cap, -1, np.int64),
                    np.full(cap, -1, np.int64),
                )
                state.add_calibration(state.transform(Xtr_v[warm_cal]), y_tr[warm_cal], warm_cal)
                tracker = PerClassRFDTracker(p=p, rank=4, global_rank=min(p - 1, 20), er_cap=80, seed=sd)

                for ep in range(des["episodes"]):
                    if ep == 0:
                        fit_ids, X_fit_ep = warm, state.transform(Xtr_v[warm])
                    else:
                        due = np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == ep))
                        ids = state.pending_ids[due]
                        positive = ~np.isin(y_tr[ids], permanent)
                        cal_m = (state.pending_calibration[due] != 0) & positive
                        fit_m = (state.pending_calibration[due] == 0) & positive
                        state.add_calibration(state.pending_X[due[cal_m]], y_tr[ids[cal_m]], ids[cal_m])
                        fit_ids, X_fit_ep = ids[fit_m], state.pending_X[due[fit_m]]
                        state.pending_X[due] = 0
                        state.pending_ids[due] = state.pending_due[due] = -1
                        state.pending_calibration[due] = 0
                    labels_ep = y_tr[fit_ids]
                    state.moments.update(X_fit_ep, labels_ep)
                    known = [int(c) for c in state.known.copy()]
                    known_arr = np.array(known, dtype=np.int64)
                    if len(labels_ep):
                        tracker.ingest(project_relu(X_fit_ep.astype(np.float64), P), labels_ep)

                    mom = tracker.build_moments(known)
                    A, At, B, beta = mom["A"], mom["A_tilde"], mom["B"], mom["beta"]

                    elig = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known_arr)
                    cutoff = float(np.quantile(novelty_scores(state, state.calibration_X[elig]), 0.9))
                    ids_e = eval_ids[ep]
                    panel_X = state.transform(Xev_v[ids_e])
                    acc_mask = novelty_scores(state, panel_X) <= cutoff
                    phi_e = project_relu(panel_X.astype(np.float64), P)
                    truth = y_ev[ids_e]
                    subjs = s_ev[ids_e]
                    prim_m = np.array([c in new_set and 0 <= ep - arrival[int(c)] < des["ages"] for c in truth])
                    old_m = np.isin(truth, old_set)

                    old_phi = phi_e[old_m]
                    old_u = subjs[old_m]
                    old_y = truth[old_m]
                    arr_phi = phi_e[prim_m] if np.any(prim_m) else None
                    arr_u = subjs[prim_m] if np.any(prim_m) else None
                    arr_y = truth[prim_m] if np.any(prim_m) else None
                    arr_acc = acc_mask[prim_m] if np.any(prim_m) else None

                    def rec(m_key, lam, W, bias=None):
                        osc = old_phi @ W + (bias[None, :] if bias is not None else 0.0)
                        ok_o = (known_arr[np.argmax(osc, axis=1)] == old_y)
                        for u in users:
                            mu = (old_u == u)
                            per_user[u][(m_key, lam)][2] += int(np.sum(ok_o[mu]))
                            per_user[u][(m_key, lam)][3] += int(np.sum(mu))
                        per_seed[sd][(m_key, lam)][2] += int(np.sum(ok_o))
                        per_seed[sd][(m_key, lam)][3] += len(ok_o)

                        if arr_phi is not None:
                            asc = arr_phi @ W + (bias[None, :] if bias is not None else 0.0)
                            ok_a = (known_arr[np.argmax(asc, axis=1)] == arr_y) & arr_acc
                            for u in users:
                                mu = (arr_u == u)
                                per_user[u][(m_key, lam)][0] += int(np.sum(ok_a[mu]))
                                per_user[u][(m_key, lam)][1] += int(np.sum(mu))
                            per_seed[sd][(m_key, lam)][0] += int(np.sum(ok_a))
                            per_seed[sd][(m_key, lam)][1] += len(ok_a)

                    if run_baselines:
                        ncm_b = -0.5 * np.sum(B * B, axis=0)
                        B_u = B / np.maximum(np.linalg.norm(B, axis=0, keepdims=True), 1e-12)
                        rec("ncm", 0.0, B, ncm_b)
                        rec("cos_ncm", 0.0, B_u, None)

                    for lam in bases:
                        rec("exact", lam, np.linalg.solve(A + lam * I_p, B))
                        rec("exact_beta", lam, np.linalg.solve(A + (lam + beta) * I_p, B))
                        rec("fd", lam, np.linalg.solve(At + lam * I_p, B))
                        rec("rfd", lam, np.linalg.solve(At + (lam + beta) * I_p, B))
                        if run_baselines:
                            rec("frob_rfd", lam, np.linalg.solve(At + (lam + alpha_f_ratio * beta) * I_p, B))
                            rec("pareto_25", lam, np.linalg.solve(At + (lam + 0.25 * beta) * I_p, B))
                            rec("pareto_50", lam, np.linalg.solve(At + (lam + 0.50 * beta) * I_p, B))
                            rec("diag_fd", lam, np.linalg.solve(At + np.diag(mom["diag_E"]) + lam * I_p, B))
                            W_rg = np.linalg.solve(mom["A_global"] + lam * I_p, mom["B_global"])
                            rec("ranpac_global", lam, W_rg)
                            rec("ranpac_fixed", lam, np.linalg.solve(mom["G_raw"] + lam * I_p, mom["B_raw"]))
                            rec("ranpac_bal_rhs", lam, np.linalg.solve(mom["A_global"] + lam * I_p, B))
                            W_slda = np.linalg.solve(mom["Sigma_W"] + lam * I_p, B)
                            b_slda = -0.5 * np.sum(B * W_slda, axis=0)
                            rec("slda", lam, W_slda, b_slda)
                            W_wa = W_rg / np.maximum(np.linalg.norm(W_rg, axis=0, keepdims=True), 1e-12)
                            rec("ranpac_wa", lam, W_wa)
                            cnts = np.maximum(mom["counts"], 1.0)
                            for g_tag, gamma_la in (("ranpac_la_25", 0.25), ("ranpac_la_50", 0.50), ("ranpac_la_75", 0.75), ("ranpac_la_100", 1.00)):
                                rec(g_tag, lam, W_rg * (cnts[None, :] ** (-gamma_la)))
                            rec("ward", lam, np.linalg.solve(mom["A_ward"] + (lam + mom["ward_shift"]) * I_p, B))
                    if run_baselines:
                        for lam_ex in SLDA_SENSOR_EXTRA:
                            W_slda = np.linalg.solve(mom["Sigma_W"] + lam_ex * I_p, B)
                            rec("slda", lam_ex, W_slda, -0.5 * np.sum(B * W_slda, axis=0))
                        for lam_ex in RANPAC_FIXED_SENSOR_EXTRA:
                            rec("ranpac_fixed", lam_ex, np.linalg.solve(mom["G_raw"] + lam_ex * I_p, mom["B_raw"]))

                    queue = offers[ep]
                    free = np.flatnonzero(state.pending_ids < 0)[: len(queue)]
                    cal_n = len(queue) // 4
                    state.pending_X[free] = state.transform(Xtr_v[queue])
                    state.pending_ids[free] = queue
                    state.pending_due[free] = ep + d
                    state.pending_calibration[free[:cal_n]] = 1
                    state.pending_calibration[free[cal_n:]] = 0

        return per_user, per_seed

    out = {"views": {}, "hapt_15seed_stability": {}, "clean_width_vs_ridge": {}}

    for view_name in ("accelerometer", "gyroscope", "fused"):
        cols = proto["feature_columns"][view_name]
        # 1) Tune lambda strictly on dev (5 users, 3 seeds)
        dev_u, _ = eval_hapt_split(cols, X_dev, y_dev, s_dev, dev_users, seeds3, p=128, bases=HAPT_BASES, run_baselines=True)
        # Dev means
        def dev_mean(m, lam):
            qs = [100.0 * dev_u[u][(m, lam)][0] / dev_u[u][(m, lam)][1] for u in dev_users]
            os_ = [100.0 * dev_u[u][(m, lam)][2] / dev_u[u][(m, lam)][3] for u in dev_users]
            return float(np.mean(qs)), float(np.mean(os_))

        _, fd10_old = dev_mean("fd", 10.0)
        floor_old = fd10_old - 1.0
        ridge_m = [
            "exact", "exact_beta", "fd", "frob_rfd", "pareto_25", "pareto_50", "rfd",
            "diag_fd", "ranpac_global", "ranpac_fixed", "ranpac_bal_rhs", "slda", "ranpac_wa",
            "ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100", "ward",
        ]
        locked_lam = {}
        dev_diag = {}
        for m in ridge_m:
            cands = []
            m_grid = SLDA_SENSOR_BASES if m == "slda" else (RANPAC_FIXED_SENSOR_BASES if m == "ranpac_fixed" else HAPT_BASES)
            for lam in m_grid:
                mq, mo = dev_mean(m, lam)
                cands.append((mo >= floor_old, mq, -lam, lam, mo))
            feas = [c for c in cands if c[0]]
            win = max(feas if feas else cands, key=lambda x: (x[1], x[2]))
            locked_lam[m] = win[3]
            dev_diag[m] = {
                "dev_floor_old": floor_old,
                "winner_dev_old": win[4],
                "winner_dev_q": win[1],
                "n_feasible": len(feas),
                "n_total": len(cands),
                "fallback_triggered": bool(len(feas) == 0),
            }
        for m in ("ncm", "cos_ncm"):
            mq_pf, mo_pf = dev_mean(m, 0.0)
            dev_diag[m] = {
                "dev_floor_old": floor_old,
                "winner_dev_old": mo_pf,
                "winner_dev_q": mq_pf,
                "n_feasible": int(mo_pf >= floor_old),
                "n_total": 1,
                "fallback_triggered": False,
                "meets_dev_floor": bool(mo_pf >= floor_old),
                "param_free": True,
            }

        # Dev-locked joint Pareto shift along Theorem 1 undominated frontier kappa >= alpha_F*/beta
        pareto_cands = []
        for pm in ("frob_rfd", "pareto_25", "pareto_50", "rfd"):
            lam = locked_lam[pm]
            mq, mo = dev_mean(pm, lam)
            pareto_cands.append((mo >= floor_old, mq, mo, pm, lam))
        p_feas = [c for c in pareto_cands if c[0]]
        best_p = max(p_feas if p_feas else pareto_cands, key=lambda x: (x[1], x[2]))
        locked_pareto = {"family": best_p[3], "lam": best_p[4]}
        dev_diag["pareto_dev"] = {
            "dev_floor_old": floor_old,
            "winner_dev_old": best_p[2],
            "winner_dev_q": best_p[1],
            "n_feasible": len(p_feas),
            "n_total": len(pareto_cands),
            "fallback_triggered": bool(len(p_feas) == 0),
        }

        # Dev-locked RanPAC-LA (eta*, lam*) using each eta's dev-locked lambda
        la_cands = []
        for gm in ("ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100"):
            lam = locked_lam[gm]
            mq, mo = dev_mean(gm, lam)
            la_cands.append((mo >= floor_old, mq, mo, gm, lam))
        la_feas = [c for c in la_cands if c[0]]
        best_la = max(la_feas if la_feas else la_cands, key=lambda x: (x[1], x[2]))
        locked_la = {"family": best_la[3], "lam": best_la[4]}
        dev_diag["ranpac_la"] = {
            "dev_floor_old": floor_old,
            "winner_dev_old": best_la[2],
            "winner_dev_q": best_la[1],
            "n_feasible": len(la_feas),
            "n_total": len(la_cands),
            "fallback_triggered": bool(len(la_feas) == 0),
        }

        # 2) Evaluate once on HAPT confirmation (n=15)
        conf_u, _ = eval_hapt_split(cols, X_conf, y_conf, s_conf, conf_users, seeds3, p=128, bases=HAPT_BASES, run_baselines=True)

        def u_vec(m, lam):
            q = np.array([100.0 * conf_u[u][(m, lam)][0] / conf_u[u][(m, lam)][1] for u in conf_users])
            o = np.array([100.0 * conf_u[u][(m, lam)][2] / conf_u[u][(m, lam)][3] for u in conf_users])
            return q, o

        # Fixed-penalty confirmation formal stats (lam=0.001 vs lam=10)
        q_ex_w, o_ex_w = u_vec("exact", 0.001)
        q_exb_w, o_exb_w = u_vec("exact_beta", 0.001)
        q_fd_w, o_fd_w = u_vec("fd", 0.001)
        q_rfd_w, o_rfd_w = u_vec("rfd", 0.001)
        q_ex_s, o_ex_s = u_vec("exact", 10.0)
        q_exb_s, o_exb_s = u_vec("exact_beta", 10.0)
        q_fd_s, o_fd_s = u_vec("fd", 10.0)
        q_rfd_s, o_rfd_s = u_vec("rfd", 10.0)

        iq_w = (q_rfd_w - q_fd_w) - (q_exb_w - q_ex_w)
        iq_s = (q_rfd_s - q_fd_s) - (q_exb_s - q_ex_s)
        io_w = (o_rfd_w - o_fd_w) - (o_exb_w - o_ex_w)
        io_s = (o_rfd_s - o_fd_s) - (o_exb_s - o_ex_s)

        fixed_means = {
            "0.001": {
                "exact_q": float(q_ex_w.mean()), "exact_old": float(o_ex_w.mean()),
                "exact_beta_q": float(q_exb_w.mean()), "exact_beta_old": float(o_exb_w.mean()),
                "fd_q": float(q_fd_w.mean()), "fd_old": float(o_fd_w.mean()),
                "rfd_q": float(q_rfd_w.mean()), "rfd_old": float(o_rfd_w.mean()),
                "iq": float(iq_w.mean()), "iold": float(io_w.mean()),
            },
            "10.0": {
                "exact_q": float(q_ex_s.mean()), "exact_old": float(o_ex_s.mean()),
                "exact_beta_q": float(q_exb_s.mean()), "exact_beta_old": float(o_exb_s.mean()),
                "fd_q": float(q_fd_s.mean()), "fd_old": float(o_fd_s.mean()),
                "rfd_q": float(q_rfd_s.mean()), "rfd_old": float(o_rfd_s.mean()),
                "iq": float(iq_s.mean()), "iold": float(io_s.mean()),
            },
        }

        # Locked-from-dev evaluation on n=15 confirmation users
        prosp = {}
        q_vecs, o_vecs = {}, {}
        for m in ridge_m:
            q_vecs[m], o_vecs[m] = u_vec(m, locked_lam[m])
        q_vecs["pareto_dev"], o_vecs["pareto_dev"] = u_vec(locked_pareto["family"], locked_pareto["lam"])
        q_vecs["ranpac_la"], o_vecs["ranpac_la"] = u_vec(locked_la["family"], locked_la["lam"])
        for m in ("ncm", "cos_ncm"):
            q_vecs[m], o_vecs[m] = u_vec(m, 0.0)

        all_disp = [
            "exact", "fd", "frob_rfd", "pareto_25", "pareto_50", "pareto_dev", "rfd",
            "diag_fd", "slda", "ranpac_global", "ranpac_fixed", "ranpac_bal_rhs", "ranpac_wa", "ranpac_la",
            "ward", "ncm", "cos_ncm",
        ]
        for m in all_disp:
            lam_val = locked_pareto["lam"] if m == "pareto_dev" else (locked_la["lam"] if m == "ranpac_la" else locked_lam.get(m, 0.0))
            prosp[m] = {
                "locked_lam": lam_val,
                "locked_family": locked_pareto["family"] if m == "pareto_dev" else (locked_la["family"] if m == "ranpac_la" else m),
                "conf_q_mean": float(q_vecs[m].mean()),
                "conf_q_sd": float(q_vecs[m].std(ddof=1)),
                "conf_old_mean": float(o_vecs[m].mean()),
                "conf_old_sd": float(o_vecs[m].std(ddof=1)),
                "vs_rfd_q": paired_inference(q_vecs[m], q_vecs["rfd"]) if m != "rfd" else None,
                "vs_rfd_old": paired_inference(o_vecs[m], o_vecs["rfd"]) if m != "rfd" else None,
                "vs_exact_q": paired_inference(q_vecs[m], q_vecs["exact"]) if m != "exact" else None,
                "vs_exact_old": paired_inference(o_vecs[m], o_vecs["exact"]) if m != "exact" else None,
            }

        ranpac_la_by_eta = {}
        for m in ("ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100"):
            ranpac_la_by_eta[m] = {
                "locked_lam": locked_lam[m],
                "conf_q_mean": float(q_vecs[m].mean()),
                "conf_q_sd": float(q_vecs[m].std(ddof=1)),
                "conf_old_mean": float(o_vecs[m].mean()),
                "conf_old_sd": float(o_vecs[m].std(ddof=1)),
                "vs_rfd_q": paired_inference(q_vecs[m], q_vecs["rfd"]),
                "vs_exact_q": paired_inference(q_vecs[m], q_vecs["exact"]),
                "vs_exact_old": paired_inference(o_vecs[m], o_vecs["exact"]),
            }

        out["views"][view_name] = {
            "fixed_means": fixed_means,
            "iq_contrast_stats": paired_inference(iq_w, iq_s),
            "io_contrast_stats": paired_inference(io_w, io_s),
            "tost_rfd_vs_exactbeta_q_001": tost_equivalence(q_rfd_w, q_exb_w, margin=0.50),
            "tost_rfd_vs_exactbeta_old_001": tost_equivalence(o_rfd_w, o_exb_w, margin=0.50),
            "tost_rfd_vs_exactbeta_q_10": tost_equivalence(q_rfd_s, q_exb_s, margin=0.50),
            "tost_rfd_vs_exactbeta_old_10": tost_equivalence(o_rfd_s, o_exb_s, margin=0.50),
            "dev_floor_old": floor_old,
            "dev_selection_diagnostics": {m: dev_diag[m] for m in all_disp},
            "locked_pareto": locked_pareto,
            "locked_ranpac_la": locked_la,
            "ranpac_la_by_eta": ranpac_la_by_eta,
            "prospective_locked": prosp,
            "users": conf_users,
            "per_user_q": {m: q_vecs[m].tolist() for m in all_disp},
            "per_user_old": {m: o_vecs[m].tolist() for m in all_disp},
            "friedman_holm_q": friedman_holm_atomic({m: q_vecs[m] for m in all_disp}, reference="rfd"),
            "friedman_holm_old": friedman_holm_atomic({m: o_vecs[m] for m in all_disp}, reference="rfd"),
            "friedman_holm_q_vs_exact": friedman_holm_atomic({m: q_vecs[m] for m in all_disp}, reference="exact"),
            "friedman_holm_old_vs_exact": friedman_holm_atomic({m: o_vecs[m] for m in all_disp}, reference="exact"),
        }
        print(f"[HAPT conf {view_name}] IQ contrast={paired_inference(iq_w, iq_s)['mean_diff']:.2f} (perm p={paired_inference(iq_w, iq_s)['perm_p']:.2e}) | fixed@0.001 IQ={iq_w.mean():+.2f}, IO={io_w.mean():+.2f} | fixed@10 IQ={iq_s.mean():+.2f}, IO={io_s.mean():+.2f}")
        for m in all_disp:
            pr = prosp[m]
            print(f"   {m:15s} lam={str(pr['locked_lam']):5s} | Q={pr['conf_q_mean']:.2f}±{pr['conf_q_sd']:.2f}, old={pr['conf_old_mean']:.2f}±{pr['conf_old_sd']:.2f}")

    # 3) 15-schedule HAPT development stability check (to see if 8-base Gyro reversal holds beyond 3 schedules!)
    seeds15 = tuple(81241 + 10 * i for i in range(15))
    for view_name in ("accelerometer", "gyroscope", "fused"):
        cols = proto["feature_columns"][view_name]
        _, sd_res = eval_hapt_split(cols, X_dev, y_dev, s_dev, dev_users, seeds15, p=128, bases=HAPT_BASES, run_baselines=False)
        # LOSO over 15 schedules: for each held-out schedule, tune FD and RFD on remaining 14 schedules
        deltas_2, deltas_8 = [], []
        for s_hold in seeds15:
            s_train = [s for s in seeds15 if s != s_hold]
            for grid_name, grid, dst in (("2", (0.001, 10.0), deltas_2), ("8", HAPT_BASES, deltas_8)):
                # Floor on retained schedules
                fd10_o = np.mean([100.0 * sd_res[s][("fd", 10.0)][2] / sd_res[s][("fd", 10.0)][3] for s in s_train]) - 1.0
                best_l = {}
                for m in ("fd", "rfd"):
                    cands = []
                    for lam in grid:
                        mq = np.mean([100.0 * sd_res[s][(m, lam)][0] / sd_res[s][(m, lam)][1] for s in s_train])
                        mo = np.mean([100.0 * sd_res[s][(m, lam)][2] / sd_res[s][(m, lam)][3] for s in s_train])
                        cands.append((mo >= fd10_o, mq, -lam, lam))
                    feas = [c for c in cands if c[0]]
                    best_l[m] = max(feas if feas else cands, key=lambda x: (x[1], x[2]))[3]
                q_r = 100.0 * sd_res[s_hold][("rfd", best_l["rfd"])][0] / sd_res[s_hold][("rfd", best_l["rfd"])][1]
                q_f = 100.0 * sd_res[s_hold][("fd", best_l["fd"])][0] / sd_res[s_hold][("fd", best_l["fd"])][1]
                dst.append(q_r - q_f)
        d2 = np.array(deltas_2)
        d8 = np.array(deltas_8)
        out["hapt_15seed_stability"][view_name] = {
            "grid2_mean": float(d2.mean()),
            "grid2_vs_0": paired_inference(d2, np.zeros_like(d2)),
            "grid8_mean": float(d8.mean()),
            "grid8_vs_0": paired_inference(d8, np.zeros_like(d8)),
            "shift_8_minus_2": paired_inference(d8, d2),
        }
        print(f"[HAPT 15-sched {view_name}] 2-base RFD-FD={d2.mean():+.2f} pp, 8-base RFD-FD={d8.mean():+.2f} pp (p={paired_inference(d8, np.zeros_like(d8))['wilcoxon_p']:.4f}), shift={paired_inference(d8, d2)['mean_diff']:+.2f} pp (p={paired_inference(d8, d2)['wilcoxon_p']:.4f})")

    # 4) Clean HAPT width-vs-ridge scaling ablation (p=128 lam=10 -> p=128 lam=20 vs p=256 lam=10) on confirmation n=15
    for view_name in ("gyroscope", "fused"):
        cols = proto["feature_columns"][view_name]
        u128, _ = eval_hapt_split(cols, X_conf, y_conf, s_conf, conf_users, seeds3, p=128, bases=(10.0, 20.0), run_baselines=False)
        u256, _ = eval_hapt_split(cols, X_conf, y_conf, s_conf, conf_users, seeds3, p=256, bases=(10.0,), run_baselines=False)
        q128_10 = np.array([100.0 * u128[u][("exact", 10.0)][0] / u128[u][("exact", 10.0)][1] for u in conf_users])
        q128_20 = np.array([100.0 * u128[u][("exact", 20.0)][0] / u128[u][("exact", 20.0)][1] for u in conf_users])
        q256_10 = np.array([100.0 * u256[u][("exact", 10.0)][0] / u256[u][("exact", 10.0)][1] for u in conf_users])
        out["clean_width_vs_ridge"][view_name] = {
            "q128_10": float(q128_10.mean()),
            "q128_20": float(q128_20.mean()),
            "q256_10": float(q256_10.mean()),
            "ridge_gain_20_vs_10": paired_inference(q128_20, q128_10),
            "width_gain_256_vs_128": paired_inference(q256_10, q128_10),
        }
        print(f"[Clean HAPT width vs ridge {view_name}] p128@10={q128_10.mean():.2f}, p128@20={q128_20.mean():.2f}, p256@10={q256_10.mean():.2f}")

    return out


# ---------------------------------------------------------------------------
# 2. WISDM Held (n=20) formal stats + locked-from-dev prospective audit
# ---------------------------------------------------------------------------

def run_wisdm_stats_and_prospective() -> dict:
    proto = json.loads((PUB / "analyses" / "wisdm_policy" / "protocol.json").read_text(encoding="utf-8"))
    X_fit = np.load(PUB / "data" / "wisdm_phone_gyroscope" / "fit" / "features.npy")
    y_fit = np.load(PUB / "data" / "wisdm_phone_gyroscope" / "fit" / "labels.npy")
    X_dev = np.load(PUB / "data" / "wisdm_phone_gyroscope" / "development" / "features.npy")
    y_dev = np.load(PUB / "data" / "wisdm_phone_gyroscope" / "development" / "labels.npy")
    s_dev = np.load(PUB / "data" / "wisdm_phone_gyroscope" / "development" / "subject_ids.npy")
    X_held = np.load(PUB / "data" / "wisdm_phone_gyroscope" / "held" / "features.npy")
    y_held = np.load(PUB / "data" / "wisdm_phone_gyroscope" / "held" / "labels.npy")
    s_held = np.load(PUB / "data" / "wisdm_phone_gyroscope" / "held" / "subject_ids.npy")

    # Official WISDM held per-person table for exact Wilcoxon / perm / BCa stats
    import csv
    rows = list(csv.DictReader((PUB / "analyses" / "wisdm_policy" / "results" / "held" / "held_participants.csv").open()))
    rows.sort(key=lambda r: int(r["participant"]))
    held_users = [int(r["participant"]) for r in rows]
    fd10_q = np.array([float(r["fd10_q_percent"]) for r in rows])
    fd10_o = np.array([float(r["fd10_old_percent"]) for r in rows])
    rfd10_q = np.array([float(r["two_q_percent"]) for r in rows])
    rfd10_o = np.array([float(r["two_old_percent"]) for r in rows])
    rfd30_q = np.array([float(r["eight_q_percent"]) for r in rows])
    rfd30_o = np.array([float(r["eight_old_percent"]) for r in rows])

    official_stats = {
        "rfd30_vs_rfd10_q": paired_inference(rfd30_q, rfd10_q),
        "rfd30_vs_rfd10_old": paired_inference(rfd30_o, rfd10_o),
        "rfd30_vs_fd10_q": paired_inference(rfd30_q, fd10_q),
        "rfd30_vs_fd10_old": paired_inference(rfd30_o, fd10_o),
        "rfd10_vs_fd10_old": paired_inference(rfd10_o, fd10_o),
    }
    print(f"[WISDM official held n=20] RFD30-RFD10 Q={official_stats['rfd30_vs_rfd10_q']['mean_diff']:+.2f} (p={official_stats['rfd30_vs_rfd10_q']['wilcoxon_p']:.4f}), "
          f"Old vs RFD10={official_stats['rfd30_vs_rfd10_old']['mean_diff']:+.2f} (p={official_stats['rfd30_vs_rfd10_old']['wilcoxon_p']:.4f}), "
          f"Old vs FD10={official_stats['rfd30_vs_fd10_old']['mean_diff']:+.2f} (CI={official_stats['rfd30_vs_fd10_old']['bca_ci95']}, p={official_stats['rfd30_vs_fd10_old']['wilcoxon_p']:.4f})")

    # Locked-from-dev prospective audit on WISDM held n=20 including Pareto shifts & NCM/RanPAC
    # Reuse HAPT schedule engine structure via wisdm_eval
    seeds3 = tuple(proto["design"]["seeds"])
    delays = tuple(proto["design"]["delays"])
    # Eligible dev users (12)
    dev_users = sorted(u for u in np.unique(s_dev) if all(np.sum((s_dev == u) & (y_dev == c)) >= 12 for c in range(6)))

    def eval_wisdm_split(X_ev, y_ev, s_ev, users):
        p = 128
        I_p = np.eye(p, dtype=np.float64)
        af_r = 10.0 / p
        ridge_m = [
            "exact", "fd", "frob_rfd", "pareto_25", "pareto_50", "rfd",
            "diag_fd", "ranpac_global", "ranpac_fixed", "ranpac_bal_rhs", "slda", "ranpac_wa",
            "ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100", "ward",
        ]
        pf_m = ["ncm", "cos_ncm"]
        def w_grid(m_name):
            if m_name == "slda":
                return SLDA_SENSOR_BASES
            if m_name == "ranpac_fixed":
                return RANPAC_FIXED_SENSOR_BASES
            return HAPT_BASES
        per_u = {u: {**{(m, lam): [0, 0, 0, 0] for m in ridge_m for lam in w_grid(m)}, **{(m, 0.0): [0, 0, 0, 0] for m in pf_m}} for u in users}
        des = dict(proto["design"])
        for sd in seeds3:
            plan = hapt.schedule(y_fit, y_ev, s_ev, des, sd)
            warm, warm_cal, offers, eval_ids, old_set, new_set, permanent, arrival = plan
            P = new_projection(sd, p, 9)
            for d in delays:
                area = X_fit[warm]
                mu0 = area.mean(axis=0).astype(np.float32)
                sd0 = area.std(axis=0).astype(np.float32)
                sd0[sd0 < 1e-6] = 1.0
                moments = Moments.empty(9, 0.1, 1e-6, class_capacity=len(old_set) + len(new_set))
                slots, cap = des["queries_cap"] * d, des["calibration_capacity"]
                state = State(
                    mu0, sd0, 6.0, moments, None,
                    np.zeros((slots, 9), np.float32),
                    np.full(slots, -1, np.int64),
                    np.full(slots, -1, np.int64),
                    np.zeros(slots, np.uint8),
                    np.zeros((cap, 9), np.float32),
                    np.full(cap, -1, np.int64),
                    np.full(cap, -1, np.int64),
                )
                state.add_calibration(state.transform(X_fit[warm_cal]), y_fit[warm_cal], warm_cal)
                tracker = PerClassRFDTracker(p=p, rank=4, global_rank=20, er_cap=80, seed=sd)
                for ep in range(des["episodes"]):
                    if ep == 0:
                        fit_ids, X_fit_ep = warm, state.transform(X_fit[warm])
                    else:
                        due = np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == ep))
                        ids = state.pending_ids[due]
                        positive = ~np.isin(y_fit[ids], permanent)
                        cal_m = (state.pending_calibration[due] != 0) & positive
                        fit_m = (state.pending_calibration[due] == 0) & positive
                        state.add_calibration(state.pending_X[due[cal_m]], y_fit[ids[cal_m]], ids[cal_m])
                        fit_ids, X_fit_ep = ids[fit_m], state.pending_X[due[fit_m]]
                        state.pending_X[due] = 0
                        state.pending_ids[due] = state.pending_due[due] = -1
                        state.pending_calibration[due] = 0
                    labels_ep = y_fit[fit_ids]
                    state.moments.update(X_fit_ep, labels_ep)
                    known = [int(c) for c in state.known.copy()]
                    known_arr = np.array(known, dtype=np.int64)
                    if len(labels_ep):
                        tracker.ingest(project_relu(X_fit_ep.astype(np.float64), P), labels_ep)
                    mom = tracker.build_moments(known)
                    A, At, B, beta = mom["A"], mom["A_tilde"], mom["B"], mom["beta"]
                    elig = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known_arr)
                    cutoff = float(np.quantile(novelty_scores(state, state.calibration_X[elig]), 0.9))
                    ids_e = eval_ids[ep]
                    panel_X = state.transform(X_ev[ids_e])
                    acc_mask = novelty_scores(state, panel_X) <= cutoff
                    phi_e = project_relu(panel_X.astype(np.float64), P)
                    truth = y_ev[ids_e]
                    subjs = s_ev[ids_e]
                    prim_m = np.array([c in new_set and 0 <= ep - arrival[int(c)] < des["ages"] for c in truth])
                    old_m = np.isin(truth, old_set)
                    old_phi, old_u, old_y = phi_e[old_m], subjs[old_m], truth[old_m]
                    arr_phi = phi_e[prim_m] if np.any(prim_m) else None
                    arr_u = subjs[prim_m] if np.any(prim_m) else None
                    arr_y = truth[prim_m] if np.any(prim_m) else None
                    arr_acc = acc_mask[prim_m] if np.any(prim_m) else None

                    def rec(mk, lam, W, bias=None):
                        ok_o = (known_arr[np.argmax(old_phi @ W + (bias[None, :] if bias is not None else 0.0), axis=1)] == old_y)
                        for u in users:
                            mu = (old_u == u)
                            per_u[u][(mk, lam)][2] += int(np.sum(ok_o[mu])); per_u[u][(mk, lam)][3] += int(np.sum(mu))
                        if arr_phi is not None:
                            ok_a = (known_arr[np.argmax(arr_phi @ W + (bias[None, :] if bias is not None else 0.0), axis=1)] == arr_y) & arr_acc
                            for u in users:
                                mu = (arr_u == u)
                                per_u[u][(mk, lam)][0] += int(np.sum(ok_a[mu])); per_u[u][(mk, lam)][1] += int(np.sum(mu))

                    rec("ncm", 0.0, B, -0.5 * np.sum(B * B, axis=0))
                    rec("cos_ncm", 0.0, B / np.maximum(np.linalg.norm(B, axis=0, keepdims=True), 1e-12))
                    cnts = np.maximum(mom["counts"], 1.0)
                    for lam in HAPT_BASES:
                        rec("exact", lam, np.linalg.solve(A + lam * I_p, B))
                        rec("fd", lam, np.linalg.solve(At + lam * I_p, B))
                        rec("frob_rfd", lam, np.linalg.solve(At + (lam + af_r * beta) * I_p, B))
                        rec("pareto_25", lam, np.linalg.solve(At + (lam + 0.25 * beta) * I_p, B))
                        rec("pareto_50", lam, np.linalg.solve(At + (lam + 0.50 * beta) * I_p, B))
                        rec("rfd", lam, np.linalg.solve(At + (lam + beta) * I_p, B))
                        rec("diag_fd", lam, np.linalg.solve(At + np.diag(mom["diag_E"]) + lam * I_p, B))
                        W_rg = np.linalg.solve(mom["A_global"] + lam * I_p, mom["B_global"])
                        rec("ranpac_global", lam, W_rg)
                        rec("ranpac_fixed", lam, np.linalg.solve(mom["G_raw"] + lam * I_p, mom["B_raw"]))
                        rec("ranpac_bal_rhs", lam, np.linalg.solve(mom["A_global"] + lam * I_p, B))
                        W_slda = np.linalg.solve(mom["Sigma_W"] + lam * I_p, B)
                        rec("slda", lam, W_slda, -0.5 * np.sum(B * W_slda, axis=0))
                        rec("ranpac_wa", lam, W_rg / np.maximum(np.linalg.norm(W_rg, axis=0, keepdims=True), 1e-12))
                        for g_tag, gamma_la in (("ranpac_la_25", 0.25), ("ranpac_la_50", 0.50), ("ranpac_la_75", 0.75), ("ranpac_la_100", 1.00)):
                            rec(g_tag, lam, W_rg * (cnts[None, :] ** (-gamma_la)))
                        rec("ward", lam, np.linalg.solve(mom["A_ward"] + (lam + mom["ward_shift"]) * I_p, B))
                    for lam_ex in SLDA_SENSOR_EXTRA:
                        W_slda = np.linalg.solve(mom["Sigma_W"] + lam_ex * I_p, B)
                        rec("slda", lam_ex, W_slda, -0.5 * np.sum(B * W_slda, axis=0))
                    for lam_ex in RANPAC_FIXED_SENSOR_EXTRA:
                        rec("ranpac_fixed", lam_ex, np.linalg.solve(mom["G_raw"] + lam_ex * I_p, mom["B_raw"]))

                    queue = offers[ep]
                    free = np.flatnonzero(state.pending_ids < 0)[: len(queue)]
                    cal_n = len(queue) // 4
                    state.pending_X[free] = state.transform(X_fit[queue])
                    state.pending_ids[free] = queue
                    state.pending_due[free] = ep + d
                    state.pending_calibration[free[:cal_n]] = 1
                    state.pending_calibration[free[cal_n:]] = 0
        return per_u

    dev_u = eval_wisdm_split(X_dev, y_dev, s_dev, dev_users)
    fd10_old = float(np.mean([100.0 * dev_u[u][("fd", 10.0)][2] / dev_u[u][("fd", 10.0)][3] for u in dev_users])) - 1.0
    ridge_m = [
        "exact", "fd", "frob_rfd", "pareto_25", "pareto_50", "rfd",
        "diag_fd", "ranpac_global", "ranpac_fixed", "ranpac_bal_rhs", "slda", "ranpac_wa",
        "ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100", "ward",
    ]
    locked = {}
    dev_diag = {}
    for m in ridge_m:
        cands = []
        m_grid = SLDA_SENSOR_BASES if m == "slda" else (RANPAC_FIXED_SENSOR_BASES if m == "ranpac_fixed" else HAPT_BASES)
        for lam in m_grid:
            mq = float(np.mean([100.0 * dev_u[u][(m, lam)][0] / dev_u[u][(m, lam)][1] for u in dev_users]))
            mo = float(np.mean([100.0 * dev_u[u][(m, lam)][2] / dev_u[u][(m, lam)][3] for u in dev_users]))
            cands.append((mo >= fd10_old, mq, -lam, lam, mo))
        feas = [c for c in cands if c[0]]
        win = max(feas if feas else cands, key=lambda x: (x[1], x[2]))
        locked[m] = win[3]
        dev_diag[m] = {
            "dev_floor_old": fd10_old,
            "winner_dev_old": win[4],
            "winner_dev_q": win[1],
            "n_feasible": len(feas),
            "n_total": len(cands),
            "fallback_triggered": bool(len(feas) == 0),
        }
    for m in ("ncm", "cos_ncm"):
        mq_pf = float(np.mean([100.0 * dev_u[u][(m, 0.0)][0] / dev_u[u][(m, 0.0)][1] for u in dev_users]))
        mo_pf = float(np.mean([100.0 * dev_u[u][(m, 0.0)][2] / dev_u[u][(m, 0.0)][3] for u in dev_users]))
        dev_diag[m] = {
            "dev_floor_old": fd10_old,
            "winner_dev_old": mo_pf,
            "winner_dev_q": mq_pf,
            "n_feasible": int(mo_pf >= fd10_old),
            "n_total": 1,
            "fallback_triggered": False,
            "meets_dev_floor": bool(mo_pf >= fd10_old),
            "param_free": True,
        }

    # Dev-locked Pareto (Theorem 1 frontier kappa >= alpha_F*/beta) & RanPAC-LA
    p_cands = []
    for pm in ("frob_rfd", "pareto_25", "pareto_50", "rfd"):
        lam = locked[pm]
        mq = float(np.mean([100.0 * dev_u[u][(pm, lam)][0] / dev_u[u][(pm, lam)][1] for u in dev_users]))
        mo = float(np.mean([100.0 * dev_u[u][(pm, lam)][2] / dev_u[u][(pm, lam)][3] for u in dev_users]))
        p_cands.append((mo >= fd10_old, mq, mo, pm, lam))
    p_feas = [c for c in p_cands if c[0]]
    bp = max(p_feas if p_feas else p_cands, key=lambda x: (x[1], x[2]))
    locked_pareto = {"family": bp[3], "lam": bp[4]}
    dev_diag["pareto_dev"] = {
        "dev_floor_old": fd10_old,
        "winner_dev_old": bp[2],
        "winner_dev_q": bp[1],
        "n_feasible": len(p_feas),
        "n_total": len(p_cands),
        "fallback_triggered": bool(len(p_feas) == 0),
    }

    la_cands = []
    for gm in ("ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100"):
        lam = locked[gm]
        mq = float(np.mean([100.0 * dev_u[u][(gm, lam)][0] / dev_u[u][(gm, lam)][1] for u in dev_users]))
        mo = float(np.mean([100.0 * dev_u[u][(gm, lam)][2] / dev_u[u][(gm, lam)][3] for u in dev_users]))
        la_cands.append((mo >= fd10_old, mq, mo, gm, lam))
    la_feas = [c for c in la_cands if c[0]]
    bla = max(la_feas if la_feas else la_cands, key=lambda x: (x[1], x[2]))
    locked_la = {"family": bla[3], "lam": bla[4]}
    dev_diag["ranpac_la"] = {
        "dev_floor_old": fd10_old,
        "winner_dev_old": bla[2],
        "winner_dev_q": bla[1],
        "n_feasible": len(la_feas),
        "n_total": len(la_cands),
        "fallback_triggered": bool(len(la_feas) == 0),
    }

    held_u = eval_wisdm_split(X_held, y_held, s_held, held_users)
    q_vecs, o_vecs, prosp = {}, {}, {}
    for m in ridge_m:
        q_vecs[m] = np.array([100.0 * held_u[u][(m, locked[m])][0] / held_u[u][(m, locked[m])][1] for u in held_users])
        o_vecs[m] = np.array([100.0 * held_u[u][(m, locked[m])][2] / held_u[u][(m, locked[m])][3] for u in held_users])
    q_vecs["pareto_dev"] = np.array([100.0 * held_u[u][(locked_pareto["family"], locked_pareto["lam"])][0] / held_u[u][(locked_pareto["family"], locked_pareto["lam"])][1] for u in held_users])
    o_vecs["pareto_dev"] = np.array([100.0 * held_u[u][(locked_pareto["family"], locked_pareto["lam"])][2] / held_u[u][(locked_pareto["family"], locked_pareto["lam"])][3] for u in held_users])
    q_vecs["ranpac_la"] = np.array([100.0 * held_u[u][(locked_la["family"], locked_la["lam"])][0] / held_u[u][(locked_la["family"], locked_la["lam"])][1] for u in held_users])
    o_vecs["ranpac_la"] = np.array([100.0 * held_u[u][(locked_la["family"], locked_la["lam"])][2] / held_u[u][(locked_la["family"], locked_la["lam"])][3] for u in held_users])
    for m in ("ncm", "cos_ncm"):
        q_vecs[m] = np.array([100.0 * held_u[u][(m, 0.0)][0] / held_u[u][(m, 0.0)][1] for u in held_users])
        o_vecs[m] = np.array([100.0 * held_u[u][(m, 0.0)][2] / held_u[u][(m, 0.0)][3] for u in held_users])

    all_disp = [
        "exact", "fd", "frob_rfd", "pareto_25", "pareto_50", "pareto_dev", "rfd",
        "diag_fd", "slda", "ranpac_global", "ranpac_fixed", "ranpac_bal_rhs", "ranpac_wa", "ranpac_la",
        "ward", "ncm", "cos_ncm",
    ]
    for m in all_disp:
        lam_val = locked_pareto["lam"] if m == "pareto_dev" else (locked_la["lam"] if m == "ranpac_la" else locked.get(m, 0.0))
        prosp[m] = {
            "locked_lam": lam_val,
            "locked_family": locked_pareto["family"] if m == "pareto_dev" else (locked_la["family"] if m == "ranpac_la" else m),
            "held_q_mean": float(q_vecs[m].mean()),
            "held_old_mean": float(o_vecs[m].mean()),
            "vs_rfd_q": paired_inference(q_vecs[m], q_vecs["rfd"]) if m != "rfd" else None,
            "vs_rfd_old": paired_inference(o_vecs[m], o_vecs["rfd"]) if m != "rfd" else None,
            "vs_exact_q": paired_inference(q_vecs[m], q_vecs["exact"]) if m != "exact" else None,
            "vs_exact_old": paired_inference(o_vecs[m], o_vecs["exact"]) if m != "exact" else None,
        }
        print(f"   [WISDM held locked] {m:14s} lam={str(prosp[m]['locked_lam']):5s} | Q={prosp[m]['held_q_mean']:.2f}, old={prosp[m]['held_old_mean']:.2f}")

    return {
        "official_stats": official_stats,
        "dev_floor_old": fd10_old,
        "dev_selection_diagnostics": {m: dev_diag[m] for m in all_disp},
        "locked_pareto": locked_pareto,
        "locked_ranpac_la": locked_la,
        "prospective_locked": prosp,
        "users": held_users,
        "per_user_q": {m: q_vecs[m].tolist() for m in all_disp},
        "per_user_old": {m: o_vecs[m].tolist() for m in all_disp},
        "friedman_holm_q": friedman_holm_atomic({m: q_vecs[m] for m in all_disp}, "rfd"),
        "friedman_holm_old": friedman_holm_atomic({m: o_vecs[m] for m in all_disp}, "rfd"),
        "friedman_holm_q_vs_exact": friedman_holm_atomic({m: q_vecs[m] for m in all_disp}, "exact"),
        "friedman_holm_old_vs_exact": friedman_holm_atomic({m: o_vecs[m] for m in all_disp}, "exact"),
    }


# ---------------------------------------------------------------------------
# 3. Theorem 2 Tightened Bounds + Theorem 3 Spectral Audit
# ---------------------------------------------------------------------------

def group_distinct_eigenspaces(
    evals: np.ndarray, c_phi: np.ndarray, c_b: np.ndarray, eig_tol: float = 1e-10
) -> tuple[np.ndarray, np.ndarray]:
    """Group sorted eigenvalues into distinct eigenspaces P_l (0 <= rho_1 < ... < rho_M)
    by summing a_l = sum_{i in group} (v_i^T phi)(v_i^T b) within relative tolerance eig_tol."""
    ev = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    prod = np.asarray(c_phi, dtype=np.float64) * np.asarray(c_b, dtype=np.float64)
    if len(ev) == 0:
        return ev, prod
    rhos = []
    a_grp = []
    cur_vals = [float(ev[0])]
    cur_a = float(prod[0])
    for i in range(1, len(ev)):
        ref = cur_vals[0]
        if abs(float(ev[i]) - ref) <= eig_tol * max(1.0, abs(ref)):
            cur_vals.append(float(ev[i]))
            cur_a += float(prod[i])
        else:
            rhos.append(float(np.mean(cur_vals)))
            a_grp.append(cur_a)
            cur_vals = [float(ev[i])]
            cur_a = float(prod[i])
    rhos.append(float(np.mean(cur_vals)))
    a_grp.append(cur_a)
    return np.array(rhos, dtype=np.float64), np.array(a_grp, dtype=np.float64)


def run_theory_audits() -> dict:
    """
    (a) Theorem 2 Loewner + W00-aware dual-regime bound vs basic bound across
        all 8 penalties on HAPT dev (n=72 admitted positive-correction episodes), plus
        empirical alpha_W*/beta ratio.
    (b) Theorem 3 (Unconditional Endpoint-Sign + Abel Tail-Sum TP2 + Cauchy-Schwarz
        Remark across t0 in {0.001, 1.0, 10.0, 100.0}) audit on HAPT Accel/Gyro
        and Clean CIFAR-100.
    """
    proto = json.loads((PUB / "analyses" / "hapt_multimodal" / "protocol.json").read_text(encoding="utf-8"))
    X_tr = np.load(PUB / "data" / "hapt" / "train" / "features.npy")
    y_tr = np.load(PUB / "data" / "hapt" / "train" / "labels.npy")
    X_dev = np.load(PUB / "data" / "hapt" / "development" / "features.npy")
    y_dev = np.load(PUB / "data" / "hapt" / "development" / "labels.npy")
    s_dev = np.load(PUB / "data" / "hapt" / "development" / "subject_ids.npy")
    seeds3 = tuple(proto["design"]["seeds"])
    delays = tuple(proto["design"]["delays"])
    I_p = np.eye(128, dtype=np.float64)
    CS_T0_GRID = (0.001, 1.0, 10.0, 100.0)

    thm2_out = {}
    thm3_out = {}

    def audit_query_theorem3(A, phi, b, t0=0.001, evals=None, evecs=None, eig_tol=1e-10, sign_tol=1e-14):
        """Returns crossing counts & Theorem 3 certificates for one (phi, b) pair
        using distinct-eigenspace grouping matching Theorem 3 (0 <= rho_1 < ... < rho_M)."""
        if evals is None:
            evals, evecs = np.linalg.eigh(A)
        evals = np.maximum(evals, 0.0)
        c_phi = evecs.T @ phi
        c_b = evecs.T @ b
        rhos, a_l = group_distinct_eigenspaces(evals, c_phi, c_b, eig_tol=eig_tol)
        nz = a_l[np.abs(a_l) > sign_tol]
        s_raw = int(np.sum(np.sign(nz[:-1]) != np.sign(nz[1:]))) if len(nz) > 1 else 0
        atilde = a_l / (rhos + t0)
        T_k = np.cumsum(atilde[::-1])[::-1]
        T_nz = T_k[np.abs(T_k) > sign_tol]
        s_tail = int(np.sum(np.sign(T_nz[:-1]) != np.sign(T_nz[1:]))) if len(T_nz) > 1 else 0
        S_k = np.cumsum(a_l)
        S_nz = S_k[np.abs(S_k) > sign_tol]
        s_pref = int(np.sum(np.sign(S_nz[:-1]) != np.sign(S_nz[1:]))) if len(S_nz) > 1 else 0

        # Eigendecomposition-free PSD Cauchy-Schwarz matrix certificate across t0 grid
        dot_inf = float(phi @ b)
        mat_certs = {}
        for t_cs in CS_T0_GRID:
            w_eig = evals / (evals + t_cs)
            mat_rhs = math.sqrt(max(float(np.sum(w_eig * c_phi * c_phi)), 0.0) * max(float(np.sum(w_eig * c_b * c_b)), 0.0))
            mat_certs[t_cs] = bool(abs(dot_inf) > mat_rhs)

        t_grid = np.geomspace(t0, 1e4, 200)
        m_vals = (1.0 / (rhos[:, None] + t_grid[None, :])).T @ a_l
        sgn = np.sign(m_vals)
        sgn_nz = sgn[sgn != 0]
        n_cross = int(np.sum(sgn_nz[:-1] != sgn_nz[1:])) if len(sgn_nz) > 1 else 0
        m0 = float(m_vals[0])
        odd_test_pos = bool((m0 * dot_inf) < 0.0)
        return s_raw, s_tail, s_pref, mat_certs, n_cross, odd_test_pos

    for view_name in ("accelerometer", "gyroscope"):
        cols = proto["feature_columns"][view_name]
        Xtr_v, Xev_v = X_tr[:, cols], X_dev[:, cols]
        rec_lam = {lam: {"actual": [], "old_bound": [], "loewner_bound": [], "w00_bound": [], "dual_bound": [], "alpha_w_ratio": []} for lam in THM2_LAMS}
        q_stats = {"n": 0, "s_raw_le1": 0, "s_tail_eq0": 0, "s_tail_le1": 0, "s_pref_eq0": 0,
                   "mat_cert": {t_cs: 0 for t_cs in CS_T0_GRID},
                   "c0": 0, "c1": 0, "c_odd_multi": 0, "c_even_multi": 0,
                   "tp": 0, "fp": 0, "tn": 0, "fn": 0, "tail_s_med": []}

        des = dict(proto["design"])
        for sd in seeds3:
            plan = hapt.schedule(y_tr, y_dev, s_dev, des, sd)
            warm, warm_cal, offers, eval_ids, old_set, new_set, permanent, arrival = plan
            P = new_projection(sd, 128, len(cols))
            for d in delays:
                area = Xtr_v[warm]
                mu0 = area.mean(axis=0).astype(np.float32)
                sd0 = area.std(axis=0).astype(np.float32)
                sd0[sd0 < 1e-6] = 1.0
                moments = Moments.empty(len(cols), 0.1, 1e-6, class_capacity=len(old_set) + len(new_set))
                slots, cap = des["queries_cap"] * d, des["calibration_capacity"]
                state = State(
                    mu0, sd0, 6.0, moments, None,
                    np.zeros((slots, len(cols)), np.float32),
                    np.full(slots, -1, np.int64),
                    np.full(slots, -1, np.int64),
                    np.zeros(slots, np.uint8),
                    np.zeros((cap, len(cols)), np.float32),
                    np.full(cap, -1, np.int64),
                    np.full(cap, -1, np.int64),
                )
                state.add_calibration(state.transform(Xtr_v[warm_cal]), y_tr[warm_cal], warm_cal)
                tracker = PerClassRFDTracker(p=128, rank=4, global_rank=20, er_cap=80, seed=sd)

                for ep in range(des["episodes"]):
                    if ep == 0:
                        fit_ids, X_fit_ep = warm, state.transform(Xtr_v[warm])
                    else:
                        due = np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == ep))
                        ids = state.pending_ids[due]
                        positive = ~np.isin(y_tr[ids], permanent)
                        cal_m = (state.pending_calibration[due] != 0) & positive
                        fit_m = (state.pending_calibration[due] == 0) & positive
                        state.add_calibration(state.pending_X[due[cal_m]], y_tr[ids[cal_m]], ids[cal_m])
                        fit_ids, X_fit_ep = ids[fit_m], state.pending_X[due[fit_m]]
                        state.pending_X[due] = 0
                        state.pending_ids[due] = state.pending_due[due] = -1
                        state.pending_calibration[due] = 0
                    labels_ep = y_tr[fit_ids]
                    state.moments.update(X_fit_ep, labels_ep)
                    known = [int(c) for c in state.known.copy()]
                    known_arr = np.array(known, dtype=np.int64)
                    known_set = set(known)
                    if len(labels_ep):
                        tracker.ingest(project_relu(X_fit_ep.astype(np.float64), P), labels_ep)

                    mom = tracker.build_moments(known)
                    A, At, E, B, beta = mom["A"], mom["A_tilde"], mom["E"], mom["B"], mom["beta"]
                    elig = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known_arr)
                    cutoff = float(np.quantile(novelty_scores(state, state.calibration_X[elig]), 0.9))
                    ids_e = eval_ids[ep]
                    panel_X = state.transform(Xev_v[ids_e])
                    acc_mask = novelty_scores(state, panel_X) <= cutoff
                    phi_e = project_relu(panel_X.astype(np.float64), P)
                    truth = y_dev[ids_e]
                    prim_m = np.array([c in new_set and 0 <= ep - arrival[int(c)] < des["ages"] for c in truth])
                    admitted_arr = [c for c in new_set if (0 <= ep - arrival[int(c)] < des["ages"]) and (int(c) in known_set)]

                    if admitted_arr and beta > 1e-12:
                        norm_E = float(np.linalg.norm(E, 2))
                        norm_B = float(np.linalg.norm(B, 2))
                        for lam in THM2_LAMS:
                            W00 = np.linalg.solve(A + lam * I_p, B)
                            W01 = np.linalg.solve(A + (lam + beta) * I_p, B)
                            W10 = np.linalg.solve(At + lam * I_p, B)
                            W11 = np.linalg.solve(At + (lam + beta) * I_p, B)
                            act = float(np.linalg.norm((W11 - W10) - (W01 - W00), 2))
                            old_b = (beta * norm_E * (2 * lam + beta) / (lam ** 2 * (lam + beta) ** 2)) * norm_B
                            loew_b = (beta / (lam * (lam + beta))) * norm_B
                            w00_b = (beta * norm_E / (lam * (lam + beta))) * (norm_B / (lam + beta) + float(np.linalg.norm(W00, 2)))
                            dual_b = min(old_b, loew_b, w00_b)
                            assert act <= dual_b + 1e-9, (act, dual_b)
                            aw = float(np.sum(W00 * (E @ W00)) / max(np.sum(W00 * W00), 1e-15))
                            rec_lam[lam]["actual"].append(act)
                            rec_lam[lam]["old_bound"].append(old_b)
                            rec_lam[lam]["loewner_bound"].append(loew_b)
                            rec_lam[lam]["w00_bound"].append(w00_b)
                            rec_lam[lam]["dual_bound"].append(dual_b)
                            rec_lam[lam]["alpha_w_ratio"].append(aw / beta)

                    elig_q = prim_m & acc_mask & np.isin(truth, known_arr)
                    if np.any(elig_q):
                        evals, evecs = np.linalg.eigh(A)
                        W00_t0 = np.linalg.solve(A + 0.001 * I_p, B)
                        c2j = {c: j for j, c in enumerate(known)}
                        for phi, c_raw in zip(phi_e[elig_q], truth[elig_q]):
                            c = int(c_raw)
                            sc_q = phi @ W00_t0
                            jc = c2j[c]
                            sc_r = sc_q.copy()
                            sc_r[jc] = -np.inf
                            jr = int(np.argmax(sc_r))
                            b_con = B[:, jc] - B[:, jr]
                            sr, st, sp, mc_map, nc, opos = audit_query_theorem3(A, phi, b_con, 0.001, evals, evecs)
                            q_stats["n"] += 1
                            q_stats["s_raw_le1"] += int(sr <= 1)
                            q_stats["s_tail_eq0"] += int(st == 0)
                            q_stats["s_tail_le1"] += int(st <= 1)
                            q_stats["s_pref_eq0"] += int(sp == 0)
                            for t_cs in CS_T0_GRID:
                                q_stats["mat_cert"][t_cs] += int(mc_map[t_cs])
                            q_stats["tail_s_med"].append(st)
                            if nc == 0: q_stats["c0"] += 1
                            elif nc == 1: q_stats["c1"] += 1
                            elif nc % 2 == 1: q_stats["c_odd_multi"] += 1
                            else: q_stats["c_even_multi"] += 1
                            has_rev = nc >= 1
                            if opos and has_rev: q_stats["tp"] += 1
                            elif opos and not has_rev: q_stats["fp"] += 1
                            elif (not opos) and (not has_rev): q_stats["tn"] += 1
                            else: q_stats["fn"] += 1

                    queue = offers[ep]
                    free = np.flatnonzero(state.pending_ids < 0)[: len(queue)]
                    cal_n = len(queue) // 4
                    state.pending_X[free] = state.transform(Xtr_v[queue])
                    state.pending_ids[free] = queue
                    state.pending_due[free] = ep + d
                    state.pending_calibration[free[:cal_n]] = 1
                    state.pending_calibration[free[cal_n:]] = 0

        thm2_out[view_name] = {}
        for lam in THM2_LAMS:
            r = rec_lam[lam]
            act_m = float(np.median(r["actual"]))
            old_m = float(np.median(r["old_bound"]))
            dual_m = float(np.median(r["dual_bound"]))
            thm2_out[view_name][str(lam)] = {
                "n_ep": len(r["actual"]),
                "actual_med": act_m,
                "old_bound_med": old_m,
                "loewner_bound_med": float(np.median(r["loewner_bound"])),
                "w00_bound_med": float(np.median(r["w00_bound"])),
                "dual_bound_med": dual_m,
                "old_ratio": old_m / max(act_m, 1e-15),
                "dual_ratio": dual_m / max(act_m, 1e-15),
                "tightening_factor": old_m / max(dual_m, 1e-15),
                "alpha_w_over_beta_med": float(np.median(r["alpha_w_ratio"])),
            }
        # Record empirical adjacent log-log slopes across the full diagnostic grid
        slopes_map = {}
        for i_s in range(len(THM2_LAMS) - 1):
            la, lb = THM2_LAMS[i_s], THM2_LAMS[i_s + 1]
            va = thm2_out[view_name][str(la)]["actual_med"]
            vb = thm2_out[view_name][str(lb)]["actual_med"]
            slopes_map[f"{la}->{lb}"] = float(math.log(vb / va) / math.log(lb / la))
        thm2_out[view_name]["loglog_slopes"] = slopes_map
        n_q = max(q_stats["n"], 1)
        tp, fp, tn, fn = q_stats["tp"], q_stats["fp"], q_stats["tn"], q_stats["fn"]
        prec = tp / max(tp + fp, 1)
        rec_v = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-15)
        mcc_den = math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
        mcc = (tp * tn - fp * fn) / mcc_den
        thm3_out[view_name] = {
            "n_queries": q_stats["n"],
            "s_raw_le1_pct": 100.0 * q_stats["s_raw_le1"] / n_q,
            "s_tail_eq0_pct": 100.0 * q_stats["s_tail_eq0"] / n_q,
            "s_tail_le1_pct": 100.0 * q_stats["s_tail_le1"] / n_q,
            "s_pref_eq0_pct": 100.0 * q_stats["s_pref_eq0"] / n_q,
            "mat_cert_pct": 100.0 * q_stats["mat_cert"][0.001] / n_q,
            "mat_cert_by_t0_pct": {str(t_cs): 100.0 * q_stats["mat_cert"][t_cs] / n_q for t_cs in CS_T0_GRID},
            "tail_s_median": float(np.median(q_stats["tail_s_med"])),
            "c0_pct": 100.0 * q_stats["c0"] / n_q,
            "c1_pct": 100.0 * q_stats["c1"] / n_q,
            "c_odd_multi_pct": 100.0 * q_stats["c_odd_multi"] / n_q,
            "c_even_multi_pct": 100.0 * q_stats["c_even_multi"] / n_q,
            "precision_pct": 100.0 * prec,
            "recall_pct": 100.0 * rec_v,
            "f1_pct": 100.0 * f1,
            "mcc": float(mcc),
        }
        print(f"[Thm2 {view_name} @0.001] actual={thm2_out[view_name]['0.001']['actual_med']:.2f}, basic={thm2_out[view_name]['0.001']['old_bound_med']:.1f}, dual={thm2_out[view_name]['0.001']['dual_bound_med']:.1f} | alpha_W*/beta(@1.0)={thm2_out[view_name]['1.0']['alpha_w_over_beta_med']:.3f}")
        print(f"[Thm3 {view_name}] n={q_stats['n']} | s_raw<=1: {thm3_out[view_name]['s_raw_le1_pct']:.2f}% | Abel s_tail==0: {thm3_out[view_name]['s_tail_eq0_pct']:.2f}%, s_tail<=1: {thm3_out[view_name]['s_tail_le1_pct']:.2f}% | mat_cert(t0): {thm3_out[view_name]['mat_cert_by_t0_pct']} | Endpoint Prec={thm3_out[view_name]['precision_pct']:.2f}%, Rec={thm3_out[view_name]['recall_pct']:.2f}%, MCC={thm3_out[view_name]['mcc']:.3f}")

    # Also audit Theorem 3 on Clean CIFAR-100 / DINOv2 (first 2 held seeds, delay=4, p=128)
    ds_c100 = load_clean_deep_dataset("cifar100_dinov2")
    X_tr_c, y_tr_c, X_ev_c, y_ev_c = ds_c100["X_tr"], ds_c100["y_tr"], ds_c100["X_held"], ds_c100["y_held"]
    cq = {"n": 0, "s_raw_le1": 0, "s_tail_eq0": 0, "s_tail_le1": 0, "s_pref_eq0": 0,
          "mat_cert": {t_cs: 0 for t_cs in CS_T0_GRID},
          "c0": 0, "c1": 0, "c_odd_multi": 0, "c_even_multi": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0, "tail_s_med": []}
    for sd in (201, 202):
        rng = np.random.Generator(np.random.PCG64(sd))
        perm_c = rng.permutation(np.unique(y_tr_c))
        old_c, arr_c, with_c = perm_c[:20].tolist(), perm_c[20:80].tolist(), perm_c[80:100].tolist()
        arr_st = {c: (2 if i < 20 else (5 if i < 40 else 8)) for i, c in enumerate(arr_c)}
        pools = {int(c): rng.permutation(np.flatnonzero(y_tr_c == c)) for c in perm_c}
        ptr = {int(c): 0 for c in perm_c}
        wf_X = np.vstack([X_tr_c[pools[c][:2]] for c in old_c])
        wf_y = np.array([c for c in old_c for _ in range(2)], np.int64)
        wc_X = np.vstack([X_tr_c[pools[c][2:4]] for c in old_c])
        wc_y = np.array([c for c in old_c for _ in range(2)], np.int64)
        for c in old_c:
            ptr[c] = 4
        mu0 = wf_X.mean(axis=0); sd0 = np.where(wf_X.std(axis=0) < 1e-6, 1.0, wf_X.std(axis=0))
        sc = lambda X: np.clip((X - mu0) / sd0, -6.0, 6.0)
        P = make_projection(sd, 128, 384)
        gate = SharedMahalanobisGate(384, cal_cap=64, q=0.90)
        tracker = PerClassRFDTracker(p=128, rank=4, global_rank=40, er_cap=200, seed=sd)
        gate.add_fit(sc(wf_X), wf_y); gate.add_cal(sc(wc_X), wc_y)
        tracker.ingest(project_relu(sc(wf_X), P), wf_y)
        ev_p = {int(c): rng.permutation(np.flatnonzero(y_ev_c == c))[:4] for c in perm_c}
        pending = []
        with_set = set(with_c)
        for ep in range(20):
            due = [it for it in pending if it[0] == ep]
            pending = [it for it in pending if it[0] > ep]
            fz_l, fp_l, fy_l, cz_l, cy_l = [], [], [], [], []
            for _, is_cal, xz, xphi, yc in due:
                if yc in with_set: continue
                if is_cal: cz_l.append(xz); cy_l.append(yc)
                else: fz_l.append(xz); fp_l.append(xphi); fy_l.append(yc)
            if fy_l:
                gate.add_fit(np.stack(fz_l), np.array(fy_l, np.int64))
                tracker.ingest(np.stack(fp_l), np.array(fy_l, np.int64))
            if cz_l: gate.add_cal(np.stack(cz_l), np.array(cy_l, np.int64))
            known = sorted(tracker.slots.keys()); known_set = set(known)
            mom = tracker.build_moments(known)
            A, B = mom["A"], mom["B"]
            admitted_arr = [c for c in arr_c if (0 <= ep - arr_st[c] <= 11) and (c in known_set)]
            if admitted_arr and ep in (8, 12, 16, 19):
                evals, evecs = np.linalg.eigh(A)
                W00_t0 = np.linalg.solve(A + 0.001 * I_p, B)
                c2j = {c: j for j, c in enumerate(known)}
                for c in admitted_arr:
                    ez = sc(X_ev_c[ev_p[c]])
                    ephi = project_relu(ez, P)
                    mask = gate.accept(ez, known_set)
                    for phi in ephi[mask]:
                        sc_q = phi @ W00_t0; jc = c2j[c]
                        sc_r = sc_q.copy(); sc_r[jc] = -np.inf
                        jr = int(np.argmax(sc_r))
                        sr, st, sp, mc_map, nc, opos = audit_query_theorem3(A, phi, B[:, jc] - B[:, jr], 0.001, evals, evecs)
                        cq["n"] += 1; cq["s_raw_le1"] += int(sr <= 1); cq["s_tail_eq0"] += int(st == 0)
                        cq["s_tail_le1"] += int(st <= 1); cq["s_pref_eq0"] += int(sp == 0)
                        for t_cs in CS_T0_GRID:
                            cq["mat_cert"][t_cs] += int(mc_map[t_cs])
                        cq["tail_s_med"].append(st)
                        if nc == 0: cq["c0"] += 1
                        elif nc == 1: cq["c1"] += 1
                        elif nc % 2 == 1: cq["c_odd_multi"] += 1
                        else: cq["c_even_multi"] += 1
                        has_rev = nc >= 1
                        if opos and has_rev: cq["tp"] += 1
                        elif opos and not has_rev: cq["fp"] += 1
                        elif (not opos) and (not has_rev): cq["tn"] += 1
                        else: cq["fn"] += 1
            cand_cls = list(old_c) + [c for c in arr_c if arr_st[c] <= ep] + list(with_c)
            for idx_q in range(32):
                avail = [c for c in cand_cls if ptr[c] < len(pools[c])]
                if not avail:
                    break
                c = int(rng.choice(avail))
                row = pools[c][ptr[c]]; ptr[c] += 1
                xz = sc(X_tr_c[row]); pending.append((ep + 4, idx_q < 8, xz, project_relu(xz[None, :], P)[0], c))

    n_q = max(cq["n"], 1)
    tp, fp, tn, fn = cq["tp"], cq["fp"], cq["tn"], cq["fn"]
    prec = tp / max(tp + fp, 1); rec_v = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-15)
    mcc = (tp * tn - fp * fn) / math.sqrt(max((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1))
    thm3_out["cifar100_dinov2"] = {
        "n_queries": cq["n"], "s_raw_le1_pct": 100.0 * cq["s_raw_le1"] / n_q,
        "s_tail_eq0_pct": 100.0 * cq["s_tail_eq0"] / n_q, "s_tail_le1_pct": 100.0 * cq["s_tail_le1"] / n_q,
        "s_pref_eq0_pct": 100.0 * cq["s_pref_eq0"] / n_q,
        "mat_cert_pct": 100.0 * cq["mat_cert"][0.001] / n_q,
        "mat_cert_by_t0_pct": {str(t_cs): 100.0 * cq["mat_cert"][t_cs] / n_q for t_cs in CS_T0_GRID},
        "tail_s_median": float(np.median(cq["tail_s_med"])),
        "c0_pct": 100.0 * cq["c0"] / n_q, "c1_pct": 100.0 * cq["c1"] / n_q,
        "c_odd_multi_pct": 100.0 * cq["c_odd_multi"] / n_q, "c_even_multi_pct": 100.0 * cq["c_even_multi"] / n_q,
        "precision_pct": 100.0 * prec, "recall_pct": 100.0 * rec_v, "f1_pct": 100.0 * f1, "mcc": float(mcc),
    }
    print(f"[Thm3 CIFAR100] n={cq['n']} | s_raw<=1: {thm3_out['cifar100_dinov2']['s_raw_le1_pct']:.2f}% | Abel s_tail<=1: {thm3_out['cifar100_dinov2']['s_tail_le1_pct']:.2f}% | mat_cert(t0): {thm3_out['cifar100_dinov2']['mat_cert_by_t0_pct']} | Prec={thm3_out['cifar100_dinov2']['precision_pct']:.2f}%, Rec={thm3_out['cifar100_dinov2']['recall_pct']:.2f}%, MCC={thm3_out['cifar100_dinov2']['mcc']:.3f}")

    return {"theorem2_bounds": thm2_out, "theorem3_spectral": thm3_out}


# ---------------------------------------------------------------------------
# 4. Stochastic & Bursty Delays + Insertion-Order Sensitivity (Proposition 1)
# ---------------------------------------------------------------------------

def run_stochastic_delay_and_order_sensitivity() -> dict:
    """Tests Constant vs Geometric vs Bursty batch delays on deduplicated CIFAR-100/DINOv2
    (100 held seeds) and measures:
      - E[G], E[A_H], E[Q], Cov(G, A_H), mean & peak pending queue length (Little's Law vs extreme value)
      - Insertion-order variance across 20 random permutations of delayed fitting receipts:
        Exact/RanPAC/NCM = 0.0000 (permutation-invariant) vs FD/Frob-RFD/RFD > 0!
    """
    ds = load_clean_deep_dataset("cifar100_dinov2")
    X_tr, y_tr, X_ev, y_ev = ds["X_tr"], ds["y_tr"], ds["X_held"], ds["y_held"]
    I_p = np.eye(128, dtype=np.float64)
    af_r = 10.0 / 128.0

    regimes = [
        ("const_4", "const", 4),
        ("geom_mean4", "geom", 4),
        ("bursty_4", "bursty", 4),
        ("const_8", "const", 8),
        ("geom_mean8", "geom", 8),
        ("bursty_8", "bursty", 8),
    ]
    out_regimes = {}
    seeds = tuple(range(301, 401))  # 100 held seeds for low-SE stochastic/bursty estimates

    for r_name, kind, param in regimes:
        Gs, AHs, Qs, Q_rfd_s, q_means, q_peaks, q_ss_means, q_ss_peaks = [], [], [], [], [], [], [], []
        qt_means, qt_peaks = [], []
        realized_B = []
        for sd in seeds:
            rng = np.random.Generator(np.random.PCG64(sd))
            perm_c = rng.permutation(np.unique(y_tr))
            old_c, arr_c, with_c = perm_c[:20].tolist(), perm_c[20:80].tolist(), perm_c[80:100].tolist()
            arr_st = {c: (2 if i < 20 else (5 if i < 40 else 8)) for i, c in enumerate(arr_c)}
            pools = {int(c): rng.permutation(np.flatnonzero(y_tr == c)) for c in perm_c}
            ptr = {int(c): 0 for c in perm_c}
            wf_X = np.vstack([X_tr[pools[c][:2]] for c in old_c])
            wf_y = np.array([c for c in old_c for _ in range(2)], np.int64)
            wc_X = np.vstack([X_tr[pools[c][2:4]] for c in old_c])
            wc_y = np.array([c for c in old_c for _ in range(2)], np.int64)
            for c in old_c: ptr[c] = 4
            mu0 = wf_X.mean(axis=0); sd0 = np.where(wf_X.std(axis=0) < 1e-6, 1.0, wf_X.std(axis=0))
            sc = lambda X: np.clip((X - mu0) / sd0, -6.0, 6.0)
            P = make_projection(sd, 128, 384)
            gate = SharedMahalanobisGate(384, cal_cap=64, q=0.90)
            tracker = PerClassRFDTracker(p=128, rank=4, global_rank=40, er_cap=200, seed=sd)
            gate.add_fit(sc(wf_X), wf_y); gate.add_cal(sc(wc_X), wc_y)
            tracker.ingest(project_relu(sc(wf_X), P), wf_y)
            ev_p = {int(c): rng.permutation(np.flatnonzero(y_ev == c))[:4] for c in perm_c}
            ev_z = {c: sc(X_ev[ev_p[c]]) for c in ev_p}
            ev_phi = {c: project_relu(ev_z[c], P) for c in ev_p}
            pending = []
            with_set = set(with_c)
            if kind == "bursty":
                # Matches mean inter-batch interval mu=param (discrete residual wait 5.875 for mu=4, 11.25 for mu=8).
                # Note: for param=8, b_lo=2 and b_hi=26 are both even and cur starts at -200 (even), so all release
                # episodes fall on even indices (fixed even-parity release clock across all 100 seeds).
                b_lo = max(1, param // 4)
                b_hi = 3 * param + b_lo
                release_eps = set()
                cur = -200
                post_burnin = False
                while cur < 80:
                    b_draw = b_lo if rng.random() < 0.75 else b_hi
                    if post_burnin:
                        realized_B.append(b_draw)
                    cur += b_draw
                    if cur > 0:
                        post_burnin = True
                        release_eps.add(cur)
                release_sorted = sorted(release_eps)

            c_N = {c: 0 for c in arr_c}; c_H = {c: 0 for c in arr_c}
            c_Cex = {c: 0 for c in arr_c}; c_Crfd = {c: 0 for c in arr_c}
            qlens = []         # true post-enqueue pending buffer occupancy (peak buffer requirement)
            qlens_trough = []  # post-delivery trough occupancy

            for ep in range(20):
                due = [it for it in pending if it[0] <= ep]
                pending = [it for it in pending if it[0] > ep]
                qlens_trough.append(len(pending))
                fz_l, fp_l, fy_l, cz_l, cy_l = [], [], [], [], []
                for _, is_cal, xz, xphi, yc in due:
                    if yc in with_set: continue
                    if is_cal: cz_l.append(xz); cy_l.append(yc)
                    else: fz_l.append(xz); fp_l.append(xphi); fy_l.append(yc)
                if fy_l:
                    gate.add_fit(np.stack(fz_l), np.array(fy_l, np.int64))
                    tracker.ingest(np.stack(fp_l), np.array(fy_l, np.int64))
                if cz_l: gate.add_cal(np.stack(cz_l), np.array(cy_l, np.int64))

                known = sorted(tracker.slots.keys()); known_arr = np.array(known, np.int64); known_set = set(known)
                mom = tracker.build_moments(known)
                W_ex = np.linalg.solve(mom["A"] + 10.0 * I_p, mom["B"])
                W_rfd = np.linalg.solve(mom["A_tilde"] + (10.0 + mom["beta"]) * I_p, mom["B"])

                for c in arr_c:
                    if 0 <= ep - arr_st[c] <= 11:
                        n_c = len(ev_phi[c])
                        c_N[c] += n_c
                        if c in known_set:
                            acc = gate.accept(ev_z[c], known_set)
                            c_H[c] += int(np.sum(acc))
                            p_ex = known_arr[np.argmax(ev_phi[c] @ W_ex, axis=1)]
                            p_rfd = known_arr[np.argmax(ev_phi[c] @ W_rfd, axis=1)]
                            c_Cex[c] += int(np.sum((p_ex == c) & acc))
                            c_Crfd[c] += int(np.sum((p_rfd == c) & acc))

                cand_cls = list(old_c) + [c for c in arr_c if arr_st[c] <= ep] + list(with_c)
                for idx_q in range(32):
                    avail = [c for c in cand_cls if ptr[c] < len(pools[c])]
                    if not avail:
                        break
                    c = int(rng.choice(avail))
                    row = pools[c][ptr[c]]; ptr[c] += 1
                    xz = sc(X_tr[row]); xphi = project_relu(xz[None, :], P)[0]
                    if kind == "const":
                        due_ep = ep + param
                    elif kind == "geom":
                        due_ep = ep + int(rng.geometric(1.0 / param))
                    else:
                        nxt = [r_ep for r_ep in release_sorted if r_ep > ep]
                        due_ep = nxt[0] if nxt else 99
                    pending.append((due_ep, idx_q < 8, xz, xphi, c))
                qlens.append(len(pending))

            c_H_cnt = np.array([c_H[c] for c in arr_c], dtype=np.float64)
            c_N_cnt = np.array([max(c_N[c], 1) for c in arr_c], dtype=np.float64)
            c_C_cnt = np.array([c_Cex[c] for c in arr_c], dtype=np.float64)
            g_c = c_H_cnt / c_N_cnt
            q_c = c_C_cnt / c_N_cnt
            qr_c = np.array([c_Crfd[c] for c in arr_c], dtype=np.float64) / c_N_cnt
            Gs.append(100.0 * float(g_c.mean()))
            Qs.append(100.0 * float(q_c.mean()))
            Q_rfd_s.append(100.0 * float(qr_c.mean()))
            h_tot = float(np.sum(c_H_cnt))
            AHs.append(100.0 * float(np.sum(c_C_cnt) / h_tot) if h_tot > 0 else float("nan"))
            q_means.append(float(np.mean(qlens)))
            q_peaks.append(float(np.max(qlens)))
            q_ss_means.append(float(np.mean(qlens[8:])))
            q_ss_peaks.append(float(np.max(qlens[8:])))
            qt_means.append(float(np.mean(qlens_trough)))
            qt_peaks.append(float(np.max(qlens_trough)))

        G_arr, AH_arr, Q_arr = np.array(Gs), np.array(AHs), np.array(Qs)
        pos_mask = np.isfinite(AH_arr)
        ah_mean = float(np.mean(AH_arr[pos_mask])) if np.any(pos_mask) else 0.0
        ah_sd = float(np.std(AH_arr[pos_mask], ddof=1)) if np.sum(pos_mask) > 1 else 0.0
        cov_ga = float(np.mean(Q_arr[pos_mask]) - (np.mean(G_arr[pos_mask]) * ah_mean / 100.0)) if np.any(pos_mask) else 0.0
        b_cv = float(np.std(realized_B, ddof=1) / np.mean(realized_B)) if realized_B else None
        out_regimes[r_name] = {
            "n_seeds": len(seeds),
            "n_pos_G": int(np.sum(pos_mask)),
            "cv_B_realized": b_cv,
            "G_mean": float(G_arr.mean()), "G_sd": float(G_arr.std(ddof=1)),
            "G_se": float(G_arr.std(ddof=1) / math.sqrt(len(seeds))),
            "AH_mean": ah_mean, "AH_sd": ah_sd,
            "Q_exact_mean": float(Q_arr.mean()), "Q_exact_sd": float(Q_arr.std(ddof=1)),
            "Q_rfd_mean": float(np.mean(Q_rfd_s)),
            "cov_G_AH_pp": cov_ga,
            "queue_mean": float(np.mean(q_means)),
            "queue_peak_mean": float(np.mean(q_peaks)),
            "peak_to_mean_ratio": float(np.mean(q_peaks) / max(np.mean(q_means), 1e-9)),
            "queue_ss_mean": float(np.mean(q_ss_means)),
            "queue_ss_peak_mean": float(np.mean(q_ss_peaks)),
            "ss_peak_to_mean_ratio": float(np.mean(q_ss_peaks) / max(np.mean(q_ss_means), 1e-9)),
            "trough_mean": float(np.mean(qt_means)),
            "trough_peak_mean": float(np.mean(qt_peaks)),
        }
        print(f"[Delay {r_name:10s}] n+={int(np.sum(pos_mask))}/{len(seeds)} G={G_arr.mean():.2f}±{G_arr.std(ddof=1)/math.sqrt(len(seeds)):.2f}%(SE), A_H={ah_mean:.2f}%, Q={Q_arr.mean():.2f}% (Cov={cov_ga:+.3f}pp) | Post-enq mean={np.mean(q_means):.1f}, peak={np.mean(q_peaks):.1f} ({np.mean(q_peaks)/np.mean(q_means):.2f}x) | SS(ep8-19) mean={np.mean(q_ss_means):.1f}, peak={np.mean(q_ss_peaks):.1f} ({np.mean(q_ss_peaks)/np.mean(q_ss_means):.2f}x)" + (f" | CV_B={b_cv:.2f}" if b_cv else ""))

    # Insertion-order sensitivity across 20 random permutations of the exact same fitting set (CIFAR-100)
    rng0 = np.random.Generator(np.random.PCG64(777))
    cls20 = rng0.choice(np.unique(y_tr), size=20, replace=False)
    X_sub_l, y_sub_l, X_ev_l, y_ev_l = [], [], [], []
    for c in cls20:
        idx_t = rng0.permutation(np.flatnonzero(y_tr == c))[:25]
        idx_e = rng0.permutation(np.flatnonzero(y_ev == c))[:20]
        X_sub_l.append(X_tr[idx_t]); y_sub_l.append(np.full(len(idx_t), c, np.int64))
        X_ev_l.append(X_ev[idx_e]); y_ev_l.append(np.full(len(idx_e), c, np.int64))
    X_sub = np.vstack(X_sub_l); y_sub = np.concatenate(y_sub_l)
    X_eva = np.vstack(X_ev_l); y_eva = np.concatenate(y_ev_l)
    mu0 = X_sub.mean(axis=0); sd0 = np.where(X_sub.std(axis=0) < 1e-6, 1.0, X_sub.std(axis=0))
    P = make_projection(777, 128, 384)
    phi_sub = project_relu(np.clip((X_sub - mu0) / sd0, -6.0, 6.0), P)
    phi_eva = project_relu(np.clip((X_eva - mu0) / sd0, -6.0, 6.0), P)
    known = sorted(int(c) for c in cls20); known_arr = np.array(known, np.int64)

    order_acc = {k: [] for k in ("exact", "fd_001", "frob_001", "rfd_001", "fd_10", "frob_10", "rfd_10")}
    betas_perm = []
    for perm_i in range(20):
        rp = np.random.default_rng(1000 + perm_i).permutation(len(y_sub))
        tr = PerClassRFDTracker(p=128, rank=4, global_rank=20, er_cap=50, seed=perm_i)
        tr.ingest(phi_sub[rp], y_sub[rp])
        mom = tr.build_moments(known)
        A, At, B, beta = mom["A"], mom["A_tilde"], mom["B"], mom["beta"]
        betas_perm.append(beta)
        for name, W in (
            ("exact", np.linalg.solve(A + 10.0 * I_p, B)),
            ("fd_001", np.linalg.solve(At + 0.001 * I_p, B)),
            ("frob_001", np.linalg.solve(At + (0.001 + af_r * beta) * I_p, B)),
            ("rfd_001", np.linalg.solve(At + (0.001 + beta) * I_p, B)),
            ("fd_10", np.linalg.solve(At + 10.0 * I_p, B)),
            ("frob_10", np.linalg.solve(At + (10.0 + af_r * beta) * I_p, B)),
            ("rfd_10", np.linalg.solve(At + (10.0 + beta) * I_p, B)),
        ):
            pred = known_arr[np.argmax(phi_eva @ W, axis=1)]
            order_acc[name].append(100.0 * float(np.mean(pred == y_eva)))

    order_summary = {
        "beta_mean": float(np.mean(betas_perm)),
        "beta_sd": float(np.std(betas_perm, ddof=1)),
        "beta_cv_pct": float(100.0 * np.std(betas_perm, ddof=1) / np.mean(betas_perm)),
        "acc_by_method": {
            k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)), "range": float(np.ptp(v))}
            for k, v in order_acc.items()
        },
    }
    print(f"[Order sensitivity 20 perms] beta CV={order_summary['beta_cv_pct']:.2f}% | "
          f"Exact sd={order_summary['acc_by_method']['exact']['sd']:.4f}, "
          f"FD@0.001 sd={order_summary['acc_by_method']['fd_001']['sd']:.2f} (range {order_summary['acc_by_method']['fd_001']['range']:.2f}pp), "
          f"Frob@0.001 sd={order_summary['acc_by_method']['frob_001']['sd']:.2f}, "
          f"RFD@10 sd={order_summary['acc_by_method']['rfd_10']['sd']:.2f}")
    return {"regimes": out_regimes, "order_sensitivity": order_summary}


# ---------------------------------------------------------------------------
# 5. Woodbury vs Dense CPU Wall-Clock Scaling + FP64/FP32/FP16 Storage Curves
# ---------------------------------------------------------------------------

def run_woodbury_and_precision_scaling() -> dict:
    """Actual single-thread CPU benchmark of Dense O(p^3) vs Woodbury O(p(Kr)^2 + (Kr)^3)
    for solving (U U^T + gamma I_p) W = B across ranks r in {4, 8, 16}, plus exact
    FP64/FP32/FP16 storage crossover thresholds.
    """
    rng = np.random.default_rng(2026)
    rows = []
    for r in (4, 8, 16):
        for p in (128, 512, 1024, 2048):
            for K in (5, 16, 40, 80):
                m = K * r
                U = rng.normal(0.0, 0.1, size=(p, m))
                B = rng.normal(0.0, 1.0, size=(p, K))
                gamma = 1.5
                A_tilde = U @ U.T
                I_p = np.eye(p, dtype=np.float64)
                I_m = np.eye(m, dtype=np.float64)

                n_rep = 15 if p <= 512 else (6 if p == 1024 else 3)
                W_dense = np.linalg.solve(A_tilde + gamma * I_p, B)
                UtB = U.T @ B
                C = gamma * I_m + U.T @ U
                W_wood = (B - U @ np.linalg.solve(C, UtB)) / gamma
                rel_err = float(np.linalg.norm(W_dense - W_wood, "fro") / max(np.linalg.norm(W_dense, "fro"), 1e-12))
                assert rel_err < 1e-10, rel_err

                t0 = time.perf_counter()
                for _ in range(n_rep):
                    _ = np.linalg.solve(A_tilde + gamma * I_p, B)
                t_dense_ms = 1000.0 * (time.perf_counter() - t0) / n_rep

                t0 = time.perf_counter()
                for _ in range(n_rep):
                    utb = U.T @ B
                    cmat = gamma * I_m + U.T @ U
                    _ = (B - U @ np.linalg.solve(cmat, utb)) / gamma
                t_wood_ms = 1000.0 * (time.perf_counter() - t0) / n_rep

                rows.append({
                    "p": p, "K": K, "r": r, "Kr": m,
                    "dense_ms": t_dense_ms, "woodbury_ms": t_wood_ms,
                    "speedup": t_dense_ms / max(t_wood_ms, 1e-9),
                    "rel_err": rel_err,
                })
                if r == 4 or (p >= 1024 and K in (5, 16, 40)):
                    print(f"[Woodbury r={r:2d}, p={p:4d}, K={K:2d}, Kr={m:4d}] dense={t_dense_ms:6.2f} ms, woodbury={t_wood_ms:6.2f} ms, speedup={t_dense_ms/t_wood_ms:5.2f}x")

    prec_thresholds = []
    for p in (128, 1024):
        for r in (4, 8, 16):
            rfd_slot_fp64 = 8 * p * (r + 1) + 24
            rfd_slot_fp32 = 4 * p * (r + 1) + 24
            prec_thresholds.append({
                "p": p, "r": r,
                "fp64_rfd_vs_fp64_replay_N_per_K": rfd_slot_fp64 / (8 * p + 1),
                "fp64_rfd_vs_fp32_replay_N_per_K": rfd_slot_fp64 / (4 * p + 1),
                "fp64_rfd_vs_fp16_replay_N_per_K": rfd_slot_fp64 / (2 * p + 1),
                "fp32_rfd_vs_fp32_replay_N_per_K": rfd_slot_fp32 / (4 * p + 1),
                "global_gram_crossover_K": (p + 1) / (2.0 * r),
            })

    return {"woodbury_timing": rows, "precision_thresholds": prec_thresholds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--woodbury-only", action="store_true", help="Refresh only the Woodbury timing block on an idle CPU.")
    ap.add_argument("--sensors-only", action="store_true", help="Refresh only HAPT and WISDM sensor audits.")
    ap.add_argument("--refresh-core", action="store_true", help="Refresh HAPT, WISDM, and Theorem 2/3 audits while preserving idle-CPU Woodbury timings and stochastic delays.")
    args = ap.parse_args()

    out_path = OUT / "sensor_stats_and_realism.json"
    with threadpool_limits(limits=1):
        if args.woodbury_only and out_path.exists():
            results = json.loads(out_path.read_text(encoding="utf-8"))
            results["woodbury_and_precision"] = run_woodbury_and_precision_scaling()
        elif args.sensors_only and out_path.exists():
            results = json.loads(out_path.read_text(encoding="utf-8"))
            results["hapt"] = run_hapt_confirm_and_prospective_audit()
            results["wisdm"] = run_wisdm_stats_and_prospective()
        elif args.refresh_core and out_path.exists():
            results = json.loads(out_path.read_text(encoding="utf-8"))
            results["hapt"] = run_hapt_confirm_and_prospective_audit()
            results["wisdm"] = run_wisdm_stats_and_prospective()
            results["theory_audits"] = run_theory_audits()
        else:
            results = {}
            results["hapt"] = run_hapt_confirm_and_prospective_audit()
            results["wisdm"] = run_wisdm_stats_and_prospective()
            results["theory_audits"] = run_theory_audits()
            results["stochastic_delays"] = run_stochastic_delay_and_order_sensitivity()
            results["woodbury_and_precision"] = run_woodbury_and_precision_scaling()

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
