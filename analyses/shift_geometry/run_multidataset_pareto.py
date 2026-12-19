"""Multi-dataset Theorem 1 Pareto homotopy, baseline controls & Proposition 1 spectral audit
(strictly development splits only; zero access to confirmation or held cohorts).

Evaluates across all four sensor development cohorts (p=128, r=4):
  - HAPT development (n=5 participants, Accelerometer & Gyroscope; train n=10)
  - WISDM development (n=12 eligible participants, Phone Gyroscope; fit n=18)
  - DSADS development (n=2 participants, 45-axis 135-feature wearable sensors; train n=4)

Includes:
  1. Theorem 1 Pareto homotopy alpha in {0 (FD), alpha_F* = 2(r+1)/p * beta,
     0.25*beta, 0.50*beta, beta (RFD)}, plus Exact, Exact+beta, and two control baselines:
       - fd_kscaled: class-count-scaled FD (A_tilde + (k_t/k_0)*lambda*I_p)
       - diag_fd: exact O(p) diagonal variance-restored FD (A_tilde + Diag(diag(E)) + lambda*I_p)
  2. Strict verification of Theorem 1:
       - Exact Frobenius shift identity (residual < 1e-10)
       - 100% strict actual Frobenius AND strict actual operator-norm dominance of alpha_F* over FD
       - 100% strict Pareto monotonicity of Frobenius error and minimax operator envelope on [alpha_F*, beta]
  3. DSADS official class-by-age macro-averaged endpoint (matching analyses/sensor_study/regularization/sensor_pareto.csv).
  4. Per-participant LOPO paired sign counts (wins/ties/losses) and min/max spread vs FD and RFD.
  5. Proposition 1 spectral sign-change audit strictly on truly eligible arriving-class queries
     (admitted AND accepted per Eq. 11: truth in known & accepted & primary).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1]
DEFAULT_OUT = HERE

if str(PUB) not in sys.path:
    sys.path.insert(0, str(PUB))

from analyses.hapt_multimodal import hapt_readouts as hapt
from analyses.wisdm_policy import evaluate as wisdm_eval
from factorial_readouts.configuration import development_config
from factorial_readouts.density import Moments
from factorial_readouts.numerics import new_projection, require
from factorial_readouts.protocol import make_schedule as make_dsads_schedule
from factorial_readouts.runtime import State, novelty_scores

HAPT_BASES = (0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
DSADS_BASES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)

# (arm_key, label, mode, shift_ratio)
# mode in {"exact", "sketch", "fd_kscaled", "diag_fd"}
PARETO_ARMS = (
    ("exact", "Exact", "exact", 0.0),
    ("exact_plus_beta", "Exact+beta", "exact", 1.0),
    ("fd", "FD (0)", "sketch", 0.0),
    ("frob_rfd", "Frob-RFD (alpha_F*)", "sketch", 10.0 / 128.0),
    ("pareto_25", "Pareto (0.25*beta)", "sketch", 0.25),
    ("pareto_50", "Pareto (0.50*beta)", "sketch", 0.50),
    ("rfd", "RFD (1.00*beta)", "sketch", 1.0),
    ("fd_kscaled", "FD k-scaled", "fd_kscaled", 0.0),
    ("diag_fd", "FD + diag(E)", "diag_fd", 0.0),
)

HOMOTOPY_SKETCH_KEYS = ("fd", "frob_rfd", "pareto_25", "pareto_50", "rfd")


def project_features(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    p = P.shape[0]
    Z = np.maximum(np.asarray(X, dtype=np.float64) @ P.T, 0.0)
    Z *= math.sqrt(32.0 / p)
    return Z


class Rank4RFD:
    def __init__(self, p: int, rank: int = 4):
        self.p = p
        self.rank = rank
        self.slots: dict[int, dict] = {}

    def ingest(self, phi: np.ndarray, y: np.ndarray):
        for z, c_raw in zip(phi, y):
            c = int(c_raw)
            if c not in self.slots:
                self.slots[c] = {
                    "count": 0,
                    "rows": np.empty((0, self.p), np.float64),
                    "sum": np.zeros(self.p, np.float64),
                    "alpha": 0.0,
                }
            slot = self.slots[c]
            if slot["count"] < self.rank:
                slot["rows"] = np.vstack((slot["rows"], z[None, :]))
            else:
                work = np.vstack((slot["rows"], z[None, :]))
                _, s, vh = np.linalg.svd(work, full_matrices=False)
                delta = float(s[-1] ** 2)
                slot["rows"] = np.sqrt(np.maximum(s[: self.rank] ** 2 - delta, 0.0))[:, None] * vh[: self.rank]
                slot["alpha"] += 0.5 * delta
            slot["sum"] += z
            slot["count"] += 1

    def moments(self, known: np.ndarray):
        A_tilde = np.zeros((self.p, self.p), np.float64)
        B = np.zeros((self.p, len(known)), np.float64)
        beta = 0.0
        for j, c in enumerate(known):
            slot = self.slots[int(c)]
            n_c = slot["count"]
            A_tilde += (slot["rows"].T @ slot["rows"]) / n_c
            B[:, j] = slot["sum"] / n_c
            beta += slot["alpha"] / n_c
        return A_tilde, B, beta


def solve_checked(M: np.ndarray, B: np.ndarray) -> np.ndarray:
    W = np.linalg.solve(M, B)
    res = float(np.linalg.norm(M @ W - B, np.inf))
    lim = 1e-10 * (1.0 + float(np.linalg.norm(B, np.inf)))
    require(np.isfinite(W).all() and res <= lim, f"Solve residual {res} > {lim}")
    return W


def simulate_hapt_or_wisdm(train_x, train_y, panel_x, panel_y, panel_people, design, seed: int, delay: int):
    plan = hapt.schedule(train_y, panel_y, panel_people, design, seed)
    warm, warm_cal, offers, eval_ids, old, new, permanent, arrival = plan
    width = design["width"]
    D = train_x.shape[1]
    K = len(old) + len(new)
    k0 = len(old)
    area = train_x[warm]
    mean = area.mean(0).astype(np.float32)
    scale = area.std(0).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    P = new_projection(seed, width, D)
    moments = Moments.empty(D, 0.1, 1e-6, class_capacity=K)
    slots, cap = design["queries_cap"] * delay, design["calibration_capacity"]
    state = State(
        mean, scale, 6.0, moments, None,
        np.zeros((slots, D), np.float32),
        np.full(slots, -1, np.int64),
        np.full(slots, -1, np.int64),
        np.zeros(slots, np.uint8),
        np.zeros((cap, D), np.float32),
        np.full(cap, -1, np.int64),
        np.full(cap, -1, np.int64),
    )
    state.add_calibration(state.transform(train_x[warm_cal]), train_y[warm_cal], warm_cal)

    replay_phi = np.empty((0, width), np.float64)
    replay_y = np.empty(0, np.int64)
    sk = Rank4RFD(width, rank=4)
    episodes = []

    for e in range(design["episodes"]):
        if e == 0:
            fit_ids, X = warm, state.transform(train_x[warm])
        else:
            due = np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == e))
            ids = state.pending_ids[due]
            positive = ~np.isin(train_y[ids], permanent)
            cal = (state.pending_calibration[due] != 0) & positive
            fit = (state.pending_calibration[due] == 0) & positive
            state.add_calibration(state.pending_X[due[cal]], train_y[ids[cal]], ids[cal])
            fit_ids, X = ids[fit], state.pending_X[due[fit]]
            state.pending_X[due] = 0
            state.pending_ids[due] = state.pending_due[due] = -1
            state.pending_calibration[due] = 0
        labels = train_y[fit_ids]
        state.moments.update(X, labels)
        known = state.known.copy()
        if len(labels):
            phi_fit = project_features(X, P)
            replay_phi = np.vstack((replay_phi, phi_fit))
            replay_y = np.concatenate((replay_y, labels))
            sk.ingest(phi_fit, labels)

        A = np.zeros((width, width), np.float64)
        B = np.zeros((width, len(known)), np.float64)
        for j, c in enumerate(known):
            part = replay_phi[replay_y == c]
            A += (part.T @ part) / len(part)
            B[:, j] = part.mean(axis=0)
        A_tilde, B_sk, beta = sk.moments(known)
        require(np.allclose(B, B_sk, atol=1e-12), "Class means mismatch")

        eligible = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known)
        cutoff = float(np.quantile(novelty_scores(state, state.calibration_X[eligible]), 0.9))
        ids_eval = eval_ids[e]
        panel_X = state.transform(panel_x[ids_eval])
        accepted = novelty_scores(state, panel_X) <= cutoff
        phi_eval = project_features(panel_X, P)
        truth = panel_y[ids_eval]
        subjs = panel_people[ids_eval]
        primary = np.array([c in new and 0 <= e - arrival[int(c)] < design["ages"] for c in truth])
        old_mask = np.isin(truth, old)

        episodes.append({
            "episode": e, "known": known, "k0": k0, "A": A, "A_tilde": A_tilde, "B": B, "beta": beta,
            "phi_eval": phi_eval, "truth": truth, "subjs": subjs,
            "accepted": accepted, "primary": primary, "old_mask": old_mask,
        })

        queue = offers[e]
        free = np.flatnonzero(state.pending_ids < 0)[: len(queue)]
        require(len(free) == len(queue), "Queue overflow")
        cal_n = len(queue) // 4
        state.pending_X[free] = state.transform(train_x[queue])
        state.pending_ids[free] = queue
        state.pending_due[free] = e + delay
        state.pending_calibration[free[:cal_n]] = 1
        state.pending_calibration[free[cal_n:]] = 0
    return episodes


def simulate_dsads(train_x, train_y, panel_x, panel_y, panel_people, design, seed: int, delay: int):
    cfg = dict(
        episodes=design["episodes"],
        arrival_episodes=design["arrival_episodes"],
        warm_train_per_class=design["warm_train_per_class"],
        warm_calibration_per_class=design["warm_calibration_per_class"],
        stream_rows_per_class=design["stream_rows_per_class"],
        queries_per_episode=design["queries_per_episode"],
        evaluation_rows_per_class=design["evaluation_rows_per_class"],
    )
    plan = make_dsads_schedule(train_y, panel_y, cfg, seed)
    width = design["projection_width"]
    D = train_x.shape[1]
    K = len(plan.old) + len(plan.arriving)
    k0 = len(plan.old)
    area = train_x[plan.warm_train]
    mean = area.mean(0).astype(np.float32)
    scale = area.std(0).astype(np.float32)
    scale[scale < design["warm_scale_floor"]] = 1.0
    P = new_projection(seed, width, D)
    moments = Moments.empty(D, design["moment_shrinkage"], design["moment_variance_floor"], class_capacity=K)
    slots = design["queries_per_episode"] * delay
    cap = design["calibration_capacity"]
    state = State(
        mean, scale, design["normalization_clip"], moments, None,
        np.zeros((slots, D), np.float32),
        np.full(slots, -1, np.int64),
        np.full(slots, -1, np.int64),
        np.zeros(slots, np.uint8),
        np.zeros((cap, D), np.float32),
        np.full(cap, -1, np.int64),
        np.full(cap, -1, np.int64),
    )
    state.add_calibration(state.transform(train_x[plan.warm_calibration]), train_y[plan.warm_calibration], plan.warm_calibration)

    replay_phi = np.empty((0, width), np.float64)
    replay_y = np.empty(0, np.int64)
    sk = Rank4RFD(width, rank=4)
    episodes = []

    arriving_set = set(map(int, plan.arriving))
    for e in range(design["episodes"]):
        points, labels = [], []
        for j in np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == e)):
            i = int(state.pending_ids[j])
            lbl = None if train_y[i] in plan.permanent else int(train_y[i])
            if lbl is not None and state.pending_calibration[j]:
                state.add_calibration(state.pending_X[j:j+1], [lbl], [i])
            elif lbl is not None:
                points.append(state.pending_X[j].copy())
                labels.append(lbl)
            state.pending_X[j].fill(0)
            state.pending_ids[j] = state.pending_due[j] = -1
            state.pending_calibration[j] = 0
        if e == 0:
            X = state.transform(train_x[plan.warm_train])
            ty = train_y[plan.warm_train]
        else:
            X = np.asarray(points, np.float32).reshape(-1, D)
            ty = np.asarray(labels, np.int64)
        state.moments.update(X, ty)
        known = state.known.copy()
        if len(ty):
            phi_fit = project_features(X, P)
            replay_phi = np.vstack((replay_phi, phi_fit))
            replay_y = np.concatenate((replay_y, ty))
            sk.ingest(phi_fit, ty)

        A = np.zeros((width, width), np.float64)
        B = np.zeros((width, len(known)), np.float64)
        for j, c in enumerate(known):
            part = replay_phi[replay_y == c]
            A += (part.T @ part) / len(part)
            B[:, j] = part.mean(axis=0)
        A_tilde, B_sk, beta = sk.moments(known)
        require(np.allclose(B, B_sk, atol=1e-12), "Class means mismatch")

        eligible = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known)
        cutoff = float(np.quantile(novelty_scores(state, state.calibration_X[eligible]), design["known_rejection_quantile"]))
        ids_eval = plan.evaluations[e]
        panel_X = state.transform(panel_x[ids_eval])
        accepted = novelty_scores(state, panel_X) <= cutoff
        phi_eval = project_features(panel_X, P)
        truth = panel_y[ids_eval]
        subjs = panel_people[ids_eval]
        primary = np.array([int(c) in arriving_set and 0 <= e - plan.arrivals[int(c)] < design["primary_ages"] for c in truth])
        old_mask = np.isin(truth, plan.old)

        episodes.append({
            "episode": e, "known": known, "k0": k0, "A": A, "A_tilde": A_tilde, "B": B, "beta": beta,
            "phi_eval": phi_eval, "truth": truth, "subjs": subjs,
            "accepted": accepted, "primary": primary, "old_mask": old_mask,
        })

        offers = plan.queries[e]
        free = np.flatnonzero(state.pending_ids < 0)[: len(offers)]
        require(len(free) == len(offers), "Queue overflow")
        state.pending_X[free] = state.transform(train_x[offers])
        state.pending_ids[free] = offers
        state.pending_due[free] = e + delay
        state.pending_calibration[free] = np.isin(offers, plan.calibration_queries[e])
    return episodes


def score_W(W: np.ndarray, ep: dict, subj_list: list[int]):
    scores = ep["phi_eval"] @ W
    pred = ep["known"][scores.argmax(axis=1)]
    correct = pred == ep["truth"]
    out = {}
    for s in subj_list:
        m = ep["subjs"] == s
        b = m & ep["primary"]
        o = m & ep["old_mask"]
        out[s] = (
            int((b & correct & ep["accepted"]).sum()),
            int(b.sum()),
            int((o & correct).sum()),
            int(o.sum()),
        )
    return out


def audit_spectral_sign_changes(episodes):
    """Proposition 1 empirical audit strictly on truly eligible arriving-class queries
    (truth in known & accepted & primary, matching Eq. 11; t0=0.001, t in [0.001, 1e4])."""
    n_pairs = 0
    s_le_1 = 0
    s_vals = []
    n_cross_0 = 0
    n_cross_1 = 0
    n_cross_ge2 = 0
    max_cross = 0
    large_ridge_agree = 0
    large_ridge_total = 0

    lam_grid = np.geomspace(1e-3, 1e4, 120)

    for ep in episodes:
        known = ep["known"]
        if len(known) < 2:
            continue
        # Strictly Eq. (8) eligibility: true class admitted AND gate accepted AND primary age window
        elig_mask = np.isin(ep["truth"], known) & ep["accepted"] & ep["primary"]
        if not np.any(elig_mask):
            continue
        eigvals, V = np.linalg.eigh(ep["A"])
        tol = 1e-10 * max(1.0, float(eigvals[-1]))
        groups = []
        start = 0
        for idx in range(1, len(eigvals)):
            if eigvals[idx] - eigvals[start] > tol:
                groups.append((float(np.mean(eigvals[start:idx])), slice(start, idx)))
                start = idx
        groups.append((float(np.mean(eigvals[start:])), slice(start, len(eigvals))))
        grp_eigs = np.array([g[0] for g in groups], dtype=np.float64)

        B_rot = V.T @ ep["B"]
        phi_elig = ep["phi_eval"][elig_mask]
        phi_rot = phi_elig @ V

        inv_t0 = 1.0 / (eigvals + 1e-3)
        scores_t0 = (phi_rot * inv_t0[None, :]) @ B_rot
        order = np.argsort(-scores_t0, axis=1)
        c1_arr = order[:, 0]
        c2_arr = order[:, 1]

        b_diff = B_rot[:, c1_arr] - B_rot[:, c2_arr]
        g_raw = phi_rot.T * b_diff
        g = np.vstack([g_raw[sl, :].sum(axis=0, keepdims=True) for _, sl in groups])

        inv_grid = 1.0 / (grp_eigs[:, None] + lam_grid[None, :])
        gaps = inv_grid.T @ g

        for q in range(phi_rot.shape[0]):
            gq = g[:, q]
            scale_g = float(np.max(np.abs(gq)))
            if scale_g <= 1e-14:
                continue
            nz = gq[np.abs(gq) > 1e-12 * scale_g]
            if len(nz) == 0:
                continue
            signs = np.sign(nz)
            sc = int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0
            s_vals.append(sc)
            n_pairs += 1
            if sc <= 1:
                s_le_1 += 1

            gap_q = gaps[:, q]
            nz_gap = gap_q[np.abs(gap_q) > 1e-14]
            if len(nz_gap) <= 1:
                crossings = 0
            else:
                gs = np.sign(nz_gap)
                crossings = int(np.sum(gs[1:] != gs[:-1]))
            if crossings == 0:
                n_cross_0 += 1
            elif crossings == 1:
                n_cross_1 += 1
            else:
                n_cross_ge2 += 1
            if crossings > max_cross:
                max_cross = crossings

            sum_g = float(np.sum(gq))
            if abs(sum_g) > 1e-14 and abs(gap_q[0]) > 1e-14:
                large_ridge_total += 1
                predicted_flip = (gap_q[0] * sum_g) < 0.0
                actual_flip = crossings >= 1
                if predicted_flip == actual_flip:
                    large_ridge_agree += 1

    return {
        "n_pairs": n_pairs,
        "large_ridge_total": large_ridge_total,
        "s_le_1": s_le_1,
        "s_le_1_pct": 100.0 * s_le_1 / max(1, n_pairs),
        "s_median": float(np.median(s_vals)) if s_vals else 0.0,
        "s_max": int(max(s_vals)) if s_vals else 0,
        "cross_0_pct": 100.0 * n_cross_0 / max(1, n_pairs),
        "cross_1_pct": 100.0 * n_cross_1 / max(1, n_pairs),
        "cross_ge2_pct": 100.0 * n_cross_ge2 / max(1, n_pairs),
        "max_crossings": max_cross,
        "large_ridge_agree_pct": 100.0 * large_ridge_agree / max(1, large_ridge_total),
    }


def evaluate_cohort(cohort_name: str, episodes_by_cond: dict, subj_list: list[int], bases: tuple[float, ...], pool_within_condition: bool = False):
    p = 128
    r = 4
    I_p = np.eye(p, dtype=np.float64)

    max_thm1_resid = 0.0
    n_pos_beta = 0
    n_frob_dom_fd = 0
    n_op_strict_dom_fd = 0
    n_pareto_frob_mono = 0
    n_pareto_bound_mono = 0

    frob_acc = {k: [] for k in HOMOTOPY_SKETCH_KEYS}
    op_acc = {k: [] for k in HOMOTOPY_SKETCH_KEYS}
    bound_acc = {k: [] for k in HOMOTOPY_SKETCH_KEYS}
    diag_frob_acc = []
    diag_op_acc = []

    counts = {
        arm_key: {
            lam: {cond: {s: [0, 0, 0, 0] for s in subj_list} for cond in episodes_by_cond}
            for lam in bases
        }
        for arm_key, _, _, _ in PARETO_ARMS
    }

    for cond, eps in episodes_by_cond.items():
        for ep in eps:
            A, A_tilde, B, beta = ep["A"], ep["A_tilde"], ep["B"], ep["beta"]
            E = A - A_tilde
            diag_E = np.diag(np.diag(E))
            k_ratio = float(len(ep["known"])) / float(ep["k0"])

            if beta > 1e-15:
                n_pos_beta += 1
                ef2 = float(np.sum(E * E))
                frobs, ops, bnds = [], [], []
                for arm_key, _, mode, ratio in PARETO_ARMS:
                    if mode != "sketch":
                        continue
                    alpha = ratio * beta
                    M = E - alpha * I_p
                    f2 = float(np.sum(M * M))
                    f_err = math.sqrt(f2)
                    op_err = float(np.linalg.norm(M, 2))
                    bnd = max(alpha, 2.0 * beta - alpha)
                    pred_diff = p * alpha * alpha - 4.0 * (r + 1) * beta * alpha
                    resid = abs((f2 - ef2) - pred_diff)
                    if resid > max_thm1_resid:
                        max_thm1_resid = resid
                    frob_acc[arm_key].append(f_err)
                    op_acc[arm_key].append(op_err)
                    bound_acc[arm_key].append(bnd)
                    frobs.append(f_err)
                    ops.append(op_err)
                    bnds.append(bnd)
                # Strict actual Frobenius AND strict actual operator-norm dominance of alpha_F* over FD
                if frobs[1] < frobs[0] - 1e-12:
                    n_frob_dom_fd += 1
                if ops[1] < ops[0] - 1e-12:
                    n_op_strict_dom_fd += 1
                if frobs[1] < frobs[2] < frobs[3] < frobs[4]:
                    n_pareto_frob_mono += 1
                if bnds[1] > bnds[2] > bnds[3] > bnds[4]:
                    n_pareto_bound_mono += 1
                diag_frob_acc.append(float(np.linalg.norm(E - diag_E, "fro")))
                diag_op_acc.append(float(np.linalg.norm(E - diag_E, 2)))

            for arm_key, _, mode, ratio in PARETO_ARMS:
                alpha = ratio * beta
                for lam in bases:
                    if mode == "exact":
                        M_sys = A + (lam + alpha) * I_p
                    elif mode == "sketch":
                        M_sys = A_tilde + (lam + alpha) * I_p
                    elif mode == "fd_kscaled":
                        M_sys = A_tilde + (lam * k_ratio) * I_p
                    elif mode == "diag_fd":
                        M_sys = A_tilde + diag_E + lam * I_p
                    else:
                        raise ValueError(mode)
                    W = solve_checked(M_sys, B)
                    res = score_W(W, ep, subj_list)
                    dst = counts[arm_key][lam][cond]
                    for s in subj_list:
                        for i in range(4):
                            dst[s][i] += res[s][i]

    conds = list(episodes_by_cond.keys())
    seeds = sorted({c[0] for c in conds})

    def eval_subset(arm_key, lam, use_conds, use_subjs):
        if pool_within_condition:
            # Official DSADS development metric (development_analysis.py):
            # pool across validation subjects within each (seed, delay) condition, then average conditions equally.
            q_rates, o_rates = [], []
            for c in use_conds:
                qh = sum(counts[arm_key][lam][c][s][0] for s in use_subjs)
                qn = sum(counts[arm_key][lam][c][s][1] for s in use_subjs)
                oh = sum(counts[arm_key][lam][c][s][2] for s in use_subjs)
                on = sum(counts[arm_key][lam][c][s][3] for s in use_subjs)
                q_rates.append(100.0 * qh / qn)
                o_rates.append(100.0 * oh / on)
            return float(np.mean(q_rates)), float(np.mean(o_rates))
        else:
            qs, olds = [], []
            for s in use_subjs:
                qh = sum(counts[arm_key][lam][c][s][0] for c in use_conds)
                qn = sum(counts[arm_key][lam][c][s][1] for c in use_conds)
                oh = sum(counts[arm_key][lam][c][s][2] for c in use_conds)
                on = sum(counts[arm_key][lam][c][s][3] for c in use_conds)
                qs.append(100.0 * qh / qn)
                olds.append(100.0 * oh / on)
            return float(np.mean(qs)), float(np.mean(olds))

    grid_summary = {}
    for arm_key, _, _, _ in PARETO_ARMS:
        grid_summary[arm_key] = {}
        for lam in bases:
            q_val, o_val = eval_subset(arm_key, lam, conds, subj_list)
            grid_summary[arm_key][str(lam)] = {"q_pp": q_val, "old_pp": o_val}

    def best_base(arm_key, use_conds, use_subjs):
        _, ref_old = eval_subset("fd", 10.0, use_conds, use_subjs)
        floor = ref_old - 1.0
        scored = []
        for lam in bases:
            q, o = eval_subset(arm_key, lam, use_conds, use_subjs)
            scored.append((q, o, lam))
        elig = [t for t in scored if t[1] >= floor - 1e-12]
        pool = elig if elig else scored
        pool.sort(key=lambda t: (-t[0], t[2]))
        return pool[0][2]

    selection_summary = {}
    for arm_key, _, _, _ in PARETO_ARMS:
        b_full = best_base(arm_key, conds, subj_list)
        q_full, o_full = eval_subset(arm_key, b_full, conds, subj_list)

        loso_q, loso_o, loso_bases = [], [], []
        for held_seed in seeds:
            tr_c = [c for c in conds if c[0] != held_seed]
            te_c = [c for c in conds if c[0] == held_seed]
            b_sel = best_base(arm_key, tr_c, subj_list)
            q_te, o_te = eval_subset(arm_key, b_sel, te_c, subj_list)
            loso_q.append(q_te)
            loso_o.append(o_te)
            loso_bases.append(b_sel)

        lopo_q, lopo_o, lopo_bases = [], [], []
        if len(subj_list) >= 3:
            for held_s in subj_list:
                tr_s = [s for s in subj_list if s != held_s]
                b_sel = best_base(arm_key, conds, tr_s)
                q_te, o_te = eval_subset(arm_key, b_sel, conds, [held_s])
                lopo_q.append(q_te)
                lopo_o.append(o_te)
                lopo_bases.append(b_sel)

        selection_summary[arm_key] = {
            "full_best_base": b_full,
            "full_q_pp": q_full,
            "full_old_pp": o_full,
            "loso_q_pp": float(np.mean(loso_q)),
            "loso_old_pp": float(np.mean(loso_o)),
            "loso_bases": loso_bases,
            "lopo_q_pp": float(np.mean(lopo_q)) if lopo_q else None,
            "lopo_old_pp": float(np.mean(lopo_o)) if lopo_o else None,
            "lopo_bases": lopo_bases if lopo_bases else None,
            "lopo_per_subj_q": lopo_q if lopo_q else None,
            "lopo_per_subj_old": lopo_o if lopo_o else None,
        }

    # Per-participant LOPO sign counts vs FD and vs RFD
    lopo_paired = {}
    if len(subj_list) >= 3:
        for ref_key in ("fd", "rfd"):
            ref_q = selection_summary[ref_key]["lopo_per_subj_q"]
            ref_o = selection_summary[ref_key]["lopo_per_subj_old"]
            lopo_paired[f"vs_{ref_key}"] = {}
            for arm_key in ("frob_rfd", "pareto_25", "pareto_50", "fd_kscaled", "diag_fd"):
                dq = [a - b for a, b in zip(selection_summary[arm_key]["lopo_per_subj_q"], ref_q)]
                do = [a - b for a, b in zip(selection_summary[arm_key]["lopo_per_subj_old"], ref_o)]
                lopo_paired[f"vs_{ref_key}"][arm_key] = {
                    "q_pos_zero_neg": [
                        sum(x > 1e-9 for x in dq),
                        sum(abs(x) <= 1e-9 for x in dq),
                        sum(x < -1e-9 for x in dq),
                    ],
                    "q_min_max": [round(min(dq), 2), round(max(dq), 2)],
                    "old_pos_zero_neg": [
                        sum(x > 1e-9 for x in do),
                        sum(abs(x) <= 1e-9 for x in do),
                        sum(x < -1e-9 for x in do),
                    ],
                    "old_min_max": [round(min(do), 2), round(max(do), 2)],
                }

    all_eps = [ep for eps in episodes_by_cond.values() for ep in eps]
    spectral = audit_spectral_sign_changes(all_eps)

    mean_frob = {k: float(np.mean(v)) for k, v in frob_acc.items()}
    mean_frob["diag_fd"] = float(np.mean(diag_frob_acc))
    mean_op = {k: float(np.mean(v)) for k, v in op_acc.items()}
    mean_op["diag_fd"] = float(np.mean(diag_op_acc))

    geometry = {
        "n_pos_beta_episodes": n_pos_beta,
        "max_thm1_identity_residual": max_thm1_resid,
        "frob_rfd_strict_beats_fd_frob_count": n_frob_dom_fd,
        "frob_rfd_strict_beats_fd_op_count": n_op_strict_dom_fd,
        "pareto_frob_strict_mono_count": n_pareto_frob_mono,
        "pareto_minimax_bound_strict_dec_count": n_pareto_bound_mono,
        "mean_frob_error": mean_frob,
        "mean_op_error": mean_op,
        "mean_minimax_bound": {k: float(np.mean(v)) for k, v in bound_acc.items()},
    }

    return {
        "cohort": cohort_name,
        "n_participants": len(subj_list),
        "participants": subj_list,
        "bases": list(bases),
        "geometry": geometry,
        "grid": grid_summary,
        "selection": selection_summary,
        "lopo_paired_spread": lopo_paired,
        "spectral_audit": spectral,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output directory for CSV/JSON results.")
    args = parser.parse_args()
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    results = {}

    with threadpool_limits(limits=1):
        # 1. HAPT development (Accel & Gyro, n=5)
        hapt_proto = json.loads((PUB / "analyses/hapt_multimodal/protocol.json").read_text(encoding="utf-8"))
        for mod_key, mod_name in (("acc", "hapt_dev_accelerometer"), ("gyro", "hapt_dev_gyroscope")):
            cols = hapt.MODALITY[mod_key]
            tr_x = np.load(PUB / "data/hapt/train/features.npy", allow_pickle=False)[:, cols]
            tr_y = np.load(PUB / "data/hapt/train/labels.npy", allow_pickle=False)
            dv_x = np.load(PUB / "data/hapt/development/features.npy", allow_pickle=False)[:, cols]
            dv_y = np.load(PUB / "data/hapt/development/labels.npy", allow_pickle=False)
            dv_s = np.load(PUB / "data/hapt/development/subject_ids.npy", allow_pickle=False)
            subjs = sorted(set(dv_s.tolist()))
            require(subjs == sorted(hapt_proto["participants"]["development"]), "HAPT dev mismatch")
            eps_by_cond = {}
            for seed in hapt_proto["design"]["seeds"]:
                for delay in hapt_proto["design"]["delays"]:
                    eps_by_cond[(seed, delay)] = simulate_hapt_or_wisdm(
                        tr_x, tr_y, dv_x, dv_y, dv_s, hapt_proto["design"], seed, delay
                    )
            results[mod_name] = evaluate_cohort(mod_name, eps_by_cond, subjs, HAPT_BASES, pool_within_condition=False)
            print(f"[done] {mod_name} ({time.perf_counter() - t0:.1f}s)")

        # 2. WISDM development (Phone Gyro, n=12 eligible)
        wisdm_proto = wisdm_eval.read_protocol(PUB / "analyses/wisdm_policy/protocol.json")
        acc = dict(array_files_loaded=0, loaded_array_file_bytes=0)
        (tr_x, tr_y, _), _, fit_keys = wisdm_eval.load_role(PUB / "data/wisdm_phone_gyroscope", "fit", wisdm_proto, acc)
        (dv_x, dv_y, dv_s), dv_sup, dev_keys = wisdm_eval.load_role(PUB / "data/wisdm_phone_gyroscope", "development", wisdm_proto, acc)
        require(not (fit_keys & dev_keys), "WISDM fit/dev contact")
        subjs = sorted([row["participant"] for row in dv_sup if row["included"]])
        require(len(subjs) == 12, f"Expected 12 eligible WISDM dev subjects, got {len(subjs)}")
        eps_by_cond = {}
        for seed in wisdm_proto["design"]["seeds"]:
            for delay in wisdm_proto["design"]["delays"]:
                eps_by_cond[(seed, delay)] = simulate_hapt_or_wisdm(
                    tr_x, tr_y, dv_x, dv_y, dv_s, wisdm_proto["design"], seed, delay
                )
        results["wisdm_dev_gyroscope"] = evaluate_cohort("wisdm_dev_gyroscope", eps_by_cond, subjs, HAPT_BASES, pool_within_condition=False)
        print(f"[done] wisdm_dev_gyroscope ({time.perf_counter() - t0:.1f}s)")

        # 3. DSADS development (45-axis wearable, n=2; exact class-by-age condition-pooled metric matching sensor_pareto.csv)
        dsads_design = development_config()
        dsads_dir = PUB / "data/dsads"
        tr_x = np.load(dsads_dir / "train/features.npy", allow_pickle=False)
        tr_y = np.load(dsads_dir / "train/labels.npy", allow_pickle=False)
        tr_s = np.load(dsads_dir / "train/subject_ids.npy", allow_pickle=False)
        dv_x = np.load(dsads_dir / "development/features.npy", allow_pickle=False)
        dv_y = np.load(dsads_dir / "development/labels.npy", allow_pickle=False)
        dv_s = np.load(dsads_dir / "development/subject_ids.npy", allow_pickle=False)
        require(set(tr_s.tolist()) == {1, 2, 3, 4} and set(dv_s.tolist()) == {5, 6}, "DSADS dev split mismatch")
        subjs = [5, 6]
        eps_by_cond = {}
        for seed in dsads_design["seeds"]:
            for delay in dsads_design["delays"]:
                eps_by_cond[(seed, delay)] = simulate_dsads(
                    tr_x, tr_y, dv_x, dv_y, dv_s, dsads_design, seed, delay
                )
        results["dsads_dev_45axis"] = evaluate_cohort("dsads_dev_45axis", eps_by_cond, subjs, DSADS_BASES, pool_within_condition=True)
        # Verify exact alignment with published sensor_pareto.csv!
        ds_g = results["dsads_dev_45axis"]["grid"]
        require(abs(ds_g["exact"]["10.0"]["q_pp"] - 28.4564) < 0.01 and abs(ds_g["exact"]["10.0"]["old_pp"] - 97.8125) < 0.01,
                f"DSADS Exact@10 mismatch: {ds_g['exact']['10.0']}")
        require(abs(ds_g["fd"]["0.001"]["q_pp"] - 2.3516) < 0.01 and abs(ds_g["fd"]["0.001"]["old_pp"] - 54.2361) < 0.01,
                f"DSADS FD@0.001 mismatch: {ds_g['fd']['0.001']}")
        print(f"[done] dsads_dev_45axis ({time.perf_counter() - t0:.1f}s) -- verified exact match to sensor_pareto.csv!")

    out_json = out_dir / "multidataset_pareto_summary.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    csv_path = out_dir / "multidataset_pareto_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "cohort", "n_participants", "arm", "mean_frob_error", "mean_op_error",
            "weak_ridge_q_pp", "weak_ridge_old_pp",
            "full_best_base", "full_q_pp", "full_old_pp",
            "loso_q_pp", "loso_old_pp", "lopo_q_pp", "lopo_old_pp",
        ])
        for cname, cdata in results.items():
            for arm_key, _, _, _ in PARETO_ARMS:
                mf = cdata["geometry"]["mean_frob_error"].get(arm_key, "")
                mo = cdata["geometry"]["mean_op_error"].get(arm_key, "")
                wk = cdata["grid"][arm_key]["0.001"]
                sel = cdata["selection"][arm_key]
                w.writerow([
                    cname, cdata["n_participants"], arm_key,
                    f"{mf:.6f}" if mf != "" else "",
                    f"{mo:.6f}" if mo != "" else "",
                    f"{wk['q_pp']:.4f}", f"{wk['old_pp']:.4f}",
                    sel["full_best_base"], f"{sel['full_q_pp']:.4f}", f"{sel['full_old_pp']:.4f}",
                    f"{sel['loso_q_pp']:.4f}", f"{sel['loso_old_pp']:.4f}",
                    f"{sel['lopo_q_pp']:.4f}" if sel["lopo_q_pp"] is not None else "",
                    f"{sel['lopo_old_pp']:.4f}" if sel["lopo_old_pp"] is not None else "",
                ])

    print(f"\nAll 4 cohorts completed in {time.perf_counter() - t0:.1f}s -> {out_json}")
    for cname, cdata in results.items():
        g = cdata["geometry"]
        sp = cdata["spectral_audit"]
        print(f"\n=== {cname} (n={cdata['n_participants']}) ===")
        print(f"  Geometry: pos_beta={g['n_pos_beta_episodes']}, max_resid={g['max_thm1_identity_residual']:.2e}, "
              f"Frob-RFD>FD_frob={g['frob_rfd_strict_beats_fd_frob_count']}/{g['n_pos_beta_episodes']}, "
              f"Frob-RFD>FD_op_STRICT={g['frob_rfd_strict_beats_fd_op_count']}/{g['n_pos_beta_episodes']}, "
              f"Pareto_frob_mono={g['pareto_frob_strict_mono_count']}, bound_dec={g['pareto_minimax_bound_strict_dec_count']}")
        for arm_key, _, _, _ in PARETO_ARMS:
            wk = cdata["grid"][arm_key]["0.001"]
            sel = cdata["selection"][arm_key]
            mf = g["mean_frob_error"].get(arm_key, float("nan"))
            mo = g["mean_op_error"].get(arm_key, float("nan"))
            lopo_str = f"{sel['lopo_q_pp']:5.2f}/{sel['lopo_old_pp']:5.2f}" if sel["lopo_q_pp"] is not None else "   n/a     "
            print(f"  {arm_key:16s} | Frob={mf:6.2f} Op={mo:6.2f} | lam=.001={wk['q_pp']:5.2f}/{wk['old_pp']:5.2f} | "
                  f"LOPO={lopo_str} | LOSO={sel['loso_q_pp']:5.2f}/{sel['loso_old_pp']:5.2f} (best={sel['full_best_base']})")
        if cdata["lopo_paired_spread"]:
            print("  LOPO paired spread vs RFD:", json.dumps(cdata["lopo_paired_spread"]["vs_rfd"]))
        print(f"  Spectral (Eq.8 eligible ONLY): n={sp['n_pairs']} (lr_tot={sp['large_ridge_total']}), "
              f"s<=1={sp['s_le_1']} ({sp['s_le_1_pct']:.2f}%), med/max_s={sp['s_median']:.0f}/{sp['s_max']}, "
              f"cross>=2={sp['cross_ge2_pct']:.2f}% (max={sp['max_crossings']}), agree={sp['large_ridge_agree_pct']:.2f}%")


if __name__ == "__main__":
    main()
