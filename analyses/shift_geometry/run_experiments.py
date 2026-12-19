"""Theory-driven development experiments on HAPT (zero confirmation access).

Runs strictly on HAPT train (10 participants) and development (5 participants):
  1. Full 8-base four-arm interaction decay & Theorem 2 bound verification (p=128, r=4, acc & gyro).
  2. Theorem 1 Frobenius-optimal isotropic correction (alpha_F* = 2(r+1)/p * beta) vs FD & RFD
     across ranks r in {4, 8, 16} (p=128, acc & gyro) and width p=1024 (r=4, gyro),
     using the unified equal-episode mean over all positive-correction episodes (matching Table 5).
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
from factorial_readouts.density import Moments
from factorial_readouts.numerics import new_projection, require
from factorial_readouts.runtime import State, novelty_scores

DATA = PUB / "data" / "hapt"
BASES_8 = (0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)


def load_hapt_dev(modality_key: str):
    protocol = json.loads((PUB / "analyses/hapt_multimodal/protocol.json").read_text(encoding="utf-8"))
    cols = hapt.MODALITY[modality_key]
    splits = {}
    for role in ("train", "development"):
        x = np.load(DATA / role / "features.npy", allow_pickle=False)
        y = np.load(DATA / role / "labels.npy", allow_pickle=False)
        s = np.load(DATA / role / "subject_ids.npy", allow_pickle=False)
        require(set(s.tolist()) == set(protocol["participants"][role]), f"Participant mismatch in {role}")
        splits[role] = (x[:, cols], y, s)
    return protocol, splits["train"], splits["development"]


def project_features(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    p = P.shape[0]
    X64 = np.asarray(X, dtype=np.float64)
    Z = np.maximum(X64 @ P.T, 0.0)
    Z *= math.sqrt(32.0 / p)
    return Z


class GeneralRFD:
    """Per-class insertion-only RFD sketch for arbitrary rank r >= 1."""

    def __init__(self, rank: int, p: int):
        self.rank = rank
        self.p = p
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
    require(np.isfinite(W).all() and res <= lim, f"Residual {res} > {lim}")
    return W


def simulate_episodes(train, train_y, panel, panel_y, people, protocol, seed: int, delay: int, width: int, ranks: tuple[int, ...]):
    """Run shared gate/feedback stream and yield exact + multi-rank sketch moments per episode."""
    design = dict(protocol["design"], width=width)
    plan = hapt.schedule(train_y, panel_y, people, design, seed)
    warm, warm_cal, offers, eval_ids, old, new, permanent, arrival = plan
    D = train.shape[1]
    K = len(old) + len(new)
    area = train[warm]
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
    state.add_calibration(state.transform(train[warm_cal]), train_y[warm_cal], warm_cal)

    replay_phi = np.empty((0, width), np.float64)
    replay_y = np.empty(0, np.int64)
    sketches = {r: GeneralRFD(r, width) for r in ranks}

    episodes = []
    for e in range(design["episodes"]):
        if e == 0:
            fit_ids, X = warm, state.transform(train[warm])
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
            for sk in sketches.values():
                sk.ingest(phi_fit, labels)

        A = np.zeros((width, width), np.float64)
        B = np.zeros((width, len(known)), np.float64)
        for j, c in enumerate(known):
            part = replay_phi[replay_y == c]
            A += (part.T @ part) / len(part)
            B[:, j] = part.mean(axis=0)

        sk_data = {}
        for r, sk in sketches.items():
            A_tilde, B_sk, beta = sk.moments(known)
            require(np.allclose(B, B_sk, atol=1e-12), "Class means mismatch")
            sk_data[r] = (A_tilde, beta)

        eligible = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known)
        cutoff = float(np.quantile(novelty_scores(state, state.calibration_X[eligible]), 0.9))
        ids_eval = eval_ids[e]
        panel_X = state.transform(panel[ids_eval])
        accepted = novelty_scores(state, panel_X) <= cutoff
        phi_eval = project_features(panel_X, P)
        truth = panel_y[ids_eval]
        subjs = people[ids_eval]
        primary = np.array([c in new and 0 <= e - arrival[int(c)] < design["ages"] for c in truth])
        old_mask = np.isin(truth, old)

        episodes.append({
            "episode": e,
            "known": known,
            "A": A,
            "B": B,
            "sketches": sk_data,
            "phi_eval": phi_eval,
            "truth": truth,
            "subjs": subjs,
            "accepted": accepted,
            "primary": primary,
            "old_mask": old_mask,
            "has_admitted_arrival": bool(np.isin(new, known).any()),
        })

        queue = offers[e]
        free = np.flatnonzero(state.pending_ids < 0)[: len(queue)]
        require(len(free) == len(queue), "Queue overflow")
        cal_n = len(queue) // 4
        state.pending_X[free] = state.transform(train[queue])
        state.pending_ids[free] = queue
        state.pending_due[free] = e + delay
        state.pending_calibration[free[:cal_n]] = 1
        state.pending_calibration[free[cal_n:]] = 0

    return episodes


def score_predictions(W: np.ndarray, ep: dict, subj_list: list[int]):
    scores = ep["phi_eval"] @ W
    pred = ep["known"][scores.argmax(axis=1)]
    correct = pred == ep["truth"]
    res = {}
    for s in subj_list:
        m = ep["subjs"] == s
        b = m & ep["primary"]
        o = m & ep["old_mask"]
        res[s] = (
            int((b & correct & ep["accepted"]).sum()),
            int(b.sum()),
            int((o & correct).sum()),
            int(o.sum()),
        )
    return res


def run_all(out_dir: Path):
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    I_128 = np.eye(128, dtype=np.float64)

    exp1_rows = []
    exp2_cond_rows = []
    exp2_person_rows = []
    exp2_matrix_rows = []
    # Pooled episode accumulators (equal episode weight across all positive-correction episodes, matching Table 5)
    pooled_mat = {}
    pooled_w_int = {}

    with threadpool_limits(limits=1):
        # ===== PART A: p=128, acc & gyro, ranks {4, 8, 16}, all 8 bases =====
        for mod_key, mod_name in (("acc", "accelerometer"), ("gyro", "gyroscope")):
            protocol, (tr, tr_y, _), (dev, dev_y, dev_p) = load_hapt_dev(mod_key)
            subj_list = sorted(protocol["participants"]["development"])
            ranks = (4, 8, 16)
            for r in ranks:
                pooled_mat[(mod_name, 128, r)] = {
                    "frob_fd": [], "frob_frob": [], "frob_rfd": [],
                    "op_fd": [], "op_frob": [], "op_rfd": [], "max_err": 0.0,
                }
            for base in BASES_8:
                pooled_w_int[(mod_name, base)] = {"norms": [], "bounds": [], "rel_norms": []}

            for seed in protocol["design"]["seeds"]:
                for delay in protocol["design"]["delays"]:
                    eps = simulate_episodes(tr, tr_y, dev, dev_y, dev_p, protocol, seed, delay, 128, ranks)

                    # Matrix geometry over ALL positive-correction episodes (beta > 1e-15), matching Table 5
                    for r in ranks:
                        factor_f = 2.0 * (r + 1) / 128.0
                        frob_fd, frob_frob, frob_rfd = [], [], []
                        op_fd, op_frob, op_rfd = [], [], []
                        max_frob_id_err = 0.0
                        dst = pooled_mat[(mod_name, 128, r)]
                        for ep in eps:
                            A_tilde, beta = ep["sketches"][r]
                            if beta <= 1e-15:
                                continue
                            E = ep["A"] - A_tilde
                            aF = factor_f * beta
                            e_fd_f = float(np.linalg.norm(E, "fro"))
                            e_frob_f = float(np.linalg.norm(E - aF * I_128, "fro"))
                            e_rfd_f = float(np.linalg.norm(E - beta * I_128, "fro"))
                            e_fd_o = float(np.linalg.norm(E, 2))
                            e_frob_o = float(np.linalg.norm(E - aF * I_128, 2))
                            e_rfd_o = float(np.linalg.norm(E - beta * I_128, 2))
                            lhs = e_frob_f**2 - e_fd_f**2
                            rhs = -(4.0 * (r + 1) ** 2 / 128.0) * (beta**2)
                            err = abs(lhs - rhs)
                            max_frob_id_err = max(max_frob_id_err, err)
                            dst["max_err"] = max(dst["max_err"], err)
                            # Verify Theorem 1 strict actual operator-norm dominance of alpha_F* over FD
                            require(e_frob_f < e_fd_f - 1e-12 and e_frob_o < e_fd_o - 1e-12,
                                    f"Strict dominance check failed for {mod_name} r={r}")
                            for lst, val in (
                                (frob_fd, e_fd_f), (frob_frob, e_frob_f), (frob_rfd, e_rfd_f),
                                (op_fd, e_fd_o), (op_frob, e_frob_o), (op_rfd, e_rfd_o),
                            ):
                                lst.append(val)
                            dst["frob_fd"].append(e_fd_f)
                            dst["frob_frob"].append(e_frob_f)
                            dst["frob_rfd"].append(e_rfd_f)
                            dst["op_fd"].append(e_fd_o)
                            dst["op_frob"].append(e_frob_o)
                            dst["op_rfd"].append(e_rfd_o)
                        exp2_matrix_rows.append({
                            "modality": mod_name, "width": 128, "rank": r, "seed": seed, "delay": delay,
                            "n_pos_beta_episodes": len(frob_fd),
                            "mean_frob_fd": float(np.mean(frob_fd)),
                            "mean_frob_frob_rfd": float(np.mean(frob_frob)),
                            "mean_frob_rfd": float(np.mean(frob_rfd)),
                            "mean_op_fd": float(np.mean(op_fd)),
                            "mean_op_frob_rfd": float(np.mean(op_frob)),
                            "mean_op_rfd": float(np.mean(op_rfd)),
                            "max_thm1_identity_err": max_frob_id_err,
                        })

                    # Evaluate all arms across all 8 bases & ranks {4, 8, 16}
                    for r in ranks:
                        factor_f = 2.0 * (r + 1) / 128.0
                        arms = ("exact", "exact_plus_alphaF", "exact_plus_beta", "fd", "rfd_frob", "rfd")
                        for base in BASES_8:
                            acc_counts = {arm: {s: [0, 0, 0, 0] for s in subj_list} for arm in arms}
                            w_int_norms, w_int_bounds, rel_int_norms = [], [], []
                            for ep in eps:
                                A = ep["A"]
                                B = ep["B"]
                                A_tilde, beta = ep["sketches"][r]
                                aF = factor_f * beta
                                W_map = {
                                    "exact": solve_checked(A + base * I_128, B),
                                    "exact_plus_alphaF": solve_checked(A + (base + aF) * I_128, B),
                                    "exact_plus_beta": solve_checked(A + (base + beta) * I_128, B),
                                    "fd": solve_checked(A_tilde + base * I_128, B),
                                    "rfd_frob": solve_checked(A_tilde + (base + aF) * I_128, B),
                                    "rfd": solve_checked(A_tilde + (base + beta) * I_128, B),
                                }
                                if r == 4 and ep["has_admitted_arrival"] and beta > 1e-15:
                                    W_int = (W_map["rfd"] - W_map["fd"]) - (W_map["exact_plus_beta"] - W_map["exact"])
                                    E = A - A_tilde
                                    norm_int = float(np.linalg.norm(W_int, 2))
                                    norm_E = float(np.linalg.norm(E, 2))
                                    norm_B = float(np.linalg.norm(B, 2))
                                    norm_W00 = float(np.linalg.norm(W_map["exact"], 2))
                                    bound_int = (beta * norm_E * (2.0 * base + beta) / (base**2 * (base + beta) ** 2)) * norm_B
                                    require(norm_int <= bound_int * (1.0 + 1e-9), f"Theorem 2 bound violated: {norm_int} > {bound_int}")
                                    w_int_norms.append(norm_int)
                                    w_int_bounds.append(bound_int)
                                    rel_int_norms.append(norm_int / max(norm_W00, 1e-15))
                                    pooled_w_int[(mod_name, base)]["norms"].append(norm_int)
                                    pooled_w_int[(mod_name, base)]["bounds"].append(bound_int)
                                    pooled_w_int[(mod_name, base)]["rel_norms"].append(norm_int / max(norm_W00, 1e-15))

                                for arm in arms:
                                    sc = score_predictions(W_map[arm], ep, subj_list)
                                    for s in subj_list:
                                        for k_i in range(4):
                                            acc_counts[arm][s][k_i] += sc[s][k_i]

                            for arm in arms:
                                qh = sum(acc_counts[arm][s][0] for s in subj_list)
                                qn = sum(acc_counts[arm][s][1] for s in subj_list)
                                oh = sum(acc_counts[arm][s][2] for s in subj_list)
                                on = sum(acc_counts[arm][s][3] for s in subj_list)
                                exp2_cond_rows.append({
                                    "modality": mod_name, "width": 128, "rank": r,
                                    "seed": seed, "delay": delay, "base": base, "arm": arm,
                                    "q_hit": qh, "q_n": qn, "Q_percent": 100.0 * qh / qn,
                                    "old_hit": oh, "old_n": on, "old_percent": 100.0 * oh / on,
                                })
                                if r == 4:
                                    for s in subj_list:
                                        sh, sn, soh, son = acc_counts[arm][s]
                                        exp2_person_rows.append({
                                            "modality": mod_name, "width": 128, "rank": r,
                                            "seed": seed, "delay": delay, "base": base, "arm": arm,
                                            "subject": s, "q_hit": sh, "q_n": sn, "old_hit": soh, "old_n": son,
                                        })

                            if r == 4:
                                q_of = lambda a: 100.0 * sum(acc_counts[a][s][0] for s in subj_list) / sum(acc_counts[a][s][1] for s in subj_list)
                                o_of = lambda a: 100.0 * sum(acc_counts[a][s][2] for s in subj_list) / sum(acc_counts[a][s][3] for s in subj_list)
                                iq = (q_of("rfd") - q_of("fd")) - (q_of("exact_plus_beta") - q_of("exact"))
                                iold = (o_of("rfd") - o_of("fd")) - (o_of("exact_plus_beta") - o_of("exact"))
                                exp1_rows.append({
                                    "modality": mod_name, "seed": seed, "delay": delay, "base": base,
                                    "Q_exact": q_of("exact"), "Q_exact_beta": q_of("exact_plus_beta"),
                                    "Q_fd": q_of("fd"), "Q_rfd_frob": q_of("rfd_frob"), "Q_rfd": q_of("rfd"),
                                    "I_Q_pp": iq, "I_old_pp": iold,
                                    "median_W_int_norm": float(np.median(w_int_norms)),
                                    "median_W_int_bound": float(np.median(w_int_bounds)),
                                    "median_rel_W_int_norm": float(np.median(rel_int_norms)),
                                })

        # ===== PART B: p=1024, gyro, rank=4, bases {0.001, 0.1, 1.0, 10.0} =====
        protocol, (tr, tr_y, _), (dev, dev_y, dev_p) = load_hapt_dev("gyro")
        subj_list = sorted(protocol["participants"]["development"])
        I_1024 = np.eye(1024, dtype=np.float64)
        factor_f_1024 = 2.0 * (4 + 1) / 1024.0
        pooled_mat[("gyroscope", 1024, 4)] = {
            "frob_fd": [], "frob_frob": [], "frob_rfd": [],
            "op_fd": [], "op_frob": [], "op_rfd": [], "max_err": 0.0,
        }
        dst1024 = pooled_mat[("gyroscope", 1024, 4)]
        for seed in protocol["design"]["seeds"]:
            for delay in protocol["design"]["delays"]:
                eps = simulate_episodes(tr, tr_y, dev, dev_y, dev_p, protocol, seed, delay, 1024, (4,))
                frob_fd, frob_frob, frob_rfd = [], [], []
                op_fd, op_frob, op_rfd = [], [], []
                max_err = 0.0
                for ep in eps:
                    A_tilde, beta = ep["sketches"][4]
                    if beta <= 1e-15:
                        continue
                    E = ep["A"] - A_tilde
                    aF = factor_f_1024 * beta
                    e_fd_f = float(np.linalg.norm(E, "fro"))
                    e_frob_f = float(np.linalg.norm(E - aF * I_1024, "fro"))
                    e_rfd_f = float(np.linalg.norm(E - beta * I_1024, "fro"))
                    e_fd_o = float(np.linalg.norm(E, 2))
                    e_frob_o = float(np.linalg.norm(E - aF * I_1024, 2))
                    e_rfd_o = float(np.linalg.norm(E - beta * I_1024, 2))
                    err = abs((e_frob_f**2 - e_fd_f**2) - (-(4.0 * 25.0 / 1024.0) * beta**2))
                    max_err = max(max_err, err)
                    dst1024["max_err"] = max(dst1024["max_err"], err)
                    require(e_frob_f < e_fd_f - 1e-12 and e_frob_o < e_fd_o - 1e-12,
                            "Strict dominance check failed at p=1024")
                    for lst, val in (
                        (frob_fd, e_fd_f), (frob_frob, e_frob_f), (frob_rfd, e_rfd_f),
                        (op_fd, e_fd_o), (op_frob, e_frob_o), (op_rfd, e_rfd_o),
                    ):
                        lst.append(val)
                    dst1024["frob_fd"].append(e_fd_f)
                    dst1024["frob_frob"].append(e_frob_f)
                    dst1024["frob_rfd"].append(e_rfd_f)
                    dst1024["op_fd"].append(e_fd_o)
                    dst1024["op_frob"].append(e_frob_o)
                    dst1024["op_rfd"].append(e_rfd_o)
                exp2_matrix_rows.append({
                    "modality": "gyroscope", "width": 1024, "rank": 4, "seed": seed, "delay": delay,
                    "n_pos_beta_episodes": len(frob_fd),
                    "mean_frob_fd": float(np.mean(frob_fd)),
                    "mean_frob_frob_rfd": float(np.mean(frob_frob)),
                    "mean_frob_rfd": float(np.mean(frob_rfd)),
                    "mean_op_fd": float(np.mean(op_fd)),
                    "mean_op_frob_rfd": float(np.mean(op_frob)),
                    "mean_op_rfd": float(np.mean(op_rfd)),
                    "max_thm1_identity_err": max_err,
                })
                for base in (0.001, 0.1, 1.0, 10.0):
                    arms = ("exact", "exact_plus_alphaF", "exact_plus_beta", "fd", "rfd_frob", "rfd")
                    acc_counts = {arm: {s: [0, 0, 0, 0] for s in subj_list} for arm in arms}
                    for ep in eps:
                        A = ep["A"]
                        B = ep["B"]
                        A_tilde, beta = ep["sketches"][4]
                        aF = factor_f_1024 * beta
                        W_map = {
                            "exact": solve_checked(A + base * I_1024, B),
                            "exact_plus_alphaF": solve_checked(A + (base + aF) * I_1024, B),
                            "exact_plus_beta": solve_checked(A + (base + beta) * I_1024, B),
                            "fd": solve_checked(A_tilde + base * I_1024, B),
                            "rfd_frob": solve_checked(A_tilde + (base + aF) * I_1024, B),
                            "rfd": solve_checked(A_tilde + (base + beta) * I_1024, B),
                        }
                        for arm in arms:
                            sc = score_predictions(W_map[arm], ep, subj_list)
                            for s in subj_list:
                                for k_i in range(4):
                                    acc_counts[arm][s][k_i] += sc[s][k_i]
                    for arm in arms:
                        qh = sum(acc_counts[arm][s][0] for s in subj_list)
                        qn = sum(acc_counts[arm][s][1] for s in subj_list)
                        oh = sum(acc_counts[arm][s][2] for s in subj_list)
                        on = sum(acc_counts[arm][s][3] for s in subj_list)
                        exp2_cond_rows.append({
                            "modality": "gyroscope", "width": 1024, "rank": 4,
                            "seed": seed, "delay": delay, "base": base, "arm": arm,
                            "q_hit": qh, "q_n": qn, "Q_percent": 100.0 * qh / qn,
                            "old_hit": oh, "old_n": on, "old_percent": 100.0 * oh / on,
                        })

    def write_csv(path: Path, rows: list[dict]):
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    write_csv(out_dir / "exp1_interaction_decay.csv", exp1_rows)
    write_csv(out_dir / "exp2_conditions.csv", exp2_cond_rows)
    write_csv(out_dir / "exp2_person_counts.csv", exp2_person_rows)
    write_csv(out_dir / "exp2_matrix_errors.csv", exp2_matrix_rows)

    summary = {"wall_seconds": round(time.perf_counter() - t0, 2)}

    exp1_sum = {}
    for mod in ("accelerometer", "gyroscope"):
        exp1_sum[mod] = {}
        for base in BASES_8:
            sub = [r for r in exp1_rows if r["modality"] == mod and r["base"] == base]
            pw = pooled_w_int[(mod, base)]
            exp1_sum[mod][str(base)] = {
                "I_Q_pp": round(float(np.mean([r["I_Q_pp"] for r in sub])), 4),
                "Q_exact": round(float(np.mean([r["Q_exact"] for r in sub])), 4),
                "Q_fd": round(float(np.mean([r["Q_fd"] for r in sub])), 4),
                "Q_rfd_frob": round(float(np.mean([r["Q_rfd_frob"] for r in sub])), 4),
                "Q_rfd": round(float(np.mean([r["Q_rfd"] for r in sub])), 4),
                "median_W_int_norm": round(float(np.median(pw["norms"])), 6),
                "median_W_int_bound": round(float(np.median(pw["bounds"])), 6),
                "median_rel_W_int_norm": round(float(np.median(pw["rel_norms"])), 6),
                "n_admitted_pos_beta_episodes": len(pw["norms"]),
            }
    summary["exp1_interaction_decay"] = exp1_sum

    exp2_sum = {}
    for mod, w, r in [
        ("accelerometer", 128, 4), ("accelerometer", 128, 8), ("accelerometer", 128, 16),
        ("gyroscope", 128, 4), ("gyroscope", 128, 8), ("gyroscope", 128, 16),
        ("gyroscope", 1024, 4),
    ]:
        key = f"{mod}_p{w}_r{r}"
        pm = pooled_mat[(mod, w, r)]
        entry = {
            "n_pos_beta_episodes": len(pm["frob_fd"]),
            "frob_fd": round(float(np.mean(pm["frob_fd"])), 6),
            "frob_frob_rfd": round(float(np.mean(pm["frob_frob"])), 6),
            "frob_rfd": round(float(np.mean(pm["frob_rfd"])), 6),
            "op_fd": round(float(np.mean(pm["op_fd"])), 6),
            "op_frob_rfd": round(float(np.mean(pm["op_frob"])), 6),
            "op_rfd": round(float(np.mean(pm["op_rfd"])), 6),
            "max_thm1_identity_err": float(pm["max_err"]),
            "bases": {},
        }
        for base in (0.001, 0.1, 1.0, 10.0):
            bdict = {}
            for arm in ("exact", "exact_plus_alphaF", "exact_plus_beta", "fd", "rfd_frob", "rfd"):
                csub = [x for x in exp2_cond_rows if x["modality"] == mod and x["width"] == w and x["rank"] == r and x["base"] == base and x["arm"] == arm]
                bdict[arm] = {
                    "Q": round(float(np.mean([x["Q_percent"] for x in csub])), 4),
                    "old": round(float(np.mean([x["old_percent"] for x in csub])), 4),
                }
            bdict["I_Q_beta"] = round((bdict["rfd"]["Q"] - bdict["fd"]["Q"]) - (bdict["exact_plus_beta"]["Q"] - bdict["exact"]["Q"]), 4)
            bdict["I_Q_alphaF"] = round((bdict["rfd_frob"]["Q"] - bdict["fd"]["Q"]) - (bdict["exact_plus_alphaF"]["Q"] - bdict["exact"]["Q"]), 4)
            entry["bases"][str(base)] = bdict
        exp2_sum[key] = entry
    summary["exp2_frob_and_rank"] = exp2_sum

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Completed run_experiments.py in {summary['wall_seconds']}s -> {out_dir / 'summary.json'}")
    for key, entry in exp2_sum.items():
        print(f"  {key:24s} (n_ep={entry['n_pos_beta_episodes']}): "
              f"Frob={entry['frob_fd']:.2f}/{entry['frob_frob_rfd']:.2f}/{entry['frob_rfd']:.2f} "
              f"Op={entry['op_fd']:.2f}/{entry['op_frob_rfd']:.2f}/{entry['op_rfd']:.2f} "
              f"max_err={entry['max_thm1_identity_err']:.2e}")
    for mod in ("accelerometer", "gyroscope"):
        print(f"  Exp1 {mod} ||Delta_int||_2 (pooled median, n={exp1_sum[mod]['0.001']['n_admitted_pos_beta_episodes']}): "
              f"lam=.001={exp1_sum[mod]['0.001']['median_W_int_norm']:.2f}, lam=30={exp1_sum[mod]['30.0']['median_W_int_norm']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT, help="Output directory for CSV/JSON results.")
    args = parser.parse_args()
    run_all(args.output)


if __name__ == "__main__":
    main()
