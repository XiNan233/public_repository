"""Compare class-balanced readouts on screened frozen features.

The source screens remove listed RGB duplicates and empty or duplicate
token sequences. ESC-50 uses only embeddings with a recording match.
Images and text split validation rows by class, audio by recording group.
Schedules 101--105 select penalties. Schedules 201--210 evaluate selected
policies on distinct rows. These schedules were used in earlier analyses.
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PUB = HERE.parents[1]
OUT = HERE
OUT.mkdir(parents=True, exist_ok=True)

BASES = (0.001, 0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
SLDA_EXTRA_BASES = (300.0, 1000.0)
SLDA_BASES = BASES + SLDA_EXTRA_BASES
RANPAC_FIXED_EXTRA_BASES = (300.0, 1000.0, 3000.0, 10000.0)
RANPAC_FIXED_BASES = BASES + RANPAC_FIXED_EXTRA_BASES
SGD_WDS = (0.0001, 0.001, 0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0)


# ---------------------------------------------------------------------------
# Statistical helpers (Wilcoxon, exact/MC paired permutation, BCa 95% CI, r)
# ---------------------------------------------------------------------------

def snap_abs_ties(abs_nz: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Cluster near-equal absolute differences within pure relative tolerance tol.

    Prevents IEEE-754 float64 rounding (~1e-14) from splitting identical rational
    hit-rate differences into distinct ranks before Wilcoxon mid-rank assignment,
    without collapsing distinct tiny-scale values (< 1e-9).
    """
    a = np.asarray(abs_nz, dtype=np.float64)
    if len(a) <= 1:
        return a.copy()
    order = np.argsort(a, kind="mergesort")
    out = np.empty_like(a)
    grp_start = 0
    for i in range(1, len(a) + 1):
        if i == len(a) or abs(a[order[i]] - a[order[grp_start]]) > tol * abs(a[order[grp_start]]):
            out[order[grp_start:i]] = float(np.mean(a[order[grp_start:i]]))
            grp_start = i
    return out


def exact_wilcoxon_midrank_p(nz: np.ndarray, tol: float = 1e-9) -> float:
    """Exact two-sided tie-aware Wilcoxon signed-rank permutation p-value over mid-ranks.

    Snaps near-tied absolute values within relative tolerance `tol` before ranking, then
    uses exact dynamic programming on doubled integer mid-ranks (2 * rankdata(|nz|)),
    which handles half-integer tied mid-ranks with zero floating-point error and
    coincides with scipy.stats.wilcoxon(..., method='exact') whenever no ties occur.
    """
    nz = np.asarray(nz, dtype=np.float64)
    nz = nz[nz != 0.0]
    m = len(nz)
    if m == 0:
        return 1.0
    ranks = stats.rankdata(snap_abs_ties(np.abs(nz), tol=tol))
    r2 = np.rint(2.0 * ranks).astype(np.int64)
    tot = int(r2.sum())
    dp = np.zeros(tot + 1, dtype=np.int64)
    dp[0] = 1
    cur_max = 0
    for w in r2:
        wi = int(w)
        dp[wi : cur_max + wi + 1] += dp[: cur_max + 1]
        cur_max += wi
    w_obs = int(r2[nz > 0].sum())
    dev = abs(2 * w_obs - tot)
    s_vals = np.arange(tot + 1, dtype=np.int64)
    tail = int(dp[np.abs(2 * s_vals - tot) >= dev].sum())
    return float(min(1.0, tail / (1 << m)))


def exact_wilcoxon_onesided_midrank_p(nz: np.ndarray, alternative: str, tol: float = 1e-9) -> float:
    """Exact one-sided tie-aware Wilcoxon signed-rank permutation p-value over mid-ranks.

    `alternative` must be 'greater' (upper tail W+ >= w_obs) or 'less' (lower tail W+ <= w_obs).
    """
    nz = np.asarray(nz, dtype=np.float64)
    nz = nz[nz != 0.0]
    m = len(nz)
    if m == 0:
        return 1.0
    ranks = stats.rankdata(snap_abs_ties(np.abs(nz), tol=tol))
    r2 = np.rint(2.0 * ranks).astype(np.int64)
    tot = int(r2.sum())
    dp = np.zeros(tot + 1, dtype=np.int64)
    dp[0] = 1
    cur_max = 0
    for w in r2:
        wi = int(w)
        dp[wi : cur_max + wi + 1] += dp[: cur_max + 1]
        cur_max += wi
    w_obs = int(r2[nz > 0].sum())
    s_vals = np.arange(tot + 1, dtype=np.int64)
    if alternative == "greater":
        tail = int(dp[s_vals >= w_obs].sum())
    elif alternative == "less":
        tail = int(dp[s_vals <= w_obs].sum())
    else:
        raise ValueError(f"Unsupported alternative: {alternative!r}")
    return float(min(1.0, tail / (1 << m)))


def compute_stratum_uniform_rate(strata_hits: dict) -> tuple[float, float]:
    """Compute populated-stratum uniform rate (%) and query-pooled rate (%) over non-empty strata."""
    populated = [np.asarray(v, dtype=np.float64) for v in strata_hits.values() if len(v) > 0]
    if not populated:
        return 0.0, 0.0
    q_uniform = 100.0 * float(np.mean([float(np.mean(v)) for v in populated]))
    total_hits = float(sum(float(np.sum(v)) for v in populated))
    total_n = int(sum(len(v) for v in populated))
    q_pooled = 100.0 * total_hits / max(total_n, 1)
    return q_uniform, q_pooled


def paired_inference(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 20261129) -> dict:
    """Paired statistics for d = a - b (in percentage points if inputs are %)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1)) if n > 1 else 0.0
    dz = float(mean_d / sd_d) if sd_d > 1e-15 else 0.0
    wins = int(np.sum(d > 1e-12))
    ties = int(np.sum(np.abs(d) <= 1e-12))
    losses = int(np.sum(d < -1e-12))

    # Exact tie-aware Wilcoxon signed-rank permutation over mid-ranks for m <= 20, normal approx for m > 20
    nz = d[np.abs(d) > 1e-12]
    if len(nz) == 0:
        w_p = 1.0
        rb_r = 0.0
    else:
        abs_snapped = snap_abs_ties(np.abs(nz))
        if len(nz) <= 20:
            w_p = exact_wilcoxon_midrank_p(nz)
        else:
            nz_snapped = np.sign(nz) * abs_snapped
            w_p = float(stats.wilcoxon(nz_snapped, alternative="two-sided", method="approx").pvalue)
        # Rank-biserial correlation: (W+ - W-) / (m(m+1)/2)
        ranks = stats.rankdata(abs_snapped)
        w_pos = float(np.sum(ranks[nz > 0]))
        w_neg = float(np.sum(ranks[nz < 0]))
        rb_r = float((w_pos - w_neg) / (w_pos + w_neg))

    # Exact paired sign-flip permutation test if n <= 15 else 10,000 MC flips
    rng = np.random.default_rng(seed)
    if n <= 15:
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm_means = (bits @ d) / n
        perm_p = float(np.mean(np.abs(perm_means) >= abs(mean_d) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
        perm_means = (signs @ d) / n
        perm_p = float((1 + np.sum(np.abs(perm_means) >= abs(mean_d) - 1e-12)) / (n_boot + 1))

    # BCa 95% bootstrap CI
    if sd_d <= 1e-15 or n < 3:
        ci_lo, ci_hi = mean_d, mean_d
    else:
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_means = d[idx].mean(axis=1)
        # Bias-correction z0
        prop_lt = float(np.mean(boot_means < mean_d))
        prop_lt = min(max(prop_lt, 1.0 / (2 * n_boot)), 1.0 - 1.0 / (2 * n_boot))
        z0 = float(stats.norm.ppf(prop_lt))
        # Jackknife acceleration a_hat
        jack = np.array([(d.sum() - d[i]) / (n - 1) for i in range(n)], dtype=np.float64)
        j_bar = float(jack.mean())
        num = float(np.sum((j_bar - jack) ** 3))
        den = float(6.0 * (np.sum((j_bar - jack) ** 2) ** 1.5))
        acc = num / den if abs(den) > 1e-15 else 0.0
        z_lo = stats.norm.ppf(0.025)
        z_hi = stats.norm.ppf(0.975)
        a1 = float(stats.norm.cdf(z0 + (z0 + z_lo) / max(1.0 - acc * (z0 + z_lo), 1e-6)))
        a2 = float(stats.norm.cdf(z0 + (z0 + z_hi) / max(1.0 - acc * (z0 + z_hi), 1e-6)))
        a1 = min(max(a1, 0.0005), 0.9995)
        a2 = min(max(a2, 0.0005), 0.9995)
        ci_lo = float(np.quantile(boot_means, a1))
        ci_hi = float(np.quantile(boot_means, a2))

    return {
        "n": n,
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "bca_ci95": [ci_lo, ci_hi],
        "wilcoxon_p": w_p,
        "perm_p": perm_p,
        "rank_biserial_r": rb_r,
        "cohen_dz": dz,
        "wtl": [wins, ties, losses],
    }


def friedman_holm(scores_by_method: dict[str, np.ndarray], reference: str) -> dict:
    """Friedman omnibus test + Holm-adjusted Wilcoxon post-hoc vs reference."""
    keys = list(scores_by_method.keys())
    mat = np.column_stack([scores_by_method[k] for k in keys])
    if mat.shape[0] < 3 or mat.shape[1] < 3:
        return {"friedman_stat": None, "friedman_p": None, "holm_vs_ref": {}}
    # Check non-constant rows
    if np.all(np.ptp(mat, axis=1) < 1e-12):
        return {"friedman_stat": 0.0, "friedman_p": 1.0, "holm_vs_ref": {}}
    stat, fp = stats.friedmanchisquare(*[mat[:, j] for j in range(mat.shape[1])])
    others = [k for k in keys if k != reference]
    raw_ps = []
    details = {}
    for k in others:
        inf = paired_inference(scores_by_method[k], scores_by_method[reference])
        details[k] = inf
        raw_ps.append((k, inf["wilcoxon_p"]))
    raw_ps.sort(key=lambda x: x[1])
    m = len(raw_ps)
    prev = 0.0
    for idx, (k, p) in enumerate(raw_ps):
        adj = min(1.0, max(prev, p * (m - idx)))
        prev = adj
        details[k]["holm_p"] = float(adj)
    return {"friedman_stat": float(stat), "friedman_p": float(fp), "holm_vs_ref": details}


def friedman_holm_atomic(
    scores_by_method: dict[str, np.ndarray],
    reference: str,
    composite_selectors: tuple[str, ...] = ("pareto_dev", "ranpac_la"),
) -> dict:
    """Use base methods for the omnibus and all named contrasts for Holm.

    The Holm family is defined by panel, endpoint and reference before
    inspecting scores. A selector always keeps its own place, even when
    it chooses another named method. The split dictionaries are for display.
    """
    sel_set = set(composite_selectors)
    atomic_scores = {k: v for k, v in scores_by_method.items() if k not in sel_set}
    res = friedman_holm(atomic_scores, reference=reference)
    details = res["holm_vs_ref"]
    selectors = {
        k: paired_inference(scores_by_method[k], scores_by_method[reference])
        for k in composite_selectors if k in scores_by_method and k != reference
    }
    all_tests = [*details.values(), *selectors.values()]
    prev = 0.0
    for i, inf in enumerate(sorted(all_tests, key=lambda v: v["wilcoxon_p"])):
        prev = min(1.0, max(prev, (len(all_tests) - i) * inf["wilcoxon_p"]))
        inf["holm_p"] = prev
    res["atomic_methods"] = list(atomic_scores)
    res["selector_holm_vs_ref"] = selectors
    res["holm_family_size"] = len(all_tests)
    return res


# ---------------------------------------------------------------------------
# Clean deduplicated dataset loaders
# ---------------------------------------------------------------------------

def load_clean_deep_dataset(name: str) -> dict:
    hf = PUB / "data" / "historical_features"
    sa = PUB / "data" / "source_audits"
    X_tr = np.load(hf / name / "train" / "features.npy").astype(np.float64)
    y_tr = np.load(hf / name / "train" / "labels.npy").astype(np.int64)
    X_va = np.load(hf / name / "validation" / "features.npy").astype(np.float64)
    y_va = np.load(hf / name / "validation" / "labels.npy").astype(np.int64)

    orig_tr, orig_va = len(X_tr), len(X_va)

    if name in ("cifar100_dinov2", "twenty_newsgroups_minilm"):
        bad_tr, bad_va = set(), set()
        with (sa / "duplicate_input_members_official_ids.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["dataset"] != name:
                    continue
                if row["feature_split"] == "train":
                    bad_tr.add(int(row["feature_row"]))
                elif row["feature_split"] == "validation":
                    bad_va.add(int(row["feature_row"]))
        keep_tr = np.array([i not in bad_tr for i in range(len(X_tr))], dtype=bool)
        keep_va = np.array([i not in bad_va for i in range(len(X_va))], dtype=bool)
        keep_tr &= np.isfinite(X_tr).all(axis=1) & (np.linalg.norm(X_tr, axis=1) > 1e-8)
        keep_va &= np.isfinite(X_va).all(axis=1) & (np.linalg.norm(X_va, axis=1) > 1e-8)
        X_tr, y_tr = X_tr[keep_tr], y_tr[keep_tr]
        X_va, y_va = X_va[keep_va], y_va[keep_va]
    elif name == "esc50_ast":
        ok_tr, ok_va = set(), set()
        tr_g, va_g = set(), set()
        row_to_group: dict[int, float] = {}
        with (sa / "audio_source_correspondence_official_ids.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                grp_s = row["official_recording_group"].strip()
                if not grp_s or grp_s.lower() == "nan":
                    continue
                grp = float(grp_s)
                frow = int(row["feature_row"])
                if row["feature_split"] == "train":
                    ok_tr.add(frow)
                    tr_g.add(grp)
                elif row["feature_split"] == "validation":
                    ok_va.add(frow)
                    va_g.add(grp)
                    row_to_group[frow] = grp
        assert len(tr_g & va_g) == 0, "Recording group overlap!"
        keep_tr = np.array([i in ok_tr for i in range(len(X_tr))], dtype=bool)
        keep_va_rows = sorted(ok_va)
        va_groups = np.array([row_to_group[r] for r in keep_va_rows])
        X_tr, y_tr = X_tr[keep_tr], y_tr[keep_tr]
        X_va, y_va = X_va[keep_va_rows], y_va[keep_va_rows]
    else:
        raise ValueError(name)

    # Split clean validation deterministically into strictly disjoint dev_val & held_val.
    # For ESC-50, partition by official_recording_group so ZERO recording groups cross dev/held!
    rng = np.random.default_rng(20261129)
    if name == "esc50_ast":
        dev_groups, held_groups = set(), set()
        # Group-stratified split: assign whole recording groups to dev or held per class
        grp_to_rows: dict[float, list[int]] = {}
        for idx_i, g in enumerate(va_groups):
            grp_to_rows.setdefault(float(g), []).append(idx_i)
        # Assign groups sorted by class so every class gets ~half in dev and ~half in held
        assigned = {}
        for c in np.unique(y_va):
            c_grps = sorted({float(va_groups[i]) for i in np.flatnonzero(y_va == c) if float(va_groups[i]) not in assigned})
            c_grps = list(rng.permutation(c_grps))
            mid = len(c_grps) // 2
            for g in c_grps[:mid]:
                assigned[g] = "dev"
                dev_groups.add(g)
            for g in c_grps[mid:]:
                assigned[g] = "held"
                held_groups.add(g)
        assert len(dev_groups & held_groups) == 0, "ESC-50 dev/held recording-group leak!"
        assert len(tr_g & dev_groups) == 0 and len(tr_g & held_groups) == 0
        dev_idx = np.array([i for i, g in enumerate(va_groups) if assigned[float(g)] == "dev"], dtype=np.int64)
        held_idx = np.array([i for i, g in enumerate(va_groups) if assigned[float(g)] == "held"], dtype=np.int64)
    else:
        dev_idx, held_idx = [], []
        for c in np.unique(y_va):
            idx = np.flatnonzero(y_va == c)
            idx = rng.permutation(idx)
            mid = len(idx) // 2
            dev_idx.append(idx[:mid])
            held_idx.append(idx[mid:])
        dev_idx = np.concatenate(dev_idx)
        held_idx = np.concatenate(held_idx)
    assert len(set(dev_idx.tolist()) & set(held_idx.tolist())) == 0

    return {
        "name": name,
        "X_tr": X_tr,
        "y_tr": y_tr,
        "X_dev": X_va[dev_idx],
        "y_dev": y_va[dev_idx],
        "X_held": X_va[held_idx],
        "y_held": y_va[held_idx],
        "orig_counts": [orig_tr, orig_va],
        "clean_counts": [len(X_tr), len(dev_idx), len(held_idx)],
        "n_classes": int(len(np.unique(y_tr))),
        "dim": int(X_tr.shape[1]),
    }


# ---------------------------------------------------------------------------
# Fast streaming protocol & all readout baselines
# ---------------------------------------------------------------------------

def make_projection(seed: int, p: int, d_in: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed ^ 23063))
    return rng.normal(0.0, 1.0 / math.sqrt(d_in), size=(p, d_in))


def project_relu(X: np.ndarray, P: np.ndarray) -> np.ndarray:
    p = P.shape[0]
    Z = np.maximum(X @ P.T, 0.0)
    Z *= math.sqrt(32.0 / p)
    return Z


class SharedMahalanobisGate:
    """Exact diagonal relative Mahalanobis distance gate matching main.tex (filtered to admitted classes)."""

    def __init__(self, d_in: int, cal_cap: int = 64, q: float = 0.90):
        self.d = d_in
        self.cal_cap = cal_cap
        self.q = q
        self.counts: dict[int, int] = {}
        self.sums: dict[int, np.ndarray] = {}
        self.sq_sums: dict[int, np.ndarray] = {}
        self.cal_ring: list[tuple[np.ndarray, int]] = []

    def add_fit(self, X: np.ndarray, y: np.ndarray):
        for x, c_raw in zip(X, y):
            c = int(c_raw)
            if c not in self.counts:
                self.counts[c] = 0
                self.sums[c] = np.zeros(self.d, np.float64)
                self.sq_sums[c] = np.zeros(self.d, np.float64)
            self.counts[c] += 1
            self.sums[c] += x
            self.sq_sums[c] += x * x

    def add_cal(self, X: np.ndarray, y: np.ndarray | None = None):
        if y is None:
            for x in X:
                self.cal_ring.append((x, -1))
        else:
            for x, c_raw in zip(X, y):
                self.cal_ring.append((x, int(c_raw)))
        if len(self.cal_ring) > self.cal_cap:
            self.cal_ring = self.cal_ring[-self.cal_cap :]

    def scores(self, X: np.ndarray) -> np.ndarray:
        classes = sorted(self.counts.keys())
        n_tot = sum(self.counts[c] for c in classes)
        mus = np.stack([self.sums[c] / self.counts[c] for c in classes], axis=0)
        mu_b = sum(self.sums[c] for c in classes) / n_tot
        s_w = np.zeros(self.d, np.float64)
        s_b = np.zeros(self.d, np.float64)
        for j, c in enumerate(classes):
            nc = self.counts[c]
            s_w += np.maximum(self.sq_sums[c] - nc * (mus[j] ** 2), 0.0)
            s_b += nc * ((mus[j] - mu_b) ** 2)
        v_w = np.maximum(0.9 * s_w / n_tot + 0.1, 1e-4)
        v_bg = np.maximum(0.9 * (s_w + s_b) / n_tot + 0.1, 1e-4)
        diff_bg = X - mu_b[None, :]
        d_bg = np.sum((diff_bg * diff_bg) / v_bg[None, :], axis=1)
        min_dc = np.full(len(X), np.inf, dtype=np.float64)
        for j in range(len(classes)):
            diff_c = X - mus[j][None, :]
            dc = np.sum((diff_c * diff_c) / v_w[None, :], axis=1)
            min_dc = np.minimum(min_dc, dc)
        return min_dc - d_bg

    def threshold(self, known_set: set[int] | None = None) -> float:
        if not self.cal_ring:
            return np.inf
        if known_set is not None:
            elig = [x for x, c in self.cal_ring if c < 0 or c in known_set]
        else:
            elig = [x for x, _ in self.cal_ring]
        if not elig:
            return np.inf
        cal_X = np.stack(elig, axis=0)
        return float(np.quantile(self.scores(cal_X), self.q))

    def accept(self, X: np.ndarray, known_set: set[int] | None = None) -> np.ndarray:
        tau = self.threshold(known_set)
        return self.scores(X) <= tau


class PerClassRFDTracker:
    """Maintains exact class-balanced (A, B), per-class rank-r FD sketch,
    Trace-Matched Ward (rank-r centers), RanPAC global Gram, and Global RFD sketch."""

    def __init__(self, p: int, rank: int = 4, global_rank: int | None = None, er_cap: int = 200, seed: int = 0):
        self.p = p
        self.rank = rank
        self.global_rank = global_rank if global_rank is not None else min(p - 1, rank * 10)
        self.slots: dict[int, dict] = {}
        self.global_A = np.zeros((p, p), np.float64)
        self.global_B_sum: dict[int, np.ndarray] = {}
        self.global_n = 0
        # Pooled global RFD
        self.g_rows = np.empty((0, p), np.float64)
        self.g_alpha = 0.0
        # Reservoir replay for Online SGD + ER (budget matched to RFD)
        self.er_cap = er_cap
        self.er_phi: list[np.ndarray] = []
        self.er_y: list[int] = []
        self.er_seen = 0
        self.rng = np.random.default_rng(seed + 9991)
        self.sgd_W: dict[int, np.ndarray] = {}

    def ingest(self, phi: np.ndarray, y: np.ndarray):
        for z, c_raw in zip(phi, y):
            c = int(c_raw)
            if c not in self.slots:
                self.slots[c] = {
                    "count": 0,
                    "A_sum": np.zeros((self.p, self.p), np.float64),
                    "sum": np.zeros(self.p, np.float64),
                    "rows": np.empty((0, self.p), np.float64),
                    "alpha": 0.0,
                    # Trace-Matched Ward
                    "w_centers": np.empty((0, self.p), np.float64),
                    "w_masses": np.empty((0,), np.float64),
                    "w_sse": 0.0,
                }
                self.global_B_sum[c] = np.zeros(self.p, np.float64)
            s = self.slots[c]
            s["A_sum"] += np.outer(z, z)
            s["sum"] += z
            self.global_A += np.outer(z, z)
            self.global_B_sum[c] += z
            self.global_n += 1

            # Per-class rank-r FD / RFD
            if s["count"] < self.rank:
                s["rows"] = np.vstack((s["rows"], z[None, :]))
            else:
                work = np.vstack((s["rows"], z[None, :]))
                _, sv, vh = np.linalg.svd(work, full_matrices=False)
                delta = float(sv[-1] ** 2)
                s["rows"] = np.sqrt(np.maximum(sv[: self.rank] ** 2 - delta, 0.0))[:, None] * vh[: self.rank]
                s["alpha"] += 0.5 * delta

            # Per-class Trace-Matched Ward (rank-r centers)
            if len(s["w_masses"]) < self.rank:
                s["w_centers"] = np.vstack((s["w_centers"], z[None, :]))
                s["w_masses"] = np.append(s["w_masses"], 1.0)
            else:
                # Append as temporary (r+1) center and merge cheapest Ward pair
                C = np.vstack((s["w_centers"], z[None, :]))
                M = np.append(s["w_masses"], 1.0)
                k = len(M)
                best_cost = np.inf
                best_ij = (0, 1)
                for i in range(k):
                    for j in range(i + 1, k):
                        d2 = float(np.sum((C[i] - C[j]) ** 2))
                        cost = (M[i] * M[j] / (M[i] + M[j])) * d2
                        if cost < best_cost:
                            best_cost = cost
                            best_ij = (i, j)
                i, j = best_ij
                mi, mj = M[i], M[j]
                new_m = mi + mj
                new_c = (mi * C[i] + mj * C[j]) / new_m
                keep = [idx for idx in range(k) if idx not in (i, j)]
                s["w_centers"] = np.vstack((C[keep], new_c[None, :]))
                s["w_masses"] = np.append(M[keep], new_m)
                s["w_sse"] += best_cost

            # Pooled Global RFD (block-doubling exact FD: shrink when buffer reaches 2*global_rank -> fast at p=1024)
            self.g_rows = np.vstack((self.g_rows, z[None, :]))
            if len(self.g_rows) >= 2 * self.global_rank:
                _, gsv, gvh = np.linalg.svd(self.g_rows, full_matrices=False)
                gdelta = float(gsv[self.global_rank] ** 2) if len(gsv) > self.global_rank else 0.0
                self.g_rows = np.sqrt(np.maximum(gsv[: self.global_rank] ** 2 - gdelta, 0.0))[:, None] * gvh[: self.global_rank]
                self.g_alpha += 0.5 * gdelta

            s["count"] += 1

            # Class-balanced reservoir sampling for Online SGD + ER (never starves emerging/tail classes!)
            self.er_seen += 1
            if len(self.er_phi) < self.er_cap:
                self.er_phi.append(z.copy())
                self.er_y.append(c)
            else:
                # Evict uniformly from the most populous class currently in the reservoir
                counts_buf: dict[int, list[int]] = {}
                for idx_b, yc_b in enumerate(self.er_y):
                    counts_buf.setdefault(yc_b, []).append(idx_b)
                max_cnt = max(len(v) for v in counts_buf.values())
                # If incoming class has strictly fewer slots than max_cnt, always admit it by evicting from max_cnt class
                if len(counts_buf.get(c, [])) < max_cnt:
                    heavy_cls = [k_c for k_c, v in counts_buf.items() if len(v) == max_cnt]
                    pick_c = heavy_cls[int(self.rng.integers(0, len(heavy_cls)))]
                    evict_idx = counts_buf[pick_c][int(self.rng.integers(0, len(counts_buf[pick_c])))]
                    self.er_phi[evict_idx] = z.copy()
                    self.er_y[evict_idx] = c
                else:
                    # Standard reservoir replacement within same class
                    j_rep = int(self.rng.integers(0, s["count"]))
                    if j_rep < len(counts_buf[c]):
                        evict_idx = counts_buf[c][j_rep]
                        self.er_phi[evict_idx] = z.copy()
                        self.er_y[evict_idx] = c

    def build_moments(self, known: list[int]) -> dict:
        p = self.p
        K = len(known)
        A = np.zeros((p, p), np.float64)
        A_tilde = np.zeros((p, p), np.float64)
        A_ward = np.zeros((p, p), np.float64)
        B = np.zeros((p, K), np.float64)
        B_sample = np.zeros((p, K), np.float64)
        beta = 0.0
        ward_shift = 0.0
        counts = np.zeros(K, np.float64)
        for j, c in enumerate(known):
            s = self.slots[c]
            nc = float(s["count"])
            counts[j] = nc
            A += s["A_sum"] / nc
            A_tilde += (s["rows"].T @ s["rows"]) / nc
            # Ward second moment + trace-matched isotropic shift (SSE / (n_c * p))
            C = s["w_centers"]
            M = s["w_masses"]
            A_ward += ((C.T * M[None, :]) @ C) / nc
            ward_shift += s["w_sse"] / (nc * p)
            B[:, j] = s["sum"] / nc
            B_sample[:, j] = s["sum"]
            beta += s["alpha"] / nc
        E = A - A_tilde
        diag_E = np.maximum(np.diag(E), 0.0)
        # Global sample-weighted Gram normalized by mean class count so lambda scale is comparable
        mean_nc = max(float(np.mean(counts)), 1.0)
        A_global = self.global_A / mean_nc
        B_global = B_sample / mean_nc
        A_global_rfd = (self.g_rows.T @ self.g_rows) / mean_nc
        beta_global = self.g_alpha / mean_nc
        # Exact SLDA pooled within-class covariance reconstructed strictly from global_A, B, and counts:
        # K * Sigma_W = (G - sum_c n_c mu_c mu_c^T) / mean_nc (same trace scale as A_global; argmax invariant)
        Sigma_W = A_global - (B * (counts[None, :] / mean_nc)) @ B.T
        Sigma_W = 0.5 * (Sigma_W + Sigma_W.T)
        return {
            "A": A,
            "A_tilde": A_tilde,
            "E": E,
            "diag_E": diag_E,
            "A_ward": A_ward,
            "ward_shift": ward_shift,
            "B": B,
            "beta": beta,
            "A_global": A_global,
            "B_global": B_global,
            "G_raw": self.global_A.copy(),
            "B_raw": B_sample.copy(),
            "mean_nc": mean_nc,
            "Sigma_W": Sigma_W,
            "A_global_rfd": A_global_rfd,
            "beta_global": beta_global,
            "counts": counts,
        }

    def fit_online_sgd_er(self, known: list[int], wd: float = 0.01, maxiter: int = 60) -> tuple[np.ndarray, np.ndarray]:
        """Warm-started exact convex class-balanced softmax (+ bias) on the class-balanced reservoir via L-BFGS-B.
        No duplicate batching; weight decay scaled by 1/K to match mean-class cross-entropy."""
        K = len(known)
        c2i = {c: i for i, c in enumerate(known)}
        mask = np.array([c in c2i for c in self.er_y], dtype=bool)
        X_buf = np.stack(self.er_phi, axis=0)[mask]
        y_buf = np.array([c2i[c] for c in self.er_y if c in c2i], dtype=np.int64)
        cnt = np.bincount(y_buf, minlength=K).astype(np.float64)
        w_row = np.where(cnt[y_buf] > 0, 1.0 / (K * np.maximum(cnt[y_buf], 1.0)), 0.0)
        rows_idx = np.arange(len(y_buf))
        p = self.p
        reg = wd / K

        # Warm-start from previous episode solution for this wd
        W0 = np.zeros((p, K), np.float64)
        b0 = np.zeros(K, np.float64)
        prev = self.sgd_W.get(wd)
        if prev is not None:
            prev_known, prev_W, prev_b = prev
            p_map = {c: i for i, c in enumerate(prev_known)}
            for j, c in enumerate(known):
                if c in p_map:
                    W0[:, j] = prev_W[:, p_map[c]]
                    b0[j] = prev_b[p_map[c]]
        theta0 = np.concatenate((W0.ravel(), b0))

        def loss_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            W = theta[: p * K].reshape(p, K)
            b_vec = theta[p * K :]
            logits = X_buf @ W + b_vec[None, :]
            lmax = logits.max(axis=1, keepdims=True)
            shifted = logits - lmax
            exp_l = np.exp(shifted)
            sum_e = exp_l.sum(axis=1, keepdims=True)
            log_probs = shifted - np.log(sum_e)
            probs = exp_l / sum_e
            ce = -float(np.sum(w_row * log_probs[rows_idx, y_buf]))
            loss = ce + 0.5 * reg * float(np.sum(W * W))
            probs[rows_idx, y_buf] -= 1.0
            pw = probs * w_row[:, None]
            gW = X_buf.T @ pw + reg * W
            gb = pw.sum(axis=0)
            return loss, np.concatenate((gW.ravel(), gb))

        res = minimize(loss_grad, theta0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-7})
        W_opt = res.x[: p * K].reshape(p, K)
        b_opt = res.x[p * K :]
        self.sgd_W[wd] = (list(known), W_opt.copy(), b_opt.copy())
        return W_opt, b_opt


def run_deep_episode_trajectory(
    ds: dict,
    eval_split: str,
    seed: int,
    delay: int,
    p: int,
    rank: int,
    n_old: int,
    n_arr: int,
    n_with: int,
    episodes: int,
    q_cap: int,
    imbalanced: bool = False,
    bases: tuple[float, ...] = BASES,
    run_sgd_er: bool = True,
    record_storage_and_flips: bool = False,
) -> dict:
    """Runs one full delayed-supervision trajectory across all readouts on shared stream."""
    rng = np.random.Generator(np.random.PCG64(seed))
    X_tr, y_tr = ds["X_tr"], ds["y_tr"]
    X_ev = ds["X_dev"] if eval_split == "dev" else ds["X_held"]
    y_ev = ds["y_dev"] if eval_split == "dev" else ds["y_held"]
    d_in = ds["dim"]

    all_classes = np.unique(y_tr)
    perm_c = rng.permutation(all_classes)
    old_cls = perm_c[:n_old].tolist()
    arr_cls = perm_c[n_old : n_old + n_arr].tolist()
    with_cls = perm_c[n_old + n_arr : n_old + n_arr + n_with].tolist()

    # Split arriving classes evenly across 3 waves: episodes 2, 5, 8
    waves = {2: arr_cls[: n_arr // 3], 5: arr_cls[n_arr // 3 : 2 * n_arr // 3], 8: arr_cls[2 * n_arr // 3 :]}
    arr_start = {}
    for w_ep, clist in waves.items():
        for c in clist:
            arr_start[c] = w_ep

    # Per-class training pools (shuffled)
    tr_pools: dict[int, np.ndarray] = {}
    for c in old_cls + arr_cls + with_cls:
        idx = rng.permutation(np.flatnonzero(y_tr == c))
        tr_pools[int(c)] = idx
    tr_ptr = {int(c): 0 for c in tr_pools}

    # Optional 10:1 Zipf-like class-imbalance sampling weights for stream offers
    if imbalanced:
        active_order = old_cls + arr_cls
        # Exponential/Zipf weights spanning 10:1 ratio from head to tail classes
        w_map = {int(c): float(10.0 ** (-(i / max(len(active_order) - 1, 1)))) for i, c in enumerate(active_order)}
        for c in with_cls:
            w_map[int(c)] = 0.25
    else:
        w_map = {int(c): 1.0 for c in old_cls + arr_cls + with_cls}

    # Evaluation query panels: up to 8 queries per class
    ev_panels: dict[int, np.ndarray] = {}
    for c in old_cls + arr_cls + with_cls:
        idx = rng.permutation(np.flatnonzero(y_ev == c))
        ev_panels[int(c)] = idx[: min(8, len(idx))]

    # Warm initialization: 2 fit + 2 cal per old class
    warm_fit_X, warm_fit_y, warm_cal_X, warm_cal_y = [], [], [], []
    for c in old_cls:
        pool = tr_pools[c]
        warm_fit_X.append(X_tr[pool[0:2]])
        warm_fit_y.extend([c, c])
        warm_cal_X.append(X_tr[pool[2:4]])
        warm_cal_y.extend([c, c])
        tr_ptr[c] = 4
    warm_fit_X = np.vstack(warm_fit_X)
    warm_fit_y = np.array(warm_fit_y, dtype=np.int64)
    warm_cal_X = np.vstack(warm_cal_X)
    warm_cal_y = np.array(warm_cal_y, dtype=np.int64)

    # Fit standardizer strictly on warm fitting examples
    mu0 = warm_fit_X.mean(axis=0)
    sd0 = warm_fit_X.std(axis=0)
    sd0 = np.where(sd0 < 1e-6, 1.0, sd0)

    def std_clip(X: np.ndarray) -> np.ndarray:
        return np.clip((X - mu0) / sd0, -6.0, 6.0)

    P = make_projection(seed, p, d_in)
    gate = SharedMahalanobisGate(d_in, cal_cap=64, q=0.90)
    # ER reservoir cap matched to fixed RFD head payload: N_cap = floor(5 * K_cap)
    k_cap = n_old + n_arr
    er_cap = min(max(5 * k_cap, 40), 400)
    tracker = PerClassRFDTracker(p=p, rank=rank, global_rank=min(p - 1, 64 if p == 128 else 128), er_cap=er_cap, seed=seed)

    wf_z = std_clip(warm_fit_X)
    wc_z = std_clip(warm_cal_X)
    gate.add_fit(wf_z, warm_fit_y)
    gate.add_cal(wc_z, warm_cal_y)
    tracker.ingest(project_relu(wf_z, P), warm_fit_y)

    # Precompute standardized & projected evaluation panels
    ev_z = {c: std_clip(X_ev[idx]) for c, idx in ev_panels.items()}
    ev_phi = {c: project_relu(ev_z[c], P) for c in ev_panels}

    # Pending queue: list of (due_ep, is_cal, x_z, phi, y)
    pending: list[tuple[int, bool, np.ndarray, np.ndarray, int]] = []
    with_set = set(with_cls)
    alpha_f_ratio = 2.0 * (rank + 1) / p

    # Methods tracked (including both n_bar-normalized and unnormalized fixed-lambda RanPAC controls)
    ridge_methods = [
        "exact", "exact_beta", "fd", "frob_rfd", "pareto_25", "pareto_50", "rfd",
        "signal_opt", "diag_fd", "ward", "slda",
        "ranpac_global", "ranpac_fixed", "ranpac_wa",
        "ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100",
        "ranpac_bal_rhs", "global_rfd",
    ]
    sgd_wds = SGD_WDS if run_sgd_er else ()
    paramfree_methods = ["ncm", "cos_ncm"]

    # Accumulators: populated class x age stratum-uniform [sum_rates, n_strata] + pooled [correct, total]
    acc_arr = {}
    acc_arr_pooled = {}
    acc_old = {}
    for m in ridge_methods:
        if m == "slda":
            m_bases = bases + SLDA_EXTRA_BASES
        elif m == "ranpac_fixed":
            m_bases = bases + RANPAC_FIXED_EXTRA_BASES
        else:
            m_bases = bases
        for lam in m_bases:
            acc_arr[(m, lam)] = [0.0, 0]
            acc_arr_pooled[(m, lam)] = [0, 0]
            acc_old[(m, lam)] = [0.0, 0]
    for wd in sgd_wds:
        acc_arr[("sgd_er", wd)] = [0.0, 0]
        acc_arr_pooled[("sgd_er", wd)] = [0, 0]
        acc_old[("sgd_er", wd)] = [0.0, 0]
    for m in paramfree_methods:
        acc_arr[(m, 0.0)] = [0.0, 0]
        acc_arr_pooled[(m, 0.0)] = [0, 0]
        acc_old[(m, 0.0)] = [0.0, 0]

    # Eligibility (G) stratum-uniform [sum_rates, n_strata] & pooled [elig, total]
    elig_stratum = [0.0, 0]
    elig_pooled = [0, 0]
    alpha_w_ratios = []
    frob_id_max_err = 0.0
    strict_dual_dom = [0, 0]
    storage_curve = []
    ep39_flip_diag = None
    I_p = np.eye(p, dtype=np.float64)
    n_fit_total = len(warm_fit_y)
    arr_compressed_ep19 = [0, 0]

    for ep in range(episodes):
        # 1. Deliver due feedback
        due = [item for item in pending if item[0] == ep]
        pending = [item for item in pending if item[0] > ep]
        fit_z_list, fit_phi_list, fit_y_list, cal_z_list, cal_y_list = [], [], [], [], []
        for _, is_cal, xz, xphi, y_true in due:
            if y_true in with_set:
                continue
            if is_cal:
                cal_z_list.append(xz)
                cal_y_list.append(y_true)
            else:
                fit_z_list.append(xz)
                fit_phi_list.append(xphi)
                fit_y_list.append(y_true)
        if fit_y_list:
            fz = np.stack(fit_z_list, axis=0)
            fp = np.stack(fit_phi_list, axis=0)
            fy = np.array(fit_y_list, dtype=np.int64)
            gate.add_fit(fz, fy)
            tracker.ingest(fp, fy)
            n_fit_total += len(fy)
        if cal_z_list:
            gate.add_cal(np.stack(cal_z_list, axis=0), np.array(cal_y_list, dtype=np.int64))

        known = sorted(tracker.slots.keys())
        known_arr = np.array(known, dtype=np.int64)
        known_set = set(known)
        if ep == min(19, episodes - 1):
            adm_arr = [c for c in arr_cls if c in known_set]
            arr_compressed_ep19 = [sum(1 for c in adm_arr if tracker.slots[c]["count"] > rank), len(adm_arr)]
        mom = tracker.build_moments(known)
        A, At, E, diag_E, B, beta = mom["A"], mom["A_tilde"], mom["E"], mom["diag_E"], mom["B"], mom["beta"]
        counts = mom["counts"]

        # Verify Theorem 1 identity & dual dominance whenever beta > 0
        if beta > 1e-12:
            af = alpha_f_ratio * beta
            f_fd = float(np.sum(E * E))
            f_af = float(np.sum((E - af * I_p) ** 2))
            pred_diff = p * (af ** 2) - 4.0 * (rank + 1) * beta * af
            frob_id_max_err = max(frob_id_max_err, abs((f_af - f_fd) - pred_diff))
            eigs = np.linalg.eigvalsh(E)
            op_fd = float(np.max(np.abs(eigs)))
            op_af = float(np.max(np.abs(eigs - af)))
            strict_dual_dom[1] += 1
            if (f_af < f_fd) and (op_af < op_fd):
                strict_dual_dom[0] += 1

        # Platform-independent array-payload accounting model (pre-enqueue evaluation snapshot;
        # shared projection + gate sums/sq_sums + cal ring + pending input vectors; excludes Python overhead)
        if record_storage_and_flips:
            n_pend = len(pending)
            shared_fp64 = 8 * (p * d_in + (2 * len(known) + 2) * d_in + len(gate.cal_ring) * d_in + n_pend * d_in)
            # Replay head: active weights (k_t*p) + N_fit stored phi vectors (N*p) + N labels (1B)
            rep_fp64 = shared_fp64 + 8 * (len(known) * p + n_fit_total * p) + n_fit_total
            rep_fp32 = shared_fp64 // 2 + 4 * (len(known) * p + n_fit_total * p) + n_fit_total
            # Replay head with matched K_cap preallocated weights (exact Eq. 16 crossover N/K > r+1)
            rep_pre_fp64 = shared_fp64 + 8 * (k_cap * p + n_fit_total * p) + n_fit_total
            # Fixed-capacity RFD: K_cap * ((r+2)*p floats + 24B metadata) [r sketch + 1 mean + 1 weight col]
            rfd_fix_fp64 = shared_fp64 + k_cap * (8 * (rank + 2) * p + 24)
            rfd_fix_fp32 = shared_fp64 // 2 + k_cap * (4 * (rank + 2) * p + 24)
            # Packed global Gram (RanPAC): p(p+1)/2 floats + K_cap*(2*p) floats
            gram_fp64 = shared_fp64 + 4 * p * (p + 1) + k_cap * (16 * p + 16)
            storage_curve.append({
                "ep": ep,
                "n_fit": n_fit_total,
                "n_known": len(known),
                "n_pend": n_pend,
                "replay_fp64": int(rep_fp64),
                "replay_prealloc_fp64": int(rep_pre_fp64),
                "rfd_fixed_fp64": int(rfd_fix_fp64),
                "global_gram_fp64": int(gram_fp64),
                "replay_fp32": int(rep_fp32),
                "rfd_fixed_fp32": int(rfd_fix_fp32),
            })

        # Active queries at this episode (populated classes only: len(ev_phi[c]) > 0)
        old_pop = [c for c in old_cls if len(ev_phi[c]) > 0]
        old_X_phi = np.vstack([ev_phi[c] for c in old_pop])
        old_y = np.concatenate([np.full(len(ev_phi[c]), c, np.int64) for c in old_pop])
        old_slices = []
        off_o = 0
        for c in old_pop:
            nc_e = len(ev_phi[c])
            old_slices.append((off_o, off_o + nc_e))
            off_o += nc_e

        # Arriving classes with age in 0..11 (scoring horizon ends at ep <= 19), populated strata only
        arr_active = [c for c in arr_cls if (0 <= (ep - arr_start[c]) <= 11) and len(ev_phi[c]) > 0]
        arr_slices = []
        if arr_active and ep <= 19:
            arr_z = np.vstack([ev_z[c] for c in arr_active])
            arr_phi = np.vstack([ev_phi[c] for c in arr_active])
            arr_y = np.concatenate([np.full(len(ev_phi[c]), c, np.int64) for c in arr_active])
            arr_acc_mask = gate.accept(arr_z, known_set)
            arr_adm_mask = np.isin(arr_y, known_arr)
            elig_mask = arr_acc_mask & arr_adm_mask
            elig_pooled[0] += int(np.sum(elig_mask))
            elig_pooled[1] += len(arr_y)
            off_a = 0
            for c in arr_active:
                nc_e = len(ev_phi[c])
                arr_slices.append((off_a, off_a + nc_e))
                elig_stratum[0] += float(np.mean(elig_mask[off_a : off_a + nc_e]))
                elig_stratum[1] += 1
                off_a += nc_e
        else:
            arr_phi = None
            arr_y = None
            arr_acc_mask = None

        # Precompute parameter-free weights
        # NCM: squared distance min_c ||phi - mu_c||^2 <=> argmax_c (phi^T mu_c - 0.5 ||mu_c||^2)
        ncm_norms = 0.5 * np.sum(B * B, axis=0)
        B_unit = B / np.maximum(np.linalg.norm(B, axis=0, keepdims=True), 1e-12)

        def score_and_accum(m_key: str, lam: float, W: np.ndarray, bias: np.ndarray | None = None):
            old_sc = old_X_phi @ W + (bias[None, :] if bias is not None else 0.0)
            old_ok = known_arr[np.argmax(old_sc, axis=1)] == old_y
            acc_old[(m_key, lam)][0] += sum(float(np.mean(old_ok[s0:s1])) for s0, s1 in old_slices)
            acc_old[(m_key, lam)][1] += len(old_slices)
            if arr_phi is not None:
                arr_sc = arr_phi @ W + (bias[None, :] if bias is not None else 0.0)
                arr_ok = (known_arr[np.argmax(arr_sc, axis=1)] == arr_y) & arr_acc_mask
                acc_arr_pooled[(m_key, lam)][0] += int(np.sum(arr_ok))
                acc_arr_pooled[(m_key, lam)][1] += len(arr_y)
                acc_arr[(m_key, lam)][0] += sum(float(np.mean(arr_ok[s0:s1])) for s0, s1 in arr_slices)
                acc_arr[(m_key, lam)][1] += len(arr_slices)

        # Evaluate parameter-free methods
        if ep <= 19:
            score_and_accum("ncm", 0.0, B, -ncm_norms)
            score_and_accum("cos_ncm", 0.0, B_unit, None)
            if run_sgd_er:
                for wd in sgd_wds:
                    W_sgd, b_sgd = tracker.fit_online_sgd_er(known, wd=wd)
                    score_and_accum("sgd_er", wd, W_sgd, b_sgd)

        # Evaluate all ridge methods across bases via single eigendecomposition per matrix (exact FP64, ~15x faster!)
        if ep <= 19 or (record_storage_and_flips and ep == episodes - 1):
            def eigh_prep(M_sym: np.ndarray, rhs: np.ndarray):
                ev, Q = np.linalg.eigh(M_sym)
                ev = np.maximum(ev, 0.0)
                return ev, Q, Q.T @ rhs

            def eigh_solve(ev, Q, QtB, shift: float) -> np.ndarray:
                return Q @ (QtB / (ev[:, None] + shift))

            ev_A, Q_A, QtB_A = eigh_prep(A, B)
            ev_At, Q_At, QtB_At = eigh_prep(At, B)
            ev_D, Q_D, QtB_D = eigh_prep(At + np.diag(diag_E), B)
            ev_W, Q_W, QtB_W = eigh_prep(mom["A_ward"], B)
            ev_S, Q_S, QtB_S = eigh_prep(mom["Sigma_W"], B)
            ev_G, Q_G, QtB_G = eigh_prep(mom["A_global"], mom["B_global"])
            ev_Graw, Q_Graw, QtB_Graw = eigh_prep(mom["G_raw"], mom["B_raw"])
            QtB_Gbal = Q_G.T @ B
            ev_GR, Q_GR, QtB_GR = eigh_prep(mom["A_global_rfd"], mom["B_global"])

            cnt_inv25 = counts ** (-0.25)
            cnt_inv50 = counts ** (-0.50)
            cnt_inv75 = counts ** (-0.75)
            cnt_inv100 = counts ** (-1.00)

            for lam in bases:
                W_ex = eigh_solve(ev_A, Q_A, QtB_A, lam)
                W_exb = eigh_solve(ev_A, Q_A, QtB_A, lam + beta)
                W_fd = eigh_solve(ev_At, Q_At, QtB_At, lam)
                W_frob = eigh_solve(ev_At, Q_At, QtB_At, lam + alpha_f_ratio * beta)
                W_p25 = eigh_solve(ev_At, Q_At, QtB_At, lam + 0.25 * beta)
                W_p50 = eigh_solve(ev_At, Q_At, QtB_At, lam + 0.50 * beta)
                W_rfd = eigh_solve(ev_At, Q_At, QtB_At, lam + beta)
                w_norm2 = float(np.sum(W_ex * W_ex))
                if w_norm2 > 1e-15 and beta > 1e-12:
                    alpha_w = float(np.sum(W_ex * (E @ W_ex)) / w_norm2)
                    if ep <= 19 and lam == 1.0:
                        alpha_w_ratios.append(alpha_w / beta)
                else:
                    alpha_w = alpha_f_ratio * beta
                W_sig = eigh_solve(ev_At, Q_At, QtB_At, lam + max(alpha_w, 0.0))
                W_diag = eigh_solve(ev_D, Q_D, QtB_D, lam)
                W_ward = eigh_solve(ev_W, Q_W, QtB_W, lam + mom["ward_shift"])
                W_slda = eigh_solve(ev_S, Q_S, QtB_S, lam)
                b_slda = -0.5 * np.sum(B * W_slda, axis=0)
                W_ranpac = eigh_solve(ev_G, Q_G, QtB_G, lam)
                W_ranpac_fixed = eigh_solve(ev_Graw, Q_Graw, QtB_Graw, lam)
                W_ranpac_wa = W_ranpac / np.maximum(np.linalg.norm(W_ranpac, axis=0, keepdims=True), 1e-12)
                W_ranpac_la25 = W_ranpac * cnt_inv25[None, :]
                W_ranpac_la50 = W_ranpac * cnt_inv50[None, :]
                W_ranpac_la75 = W_ranpac * cnt_inv75[None, :]
                W_ranpac_la100 = W_ranpac * cnt_inv100[None, :]
                W_ranpac_bal = eigh_solve(ev_G, Q_G, QtB_Gbal, lam)
                W_grfd = eigh_solve(ev_GR, Q_GR, QtB_GR, lam + mom["beta_global"])

                if ep <= 19:
                    score_and_accum("slda", lam, W_slda, b_slda)
                    for m_key, W_cur in (
                        ("exact", W_ex), ("exact_beta", W_exb), ("fd", W_fd),
                        ("frob_rfd", W_frob), ("pareto_25", W_p25), ("pareto_50", W_p50),
                        ("rfd", W_rfd), ("signal_opt", W_sig), ("diag_fd", W_diag),
                        ("ward", W_ward), ("ranpac_global", W_ranpac),
                        ("ranpac_fixed", W_ranpac_fixed),
                        ("ranpac_wa", W_ranpac_wa),
                        ("ranpac_la_25", W_ranpac_la25),
                        ("ranpac_la_50", W_ranpac_la50),
                        ("ranpac_la_75", W_ranpac_la75),
                        ("ranpac_la_100", W_ranpac_la100),
                        ("ranpac_bal_rhs", W_ranpac_bal), ("global_rfd", W_grfd),
                    ):
                        score_and_accum(m_key, lam, W_cur)

                # Terminal weight-flip & rescaling diagnostic at final episode, lam=10.0
                if record_storage_and_flips and ep == episodes - 1 and lam == 10.0:
                    all_ev_phi = np.vstack([ev_phi[c] for c in known])
                    sc_ex = all_ev_phi @ W_ex
                    sc_rfd = all_ev_phi @ W_rfd
                    pred_ex = np.argmax(sc_ex, axis=1)
                    pred_rfd = np.argmax(sc_rfd, axis=1)
                    flips = pred_ex != pred_rfd
                    part = np.partition(sc_ex, -2, axis=1)
                    margins = part[:, -1] - part[:, -2]
                    rel_frob = float(np.linalg.norm(W_rfd - W_ex, "fro") / max(np.linalg.norm(W_ex, "fro"), 1e-12))
                    scale_a = float(np.sum(W_ex * W_rfd) / max(np.sum(W_ex * W_ex), 1e-12))
                    scale_frac = float(((scale_a - 1.0) ** 2 * np.sum(W_ex * W_ex)) / max(np.sum((W_rfd - W_ex) ** 2), 1e-15))
                    ep39_flip_diag = {
                        "n_queries": int(len(flips)),
                        "n_flips": int(np.sum(flips)),
                        "flip_rate_pct": float(100.0 * np.mean(flips)),
                        "rel_weight_frob_pct": float(100.0 * rel_frob),
                        "scale_explained_pct": float(100.0 * scale_frac),
                        "median_margin_all": float(np.median(margins)),
                        "median_margin_flips": float(np.median(margins[flips])) if np.any(flips) else 0.0,
                    }

            if ep <= 19:
                for lam_ex in SLDA_EXTRA_BASES:
                    W_slda = eigh_solve(ev_S, Q_S, QtB_S, lam_ex)
                    b_slda = -0.5 * np.sum(B * W_slda, axis=0)
                    score_and_accum("slda", lam_ex, W_slda, b_slda)
                for lam_ex in RANPAC_FIXED_EXTRA_BASES:
                    W_rf = eigh_solve(ev_Graw, Q_Graw, QtB_Graw, lam_ex)
                    score_and_accum("ranpac_fixed", lam_ex, W_rf)

        # 3. Enqueue new label requests due at ep + delay (strictly without replacement)
        n_cal_req = q_cap // 4
        cand_cls = list(old_cls) + [c for c in arr_cls if arr_start[c] <= ep] + list(with_cls)
        for idx_q in range(q_cap):
            avail = [c for c in cand_cls if tr_ptr[c] < len(tr_pools[c])]
            if not avail:
                break
            weights = np.array([w_map[c] for c in avail], dtype=np.float64)
            weights /= weights.sum()
            c = int(rng.choice(avail, p=weights))
            pool = tr_pools[c]
            row = pool[tr_ptr[c]]
            tr_ptr[c] += 1
            xz = std_clip(X_tr[row])
            xphi = project_relu(xz[None, :], P)[0]
            pending.append((ep + delay, idx_q < n_cal_req, xz, xphi, c))

    # Summarize percentages (primary: populated class x age uniform; secondary: query-pooled diagnostic)
    metrics = {}
    metrics_pooled = {}
    for (m, lam), (ac, at) in acc_arr.items():
        oc, ot = acc_old[(m, lam)]
        pc, pt = acc_arr_pooled[(m, lam)]
        metrics[(m, lam)] = (
            100.0 * ac / max(at, 1),
            100.0 * oc / max(ot, 1),
        )
        metrics_pooled[(m, lam)] = 100.0 * pc / max(pt, 1)
    return {
        "metrics": metrics,
        "metrics_pooled": metrics_pooled,
        "eligibility_G_pct": 100.0 * elig_stratum[0] / max(elig_stratum[1], 1),
        "eligibility_G_pooled_pct": 100.0 * elig_pooled[0] / max(elig_pooled[1], 1),
        "arr_compressed_ep19": arr_compressed_ep19,
        "alpha_w_over_beta_median": float(np.median(alpha_w_ratios)) if alpha_w_ratios else None,
        "frob_id_max_err": frob_id_max_err,
        "strict_dual_dom": strict_dual_dom,
        "storage_curve": storage_curve,
        "ep39_flip_diag": ep39_flip_diag,
    }


_WORKER_DS_CACHE: dict[str, dict] = {}


def _eval_deep_traj_worker(args: tuple) -> tuple:
    ds_name, eval_split, sd, d, p, rank, n_old, n_arr, n_with, episodes, q_cap, imbalanced, run_sgd_er, record_sf = args
    with threadpool_limits(limits=1):
        ds = _WORKER_DS_CACHE.get(ds_name)
        if ds is None:
            ds = load_clean_deep_dataset(ds_name)
            _WORKER_DS_CACHE[ds_name] = ds
        res = run_deep_episode_trajectory(
            ds, eval_split, sd, d, p, rank, n_old, n_arr, n_with, episodes, q_cap,
            imbalanced=imbalanced, run_sgd_er=run_sgd_er, record_storage_and_flips=record_sf,
        )
    return sd, d, res


def evaluate_clean_benchmark(
    ds: dict,
    tag: str,
    p: int,
    rank: int,
    n_old: int,
    n_arr: int,
    n_with: int,
    q_cap: int,
    imbalanced: bool = False,
    dev_seeds: tuple[int, ...] = (101, 102, 103, 104, 105),
    held_seeds: tuple[int, ...] = (201, 202, 203, 204, 205, 206, 207, 208, 209, 210),
    delays: tuple[int, ...] = (4, 8),
    run_sgd_er: bool = True,
    episodes_held: int = 20,
    record_storage_and_flips: bool = False,
) -> dict:
    """Tunes hyperparameters strictly on dev_seeds/dev_val, then evaluates the selected policies on held_seeds/held_val."""
    t0 = time.perf_counter()
    ridge_methods = [
        "exact", "exact_beta", "fd", "frob_rfd", "pareto_25", "pareto_50", "rfd",
        "signal_opt", "diag_fd", "ward", "slda",
        "ranpac_global", "ranpac_fixed", "ranpac_wa",
        "ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100",
        "ranpac_bal_rhs", "global_rfd",
    ]
    sgd_wds = SGD_WDS
    paramfree_methods = ["ncm", "cos_ncm"]
    composite_methods = ["pareto_dev", "ranpac_la"]
    all_methods = ridge_methods + composite_methods + paramfree_methods + (["sgd_er"] if run_sgd_er else [])

    def method_grid(m: str):
        if m == "slda":
            return SLDA_BASES
        if m == "ranpac_fixed":
            return RANPAC_FIXED_BASES
        return BASES

    # 1. Development phase
    dev_q = {}
    dev_old = {}
    for m in ridge_methods:
        for lam in method_grid(m):
            dev_q[(m, lam)] = []
            dev_old[(m, lam)] = []
    for m in paramfree_methods:
        dev_q[(m, 0.0)] = []
        dev_old[(m, 0.0)] = []
    if run_sgd_er:
        for wd in sgd_wds:
            dev_q[("sgd_er", wd)] = []
            dev_old[("sgd_er", wd)] = []

    alpha_w_meds = []
    frob_err_max = 0.0
    dual_ok, dual_tot = 0, 0

    n_workers = min(2 if p >= 1024 else 4, os.cpu_count() or 1)
    dev_tasks = [
        (ds["name"], "dev", sd, d, p, rank, n_old, n_arr, n_with, 20, q_cap, imbalanced, run_sgd_er, False)
        for sd in dev_seeds for d in delays
    ]
    with ProcessPoolExecutor(max_workers=min(n_workers, len(dev_tasks))) as ex:
        dev_results = list(ex.map(_eval_deep_traj_worker, dev_tasks))
    for _sd, _d, res in dev_results:
        for k, (qv, ov) in res["metrics"].items():
            dev_q[k].append(qv)
            dev_old[k].append(ov)
        if res["alpha_w_over_beta_median"] is not None:
            alpha_w_meds.append(res["alpha_w_over_beta_median"])
        frob_err_max = max(frob_err_max, res["frob_id_max_err"])
        dual_ok += res["strict_dual_dom"][0]
        dual_tot += res["strict_dual_dom"][1]

    # Retention floor: FD @ 10 - 1.0 pp
    floor_old = float(np.mean(dev_old[("fd", 10.0)])) - 1.0

    locked_lam = {}
    dev_diag = {}
    for m in ridge_methods:
        cands = []
        for lam in method_grid(m):
            mq = float(np.mean(dev_q[(m, lam)]))
            mo = float(np.mean(dev_old[(m, lam)]))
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
    if run_sgd_er:
        cands = []
        for wd in sgd_wds:
            mq = float(np.mean(dev_q[("sgd_er", wd)]))
            mo = float(np.mean(dev_old[("sgd_er", wd)]))
            cands.append((mo >= floor_old, mq, -wd, wd, mo))
        feas = [c for c in cands if c[0]]
        win = max(feas if feas else cands, key=lambda x: (x[1], x[2]))
        locked_lam["sgd_er"] = win[3]
        dev_diag["sgd_er"] = {
            "dev_floor_old": floor_old,
            "winner_dev_old": win[4],
            "winner_dev_q": win[1],
            "n_feasible": len(feas),
            "n_total": len(cands),
            "fallback_triggered": bool(len(feas) == 0),
        }
    for m in paramfree_methods:
        mq_pf = float(np.mean(dev_q[(m, 0.0)]))
        mo_pf = float(np.mean(dev_old[(m, 0.0)]))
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

    # Jointly lock deployable Pareto shift (c*, lam*) strictly on dev along undominated frontier kappa >= alpha_F*/beta
    alpha_f_ratio = 2.0 * (rank + 1) / p
    pareto_pool = ["frob_rfd"]
    if 0.25 >= alpha_f_ratio - 1e-12:
        pareto_pool.append("pareto_25")
    if 0.50 >= alpha_f_ratio - 1e-12:
        pareto_pool.append("pareto_50")
    pareto_pool.append("rfd")
    pareto_cands = []
    for m in pareto_pool:
        lam = locked_lam[m]
        pareto_cands.append((float(np.mean(dev_old[(m, lam)])) >= floor_old, float(np.mean(dev_q[(m, lam)])), float(np.mean(dev_old[(m, lam)])), m, lam))
    pareto_feas = [c for c in pareto_cands if c[0]]
    best_pareto = max(pareto_feas or pareto_cands, key=lambda x: (x[1], x[2]))
    locked_pareto_choice = (best_pareto[3], best_pareto[4])
    locked_lam["pareto_dev"] = f"{best_pareto[3]}@{best_pareto[4]}"
    dev_diag["pareto_dev"] = {
        "dev_floor_old": floor_old,
        "winner_dev_old": best_pareto[2],
        "winner_dev_q": best_pareto[1],
        "n_feasible": len(pareto_feas),
        "n_total": len(pareto_cands),
        "fallback_triggered": bool(len(pareto_feas) == 0),
    }

    # Jointly lock post-hoc frequency-adjusted RanPAC-LA (gamma*, lam*) strictly on dev
    la_cands = []
    for m in ("ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100"):
        lam = locked_lam[m]
        la_cands.append((float(np.mean(dev_old[(m, lam)])) >= floor_old, float(np.mean(dev_q[(m, lam)])), float(np.mean(dev_old[(m, lam)])), m, lam))
    la_feas = [c for c in la_cands if c[0]]
    best_la = max(la_feas or la_cands, key=lambda x: (x[1], x[2]))
    locked_la_choice = (best_la[3], best_la[4])
    locked_lam["ranpac_la"] = f"{best_la[3]}@{best_la[4]}"
    dev_diag["ranpac_la"] = {
        "dev_floor_old": floor_old,
        "winner_dev_old": best_la[2],
        "winner_dev_q": best_la[1],
        "n_feasible": len(la_feas),
        "n_total": len(la_cands),
        "fallback_triggered": bool(len(la_feas) == 0),
    }

    # 2. Prospective held-out evaluation
    held_per_seed_q = {m: [] for m in all_methods}
    held_per_seed_q_pooled = {m: [] for m in all_methods}
    held_per_seed_old = {m: [] for m in all_methods}
    held_weak_q = {m: [] for m in ridge_methods}
    held_weak_old = {m: [] for m in ridge_methods}
    held_G_per_seed = []
    held_G_pooled_per_seed = []
    comp_arr_num, comp_arr_den = 0, 0
    storage_reversals = []
    flip_diags = []

    held_tasks = [
        (ds["name"], "held", sd, d, p, rank, n_old, n_arr, n_with, episodes_held, q_cap, imbalanced, run_sgd_er, record_storage_and_flips)
        for sd in held_seeds for d in delays
    ]
    with ProcessPoolExecutor(max_workers=min(n_workers, len(held_tasks))) as ex:
        held_map = {(sd, d): res for sd, d, res in ex.map(_eval_deep_traj_worker, held_tasks)}

    for sd in held_seeds:
        sd_q = {m: [] for m in all_methods}
        sd_qp = {m: [] for m in all_methods}
        sd_o = {m: [] for m in all_methods}
        sd_wq = {m: [] for m in ridge_methods}
        sd_wo = {m: [] for m in ridge_methods}
        sd_G = []
        sd_Gp = []
        for d in delays:
            res = held_map[(sd, d)]
            sd_G.append(res["eligibility_G_pct"])
            sd_Gp.append(res["eligibility_G_pooled_pct"])
            comp_arr_num += res["arr_compressed_ep19"][0]
            comp_arr_den += res["arr_compressed_ep19"][1]
            frob_err_max = max(frob_err_max, res["frob_id_max_err"])
            dual_ok += res["strict_dual_dom"][0]
            dual_tot += res["strict_dual_dom"][1]
            if res["alpha_w_over_beta_median"] is not None:
                alpha_w_meds.append(res["alpha_w_over_beta_median"])
            for m in ridge_methods:
                qv, ov = res["metrics"][(m, locked_lam[m])]
                sd_q[m].append(qv)
                sd_qp[m].append(res["metrics_pooled"][(m, locked_lam[m])])
                sd_o[m].append(ov)
                wqv, wov = res["metrics"][(m, 0.001)]
                sd_wq[m].append(wqv)
                sd_wo[m].append(wov)
            # Deployable dev-locked composite policies
            pq, po = res["metrics"][(locked_pareto_choice[0], locked_pareto_choice[1])]
            sd_q["pareto_dev"].append(pq)
            sd_qp["pareto_dev"].append(res["metrics_pooled"][(locked_pareto_choice[0], locked_pareto_choice[1])])
            sd_o["pareto_dev"].append(po)
            lq, lo = res["metrics"][(locked_la_choice[0], locked_la_choice[1])]
            sd_q["ranpac_la"].append(lq)
            sd_qp["ranpac_la"].append(res["metrics_pooled"][(locked_la_choice[0], locked_la_choice[1])])
            sd_o["ranpac_la"].append(lo)
            for m in paramfree_methods:
                qv, ov = res["metrics"][(m, 0.0)]
                sd_q[m].append(qv)
                sd_qp[m].append(res["metrics_pooled"][(m, 0.0)])
                sd_o[m].append(ov)
            if run_sgd_er:
                qv, ov = res["metrics"][("sgd_er", locked_lam["sgd_er"])]
                sd_q["sgd_er"].append(qv)
                sd_qp["sgd_er"].append(res["metrics_pooled"][("sgd_er", locked_lam["sgd_er"])])
                sd_o["sgd_er"].append(ov)
            if record_storage_and_flips and res["storage_curve"]:
                sc = res["storage_curve"]
                sc_q = [x for x in sc if x["ep"] <= 19]
                for prec in ("fp64", "fp32"):
                    pk_rep_q = max(x[f"replay_{prec}"] for x in sc_q)
                    pk_rfd_q = max(x[f"rfd_fixed_{prec}"] for x in sc_q)
                    pk_rep_f = max(x[f"replay_{prec}"] for x in sc)
                    pk_rfd_f = max(x[f"rfd_fixed_{prec}"] for x in sc)
                    cross_eps = [x["ep"] for x in sc if x[f"replay_{prec}"] > x[f"rfd_fixed_{prec}"]]
                    storage_reversals.append({
                        "seed": sd, "delay": d, "prec": prec,
                        "rel_diff_q_pct": 100.0 * (pk_rfd_q - pk_rep_q) / pk_rep_q,
                        "rel_diff_full_pct": 100.0 * (pk_rfd_f - pk_rep_f) / pk_rep_f,
                        "pk_rep_q": pk_rep_q, "pk_rfd_q": pk_rfd_q,
                        "pk_rep_f": pk_rep_f, "pk_rfd_f": pk_rfd_f,
                        "cross_ep": cross_eps[0] if cross_eps else None,
                    })
                if res["ep39_flip_diag"] is not None:
                    flip_diags.append({"seed": sd, "delay": d, **res["ep39_flip_diag"]})

        held_G_per_seed.append(float(np.mean(sd_G)))
        held_G_pooled_per_seed.append(float(np.mean(sd_Gp)))
        for m in all_methods:
            held_per_seed_q[m].append(float(np.mean(sd_q[m])))
            held_per_seed_q_pooled[m].append(float(np.mean(sd_qp[m])))
            held_per_seed_old[m].append(float(np.mean(sd_o[m])))
        for m in ridge_methods:
            held_weak_q[m].append(float(np.mean(sd_wq[m])))
            held_weak_old[m].append(float(np.mean(sd_wo[m])))

    realized_G_mean = float(np.mean(held_G_per_seed))
    realized_G_pooled_mean = float(np.mean(held_G_pooled_per_seed))
    g_max_structural = float(np.mean([100.0 * max(12 - d, 0) / 12.0 for d in delays]))

    # Summary table + formal tests vs RFD and vs Exact
    summary = {}
    for m in all_methods:
        qa = np.array(held_per_seed_q[m])
        qpa = np.array(held_per_seed_q_pooled[m])
        oa = np.array(held_per_seed_old[m])
        entry = {
            "locked_lam": locked_lam.get(m, 0.0),
            "held_q_mean": float(qa.mean()),
            "held_q_sd": float(qa.std(ddof=1)),
            "held_q_pooled_mean": float(qpa.mean()),
            "held_ah_implied": float(100.0 * qa.mean() / max(realized_G_mean, 1e-9)),
            "held_ah_per_seed_mean": float(
                np.mean([100.0 * float(qv) / float(gv) for qv, gv in zip(qa, held_G_per_seed) if gv > 0])
            ) if any(gv > 0 for gv in held_G_per_seed) else 0.0,
            "held_old_mean": float(oa.mean()),
            "held_old_sd": float(oa.std(ddof=1)),
        }
        if m in ridge_methods:
            entry["weak_q_mean"] = float(np.mean(held_weak_q[m]))
            entry["weak_old_mean"] = float(np.mean(held_weak_old[m]))
        if m != "rfd":
            entry["vs_rfd_q"] = paired_inference(qa, np.array(held_per_seed_q["rfd"]))
            entry["vs_rfd_old"] = paired_inference(oa, np.array(held_per_seed_old["rfd"]))
        if m != "exact":
            entry["vs_exact_q"] = paired_inference(qa, np.array(held_per_seed_q["exact"]))
            entry["vs_exact_old"] = paired_inference(oa, np.array(held_per_seed_old["exact"]))
        summary[m] = entry

    iq_weak = (np.array(held_weak_q["rfd"]) - np.array(held_weak_q["fd"])) - (
        np.array(held_weak_q["exact_beta"]) - np.array(held_weak_q["exact"])
    )
    iq_weak_inf = paired_inference(iq_weak, np.zeros_like(iq_weak))

    # Clean deployable Friedman + Holm family (excludes non-deployable oracle signal_opt & redundant global_rfd)
    key_methods = [
        m for m in (
            "exact", "fd", "frob_rfd", "pareto_25", "pareto_50", "pareto_dev", "rfd",
            "diag_fd", "ward", "slda", "ranpac_global", "ranpac_fixed", "ranpac_wa", "ranpac_la",
            "ranpac_bal_rhs", "ncm", "cos_ncm", "sgd_er",
        )
        if m in held_per_seed_q
    ]
    fh_q = friedman_holm_atomic({m: np.array(held_per_seed_q[m]) for m in key_methods}, reference="rfd")
    fh_old = friedman_holm_atomic({m: np.array(held_per_seed_old[m]) for m in key_methods}, reference="rfd")
    fh_q_ex = friedman_holm_atomic({m: np.array(held_per_seed_q[m]) for m in key_methods}, reference="exact")
    fh_old_ex = friedman_holm_atomic({m: np.array(held_per_seed_old[m]) for m in key_methods}, reference="exact")

    elapsed = time.perf_counter() - t0
    print(f"[{tag}] done in {elapsed:.1f}s | G_max={g_max_structural:.1f}%, G={realized_G_mean:.2f}%, Exact A_H={summary['exact']['held_ah_implied']:.1f}% | arr_comp={comp_arr_num}/{comp_arr_den} | pareto_dev={locked_pareto_choice} | la={locked_la_choice}")
    for m in key_methods + ["signal_opt", "global_rfd"]:
        if m in summary:
            s = summary[m]
            wq = f"weak={s['weak_q_mean']:.2f}/{s['weak_old_mean']:.2f}" if "weak_q_mean" in s else "weak=---"
            print(f"   {m:15s} lam={str(s['locked_lam']):14s} | {wq:18s} | held Q={s['held_q_mean']:.2f}±{s['held_q_sd']:.2f}, old={s['held_old_mean']:.2f}±{s['held_old_sd']:.2f}")

    return {
        "tag": tag,
        "dataset": ds["name"],
        "delays": list(delays),
        "held_seeds": list(held_seeds),
        "g_max_structural_pct": g_max_structural,
        "realized_G_mean_pct": realized_G_mean,
        "realized_G_pooled_mean_pct": realized_G_pooled_mean,
        "per_seed_G_pct": held_G_per_seed,
        "arr_compressed_ep19": [comp_arr_num, comp_arr_den],
        "orig_counts": ds["orig_counts"],
        "clean_counts": ds["clean_counts"],
        "p": p,
        "rank": rank,
        "imbalanced": imbalanced,
        "dev_floor_old": floor_old,
        "dev_selection_diagnostics": {m: dev_diag[m] for m in key_methods if m in dev_diag},
        "locked_pareto_choice": list(locked_pareto_choice),
        "locked_la_choice": list(locked_la_choice),
        "alpha_w_over_beta_median": float(np.median(alpha_w_meds)) if alpha_w_meds else None,
        "frob_id_max_err": frob_err_max,
        "strict_dual_dom": [dual_ok, dual_tot],
        "iq_weak_held": iq_weak_inf,
        "methods": summary,
        "per_seed_q": {m: held_per_seed_q[m] for m in key_methods},
        "per_seed_old": {m: held_per_seed_old[m] for m in key_methods},
        "friedman_holm_q": fh_q,
        "friedman_holm_old": fh_old,
        "friedman_holm_q_vs_exact": fh_q_ex,
        "friedman_holm_old_vs_exact": fh_old_ex,
        "storage_reversals": storage_reversals,
        "ep39_flip_diags": flip_diags,
        "elapsed_s": elapsed,
    }


def run_multirank_compression_ablation(ds_ng: dict) -> dict:
    """High-support multi-rank ablation (r in {2, 4, 8, 16}) on clean 20Newsgroups/MiniLM (p=128, q_cap=64, d=4)
    so arriving classes genuinely exceed sketch rank (n_c >> r) and experience active SVD compression."""
    out = {}
    for r in (2, 4, 8, 16):
        out[f"r{r}"] = evaluate_clean_benchmark(
            ds_ng, f"newsgroups_highsup_r{r}", p=128, rank=r, n_old=4, n_arr=12, n_with=4,
            q_cap=64, imbalanced=False, dev_seeds=(101, 102, 103, 104, 105),
            held_seeds=(201, 202, 203, 204, 205, 206, 207, 208, 209, 210),
            delays=(4,), run_sgd_er=False, episodes_held=20, record_storage_and_flips=False,
        )
    return out


def main():
    with threadpool_limits(limits=1):
        results = {}
        # 1. Clean deduplicated CIFAR-100 / DINOv2 (C=100, D=384)
        ds_c100 = load_clean_deep_dataset("cifar100_dinov2")
        results["cifar100_p128_bal"] = evaluate_clean_benchmark(
            ds_c100, "cifar100_p128_bal", p=128, rank=4, n_old=20, n_arr=60, n_with=20,
            q_cap=32, imbalanced=False, episodes_held=40, record_storage_and_flips=True,
        )
        results["cifar100_p128_imb10"] = evaluate_clean_benchmark(
            ds_c100, "cifar100_p128_imb10", p=128, rank=4, n_old=20, n_arr=60, n_with=20,
            q_cap=32, imbalanced=True, episodes_held=20, record_storage_and_flips=False,
        )
        # Wide RanPAC-scale p=1024 on CIFAR-100 / DINOv2 (5 dev + 10 held seeds at d=4!)
        results["cifar100_p1024_bal"] = evaluate_clean_benchmark(
            ds_c100, "cifar100_p1024_bal", p=1024, rank=4, n_old=20, n_arr=60, n_with=20,
            q_cap=32, imbalanced=False, dev_seeds=(101, 102, 103, 104, 105),
            held_seeds=(201, 202, 203, 204, 205, 206, 207, 208, 209, 210),
            delays=(4,), run_sgd_er=True, episodes_held=20, record_storage_and_flips=False,
        )

        # 2. Clean deduplicated 20Newsgroups / MiniLM (C=20, D=384)
        ds_ng = load_clean_deep_dataset("twenty_newsgroups_minilm")
        results["newsgroups_p128_bal"] = evaluate_clean_benchmark(
            ds_ng, "newsgroups_p128_bal", p=128, rank=4, n_old=4, n_arr=12, n_with=4,
            q_cap=24, imbalanced=False, episodes_held=20, record_storage_and_flips=False,
        )
        results["newsgroups_p128_imb10"] = evaluate_clean_benchmark(
            ds_ng, "newsgroups_p128_imb10", p=128, rank=4, n_old=4, n_arr=12, n_with=4,
            q_cap=24, imbalanced=True, episodes_held=20, record_storage_and_flips=False,
        )

        # 3. Clean source-verified ESC-50 / AST (C=50, D=768, 0 recording-group overlap)
        ds_esc = load_clean_deep_dataset("esc50_ast")
        results["esc50_p128_bal"] = evaluate_clean_benchmark(
            ds_esc, "esc50_p128_bal", p=128, rank=4, n_old=10, n_arr=30, n_with=10,
            q_cap=16, imbalanced=False, episodes_held=20, record_storage_and_flips=False,
        )

        # 4. High-support multi-rank compression ablation (r in {2, 4, 8, 16})
        results["multirank_ablation_20ng"] = run_multirank_compression_ablation(ds_ng)

    out_path = OUT / "deep_clean_benchmarks.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
