"""One shared feature/statistic trajectory, four estimator arms, fixed ridges.

No true features, saved models, or files are accessed by this module.  Exact
moments are retained as per-class full Grams, not as a replay implementation.
The half-delta trace/norm identity is an implementation-specific corollary,
not a predictive guarantee or a new learning algorithm.
"""
from dataclasses import dataclass
from types import SimpleNamespace
import math

import numpy as np
from .numerics import (
    ProjectionHead, RFDStats, new_projection, require, rfd_push, solve_system,
)

ARMS = ("exact", "exact_plus_beta", "fd", "fd_plus_beta")
FACTORS = {"exact": (0, 0), "exact_plus_beta": (0, 1),
           "fd": (1, 0), "fd_plus_beta": (1, 1)}
EDGES = (("correction_on_exact", "exact", "exact_plus_beta"),
         ("compression_after_correction", "exact_plus_beta", "fd_plus_beta"),
         ("compression_before_correction", "exact", "fd"),
         ("correction_on_fd", "fd", "fd_plus_beta"))


@dataclass(slots=True)
class SharedStatistics(ProjectionHead):
    projection: np.ndarray
    weight: np.ndarray  # Shape-only projection workspace, never a fitted head.
    labels: np.ndarray
    counts: np.ndarray
    sums: np.ndarray
    grams: np.ndarray
    stats: RFDStats

    @classmethod
    def create(cls, seed, p, D, capacity):
        return cls(new_projection(seed, p, D), np.zeros((p, capacity)),
                   np.full(capacity, -1, np.int64), np.zeros(capacity, np.int64),
                   np.zeros((capacity, p)), np.zeros((capacity, p, p)),
                   RFDStats(np.zeros((capacity, 4, p)), np.zeros(capacity)))

    def update_phi(self, phi, labels, known, observer):
        p = self.projection.shape[0]
        require(phi.shape == (len(labels), p) and phi.dtype == np.float64
                and np.isfinite(phi).all() and labels.dtype == np.int64,
                "Finite original shared projected receipt batch")
        require(np.all(np.isin(labels, known)), "Only received legal positive labels")
        for z, c in zip(phi, labels):
            found = np.flatnonzero(self.labels == c)
            if len(found):
                j = int(found[0])
            else:
                free = np.flatnonzero(self.labels < 0)
                require(len(free) > 0, "Declared admitted-class capacity")
                j = int(free[0]); self.labels[j] = c
            previous = int(self.counts[j])
            rfd_push(self.stats.B, self.stats.alpha, j, z, previous,
                     observer, "incremental")
            self.grams[j] += np.outer(z, z)
            self.sums[j] += z
            self.counts[j] += 1
            observer.add("exact_class_gram_rank_one_updates")
            observer.add("shared_positive_TRAIN_rows")
            observer.check()
        order = [int(np.flatnonzero(self.labels == c)[0]) for c in known]
        require(all(self.counts[j] > 0 for j in order),
                "Every admitted class has original received support")
        require(set(map(int, self.labels[self.counts > 0])) == set(map(int, known)),
                "Exact/sketch/original-admission class closure")

    def snapshot(self, known, observer, geometry_tolerance=1e-8):
        p = self.projection.shape[0]
        A, low = np.zeros((p, p)), np.zeros((p, p))
        rhs = np.zeros((p, len(known)))
        counts, alphas = [], []
        for col, c in enumerate(known):
            j = int(np.flatnonzero(self.labels == c)[0]); n = int(self.counts[j])
            require(n > 0, "Positive denominators at the current prefix")
            A += self.grams[j] / n
            low += self.stats.B[j].T @ self.stats.B[j] / n
            rhs[:, col] = self.sums[j] / n
            counts.append(n); alphas.append(float(self.stats.alpha[j]))
            observer.add("shared_fd_gram_products")
        beta = float(sum(alpha / n for alpha, n in zip(alphas, counts)))
        E = A - low
        observer.add("eigendecomposition_attempts")
        eigen = np.linalg.eigvalsh(E)
        observer.add("eigendecompositions")
        observer.add("moment_residual_eigendecompositions")
        observer.add("eigendecomposition_attempts")
        rhs_eigen = np.linalg.eigvalsh(rhs.T @ rhs)
        observer.add("eigendecompositions")
        observer.add("cross_statistic_small_eigendecompositions")
        eps = float(np.max(np.abs(eigen)))
        corrected_op = float(np.max(np.abs(eigen - beta)))
        trace = float(np.trace(A)); trace_loss = float(np.trace(E))
        scale = max(1.0, abs(trace_loss), 10 * beta)
        require(np.isfinite(A).all() and np.isfinite(low).all()
                and np.isfinite(rhs).all() and math.isfinite(beta) and beta >= 0,
                "Finite shared moments and nonnegative correction")
        require(float(eigen[0]) >= -geometry_tolerance * max(1., eps, beta)
                and float(eigen[-1]) <= 2*beta + geometry_tolerance*max(1., eps, beta),
                "FD Loewner numerical consistency; stop without repair")
        require(abs(trace_loss - 10*beta) <= geometry_tolerance * scale,
                "Working-five half-delta trace consistency; stop without repair")
        return dict(A=A, low=low, B=rhs, beta=beta, eps=eps,
                    corrected_operator_error=corrected_op,
                    B_operator=math.sqrt(max(0., float(rhs_eigen[-1]))),
                    known=np.asarray(known, np.int64).copy(), counts=counts,
                    trace_A=trace, mean_eigenvalue_A=trace/p,
                    trace_loss=trace_loss, E_min=float(eigen[0]),
                    E_max=float(eigen[-1]), E_F=float(np.linalg.norm(E, "fro")),
                    corrected_E_F=float(np.linalg.norm(E-beta*np.eye(p), "fro")),
                    trace_geometry_scaled_residual=(trace_loss-10*beta)/scale,
                    implementation_corollary_only=True)


def model_key(arm, ridge=None):
    return "mean" if arm == "mean" else f"{arm}@{ridge:g}"


def fit_readouts(snapshot, ridges, observer):
    """Four algebraic systems at every base, one unscaled class-mean head."""
    p, classes = snapshot["B"].shape
    cache = {}
    for ridge in ridges:
        require(math.isfinite(ridge) and ridge > 0, "Positive finite base ridge")
        for arm in ARMS:
            compression, correction = FACTORS[arm]
            penalty = ridge + correction*snapshot["beta"]
            moment = snapshot["low"] if compression else snapshot["A"]
            matrix = moment + penalty*np.eye(p)
            head = SimpleNamespace(weight=np.zeros((p, classes)))
            # The public finite/symmetry/residual test has no retry or fallback.
            witness = solve_system(head, matrix, snapshot["B"], observer)
            cache[model_key(arm, ridge)] = dict(
                W=head.weight.copy(), arm=arm, ridge=float(ridge),
                effective_ridge=float(penalty), factor_compression=compression,
                factor_correction=correction, solve=witness)
    cache["mean"] = dict(W=snapshot["B"].copy(), arm="mean", ridge=None,
                          effective_ridge=None, solve=None)
    return cache


def trajectory_scalars(snapshot, ridges):
    keep = ("beta", "eps", "corrected_operator_error", "B_operator", "counts",
            "trace_A", "mean_eigenvalue_A", "trace_loss", "E_min", "E_max",
            "E_F", "corrected_E_F", "trace_geometry_scaled_residual",
            "implementation_corollary_only")
    result = {key: snapshot[key] for key in keep}
    k, scale = len(snapshot["known"]), snapshot["mean_eigenvalue_A"]
    result.update(K=k, received_rows=sum(snapshot["counts"]),
                  supported_class_mean_count=sum(snapshot["counts"])/k,
                  beta_over_trace_scale=snapshot["beta"]/scale if scale else None,
                  ridge_scales=[dict(base=lam, effective=lam+snapshot["beta"],
                      base_over_trace_scale=lam/scale if scale else None,
                      effective_over_trace_scale=(lam+snapshot["beta"])/scale if scale else None,
                      base_per_class=lam/k,
                      effective_per_class=(lam+snapshot["beta"])/k) for lam in ridges])
    return result


def fit_dynamic_exact(A, rhs, anchor, K, warm_K, trace_A, warm_trace_A, observer):
    """Only two policies after the ordinary Exact development anchor is fixed."""
    require(anchor > 0 and K > 0 and warm_K > 0 and trace_A > 0 and warm_trace_A > 0,
            "Positive predeclared dynamic-ridge scales; no zero-scale fallback")
    p, classes = rhs.shape
    output = {}
    for key, scale in (("dynamic_classes", K/warm_K), ("dynamic_trace", trace_A/warm_trace_A)):
        penalty = float(anchor*scale)
        head = SimpleNamespace(weight=np.zeros((p, classes)))
        witness = solve_system(head, A+penalty*np.eye(p), rhs, observer)
        output[key] = dict(W=head.weight.copy(), anchor=float(anchor), effective_ridge=penalty,
                           scale=float(scale), solve=witness)
    return output
