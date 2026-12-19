"""FP64 projection, rank-four sketch and residual-checked ridge solves."""
from dataclasses import dataclass
import math
import numpy as np
RANK, BLOCK = 4, 32
WIDTHS = (32, 64, 96, 128, 1024)

def require(ok, message):
    if not ok:
        raise ValueError(message)


def new_projection(seed, p, D):
    require(p in WIDTHS, 'Unsupported projection width')
    rng = np.random.Generator(np.random.PCG64(seed ^ 23063))
    a = rng.normal(0.0, 1 / math.sqrt(D), (p, D))
    require(a.dtype == np.float64 and a.flags.owndata and a.flags.c_contiguous and (a.nbytes == 8 * p * D), 'Own exact selected P, no wider backing')
    a.setflags(write=False)
    return a


class ProjectionHead:
    __slots__ = ()

    def features(self, X, observer, prefix_width=None):
        p, D = self.projection.shape
        K = self.weight.shape[1]
        n = len(X)
        require(X.shape == (n, D) and p in WIDTHS and (prefix_width is None or (prefix_width in WIDTHS and prefix_width <= p)), 'Fixed-block projection shape')
        observer.visible(2 * 2359296 + 8 * n * (D + p + BLOCK) + 8 * p * K * 4 + 8388608, 'fixed32_block_projection_normalization')
        X64 = np.array(X, dtype=np.float64, order='C', copy=True)
        Z = np.empty((n, p), np.float64)
        observer.work_bytes['phi_input_copy_read_bytes'] += int(X.nbytes)
        observer.work_bytes['phi_input_copy_write_bytes'] += int(X64.nbytes)
        for lo in range(0, p, BLOCK):
            block = X64 @ self.projection[lo:lo + BLOCK].T
            require(block.shape == (n, BLOCK) and block.flags.c_contiguous, 'Contiguous independent32-output block')
            np.maximum(block, 0.0, out=block)
            Z[:, lo:lo + BLOCK] = block
            observer.add('feature_projection_blocks')
            observer.add('feature_projection_block_rows', n)
            observer.work_bytes['phi_block_assignment_read_write_bytes'] += 2 * block.nbytes
            del block
        work = dict(phi_projection_blocks=p // BLOCK, phi_input_rows=n, phi_normalized_elements=n * p, phi_input_copy_read_bytes=int(X.nbytes), phi_input_copy_write_bytes=int(X64.nbytes), phi_block_assignment_read_write_bytes=16 * n * p)
        with observer.timed('width_normalization_CPU'):
            Z *= math.sqrt(BLOCK / p)
        observer.add('feature_projection_calls')
        observer.add('feature_rows', n)
        observer.add('feature_normalization_elements', n * p)
        observer.work_bytes['feature_normalization_read_write_bytes'] += 16 * n * p
        require(np.isfinite(Z).all(), 'Finite normalized phi')
        return (Z, work)

    def predict(self, X, classes, observer):
        require(len(classes) > 0, 'No empty-head prediction')
        Z, _ = self.features(X, observer)
        scores = Z @ self.weight[:, :len(classes)]
        return classes[scores.argmax(axis=1)]


def solve_system(head, A, H, observer):
    symmetry = float(np.max(np.abs(A - A.T)))
    require(np.isfinite(A).all() and np.isfinite(H).all() and (symmetry <= 1e-12 * (1 + float(np.linalg.norm(A, np.inf)))), 'Finite symmetric canonical system')
    observer.add('head_solve_attempts')
    with observer.timed('FP64_ridge_solve_CPU'):
        solution = np.linalg.solve(A, H)
    observer.add('head_solves')
    residual = float(np.linalg.norm(A @ solution - H, np.inf))
    limit = 1e-10 * (1 + float(np.linalg.norm(H, np.inf)))
    require(np.isfinite(solution).all() and residual <= limit, 'Actual FP64 residual STOP without retry')
    head.weight.fill(0)
    head.weight[:, :H.shape[1]] = solution
    observer.add('positive_TRAIN_callbacks')
    return dict(actual_solves=1, residual_inf=residual, residual_limit=limit, symmetry_inf=symmetry)


def rfd_push(B, alpha, j, z, previous, observer, kind):
    require(kind in ('incremental', 'shadow'), 'Separate RFD work provenance')
    if previous < RANK:
        B[j, previous] = z
        return None
    observer.add('RFD_' + kind + '_SVD_attempts')
    with observer.timed('RFD_' + kind + '_5row_SVD_CPU'):
        rows = np.vstack((B[j], z))
        U, singular, Vh = np.linalg.svd(rows, full_matrices=False)
        require(singular.shape == (5,) and np.isfinite(singular).all() and np.isfinite(Vh).all(), 'Actual5row thin SVD')
        delta = float(singular[-1] ** 2)
        require(math.isfinite(delta) and delta >= 0, 'Nonnegative finite discarded sigma5 squared')
        B[j] = np.sqrt(np.maximum(singular[:RANK] ** 2 - delta, 0.0))[:, None] * Vh[:RANK]
        alpha[j] += delta / 2
        del rows, U, singular, Vh
    observer.add('RFD_' + kind + '_SVDs')
    observer.add('RFD_SVDs')
    observer.work_bytes['RFD_' + kind + '_5row_materialization_read_write_bytes'] += 16 * 5 * len(z)
    return delta


@dataclass(slots=True)
class RFDStats:
    B: np.ndarray
    alpha: np.ndarray

