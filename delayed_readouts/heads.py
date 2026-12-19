"""Exact and covariance-sketched class-balanced ridge readouts."""
from dataclasses import dataclass
import math
import numpy as np

RANK, BLOCK = 4, 32
WIDTHS = (32, 64, 96, 128)
ARMS = ("exact_replay", "correction_matched_exact", "robust_frequent_directions", "trace_matched_ward")

def head_witness(head, classes, counts, sums, observer, prefix_width):
    require(len(classes) == len(counts) == len(sums) and np.all(counts > 0), "Positive admitted support")
    p, dimensions = head.projection.shape
    return dict(current_label_positive_TRAIN_counts={str(int(c)): int(n) for c, n in zip(classes, counts)},
                phi_dimension=p, width_scale=math.sqrt(BLOCK / p), input_dimension=dimensions,
                class_capacity=head.weight.shape[1], prefix_width=prefix_width,
                lambda_canonical=head.ridge)

def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(slots=True)
class ReplayStats:
    phi: np.ndarray
    y: np.ndarray


@dataclass(slots=True)
class WardStats:
    centers: np.ndarray
    masses: np.ndarray
    SSE: np.ndarray


def new_projection(seed, p, D):
    require(p in WIDTHS, 'Fixed p128 only')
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


def empty_work():
    return dict(actual_solves=0, actual_merges=0, actual_SVDs=0, isotropic_shift_evaluations=0, actual_incremental_SVDs=0, actual_shadow_SVDs=0, RFD_shadow_rebuilds=0, RFD_shadow_prefix_rows=0, RFD_shadow_visited_rows=0, RFD_shadow_SVDs=0, RFD_shadow_discarded_delta_sum=0.0, RFD_shadow_class_callback=[], RFD_shadow_class_counts={}, RFD_shadow_uncorrected_cov_trace_loss=None, RFD_discarded_delta_sum=0.0, RFD_class_callback=[], RFD_class_alpha={}, Ward_class_SSE={}, residual_inf=None, residual_limit=None, symmetry_inf=None, replay_materializations=0, replay_growth_read_bytes=0, replay_growth_write_bytes=0, replay_growth_copy_bytes=0, replay_rebuild_rows=0, replay_gram_blocks=0, replay_class_materialization_rows=0, replay_class_copy_bytes=0, replay_label_filter_scan_bytes=0, replay_witness_only_rebuilds=0, phi_projection_blocks=0, phi_input_rows=0, phi_normalized_elements=0, phi_input_copy_read_bytes=0, phi_input_copy_write_bytes=0, phi_block_assignment_read_write_bytes=0)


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


def shadow_rfd(phi, y, classes, observer, K):
    p = phi.shape[1]
    N = len(y)
    labels = np.full(K, -1, np.int64)
    counts = np.zeros(K, np.int64)
    B = np.zeros((K, RANK, p), np.float64)
    alpha = np.zeros(K, np.float64)
    numeric = labels.nbytes + counts.nbytes + B.nbytes + alpha.nbytes
    require(numeric == K * (24 + 32 * p), 'Exact per-domain K-slot shadow numeric workspace')
    observer.visible(2 * 2359296 + (8 * p + 1) * N + numeric + 8 * p * K * 10 + 8 * p * p * 12 + 8388608, 'full_prefix_RFD_shadow')
    observer.work_bytes['RFD_shadow_temporary_numeric_allocation_bytes'] += numeric
    events = {}
    svds = 0
    discarded = 0.0
    with observer.timed('RFD_full_prefix_shadow_rebuild_CPU'):
        for z, label in zip(phi, y):
            label = int(label)
            found = np.flatnonzero(labels == label)
            if len(found):
                j = int(found[0])
            else:
                free = np.flatnonzero(labels < 0)
                require(len(free) > 0, 'Exact domain capacity shadow legal classes')
                j = int(free[0])
                labels[j] = label
                events[label] = dict(class_label=label, previous_count=0, positive_rows=0, SVD_events=0, discarded_delta_sum=0.0, alpha_before=0.0)
            previous = int(counts[j])
            event = events[label]
            event['positive_rows'] += 1
            delta = rfd_push(B, alpha, j, z, previous, observer, 'shadow')
            if delta is not None:
                event['SVD_events'] += 1
                event['discarded_delta_sum'] += delta
                svds += 1
                discarded += delta
            counts[j] += 1
            event['alpha_after'] = float(alpha[j])
            observer.check()
    order = [int(np.flatnonzero(labels == c)[0]) for c in classes]
    require(int(counts.sum()) == N and all((counts[j] > 0 for j in order)), 'Own complete legal shadow prefix')
    require(svds == sum((max(int(counts[j]) - RANK, 0) for j in order)), 'Full shadow event count from zero')
    for event in events.values():
        target = event['discarded_delta_sum'] / 2
        require(abs(event['alpha_after'] - target) <= 1e-12 * (1 + abs(target) + abs(event['alpha_after'])), 'Full shadow half-delta recurrence')
    shift = float(sum((alpha[j] / counts[j] for j in order)))
    observer.add('RFD_shadow_rebuilds')
    observer.add('RFD_shadow_prefix_rows_visited', N)
    observer.work_bytes['RFD_shadow_prefix_source_bytes_visited'] += (8 * p + 1) * N
    result = dict(RFD_shadow_rebuilds=1, RFD_shadow_prefix_rows=N, RFD_shadow_visited_rows=N, RFD_shadow_SVDs=svds, actual_shadow_SVDs=svds, actual_SVDs=svds, RFD_shadow_discarded_delta_sum=discarded, RFD_shadow_class_callback=[events[c] for c in sorted(events)], RFD_shadow_class_counts={str(int(c)): int(counts[j]) for c, j in zip(classes, order)}, RFD_class_alpha={str(int(c)): float(alpha[j]) for c, j in zip(classes, order)}, RFD_shadow_uncorrected_cov_trace_loss=10 * shift)
    return (shift, result)


@dataclass(slots=True)
class ReplayHead(ProjectionHead):
    projection: np.ndarray
    weight: np.ndarray
    stats: ReplayStats
    ridge: float

    @classmethod
    def create(cls, seed, p, D, K):
        return cls(new_projection(seed, p, D), np.zeros((p, K), np.float64), ReplayStats(np.empty((0, p), np.float64), np.empty(0, np.uint8)), 0.001)

    def update(self, X, y, classes, observer, prefix_width):
        p, D = self.projection.shape
        K = self.weight.shape[1]
        work = empty_work()
        require(X.shape == (len(y), D) and y.dtype == np.int64 and np.all((y >= 0) & (y < K * 5 // 4)), 'Public domain global labels before lossless uint8 conversion')
        incoming = len(y)
        if incoming:
            with observer.timed('common_phi_CPU'):
                Z, phiwork = self.features(X, observer, prefix_width)
            work.update(phiwork)
            require(np.isfinite(Z).all(), 'Finite received phi')
            target = y.astype(np.uint8)
            oldphi, oldy = (self.stats.phi, self.stats.y)
            old_bytes = oldphi.nbytes + oldy.nbytes
            new_bytes = old_bytes + Z.nbytes + target.nbytes
            observer.visible(2 * 2359296 + old_bytes + new_bytes + Z.nbytes + target.nbytes + 8 * incoming * D + 8 * p * K * 10 + 8 * p * p * 12 + 8388608, 'tight_replay_growth_and_rebuild')
            with observer.timed('replay_tight_prefix_growth_CPU'):
                self.stats.phi = np.concatenate((oldphi, Z), axis=0)
                self.stats.y = np.concatenate((oldy, target))
            work.update(replay_materializations=1, replay_growth_read_bytes=new_bytes, replay_growth_write_bytes=new_bytes, replay_growth_copy_bytes=2 * new_bytes)
            observer.add('replay_materializations')
            for key in ('replay_growth_read_bytes', 'replay_growth_write_bytes', 'replay_growth_copy_bytes'):
                observer.work_bytes[key] += work[key]
            del oldphi, oldy, Z, target
        N = len(self.stats.y)
        observer.visible(2 * 2359296 + (8 * p + 1) * N + len(classes) * (8 + p * 8) + 8 * p * p * 12 + 8388608, 'replay_prefix_witness_or_assembly_CPU')
        require(self.stats.phi.shape == (N, p) and self.stats.phi.dtype == np.float64 and (self.stats.y.shape == (N,)) and (self.stats.y.dtype == np.uint8) and self.stats.phi.flags.owndata and self.stats.y.flags.owndata and self.stats.phi.flags.c_contiguous and self.stats.y.flags.c_contiguous and (self.stats.phi.nbytes == 8 * p * N) and (self.stats.y.nbytes == N), 'Only tight actual received prefix, no spare capacity')
        counts = np.zeros(len(classes), np.int64)
        sums = np.zeros((len(classes), p), np.float64)
        lookup = {int(c): i for i, c in enumerate(classes)}
        phase = 'replay_required_prefix_rebuild_CPU' if incoming else 'replay_witness_only_rebuild_CPU'
        with observer.timed(phase):
            for z, label in zip(self.stats.phi, self.stats.y):
                require(int(label) in lookup, 'Replay label is actually admitted')
                j = lookup[int(label)]
                counts[j] += 1
                sums[j] += z
                observer.check()
        observer.add('replay_prefix_rebuilds')
        observer.add('replay_prefix_rows_rebuilt', N)
        observer.work_bytes['replay_prefix_source_bytes_visited'] += (8 * p + 1) * N
        work['replay_rebuild_rows'] = N
        if not incoming:
            observer.add('replay_witness_only_rebuilds')
            work['replay_witness_only_rebuilds'] = 1
        require(np.all(counts > 0) and int(counts.sum()) == N, 'Exact current received support')
        shift = 0.0
        if isinstance(self, ShiftedReplayHead):
            shift, shadowwork = shadow_rfd(self.stats.phi, self.stats.y, classes, observer, K)
            work.update(shadowwork)
            observer.add('isotropic_shift_evaluations')
            work['isotropic_shift_evaluations'] = 1
        if incoming:
            H = (sums / counts[:, None]).T.copy()
            A = np.eye(p, dtype=np.float64) * self.ridge
            with observer.timed('replay_exact_system_assembly_CPU'):
                for j, c in enumerate(classes):
                    selected = self.stats.phi[self.stats.y == c]
                    require(len(selected) == counts[j], 'Canonical exact per-class support')
                    A += selected.T @ selected / counts[j]
                    work['replay_gram_blocks'] += 1
                    work['replay_class_materialization_rows'] += len(selected)
                    work['replay_class_copy_bytes'] += 2 * selected.nbytes
                    work['replay_label_filter_scan_bytes'] += N
                    observer.check()
                del selected
            observer.add('replay_gram_blocks', work['replay_gram_blocks'])
            observer.add('replay_class_materialization_rows', work['replay_class_materialization_rows'])
            observer.work_bytes['replay_class_copy_bytes'] += work['replay_class_copy_bytes']
            observer.work_bytes['replay_label_filter_scan_bytes'] += work['replay_label_filter_scan_bytes']
            named = [('classes', classes), ('A_before_shift', A), ('H', H)]
            if isinstance(self, ShiftedReplayHead):
                A += np.eye(p, dtype=np.float64) * shift
                observer.add('isotropic_shift_assemblies')
                observer.add('isotropic_shift_diagonal_elements', p)
            work.update(solve_system(self, A, H, observer))
        observer.add('positive_TRAIN_rows', incoming)
        result = dict(work, updated=bool(incoming), positive_TRAIN_rows=incoming, replay_prefix_rows=N, retained_phi_shape=[N, p], retained_phi_dtype='float64', retained_label_shape=[N], retained_label_dtype='uint8', diagnostic_trace_loss=0.0, ideal_weight_F_error_bound=0.0, bound_scope='same-p ideal trace diagnostic only; no operator/coefficient/accuracy or FP64 certificate')
        result.update(diagnostic_fields(0.0, shift, p, self.ridge))
        result.update(head_witness(self, classes, counts, sums, observer, prefix_width))
        return result


class ShiftedReplayHead(ReplayHead):
    __slots__ = ()


@dataclass(slots=True)
class WardHead(ProjectionHead):
    projection: np.ndarray
    labels: np.ndarray
    counts: np.ndarray
    sums: np.ndarray
    weight: np.ndarray
    stats: WardStats
    ridge: float

    @classmethod
    def create(cls, seed, p, D, K):
        return cls(new_projection(seed, p, D), np.full(K, -1, np.int64), np.zeros(K, np.int64), np.zeros((K, p), np.float64), np.zeros((p, K), np.float64), WardStats(np.zeros((K, 4, p), np.float64), np.zeros((K, 4), np.int64), np.zeros((K, 4), np.float64)), 0.001)

    def add_ward(self, j, z):
        s = self.stats
        free = np.flatnonzero(s.masses[j] == 0)
        if len(free):
            t = int(free[0])
            s.centers[j, t], s.masses[j, t], s.SSE[j, t] = (z, 1, 0.0)
            return 0
        centers = np.vstack((s.centers[j], z))
        mass = np.concatenate((s.masses[j], np.ones(1, np.int64)))
        SSE = np.concatenate((s.SSE[j], np.zeros(1, np.float64)))
        best = None
        for a in range(5):
            for b in range(a + 1, 5):
                delta = float(mass[a] * mass[b] / (mass[a] + mass[b]) * np.square(centers[a] - centers[b]).sum(dtype=np.float64))
                if best is None or (delta, a, b) < best:
                    best = (delta, a, b)
        delta, a, b = best
        centers[a] += (centers[b] - centers[a]) * (mass[b] / (mass[a] + mass[b]))
        SSE[a] += SSE[b] + delta
        mass[a] += mass[b]
        keep = [i for i in range(5) if i != b]
        s.centers[j], s.masses[j], s.SSE[j] = (centers[keep], mass[keep], SSE[keep])
        return 1

    def update(self, X, y, classes, observer, prefix_width):
        p, D = self.projection.shape
        K = self.weight.shape[1]
        work = empty_work()
        incoming = len(y)
        require(X.shape == (incoming, D) and y.dtype == np.int64 and np.all((y >= 0) & (y < K * 5 // 4)), 'Only actual positive TRAIN')
        observer.visible(2 * 2359296 + 8 * incoming * (D + p) * 6 + 8 * p * K * 16 + 8 * p * p * 20 + 8388608, 'Ward_update_CPU')
        if incoming:
            with observer.timed('common_phi_CPU'):
                Z, phiwork = self.features(X, observer, prefix_width)
            work.update(phiwork)
            require(np.isfinite(Z).all(), 'Finite common phi')
            with observer.timed('Ward_statistics_update_CPU'):
                for z, label in zip(Z, y):
                    found = np.flatnonzero(self.labels == label)
                    if len(found):
                        j = int(found[0])
                    else:
                        free = np.flatnonzero(self.labels < 0)
                        require(len(free) > 0, 'Exact domain capacity true admitted classes')
                        j = int(free[0])
                        self.labels[j] = label
                    self.counts[j] += 1
                    self.sums[j] += z
                    work['actual_merges'] += self.add_ward(j, z)
                    observer.check()
        order = np.asarray([int(np.flatnonzero(self.labels == c)[0]) for c in classes], np.int64)
        counts = self.counts[order].copy()
        sums = self.sums[order].copy()
        SSE_values = {str(int(c)): float(self.stats.SSE[j].sum(dtype=np.float64)) for c, j in zip(classes, order)}
        require(all((math.isfinite(v) and v >= 0 for v in SSE_values.values())), 'Finite nonnegative classSSE')
        work['Ward_class_SSE'] = SSE_values
        observer.work_bytes['Ward_class_SSE_witness_read_bytes'] += 8 * RANK * len(order)
        trace_loss = float(sum((SSE_values[str(int(c))] / self.counts[j] for c, j in zip(classes, order))))
        shift = trace_loss / p if isinstance(self, TraceWardHead) else 0.0
        if isinstance(self, TraceWardHead):
            observer.add('isotropic_shift_evaluations')
            work['isotropic_shift_evaluations'] = 1
        if incoming:
            H = (sums / counts[:, None]).T.copy()
            A = np.eye(p, dtype=np.float64) * self.ridge
            with observer.timed('Ward_balanced_system_assembly_CPU'):
                for j in order:
                    require(int(self.stats.masses[j].sum()) == self.counts[j], 'Ward exact integer mass')
                    A += self.stats.centers[j].T * self.stats.masses[j] @ self.stats.centers[j] / self.counts[j]
                if isinstance(self, TraceWardHead):
                    A += np.eye(p, dtype=np.float64) * shift
                    observer.add('isotropic_shift_assemblies')
                    observer.add('isotropic_shift_diagonal_elements', p)
            work.update(solve_system(self, A, H, observer))
        observer.add('positive_TRAIN_rows', incoming)
        observer.add('Ward_merges', work['actual_merges'])
        result = dict(work, updated=bool(incoming), positive_TRAIN_rows=incoming, replay_prefix_rows=None, retained_phi_shape=None, retained_phi_dtype=None, retained_label_shape=None, retained_label_dtype=None, diagnostic_trace_loss=trace_loss, ideal_weight_F_error_bound=None, bound_scope='same-p ideal trace diagnostic only; no operator/coefficient/accuracy or FP64 certificate')
        result.update(diagnostic_fields(trace_loss, shift, p, self.ridge))
        result.update(head_witness(self, classes, counts, sums, observer, prefix_width))
        return result


def diagnostic_fields(raw_loss, shift, p, base_lambda=0.001):
    require(math.isfinite(raw_loss) and raw_loss >= 0 and math.isfinite(shift) and (shift >= 0) and (base_lambda > 0), 'Finite nonnegative loss/shift; immutable base lambda')
    gap = raw_loss - p * shift
    require(math.isfinite(gap), 'Signed corrected trace is finite')
    return dict(uncorrected_cov_trace_loss=raw_loss, isotropic_shift=shift, corrected_trace_gap=gap, base_lambda=base_lambda, effective_lambda=base_lambda + shift, ideal_weight_F_error_bound=None, trace_gap_is_not_operator_or_coefficient_error=True, bound_scope='same-p ideal trace diagnostic only; no operator/coefficient/accuracy or FP64 certificate')


class TraceWardHead(WardHead):
    __slots__ = ()


@dataclass(slots=True)
class RFDStats:
    B: np.ndarray
    alpha: np.ndarray


@dataclass(slots=True)
class RobustFDHead(ProjectionHead):
    projection: np.ndarray
    labels: np.ndarray
    counts: np.ndarray
    sums: np.ndarray
    weight: np.ndarray
    stats: RFDStats
    ridge: float

    @classmethod
    def create(cls, seed, p, D, K):
        return cls(new_projection(seed, p, D), np.full(K, -1, np.int64), np.zeros(K, np.int64), np.zeros((K, p), np.float64), np.zeros((p, K), np.float64), RFDStats(np.zeros((K, RANK, p), np.float64), np.zeros(K, np.float64)), 0.001)

    def update(self, X, y, classes, observer, prefix_width):
        p, D = self.projection.shape
        K = self.weight.shape[1]
        incoming = len(y)
        work = empty_work()
        events = {}
        require(X.shape == (incoming, D) and y.dtype == np.int64 and np.all((y >= 0) & (y < K * 5 // 4)), 'Actual positive TRAIN only')
        observer.visible(2 * 2359296 + 8 * incoming * (D + p) * 6 + 8 * p * K * 16 + 8 * p * p * 20 + 8388608, 'RFD_update_5row_SVD_CPU')
        if incoming:
            with observer.timed('common_phi_CPU'):
                Z, phiwork = self.features(X, observer, prefix_width)
            work.update(phiwork)
            with observer.timed('RFD_statistics_update_CPU'):
                for z, label in zip(Z, y):
                    found = np.flatnonzero(self.labels == label)
                    if len(found):
                        j = int(found[0])
                    else:
                        free = np.flatnonzero(self.labels < 0)
                        require(len(free) > 0, 'Exact domain capacity true admitted classes')
                        j = int(free[0])
                        self.labels[j] = label
                    previous = int(self.counts[j])
                    key = int(label)
                    if key not in events:
                        events[key] = dict(class_label=key, previous_count=previous, positive_rows=0, SVD_events=0, discarded_delta_sum=0.0, alpha_before=float(self.stats.alpha[j]))
                    events[key]['positive_rows'] += 1
                    delta = rfd_push(self.stats.B, self.stats.alpha, j, z, previous, observer, 'incremental')
                    if delta is not None:
                        events[key]['SVD_events'] += 1
                        events[key]['discarded_delta_sum'] += delta
                        work['actual_SVDs'] += 1
                        work['actual_incremental_SVDs'] += 1
                        work['RFD_discarded_delta_sum'] += delta
                    self.counts[j] += 1
                    self.sums[j] += z
                    events[key]['alpha_after'] = float(self.stats.alpha[j])
                    observer.check()
        order = np.asarray([int(np.flatnonzero(self.labels == c)[0]) for c in classes], np.int64)
        counts = self.counts[order].copy()
        sums = self.sums[order].copy()
        require(np.isfinite(self.stats.alpha).all() and np.all(self.stats.alpha >= 0), 'Finite nonnegative persistent class alpha')
        shift = float(sum((self.stats.alpha[j] / self.counts[j] for j in order)))
        raw_loss = 10 * shift
        observer.add('isotropic_shift_evaluations')
        work['isotropic_shift_evaluations'] = 1
        if incoming:
            H = (sums / counts[:, None]).T.copy()
            A = np.eye(p, dtype=np.float64) * self.ridge
            with observer.timed('RFD_balanced_shifted_system_assembly_CPU'):
                for j in order:
                    A += self.stats.B[j].T @ self.stats.B[j] / self.counts[j]
                A += np.eye(p, dtype=np.float64) * shift
                observer.add('isotropic_shift_assemblies')
                observer.add('isotropic_shift_diagonal_elements', p)
            work.update(solve_system(self, A, H, observer))
        observer.add('positive_TRAIN_rows', incoming)
        for event in events.values():
            before = event['previous_count']
            after = before + event['positive_rows']
            require(event['SVD_events'] == max(after - RANK, 0) - max(before - RANK, 0), 'Exact RFD event count from real support')
            change = event['alpha_after'] - event['alpha_before']
            target = event['discarded_delta_sum'] / 2
            require(abs(change - target) <= 1e-12 * (1 + abs(event['alpha_before']) + abs(event['alpha_after']) + abs(target)), 'RFD delta-half recurrence witness')
        work['RFD_class_callback'] = [events[c] for c in sorted(events)]
        work['RFD_class_alpha'] = {str(int(c)): float(self.stats.alpha[j]) for c, j in zip(classes, order)}
        result = dict(work, updated=bool(incoming), positive_TRAIN_rows=incoming, replay_prefix_rows=None, retained_phi_shape=None, retained_phi_dtype=None, retained_label_shape=None, retained_label_dtype=None, diagnostic_trace_loss=raw_loss, RFD_retained_rows=4, RFD_working_rows=5, RFD_alpha_increment_factor=0.5)
        result.update(diagnostic_fields(raw_loss, shift, p, self.ridge))
        result.update(head_witness(self, classes, counts, sums, observer, prefix_width))
        return result


def create_head(arm, seed, p, D, K):
    if arm == ARMS[0]:
        return ReplayHead.create(seed, p, D, K)
    if arm == ARMS[1]:
        return ShiftedReplayHead.create(seed, p, D, K)
    if arm == ARMS[2]:
        return RobustFDHead.create(seed, p, D, K)
    if arm == ARMS[3]:
        return TraceWardHead.create(seed, p, D, K)
    raise ValueError('Only the four fixed mechanism arms')
