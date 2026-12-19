"""Shared numerical accounting, state and serialization helpers."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
import csv
import json
from pathlib import Path
import time
import numpy as np
from .numerics import require
from .density import Moments
from .engine import SharedStatistics

class Observer:
    def __init__(self, max_seconds):
        self.counts, self.seconds, self.work_bytes = Counter(), Counter(), Counter()
        self.started = time.perf_counter()
        self.max_seconds = max_seconds
        self.workspace_bound_bytes = 0

    def check(self):
        if time.perf_counter() - self.started > self.max_seconds:
            raise TimeoutError("Run time limit reached; partial outputs retained")

    def add(self, name, amount=1, limit=None):
        self.counts[name] += amount
        if limit is not None:
            require(self.counts[name] <= limit, "Work limit: " + name)

    def visible(self, amount, name):
        self.workspace_bound_bytes = max(self.workspace_bound_bytes, int(amount))
        require(amount <= 134217728, "Known workspace bound exceeded: " + name)

    @contextmanager
    def timed(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += time.perf_counter() - start


@dataclass
class State:
    mean: np.ndarray
    scale: np.ndarray
    clip: float
    moments: Moments
    head: object
    pending_X: np.ndarray
    pending_ids: np.ndarray
    pending_due: np.ndarray
    pending_calibration: np.ndarray
    calibration_X: np.ndarray
    calibration_y: np.ndarray
    calibration_ids: np.ndarray
    calibration_cursor: int = 0

    def transform(self, X):
        return np.clip((np.asarray(X, np.float32) - self.mean) / self.scale,
                       -self.clip, self.clip).astype(np.float32)

    @property
    def known(self):
        return np.sort(self.moments.labels[self.moments.counts > 0])

    def add_calibration(self, X, y, ids):
        for x, c, i in zip(X, y, ids):
            j = self.calibration_cursor % len(self.calibration_ids)
            self.calibration_X[j], self.calibration_y[j], self.calibration_ids[j] = x, c, i
            self.calibration_cursor += 1


def novelty_scores(state, X):
    means, within, background, total = state.moments.parameters()
    parts = []
    for lo in range(0, len(X), 32):
        z = np.asarray(X[lo:lo + 32], np.float64)
        distances = (np.square(z[:, None, :] - means[None, :, :]) / within).sum(axis=2)
        value = distances.min(axis=1) - (np.square(z - background) / total).sum(axis=1)
        require(np.isfinite(value).all(), "Nonfinite novelty score")
        parts.append(value)
    return np.concatenate(parts) if parts else np.empty(0, np.float64)


def array_payload_bytes(value):
    seen = set()
    def count(item):
        if isinstance(item, np.ndarray):
            while isinstance(item.base, np.ndarray):
                item = item.base
            if id(item) in seen:
                return 0
            seen.add(id(item))
            return item.nbytes
        if is_dataclass(item):
            return sum(count(getattr(item, field.name)) for field in fields(item))
        return 0
    return int(count(value))

class BudgetObserver(Observer):
    def __init__(self, seconds, design):
        super().__init__(seconds)
        self.design = design

    def add(self, name, amount=1, limit=None):
        super().add(name, amount, limit)
        caps = {"RFD_SVDs": "max_svd_calls", "RFD_incremental_SVD_attempts": "max_svd_calls",
                "head_solves": "max_head_solves", "head_solve_attempts": "max_head_solves",
                "eigendecomposition_attempts": "max_eigendecompositions",
                "eigendecompositions": "max_eigendecompositions"}
        if name in caps:
            require(self.counts[name] <= self.design[caps[name]],
                    "Frozen operation ceiling exceeded: "+name)


def _encode(value):
    def scalar(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    return json.dumps(value, indent=2, allow_nan=False, default=scalar)+"\n"


class Writer:
    def __init__(self, folder, design):
        self.folder, self.design = Path(folder), design
        self.file_bytes = self.score_member_bytes = 0

    def json(self, name, value):
        encoded = _encode(value).encode("utf-8")
        require(self.file_bytes+len(encoded) <= self.design["max_output_bytes"], "Output byte ceiling")
        path = self.folder/name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream: stream.write(encoded)
        self.file_bytes += len(encoded)

    def csv(self, name, rows):
        rows = list(rows)
        path = self.folder/name
        with path.open("x", newline="", encoding="utf-8") as stream:
            columns = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                                 for k, v in row.items()})
        self.file_bytes += path.stat().st_size
        require(self.file_bytes <= self.design["max_output_bytes"], "Output byte ceiling")

    def scores(self, name, packet):
        require(all(isinstance(value, np.ndarray) and value.dtype != object
                    for value in packet.values()), "Non-pickled numeric/string score packet only")
        logical = sum(value.nbytes for value in packet.values())
        require(logical <= self.design["max_episode_score_payload_bytes"], "Per-episode score payload ceiling")
        require(self.score_member_bytes+logical <= self.design["max_score_member_payload_bytes"],
                "Total uncompressed score-member payload ceiling")
        path = self.folder/name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream: np.savez_compressed(stream, **packet)
        self.score_member_bytes += logical
        self.file_bytes += path.stat().st_size
        require(self.file_bytes <= self.design["max_output_bytes"], "Output byte ceiling")


def initialize(X, y, plan, design, seed, delay):
    D, K = X.shape[1], len(plan.old)+len(plan.arriving)
    warm = np.asarray(X[plan.warm_train], np.float32)
    mean, scale = warm.mean(0).astype(np.float32), warm.std(0).astype(np.float32)
    scale[scale < design["warm_scale_floor"]] = 1
    head = SharedStatistics.create(seed, design["projection_width"], D, K)
    moments = Moments.empty(D, design["moment_shrinkage"], design["moment_variance_floor"], class_capacity=K)
    slots, cap = design["queries_per_episode"]*delay, design["calibration_capacity"]
    state = State(mean, scale, design["normalization_clip"], moments, head,
        np.zeros((slots, D), np.float32), np.full(slots, -1, np.int64), np.full(slots, -1, np.int64),
        np.zeros(slots, np.uint8), np.zeros((cap, D), np.float32),
        np.full(cap, -1, np.int64), np.full(cap, -1, np.int64))
    state.add_calibration(state.transform(X[plan.warm_calibration]), y[plan.warm_calibration], plan.warm_calibration)
    return state

