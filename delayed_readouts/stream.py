"""Due-first delayed learning with separate training and calibration channels."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
from fractions import Fraction
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .heads import ARMS, create_head, require
from .moments import Moments
from .protocol import schedule, metrics


def save_json(path, value):
    def scalar(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(type(item).__name__)
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=scalar) + "\n", encoding="utf-8")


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


def initialize(X, plan, config, seed, delay, arm, ridge):
    dimensions, capacity = X.shape[1], len(plan.old) + len(plan.arriving)
    warm = np.asarray(X[plan.warm_train], np.float32)
    mean, scale = warm.mean(0).astype(np.float32), warm.std(0).astype(np.float32)
    scale[scale < 1e-6] = 1
    head = create_head(arm, seed, config["projection_width"], dimensions, capacity)
    head.ridge = ridge
    moments = Moments.empty(dimensions, config["moment_shrinkage"], config["moment_variance_floor"],
                            class_capacity=capacity)
    slots = config["queries_per_episode"][config["dataset"]] * delay
    cap = config["calibration_capacity"]
    state = State(mean, scale, config["normalization_clip"], moments, head,
                  np.zeros((slots, dimensions), np.float32), np.full(slots, -1, np.int64),
                  np.full(slots, -1, np.int64), np.zeros(slots, np.uint8),
                  np.zeros((cap, dimensions), np.float32), np.full(cap, -1, np.int64),
                  np.full(cap, -1, np.int64))
    state.add_calibration(state.transform(X[plan.warm_calibration]),
                          config["train_labels"][plan.warm_calibration], plan.warm_calibration)
    return state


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


def step(state, X, y, V, v, plan, config, delay, episode, observer):
    observer.check()
    points, labels, train_ids, receipts = [], [], [], []
    for j in np.flatnonzero((state.pending_ids >= 0) & (state.pending_due == episode)):
        i = int(state.pending_ids[j])
        label = None if y[i] in plan.permanent else int(y[i])
        channel = "calibration" if state.pending_calibration[j] else "train"
        receipts.append(dict(id=i, label=label, channel=channel, delivered_at=episode))
        if label is not None and channel == "calibration":
            state.add_calibration(state.pending_X[j:j + 1], [label], [i])
        elif label is not None:
            points.append(state.pending_X[j].copy())
            labels.append(label)
            train_ids.append(i)
        state.pending_X[j].fill(0)
        state.pending_ids[j] = state.pending_due[j] = -1
        state.pending_calibration[j] = 0
    if episode == 0:
        train_ids = plan.warm_train.tolist()
        tx, ty = state.transform(X[train_ids]), y[train_ids]
    else:
        tx = np.asarray(points, np.float32).reshape(-1, X.shape[1])
        ty = np.asarray(labels, np.int64)
    state.moments.update(tx, ty)
    known = state.known
    update = state.head.update(tx, ty, known, observer, config["projection_width"])
    counts = {str(int(c)): int(n) for c, n in zip(state.moments.labels, state.moments.counts) if n > 0}
    require(update["current_label_positive_TRAIN_counts"] == counts, "Readout and density support differ")
    eligible = (state.calibration_ids >= 0) & np.isin(state.calibration_y, known)
    require(eligible.any(), "No eligible past calibration examples")
    cal_scores = novelty_scores(state, state.calibration_X[eligible])
    threshold = float(np.quantile(cal_scores, config["known_rejection_quantile"]))
    outputs = {}
    for scope, features, truth, ids in (("heldout", V, v, plan.evaluations[episode]),
                                       ("stream", X, y, plan.streams[episode])):
        transformed = state.transform(features[ids])
        novelty = novelty_scores(state, transformed)
        closed = state.head.predict(transformed, known, observer)
        measured, opened = metrics(truth[ids], closed, novelty, threshold, known, plan, episode)
        outputs[scope] = dict(ids=ids.tolist(), truth=truth[ids].tolist(),
                             closed_prediction=closed.tolist(), open_prediction=opened.tolist(),
                             novelty=novelty.tolist(), metrics=measured)
    primary = []
    raw = outputs["heldout"]
    truth, opened = np.asarray(raw["truth"]), np.asarray(raw["open_prediction"])
    for c in plan.arriving:
        age = episode - plan.arrivals[int(c)]
        if 0 <= age < config["primary_ages"]:
            keep = truth == c
            require(int(keep.sum()) == config["evaluation_rows_per_class"], "Incomplete fixed class-age panel")
            primary.append(dict(class_label=int(c), arrival_age=age, n=int(keep.sum()),
                                successes=int((opened[keep] == c).sum()),
                                wrong_accepts=int(((opened[keep] != c) & (opened[keep] != -1)).sum()),
                                rejects=int((opened[keep] == -1).sum())))
    offers = plan.queries[episode]
    free = np.flatnonzero(state.pending_ids < 0)[:len(offers)]
    require(len(free) == len(offers), "Delayed queue capacity exceeded")
    state.pending_X[free] = state.transform(X[offers])
    state.pending_ids[free], state.pending_due[free] = offers, episode + delay
    state.pending_calibration[free] = np.isin(offers, plan.calibration_queries[episode])
    return dict(episode=episode, known_classes=known.tolist(), train_ids=train_ids,
                received_labels=receipts, queries=offers.tolist(),
                calibration_ids=state.calibration_ids[eligible].tolist(), threshold=threshold,
                readouts=outputs, primary_cells=primary, head_update=update,
                pending=int((state.pending_ids >= 0).sum()), state_array_bytes=array_payload_bytes(state))


def validate_config(config):
    positive = ("dimensions", "classes", "episodes", "calibration_capacity",
                "warm_train_per_class", "warm_calibration_per_class", "evaluation_rows_per_class",
                "primary_ages", "projection_width", "max_cells")
    require(all(type(config[k]) is int and config[k] > 0 for k in positive), "Positive integer configuration fields required")
    require(config["classes"] >= 10 and config["classes"] % 5 == 0, "Class vocabulary must be divisible into five roles")
    arrivals = config["arrival_episodes"]
    require(len(arrivals) == 3 and all(type(e) is int and e >= 0 for e in arrivals)
            and arrivals == sorted(set(arrivals)), "Three distinct ordered arrival episodes required")
    require(config["projection_width"] in (32, 64, 96, 128), "Unsupported projection width")
    require(config["primary_ages"] == 12, "Primary uses twelve fixed ages")
    require(config["episodes"] >= max(config["arrival_episodes"]) + config["primary_ages"], "Incomplete primary observation window")
    require(config["delays"] and all(type(d) is int and d > 0 for d in config["delays"])
            and len(set(config["delays"])) == len(config["delays"]), "Distinct positive integer delays required")
    require(config["seeds"] and all(type(s) is int and s >= 0 for s in config["seeds"])
            and len(set(config["seeds"])) == len(config["seeds"]), "Distinct nonnegative integer seeds required")
    require(config["arms"] and len(set(config["arms"])) == len(config["arms"])
            and set(config["arms"]) <= set(ARMS), "Distinct supported estimators required")
    require(config["ridge_grid"] and all(type(r) in (int, float) and np.isfinite(r) and r > 0
                                        for r in config["ridge_grid"]), "Invalid ridge grid")
    require(len(set(config["ridge_grid"])) == len(config["ridge_grid"]), "Repeated ridge candidates")
    require(np.isfinite(config["max_seconds"]) and config["max_seconds"] > 0, "Positive run limits required")
    stream_rows = config["stream_rows_per_class"][config["dataset"]]
    queries = config["queries_per_episode"][config["dataset"]]
    require(type(stream_rows) is int and stream_rows > 0 and type(queries) is int
            and queries > 0 and queries % 4 == 0
            and queries <= 2 * config["classes"] // 5 * stream_rows, "Invalid stream or query allocation")
    selection, evaluation = config.get("selection_seed_indices", []), config.get("evaluation_seed_indices", [])
    for indices in (selection, evaluation):
        require(len(indices) == len(set(indices)) and all(type(i) is int and 0 <= i < len(config["seeds"])
                                                        for i in indices), "Invalid seed-role indices")
    require(not set(selection) & set(evaluation), "Selection and evaluation seed roles overlap")
    cells = len(config["seeds"]) * len(config["delays"]) * len(config["arms"]) * len(config["ridge_grid"])
    require(0 < cells <= config["max_cells"], "Run exceeds configured cell limit")
    return cells


def load_features(path, config):
    path = Path(path)
    if path.is_dir():
        files = {
            "X_train": "train/features.npy",
            "y_train": "train/labels.npy",
            "X_val": "validation/features.npy",
            "y_val": "validation/labels.npy",
        }
        arrays = {key: np.load(path / name, allow_pickle=False) for key, name in files.items()}
    else:
        with np.load(path, allow_pickle=False) as bundle:
            arrays = {key: np.asarray(bundle[key]) for key in ("X_train", "y_train", "X_val", "y_val")}
    for split in ("train", "val"):
        X, y = arrays["X_" + split], arrays["y_" + split]
        require(X.ndim == 2 and y.ndim == 1 and len(X) == len(y), "Invalid feature shapes")
        require(X.dtype == np.float32 and y.dtype == np.int64, "Expected float32 features and int64 labels")
        require(X.shape[1] == config["dimensions"] and np.isfinite(X).all(), "Invalid feature dimensions or values")
        require(np.array_equal(np.unique(y), np.arange(config["classes"])), "Incomplete class vocabulary")
        expected = config.get("expected_train_rows" if split == "train" else "expected_validation_rows")
        require(expected is None or len(X) == expected, "Feature population differs from configuration")
    return arrays["X_train"], arrays["y_train"], arrays["X_val"], arrays["y_val"]


def save_model(path, state, known):
    arrays = dict(projection=state.head.projection, weight=state.head.weight, known_classes=known,
                  normalizer_mean=state.mean, normalizer_scale=state.scale,
                  density_labels=state.moments.labels, density_counts=state.moments.counts,
                  density_means=state.moments.means, density_within_scatter=state.moments.within_scatter)
    for name in ("labels", "counts", "sums"):
        if hasattr(state.head, name):
            arrays["head_" + name] = getattr(state.head, name)
    for field in fields(state.head.stats):
        arrays["statistics_" + field.name] = getattr(state.head.stats, field.name)
    np.savez_compressed(path, **arrays)


def run(config, features, output):
    validate_config(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "config.json", config)
    environment = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("numpy", "scipy", "scikit-learn", "threadpoolctl"):
        environment[name] = importlib.metadata.version(name)
    save_json(output / "environment.json", environment)
    observer = Observer(config["max_seconds"])
    try:
        X, y, V, v = load_features(features, config)
        runtime_config = dict(config, train_labels=y)
        with threadpool_limits(limits=1):
            for seed in config["seeds"]:
                plan = schedule(y, v, config, config["dataset"], seed)
                save_json(output / f"schedule_{seed}.json", {f.name: getattr(plan, f.name) for f in fields(plan)})
                for delay in config["delays"]:
                    for ridge in config["ridge_grid"]:
                        for arm in config["arms"]:
                            cell = f"seed_{seed}_delay_{delay}_{arm}_ridge_{ridge:g}"
                            folder = output / cell
                            folder.mkdir()
                            state = initialize(X, plan, runtime_config, seed, delay, arm, ridge)
                            start = time.perf_counter()
                            before = observer.counts.copy()
                            before_seconds = observer.seconds.copy()
                            before_work = observer.work_bytes.copy()
                            with (folder / "episodes.jsonl").open("w", encoding="utf-8") as stream:
                                for episode in range(config["episodes"]):
                                    row = step(state, X, y, V, v, plan, config, delay, episode, observer)
                                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                                    stream.flush()
                            save_model(folder / "model.npz", state, state.known)
                            save_json(folder / "computation.json", dict(
                                dataset=config["dataset"], seed=seed, delay=delay, arm=arm, ridge=ridge,
                                elapsed_seconds=time.perf_counter() - start,
                                instrumented_operations=dict(observer.counts - before),
                                instrumented_stage_wall_seconds={k: observer.seconds[k] - before_seconds[k]
                                                                 for k in observer.seconds},
                                instrumented_work_bytes={k: observer.work_bytes[k] - before_work[k]
                                                         for k in observer.work_bytes},
                                known_workspace_bound_bytes=observer.workspace_bound_bytes,
                                state_array_bytes=array_payload_bytes(state),
                                state_scope="Retained ndarray backing storage, not Python overhead, process RAM or historical whole-state charges"))
        save_json(output / "completion.json", {"status": "complete", "cells": validate_config(config)})
    except Exception as error:
        save_json(output / "failure.json", {"type": type(error).__name__, "message": str(error),
                                           "status": "incomplete", "partial_outputs_retained": True})
        raise
    return output
