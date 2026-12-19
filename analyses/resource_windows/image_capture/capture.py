"""Measure the complete fixed-capacity Image initializer after warm calibration."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, fields, is_dataclass
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform
import struct
import sys
import time

import numpy as np


RELEASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RELEASE))
from delayed_readouts import stream
from delayed_readouts.heads import RobustFDHead
from delayed_readouts.moments import Moments


SEED = 64511
DELAY = 4
CAP = 2_359_296
ALLOWANCE = 4_096


@dataclass(slots=True)
class InitializerPlan:
    old: np.ndarray
    arriving: np.ndarray
    warm_train: np.ndarray
    warm_calibration: np.ndarray


@dataclass(slots=True)
class ImageLearner:
    """Public form of the complete fixed-layout learner at the initial boundary."""
    arm: str
    seed: int
    device: str
    budget_bytes: int
    guard_bytes: int
    mean: np.ndarray
    scale: np.ndarray
    clip: float
    moments: Moments
    memory: object
    pending_X: np.ndarray
    pending_ids: np.ndarray
    pending_due: np.ndarray
    pending_calibration: np.ndarray
    calibration_X: np.ndarray
    calibration_y: np.ndarray
    calibration_ids: np.ndarray
    calibration_cursor: int
    classes: np.ndarray
    incorporation: np.ndarray
    head_weight: np.ndarray
    head_bias: np.ndarray
    counters: np.ndarray
    head: RobustFDHead
    next_episode: int
    delay: int


def initial_plan(labels, config):
    """Take only the training-row draws that precede the first episode."""
    vocabulary = np.unique(labels)
    if not np.array_equal(vocabulary, np.arange(100)):
        raise ValueError("Expected the complete original Image training label vocabulary")
    roles = np.random.default_rng(SEED).permutation(vocabulary)
    old, arriving = roles[:20], roles[20:80]
    warm, calibration = [], []
    for label in np.sort(old):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, int(label), 58011]))
        rows = rng.permutation(np.flatnonzero(labels == label))
        n, m = config["warm_train_per_class"], config["warm_calibration_per_class"]
        if len(rows) < n + m:
            raise ValueError("Insufficient warm training or calibration rows")
        warm.extend(rows[:n])
        calibration.extend(rows[n:n + m])
    return InitializerPlan(old, arriving, np.asarray(warm, np.int64), np.asarray(calibration, np.int64))


def build_learner(root):
    dataset = "cifar100_dinov2"
    config = json.loads((root / "configs" / "cifar100_matched.json").read_text(encoding="utf-8"))
    expected = {"dataset": dataset, "classes": 100, "dimensions": 384, "projection_width": 128,
                "expected_train_rows": 40000, "calibration_capacity": 64,
                "warm_train_per_class": 2, "warm_calibration_per_class": 2}
    if (any(config.get(key) != value for key, value in expected.items())
            or config["queries_per_episode"][dataset] != 32 or SEED not in config["seeds"]
            or DELAY not in config["delays"] or config["ridge_grid"] != [0.001]
            or config["moment_shrinkage"] != 0.1 or config["moment_variance_floor"] != 0.0001
            or config["normalization_clip"] != 6.0):
        raise ValueError("Expected the published fixed-base Image protocol")
    train = root / dataset / "train"
    features = np.load(train / "features.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(train / "labels.npy", allow_pickle=False)
    if (features.shape != (40000, 384) or features.dtype != np.dtype("<f4")
            or labels.shape != (40000,) or labels.dtype != np.dtype("<i8")):
        raise ValueError("Expected the published Image training feature and label arrays")
    plan = initial_plan(labels, config)
    config["train_labels"] = labels
    state = stream.initialize(features, plan, config, SEED, DELAY, "robust_frequent_directions", 0.001)
    k = len(plan.old) + len(plan.arriving)
    # The historical owner stored these protocol fields alongside the scientific readout.
    # The public stream initializer supplies the same projection, RFD arrays, gate,
    # standardizer, pending queue and populated calibration ring.
    learner = ImageLearner(
        "robust_FD_r4", SEED, "cpu", CAP, ALLOWANCE, state.mean, state.scale, state.clip,
        state.moments, None, state.pending_X, state.pending_ids, state.pending_due,
        state.pending_calibration, state.calibration_X, state.calibration_y, state.calibration_ids,
        state.calibration_cursor, np.full(k, -1, np.int64), np.full(k, -1, np.int64),
        np.zeros((0, features.shape[1]), np.float32), np.zeros(0, np.float32),
        np.zeros(3, np.int64), state.head, 0, DELAY)
    if (learner.calibration_cursor != 40 or len(np.unique(np.r_[plan.warm_train, plan.warm_calibration])) != 80
            or not np.array_equal(learner.calibration_ids[:40], plan.warm_calibration)
            or not np.array_equal(learner.calibration_y[:40], labels[plan.warm_calibration])
            or not np.all(learner.calibration_ids[40:] == -1)
            or not np.isfinite(learner.mean).all() or not np.isfinite(learner.scale).all()
            or not np.isfinite(learner.calibration_X[:40]).all()
            or not np.all(learner.pending_ids == -1) or np.any(learner.head.counts)
            or np.any(learner.moments.counts)):
        raise ValueError("The requested warm-calibration boundary was not reached")
    inputs = {
        "dataset": dataset, "partition": "train", "training_label_rows": len(labels),
        "scaler_rows": plan.warm_train.tolist(), "calibration_rows": plan.warm_calibration.tolist(),
        "selected_feature_payload_bytes": int((len(plan.warm_train) + len(plan.warm_calibration))
                                              * features.shape[1] * features.dtype.itemsize),
        "label_array_payload_bytes": labels.nbytes,
    }
    return learner, inputs


def allocation(array):
    """Follow a NumPy data buffer to its owning allocation, including restored buffers."""
    chain = []
    item = array
    while True:
        if any(item is prior for prior in chain):
            raise ValueError("Cyclic data buffer")
        chain.append(item)
        if isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise ValueError("Object arrays are outside this census")
            if item.base is None:
                if not item.flags.owndata:
                    raise ValueError("NumPy allocation owner is unavailable")
                return item, item.nbytes, item.ctypes.data, chain
            item = item.base
        elif isinstance(item, memoryview) and item.contiguous:
            item = item.obj
        elif isinstance(item, (bytes, bytearray)):
            pointer = np.frombuffer(item, np.uint8).ctypes.data if len(item) else 0
            return item, len(item), pointer, chain
        else:
            raise TypeError(f"Unsupported NumPy backing object {type(item).__name__}")


def census(value, logical):
    """Apply the study's owner, object-header and scalar rules to this slots-based state."""
    objects, headers, owners, regions = set(), set(), set(), []
    numeric_bytes = 0

    def header_size(item):
        if id(item) in headers:
            return 0
        headers.add(id(item))
        size = sys.getsizeof(item)
        if isinstance(item, np.ndarray) and item.flags.owndata:
            size -= item.nbytes
        elif isinstance(item, (bytes, bytearray)):
            size -= len(item)
        return max(0, size)

    def visit(item):
        nonlocal numeric_bytes
        if not logical and id(item) in objects:
            return 0
        objects.add(id(item))
        if isinstance(item, np.ndarray):
            owner, size, address, chain = allocation(item)
            header = 384 if logical else sum(header_size(obj) for obj in chain)
            if id(owner) in owners:
                return header
            owners.add(id(owner))
            if size:
                if any(address < end and start < address + size for start, end in regions):
                    raise ValueError("Independent numeric owners overlap")
                regions.append((address, address + size))
            numeric_bytes += size
            return header + size
        if item is None or isinstance(item, (int, float, bool, np.generic)):
            return max(64, sys.getsizeof(item)) if logical else sys.getsizeof(item)
        if isinstance(item, str):
            return 64 + 4 * len(item) if logical else sys.getsizeof(item)
        if is_dataclass(item) and not hasattr(item, "__dict__"):
            members = fields(item)
            header = 128 + 16 * len(members) if logical else sys.getsizeof(item)
            return header + sum(visit(getattr(item, member.name)) for member in members)
        raise TypeError(f"Unexpected persistent field {type(item).__name__}")

    measured = visit(value)
    return measured, numeric_bytes


def group(path):
    if path == "head.projection":
        return "projection"
    if path.startswith("head."):
        return "weights_and_sketch"
    if path.startswith("pending_"):
        return "pending_feedback"
    if path in ("calibration_X", "calibration_y", "calibration_ids"):
        return "calibration_ring"
    if path.startswith("moments."):
        return "rejection_moments"
    return "standardizer_and_protocol_arrays"


def restored_array_inventory(value, restored, path=""):
    """Verify restored field values and report the shape and size of each numeric field."""
    if type(value) is not type(restored):
        raise ValueError(f"Restoration changed the field type at {path}")
    if isinstance(value, np.ndarray):
        if value.dtype != restored.dtype or not np.array_equal(value, restored):
            raise ValueError(f"Restoration changed an array at {path}")
        return {path: {"shape": list(value.shape), "dtype": value.dtype.str, "bytes": value.nbytes}}
    if is_dataclass(value):
        result = {}
        for member in fields(value):
            child = f"{path}.{member.name}" if path else member.name
            result.update(restored_array_inventory(getattr(value, member.name),
                                                   getattr(restored, member.name), child))
        return result
    if value != restored:
        raise ValueError(f"Restoration changed a scalar at {path}")
    return {}


def capture(learner):
    # The only pickle read is the freshly produced in-memory representation of this learner.
    binary = pickle.dumps(learner, protocol=5)
    restored = pickle.loads(binary)
    arrays = restored_array_inventory(learner, restored)
    components = {"serialized_bytes": len(binary)}
    owners = []
    for prefix, state in (("", learner), ("restored_", restored)):
        for name, logical in (("contract_bytes", True), ("resident_bytes", False)):
            components[prefix + name], size = census(state, logical)
            owners.append(size)
    groups = defaultdict(int)
    for path, item in arrays.items():
        groups[group(path)] += item["bytes"]
    payload = sum(groups.values())
    if any(measured != payload for measured in owners):
        raise ValueError("A live or restored numeric owner disagrees with the field inventory")
    largest = max(components.values())
    charge = largest + learner.guard_bytes
    components.update({
        "winning_components": [key for key, amount in components.items() if amount == largest],
        "numeric_owner_bytes": payload, "numeric_payload_by_group": dict(sorted(groups.items())),
        "winning_component_overhead_above_numeric_bytes": largest - payload,
        "allowance_bytes": learner.guard_bytes, "charged_bytes": charge,
        "cap_bytes": learner.budget_bytes, "headroom_bytes": learner.budget_bytes - charge,
    })
    return {"components": components, "array_inventory": arrays,
            "restored_field_values_equal": True, "retained_array_fields": len(arrays)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=RELEASE / "data" / "historical_features",
                        help="Directory containing configs/ and cifar100_dinov2/train/")
    parser.add_argument("--output", type=Path, help="Create a new measurement JSON (default: print it)")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Use a new output filename")
    wall_start, cpu_start = time.perf_counter(), time.process_time()
    learner, inputs = build_learner(args.data_root)
    report = {
        "schema": "image-initial-state-capture-v1",
        "layout": "public slots-based Image initializer with the fixed-capacity RFD head",
        "boundary": "warm calibration inserted, before episode 0 fitting",
        "seed": SEED, "delay_episodes": DELAY, "pickle_protocol": 5,
        "environment": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                        "numpy": np.__version__, "scipy": version("scipy"),
                        "scikit_learn": version("scikit-learn"), "threadpoolctl": version("threadpoolctl"),
                        "os": platform.system(), "os_release": platform.release(), "os_version": platform.version(),
                        "machine": platform.machine(), "pointer_bits": 8 * struct.calcsize("P"),
                        "byte_order": sys.byteorder},
        "inputs": inputs, "measurement": capture(learner),
        "work": {"captures": 1, "head_updates": 0, "predictions": 0, "episodes": 0},
    }
    report["work"].update(measurement_wall_seconds=time.perf_counter() - wall_start,
                          measurement_process_cpu_seconds=time.process_time() - cpu_start)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(text, end="")
    else:
        with args.output.open("x", encoding="utf-8", newline="\n") as destination:
            destination.write(text)


if __name__ == "__main__":
    main()

