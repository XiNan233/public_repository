"""Compare warm and mean-training-prefix scaling on the DSADS development panel."""

import argparse
from contextlib import contextmanager
from collections import Counter, defaultdict
import csv
import ctypes
from fractions import Fraction
from io import BytesIO
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import time


SEEDS = (88601, 88602, 88603)
DELAYS = (4, 8)
KEYS = ("dynamic_classes", "dynamic_trace")
ANCHOR = 10.0
WALL_SECONDS = 120
RSS_LIMIT = 512 * 1024**2
SOLVE_LIMIT = 480


def working_set_peak():
    if sys.platform == "win32":
        from ctypes import wintypes

        class ProcessMemory(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (f"counter_{index}", ctypes.c_size_t) for index in range(8)
            ]

        windows = ctypes.WinDLL("kernel32", use_last_error=True)
        windows.GetCurrentProcess.restype = wintypes.HANDLE
        process = ProcessMemory()
        process.size = ctypes.sizeof(process)
        info = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        info.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD)
        if not info(windows.GetCurrentProcess(), ctypes.byref(process), process.size):
            raise ctypes.WinError(ctypes.get_last_error())
        return process.counter_0
    import resource
    multiplier = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier


class RunLimits:
    def __init__(self):
        self.start = time.perf_counter()
        self.counts = Counter()
        self.input_bytes = 0

    def check(self):
        if time.perf_counter() - self.start > WALL_SECONDS:
            raise TimeoutError("Development analysis exceeded its wall-time budget")
        if working_set_peak() > RSS_LIMIT:
            raise MemoryError("Development analysis exceeded its peak working-set target")

    def add(self, name, amount=1):
        self.counts[name] += amount
        if name == "head_solve_attempts" and self.counts[name] > SOLVE_LIMIT:
            raise RuntimeError("Development analysis exceeded its solve limit")

    @contextmanager
    def timed(self, name):
        self.check()
        yield

    def read(self, path):
        self.check()
        if path.stat().st_size > 3 * 1024**2:
            raise ValueError("Unexpected cache-file size")
        raw = path.read_bytes()
        self.input_bytes += len(raw)
        return raw


def season_roles(np, seed):
    class_order = np.random.default_rng(seed).permutation(np.arange(19))
    arrive = class_order[3:14]
    episodes = {int(label): episode for wave, episode in zip(np.array_split(arrive, 3), (2, 5, 8))
                for label in wave}
    return class_order[:3], episodes


def as_fraction_pair(row):
    return (Fraction(int(row["primary_n"]), int(row["primary_d"])),
            Fraction(int(row["heldout_old_accuracy_n"]), int(row["heldout_old_accuracy_d"])))


def add_endpoints(np, previous, closed, truth, heldout, old_classes, arrivals, episode):
    correct = closed == truth
    old = np.isin(truth, old_classes)
    if int(old.sum()) != 24:
        raise ValueError("Missing old-class development support")
    previous[1].append(Fraction(int(correct[old].sum()), int(old.sum())))
    for label, first in arrivals.items():
        if first <= episode < first + 12:
            cell = truth == label
            n = int(cell.sum())
            if n != 8:
                raise ValueError("Missing arriving-class development support")
            previous[0].append(Fraction(int((correct & heldout)[cell].sum()), n))


def render_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_inputs(args, limits):
    scales = list(csv.DictReader(limits.read(args.scales).decode("utf-8-sig").splitlines()))
    expected = {(seed, delay, episode) for seed in SEEDS for delay in DELAYS for episode in range(20)}
    scale_index = {(int(row["seed"]), int(row["delay"]), int(row["episode"])):
                   (int(row["classes"]), float(row["trace_A"])) for row in scales}
    if len(scales) != len(expected) or scale_index.keys() != expected:
        raise ValueError("Incomplete development-only scheduled fitting-prefix scales")
    endpoint_rows = csv.DictReader(limits.read(args.prefix / "all_ridge_endpoints.csv").decode("utf-8-sig").splitlines())
    reference = {(int(row["seed"]), int(row["delay"]), row["model"]): as_fraction_pair(row)
                 for row in endpoint_rows if row["model"] in {*KEYS, "exact@10"}}
    if len(reference) != 18:
        raise ValueError("Archived warm-anchor and static baseline conditions are required")
    return scale_index, reference


def run(args, limits):
    scale_index, reference = read_inputs(args, limits)
    reference_k = mean(value[0] for value in scale_index.values())
    reference_trace = mean(value[1] for value in scale_index.values())
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    sys.path.insert(0, str(args.source.resolve()))
    import numpy as np
    from threadpoolctl import threadpool_info, threadpool_limits
    from factorial_readouts.engine import fit_dynamic_exact

    outputs, penalties = [], []
    # Only archived fitting statistics and already projected development queries enter the new solves.
    with threadpool_limits(limits=1):
        pools = threadpool_info()
        if not pools or any(pool["num_threads"] != 1 for pool in pools):
            raise RuntimeError("A verified single-threaded numeric pool is required")
        for seed in SEEDS:
            old, arrivals = season_roles(np, seed)
            for delay in DELAYS:
                totals = defaultdict(lambda: ([], []))
                warm_k, warm_trace = scale_index[seed, delay, 0]
                for episode in range(20):
                    key = f"seed_{seed}/delay_{delay}/episode_{episode:02d}_scores.npz"
                    raw = limits.read(args.prefix / key)
                    with np.load(BytesIO(raw), allow_pickle=False) as cache:
                        known, A, B = (cache[name] for name in ("known", "A", "B"))
                        phi, truth, heldout = (cache[name] for name in ("heldout_phi", "heldout_truth", "heldout_accepted"))
                        if not set(cache["heldout_subjects"]).issubset({5, 6}) or not np.all(np.isin(old, known)):
                            raise ValueError("Unexpected development prediction population or class roles")
                        k, trace = scale_index[seed, delay, episode]
                        if (len(known) != k or A.shape != (128,128) or B.shape != (128,k) or phi.shape != (len(truth),128)
                                or int(cache["warm_K"]) != warm_k or not math.isclose(float(cache["warm_trace_A"]), warm_trace, rel_tol=1e-14)
                                or not math.isclose(float(np.trace(A)), trace, rel_tol=1e-14)):
                            raise ValueError("Cached moment and scheduled prefix differ")
                        static = list(cache["model_order"]).index("exact@10")
                        add_endpoints(np, totals["exact@10"], known[cache["heldout_scores"][static].argmax(1)],
                                      truth, heldout, old, arrivals, episode)
                    for anchor, denominator_k, denominator_trace in (("warm",warm_k,warm_trace),
                                                                     ("development_mean",reference_k,reference_trace)):
                        for kind, fit in fit_dynamic_exact(A, B, ANCHOR, k, denominator_k, trace, denominator_trace, limits).items():
                            prediction = known[(phi @ fit["W"]).argmax(1)]
                            add_endpoints(np, totals[anchor+":"+kind], prediction, truth, heldout, old, arrivals, episode)
                            penalties.append(dict(seed=seed, delay=delay, episode=episode, rule=kind, anchor=anchor,
                                                  reference_scale=denominator_k if kind == KEYS[0] else denominator_trace,
                                                  lambda_t=fit["effective_ridge"]))
                for model, (q, acc) in totals.items():
                    if len(q) != 132 or len(acc) != 20:
                        raise ValueError("Incomplete development endpoints")
                    q, acc = mean(q), mean(acc)
                    if model.startswith("warm:") or model == "exact@10":
                        if (q, acc) != reference[(seed, delay, model.split(":")[-1])]:
                            raise ValueError(f"Archived endpoint parity failed at {seed}/{delay}/{model}")
                    outputs.append(dict(seed=seed, delay=delay, model=model, q_n=q.numerator, q_d=q.denominator,
                                        old_n=acc.numerator, old_d=acc.denominator))
    if len(outputs) != 30 or len(penalties) != 480 or limits.counts["head_solve_attempts"] != 480:
        raise ValueError("Development work or outputs differ from the fixed analysis scope")
    by_model = defaultdict(list)
    for row in outputs:
        by_model[row["model"]].append((Fraction(row["q_n"],row["q_d"]), Fraction(row["old_n"],row["old_d"])))
    summary = {}
    for model, values in by_model.items():
        q, acc = (mean(items) for items in zip(*values))
        summary[model] = dict(q_percent=float(100*q), old_percent=float(100*acc))
        if model != "exact@10":
            anchor, kind = model.split(":")
            ridges = [row["lambda_t"] for row in penalties if row["anchor"]==anchor and row["rule"]==kind]
            summary[model].update(lambda_min=min(ridges), lambda_mean=mean(ridges), lambda_max=max(ridges))
    for row in summary.values():
        row["q_difference_pp_vs_static_10"] = row["q_percent"] - summary["exact@10"]["q_percent"]
        row["old_difference_pp_vs_static_10"] = row["old_percent"] - summary["exact@10"]["old_percent"]
    render_csv(args.output / "dynamic_development_endpoints.csv", outputs)
    render_csv(args.output / "dynamic_development_ridges.csv", penalties)
    result = dict(scope="Development-panel exploratory analysis on existing fitting prefixes",
                  scheduled_prefixes=120, ridge_scale=ANCHOR, class_count_development_reference=reference_k,
                  trace_development_reference=reference_trace, exact_parity_cases=18, policies=summary)
    (args.output / "dynamic_development_summary.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf-8")
    limits.check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--scales", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    limits = RunLimits()
    start_cpu = time.process_time()
    completed = False
    try:
        run(args, limits)
        completed = True
    finally:
        receipt = dict(completed=completed, wall_seconds=time.perf_counter()-limits.start,
                       process_cpu_seconds=time.process_time()-start_cpu, peak_working_set_bytes=working_set_peak(),
                       logical_input_bytes=limits.input_bytes,
                       solve_attempts=limits.counts["head_solve_attempts"])
        (args.output / "run_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
