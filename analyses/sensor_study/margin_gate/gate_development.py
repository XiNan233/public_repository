"""Evaluate a readout-margin gate on saved DSADS development prefixes."""

import argparse
from collections import defaultdict, deque
import csv
from io import BytesIO
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


SEEDS = (88601, 88602, 88603)
DELAYS = (4, 8)
EPISODES = 20
PEOPLE = (5, 6)
BASE = 10
GATES = ("relative_mahalanobis", "margin")
ARMS = ("exact", "exact_plus_beta", "fd", "fd_plus_beta")
CAL_FRACTION = 0.1
MAX_BYTES = 160 * 1024**2
MAX_RSS = 512 * 1024**2
MAX_WALL = 120
MAX_OUTPUT = 10 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def peak_working_set():
    import sys
    if sys.platform != "win32":
        import resource
        multiplier = 1 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * multiplier

    from ctypes import POINTER, WinDLL, WinError, Structure, c_size_t, sizeof
    from ctypes.wintypes import DWORD, HANDLE

    class MemoryCounters(Structure):
        _fields_ = [("size", DWORD), ("faults", DWORD)] + [
            (f"bytes_{i}", c_size_t) for i in range(8)
        ]

    windows = WinDLL("kernel32", use_last_error=True)
    windows.GetCurrentProcess.restype = HANDLE
    counters = MemoryCounters()
    counters.size = sizeof(counters)
    get_memory = WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get_memory.argtypes = (HANDLE, POINTER(MemoryCounters), DWORD)
    if not get_memory(windows.GetCurrentProcess(), counters, counters.size):
        raise WinError()
    return counters.bytes_0


class Budget:
    def __init__(self):
        self.start = time.perf_counter()
        self.cpu = time.process_time()
        self.bytes = 0
        self.array_member_bytes = 0
        self.fits = 0
        self.projected_train_rows = 0
        self.validated = 0

    def check(self):
        require(time.perf_counter() - self.start <= MAX_WALL, "Wall limit")
        require(peak_working_set() <= MAX_RSS, "Working set limit")

    def read(self, path):
        self.check()
        size = path.stat().st_size
        require(0 < size <= 3 * 1024**2 and self.bytes + size <= MAX_BYTES,
                "Input size or total byte limit")
        payload = path.read_bytes()
        self.bytes += len(payload)
        require(len(payload) == size, "Input length changed")
        return payload

    def stats(self):
        return dict(wall_seconds=time.perf_counter()-self.start,
                    process_cpu_seconds=time.process_time()-self.cpu,
                    peak_working_set_bytes=peak_working_set(), logical_input_bytes=self.bytes,
                    decoded_array_bytes=self.array_member_bytes, readout_solves=self.fits,
                    additional_train_rows_projected=self.projected_train_rows,
                    validated_prefixes=self.validated)


def expected_files():
    return sorted(["train/" + f for f in ("features.npy", "labels.npy", "subject_ids.npy")]
        + [f"seed_{s}/schedule.json" for s in SEEDS]
        + [f"seed_{s}/delay_{d}/episode_{e:02d}{suffix}" for s in SEEDS for d in DELAYS
           for e in range(EPISODES) for suffix in (".json", "_scores.npz")])


def input_reader(args, budget):
    source = args.source.resolve()
    train = args.train.resolve()
    require(train.name == "train", "Expected a DSADS train input directory")
    names = set(expected_files())

    def read(name):
        require(name in names, "Unexpected development input member")
        role = train if name.startswith("train/") else source
        path = role / (name.removeprefix("train/") if role == train else name)
        require(path.resolve().is_relative_to(role), "Path outside the requested input directories")
        return budget.read(path)

    return read

def fitted_lineage(row, e, d, schedule, y, fitted, ring):
    receipts = row["received_labels"]
    previous_offers = schedule["queries"][e-d] if e >= d else []
    previous_cal = set(schedule["calibration_queries"][e-d]) if e >= d else set()
    require(sorted(x["id"] for x in receipts) == sorted(previous_offers), "Unexpected due offer set")
    current_train = []
    for item in receipts:
        i = item["id"]
        label = int(y[i])
        is_cal = i in previous_cal
        require(item["due"] == e and item["delivered_at"] == e
                and item["channel"] == ("calibration" if is_cal else "train")
                and item["label"] == (None if label in schedule["permanent"] else label),
                "Unexpected receipt time, channel or label")
        if item["label"] is None:
            continue
        if is_cal:
            require(i not in fitted and i not in ring, "Calibration row previously consumed")
            ring.append(i)
        else:
            require(i not in fitted and i not in ring, "Fitting row previously consumed")
            fitted.add(i)
            current_train.append(i)
    wanted = schedule["warm_train"] if e == 0 else current_train
    require(row["train_ids"] == wanted, "Archive does not reproduce the fitting label lineage")
    known = np.array(sorted({int(y[i]) for i in fitted}), dtype=np.int64)
    eligible = [i for i in ring if int(y[i]) in known]
    require(len(eligible) >= 2 and sorted(row["calibration_ids"]) == sorted(eligible),
            "Warm or delivered calibration ring differs")
    require(np.array_equal(known, row["known"]), "Admission from received fitting labels differs")
    return known, eligible


def projection(seed, D):
    rng = np.random.Generator(np.random.PCG64(seed ^ 23063))
    return rng.normal(0., 1 / np.sqrt(D), (128, D))


def project(x, mean, scale, P):
    x = np.clip((x - mean) / scale, -6, 6).astype(np.float64)
    return .5 * np.hstack([np.maximum(x @ P[lo:lo+32].T, 0) for lo in range(0, 128, 32)])


def margin(scores):
    require(scores.ndim == 2 and scores.shape[1] >= 2 and np.isfinite(scores).all(),
            "Finite margin scores with at least two known classes")
    top_two = np.partition(scores, -2, axis=1)[:, -2:]
    return top_two[:, 1] - top_two[:, 0]


def auc(unknown, novelty):
    # Average ties and preserve subject-and-episode-defined negative/positive support.
    pos = novelty[unknown]
    neg = np.sort(novelty[~unknown])
    if not len(pos) or not len(neg):
        return None
    below = np.searchsorted(neg, pos, side="left")
    upto = np.searchsorted(neg, pos, side="right")
    return float((below + upto).sum()) / (2 * len(pos) * len(neg))


def weights(A, low, B, beta, arm, budget):
    use_low = arm in ("fd", "fd_plus_beta")
    penalty = BASE + (beta if arm in ("exact_plus_beta", "fd_plus_beta") else 0.)
    system = (low if use_low else A) + penalty * np.eye(128)
    require(np.isfinite(system).all()
            and np.max(np.abs(system-system.T)) <= 1e-12*(1+np.linalg.norm(system, np.inf)),
            "Finite symmetric refit system")
    budget.check()
    require(budget.fits < 480, "Readout solve cap")
    budget.fits += 1
    W = np.linalg.solve(system, B)
    require(np.isfinite(W).all() and np.linalg.norm(system @ W - B, np.inf)
            <= 1e-10*(1+np.linalg.norm(B, np.inf)), "Refit residual")
    return W


def counts(accept, novelty, correct, known, permanent, q_mask, person):
    known = known[person]
    perm = permanent[person]
    primary = q_mask[person]
    accept, correct, novelty = accept[person], correct[person], novelty[person]
    return dict(known_n=int(known.sum()), known_accepted=int((known & accept).sum()),
                unknown_n=int(perm.sum()), unknown_accepted=int((perm & accept).sum()),
                primary_n=int(primary.sum()), primary_correct=int((primary & accept & correct).sum()),
                unknown_auroc=auc(~known, novelty))


def condition_summary(episodes):
    out = {}
    for n, k, rate in (("known_n", "known_accepted", "known_acceptance"),
                       ("unknown_n", "unknown_accepted", "permanent_unknown_far"),
                       ("primary_n", "primary_correct", "q_position_rate")):
        out[n] = sum(row[n] for row in episodes)
        out[k] = sum(row[k] for row in episodes)
        require(out[n] > 0, "No support for required condition endpoint")
        out[rate] = out[k]/out[n]
    valid = [x["unknown_auroc"] for x in episodes if x["unknown_auroc"] is not None]
    out["auroc_defined_episodes"] = len(valid)
    require(len(valid) == EPISODES, "No per-episode AUROC support")
    out["unknown_auroc"] = sum(valid)/len(valid)
    return out


def study(read, budget):
    def train_array(name):
        x = np.load(BytesIO(read("train/" + name + ".npy")), allow_pickle=False)
        budget.array_member_bytes += x.nbytes
        return x

    X, y, s = (train_array(k) for k in ("features", "labels", "subject_ids"))
    require(X.shape == (4560, 135) and X.dtype == np.float32 and np.isfinite(X).all()
            and y.shape == s.shape == (4560,) and y.dtype == s.dtype == np.int64
            and set(s.tolist()) == {1,2,3,4} and set(y.tolist()) == set(range(19)),
            "Expected TRAIN-only DSADS feature arrays")
    groups = defaultdict(list)
    for seed in SEEDS:
        schedule = json.loads(read(f"seed_{seed}/schedule.json"))
        arrivals = {int(c): int(t) for c,t in schedule["arrivals"].items()}
        require(len(schedule["old"]) == 3 and len(schedule["arriving"]) == 11
                and len(schedule["permanent"]) == 5, "Expected class roles")
        warm, warm_cal = schedule["warm_train"], schedule["warm_calibration"]
        require(len(warm) == len(warm_cal) == 6 and not (set(warm) & set(warm_cal)),
                "Different warm fitting and calibration members")
        mean, scale = X[warm].mean(0), X[warm].std(0)
        scale[scale < 1e-6] = 1.
        P = projection(seed, X.shape[1])
        for delay in DELAYS:
            fitted, ring = set(warm), deque(warm_cal, maxlen=64)
            for e in range(EPISODES):
                key = f"seed_{seed}/delay_{delay}/episode_{e:02d}"
                row = json.loads(read(key + ".json"))
                require((row["seed"],row["delay"],row["episode"]) == (seed,delay,e),
                        "Prefix labels do not match their scheduled role")
                known, eligible = fitted_lineage(row, e, delay, schedule, y, fitted, ring)
                selected = (*eligible, *schedule["streams"][e][:2])
                p_cal, p_check = np.split(project(X[list(selected)], mean, scale, P), [len(eligible)])
                budget.projected_train_rows += len(selected)
                with np.load(BytesIO(read(key + "_scores.npz")), allow_pickle=False) as cache:
                    fields = ("known","model_order","A","low","B","beta","stream_ids","stream_phi",
                              "heldout_ids","heldout_phi","heldout_scores","heldout_subjects",
                              "heldout_truth","heldout_accepted","heldout_novelty","threshold")
                    x = {k: cache[k] for k in fields}
                    budget.array_member_bytes += sum(v.nbytes for v in x.values())
                require(np.array_equal(known, x["known"]) and x["A"].shape == x["low"].shape == (128,128)
                        and x["B"].shape == (128,len(known)) and float(x["beta"]) >= 0.,
                        "Unexpected stored prefix moments")
                require(np.array_equal(x["stream_ids"], schedule["streams"][e])
                        and np.allclose(x["stream_phi"][:2], p_check, atol=1e-11, rtol=1e-11),
                        "CAL projection does not match the archived TRAIN projection")
                truth, people, rmd, accepted = (x[k] for k in ("heldout_truth",
                    "heldout_subjects", "heldout_novelty", "heldout_accepted"))
                require(set(people.tolist()) == set(PEOPLE)
                        and np.array_equal(x["heldout_ids"], schedule["evaluations"][e])
                        and np.array_equal(accepted, rmd <= float(x["threshold"])),
                        "Unexpected development sample identity or shared gate")
                known_mask, perm = np.isin(truth, known), np.isin(truth, schedule["permanent"])
                primary = np.isin(truth, [c for c in schedule["arriving"] if 0 <= e-arrivals[c] < 12])
                require(not np.any(known_mask & perm), "Withheld class admitted")
                order = x["model_order"].tolist()
                for arm in ARMS:
                    W = weights(x["A"],x["low"],x["B"],float(x["beta"]),arm,budget)
                    score = x["heldout_phi"] @ W
                    original = x["heldout_scores"][order.index(f"{arm}@{BASE:g}")]
                    require(np.allclose(score, original, atol=1e-10, rtol=1e-10)
                            and np.array_equal(score.argmax(1), original.argmax(1)),
                            "Readout scores or decisions do not reproduce")
                    correct = known[original.argmax(1)] == truth
                    archived_cells = row["models"][f"{arm}@{BASE:g}"]["primary_cells"]
                    require({int(cell["class_label"]) for cell in archived_cells}
                            == set(truth[primary].tolist()), "Archived primary class-age windows differ")
                    for cell in archived_cells:
                        use = truth == int(cell["class_label"])
                        require(int(use.sum()) == cell["n"] == 8
                                and int((use & accepted & correct).sum()) == cell["successes"],
                                "Shared-gate full-panel Q count differs from its exact archived cell")
                    margin_target = margin(original)
                    threshold = float(np.quantile(margin(p_cal @ W), CAL_FRACTION, method="linear"))
                    for person in ("pooled_panel", *PEOPLE):
                        use = np.ones(len(people), dtype=bool) if person == "pooled_panel" else people == person
                        for gate, take, novelty in ((GATES[0],accepted,rmd),
                                                   (GATES[1],margin_target>=threshold,-margin_target)):
                            record = counts(take,novelty,correct,known_mask,perm,primary,use)
                            groups[seed,delay,arm,person,gate].append(record)
                budget.validated += 1

    require(budget.validated == 120 and budget.fits == 480, "Incomplete prespecified grid")
    conditions, deltas = [], []
    metrics = ("known_acceptance","permanent_unknown_far","unknown_auroc","q_position_rate")
    for (seed,delay,arm,person,gate), episodes in groups.items():
        data = condition_summary(episodes)
        if person == "pooled_panel":
            require(data["primary_n"] == 11*12*8, "Pooled panel omitted a fixed class-age position")
        data["Q_paper"] = data["q_position_rate"] if person == "pooled_panel" else None
        conditions.append(dict(seed=seed,delay=delay,arm=arm,participant=person,gate=gate,
                               **data))
    lookup = {(r["seed"],r["delay"],r["arm"],r["participant"],r["gate"]):r for r in conditions}
    for seed in SEEDS:
        for delay in DELAYS:
            for person in ("pooled_panel", *PEOPLE):
                for arm in ARMS:
                    a, b = (lookup[seed,delay,arm,person,g] for g in GATES)
                    deltas.append(dict(seed=seed,delay=delay,participant=person,arm=arm,
                                      Q_paper_delta_margin_minus_rmd=(
                                      b["Q_paper"]-a["Q_paper"] if person=="pooled_panel" else None),
                                      **{m+"_delta_margin_minus_rmd": b[m]-a[m] for m in metrics}))
    summary = []
    for arm in ARMS:
        for person in ("pooled_panel", "mean_participant_rate", *PEOPLE):
            for gate in GATES:
                rows = [r for r in conditions if r["arm"] == arm and r["gate"] == gate
                        and (r["participant"] == person or
                             (person == "mean_participant_rate" and r["participant"] in PEOPLE))]
                summary.append(dict(arm=arm,participant=person,gate=gate,condition_count=len(rows),
                                    Q_paper=(sum(r["Q_paper"] for r in rows)/len(rows)
                                             if person=="pooled_panel" else None),
                                    **{m:sum(r[m] for r in rows)/len(rows) for m in metrics}))
    return conditions,deltas,summary


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "train", "output"):
        ap.add_argument("--"+name, type=Path, required=True)
    args = ap.parse_args()
    budget = Budget()
    read = input_reader(args, budget)
    args.output.mkdir(exist_ok=False)
    status = "failed"
    try:
        with threadpool_limits(limits=1):
            pools = threadpool_info()
            require(pools and all(x["num_threads"] == 1 for x in pools),
                    "Single-threaded numerical calculation required")
            conditions,deltas,summary = study(read, budget)
        for name,rows in (("conditions",conditions),("paired_deltas",deltas),("mean_participant",summary)):
            write_csv(args.output/(name + ".csv"),rows)
        require(sum(p.stat().st_size for p in args.output.iterdir()) <= MAX_OUTPUT,
                "Result byte ceiling")
        budget.check()
        status = "complete"
    finally:
        receipt = {"status":status,"cohort":"P5–6 development","base":BASE,
                   "top_two_calibration_lower_quantile":CAL_FRACTION,"confirmation_access":False,
                   **budget.stats()}
        (args.output/"run_receipt.json").write_text(json.dumps(receipt, indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
