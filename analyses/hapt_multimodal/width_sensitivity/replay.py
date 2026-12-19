"""Replay the four standing HAPT gyroscope readouts at width 1,024 on development."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from analyses.hapt_multimodal import hapt_readouts as hapt
from factorial_readouts.numerics import WIDTHS, require


WIDTH = 1024
MAX_SECONDS, MAX_SOLVES, MAX_SVDS = 480, 1080, 125000
SPLITS = {"train": 10, "development": 5}
FILES = ("features.npy", "labels.npy", "subject_ids.npy")
KEYS = ("phase", "modality", "width", "rank", "seed", "delay", "base", "arm")
METRICS = {
    "Q_percent": ("q_hit", "q_n"),
    "old_closed_percent": ("old_hit", "old_n"),
    "known_acceptance_percent": ("known_accepted", "known_n"),
    "permanent_unknown_FAR_percent": ("unknown_accepted", "unknown_n"),
}
COUNTS = tuple(field for pair in METRICS.values() for field in pair)
CHARGES = ("scheduled_visits", "sum_scheduled_charge_bytes", "all_charged_peak_bytes",
           "avg_scheduled_charge_bytes", "state_cap_bytes", "charged_cap_violations")


def load_development(data, memberships, loaded):
    sets = []
    for scope, number in SPLITS.items():
        arrays = []
        for name in FILES:
            arrays.append(np.load(data / scope / name, allow_pickle=False))
            loaded.append(f"{scope}/{name}")
        x, y, people = arrays
        require(x.ndim == 2 and x.shape[1] == 18 and x.dtype == np.float32
                and np.isfinite(x).all(), "Expected 18 aligned finite HAPT features")
        require(y.shape == people.shape == (len(x),) and y.dtype == people.dtype == np.int64,
                "Expected aligned integer activities and participant identifiers")
        expected = set(memberships[scope])
        require(len(expected) == number and set(people.tolist()) == expected,
                "Participant identifiers differ from the published split")
        sets.append((x[:, hapt.MODALITY["gyro"]], y, people))
    (train, train_y, train_ids), (panel, panel_y, panel_ids) = sets
    require(set(train_ids).isdisjoint(panel_ids), "Participant overlap between splits")

    def row_keys(x):
        return {row.tobytes() for row in np.where(x == 0, np.float32(0), x)}

    require(row_keys(train).isdisjoint(row_keys(panel)), "Gyroscope feature row overlap between splits")
    return train, train_y, panel, panel_y, panel_ids


def condition_rows(condition, design, people, key):
    history = condition["history"]
    require([row["episode"] for row in history] == list(range(design["episodes"])),
            "Incomplete episode sequence")
    points = [condition["initial"], *(p for row in history for p in row["accounts"]), condition["final"]]
    visits = [("initial", -1)]
    visits.extend((phase, e) for e in range(design["episodes"])
                  for phase in ("pre_score", "after_offer", "checkpoint"))
    visits.append(("final", design["episodes"] - 1))
    require([(p["phase"], p["episode"]) for p in points] == visits, "Incomplete scheduled state visits")

    summary = hapt.publish_summary(condition, {}, design)
    members = summary["subjects"]
    require([row["subject"] for row in members] == sorted(people), "Incomplete development participant set")
    q_n = design["arriving"] * design["ages"] * design["panel_per_subject_class"]
    old_n = design["old"] * design["episodes"] * design["panel_per_subject_class"]
    require(all(row["q_n"] == q_n and row["old_n"] == old_n for row in members),
            "Incomplete arriving class-age or old-class coverage")
    require(all(0 <= row[hit] <= row[total] and row[total] > 0
                for row in members for hit, total in METRICS.values()), "Invalid metric counts")
    totals = {name: sum(row[name] for row in members) for name in COUNTS}
    rates = {name: 100 * totals[hit] / totals[total] for name, (hit, total) in METRICS.items()}
    charge_sum = sum(point["charged"] for point in points)
    cell = dict(**key, **totals, **rates, scheduled_visits=len(points),
                sum_scheduled_charge_bytes=charge_sum, all_charged_peak_bytes=summary["peak_charge"],
                avg_scheduled_charge_bytes=summary["scheduled_mean_charge"], state_cap_bytes=design["state_cap"],
                charged_cap_violations=summary["state_violations"])
    individuals = [{**key, "subject": row["subject"], **{name: row[name] for name in COUNTS}}
                   for row in members]
    return cell, individuals


def run(data, output):
    started, cpu = time.perf_counter(), time.process_time()
    output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "status": "running", "phase": "development", "modality": "gyroscope", "width": WIDTH, "rank": 4,
        "planned_trajectories": 48, "begun_trajectories": 0, "completed_trajectories": 0,
        "completed_episodes": 0, "published_participant_rows": 0, "published_account_visits": 0,
        "published_over_cap_visits": 0, "gate_episode_comparisons": 0, "active_condition": None,
        "input_files_loaded": [], "threads": 1, "soft_wall_limit_seconds": MAX_SECONDS,
        "solve_attempt_limit": MAX_SOLVES, "combined_svd_attempt_limit": MAX_SVDS,
    }
    observer = None

    def save_receipt():
        receipt["wall_seconds"] = time.perf_counter() - started
        receipt["process_cpu_seconds"] = time.process_time() - cpu
        receipt["work_counts"] = dict(observer.counts) if observer is not None else {}
        temp = output / "receipt.tmp"
        temp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temp.replace(output / "receipt.json")

    def episode_finished(_row):
        receipt["completed_episodes"] += 1

    save_receipt()
    try:
        protocol = json.loads(Path(hapt.__file__).with_name("protocol.json").read_text(encoding="utf-8"))
        original = dict(protocol["design"], monitored_modality="gyro")
        hapt.hapt_contract(original)
        require(WIDTH in WIDTHS and hapt.RANK == 4, "Expected the public wide projection and rank four")
        design = dict(original, width=WIDTH, max_seconds=MAX_SECONDS, max_solves=MAX_SOLVES, max_svds=MAX_SVDS)
        observer = hapt.BoundedObserver(design)
        observer.started = started
        with threadpool_limits(limits=1), (output / "conditions.csv").open("x", encoding="utf-8", newline="") as cf, \
                (output / "participants.csv").open("x", encoding="utf-8", newline="") as pf:
            pools = threadpool_info()
            require(all(pool["num_threads"] == 1 for pool in pools), "Numerical thread limit was not applied")
            receipt["numerical_pools"] = [{"library": p["internal_api"], "threads": p["num_threads"]} for p in pools]
            cells = csv.DictWriter(cf, fieldnames=(*KEYS, *COUNTS, *METRICS, *CHARGES))
            participants = csv.DictWriter(pf, fieldnames=(*KEYS, "subject", *COUNTS))
            cells.writeheader()
            participants.writeheader()
            train, train_y, panel, panel_y, people = load_development(data, protocol["participants"],
                                                                       receipt["input_files_loaded"])
            for seed in design["seeds"]:
                plan = hapt.schedule(train_y, panel_y, people, design, seed)
                for delay in design["delays"]:
                    common_gate = None
                    for base in design["bases"]:
                        for arm in hapt.FOUR:
                            observer.check()
                            key = dict(phase="development", modality="gyroscope", width=WIDTH, rank=hapt.RANK,
                                       seed=seed, delay=delay, base=base, arm=arm)
                            receipt["active_condition"] = key
                            receipt["begun_trajectories"] += 1
                            save_receipt()
                            condition = hapt.run_condition(train, train_y, panel, panel_y, people, plan,
                                                           design, seed, delay, arm, base, observer, episode_finished)
                            gate = [row["gate_digest"] for row in condition["history"]]
                            if common_gate is None:
                                common_gate = gate
                            else:
                                require(gate == common_gate, "Shared feedback or gate differs across arms or bases")
                                receipt["gate_episode_comparisons"] += len(gate)
                            cell, members = condition_rows(condition, design, protocol["participants"]["development"], key)
                            participants.writerows(members)
                            cells.writerow(cell)
                            pf.flush()
                            cf.flush()
                            receipt["completed_trajectories"] += 1
                            receipt["published_participant_rows"] += len(members)
                            receipt["published_account_visits"] += cell["scheduled_visits"]
                            receipt["published_over_cap_visits"] += cell["charged_cap_violations"]
                            receipt["active_condition"] = None
        require(receipt["completed_trajectories"] == 48 and receipt["completed_episodes"] == 960
                and receipt["published_account_visits"] == 2976 and receipt["published_participant_rows"] == 240
                and receipt["gate_episode_comparisons"] == 840, "Incomplete width-sensitivity grid")
        observer.check()
        receipt["status"] = "completed"
    except (Exception, KeyboardInterrupt) as exc:
        receipt["status"] = "failed"
        receipt["error_type"] = type(exc).__name__
        receipt["error"] = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        raise
    finally:
        save_receipt()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Parent of the train and development HAPT splits")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the CSVs and receipt")
    args = parser.parse_args()
    run(args.data, args.output)
