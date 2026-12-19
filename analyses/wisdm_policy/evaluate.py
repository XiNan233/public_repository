"""Develop, lock and confirm the phone-gyroscope readout policies on disjoint people."""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys
import time

import numpy as np
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analyses.wisdm_policy import policy_counts as pc


def read_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_protocol(path):
    protocol = read_json(path)
    fixed = dict(classes=6, old=2, arriving=3, width=128, episodes=20, ages=12, rows_per_class=6,
                 warm_fit=2, warm_cal=2, panel_per_subject_class=12, queries_cap=24,
                 calibration_capacity=64, state_cap=2359296, arrivals=[2, 5, 8],
                 seeds=[81241, 81247, 81257], delays=[4, 8], monitored_modality="gyro")
    pc.check(all(protocol["design"][k] == v for k, v in fixed.items())
             and list(protocol["activities"]) == list("GHIJKL")
             and protocol["arms"] == list(pc.ARMS)
             and protocol["penalty_grids"] == dict(two=list(pc.TWO), eight=list(pc.EIGHT)),
             "Unexpected WISDM schedule, activities, readouts or candidate grids")
    f = protocol["features"]
    pc.check((f["panel_minimum_windows_per_person_activity"], f["minimum_development_people"],
              f["minimum_held_people"]) == (12, 8, 12), "Unexpected structural support rule")
    cohorts = protocol["participants"]
    ids = [p for role in ("fit", "development", "held") for p in cohorts[role]]
    pc.check(set(cohorts) == {"fit", "development", "held"}
             and all(type(p) is int for p in ids) and len(set(ids)) == len(ids)
             and [len(cohorts[k]) for k in ("fit", "development", "held")] == [18, 13, 20],
             "Expected distinct prespecified fitting, development and held participants")
    return protocol


def load_role(data, role, protocol, input_account):
    arrays = []
    for name in ("features", "labels", "subject_ids"):
        path = data / role / (name+".npy")
        array = np.load(path, allow_pickle=False)
        arrays.append(array)
        input_account["array_files_loaded"] += 1
        input_account["loaded_array_file_bytes"] += path.stat().st_size
    x, y, subjects = arrays
    assigned = protocol["participants"][role]
    pc.check(x.ndim == 2 and x.shape == (len(y), 9) and x.dtype == np.float32 and np.isfinite(x).all()
             and y.shape == subjects.shape == (len(x),) and y.dtype == subjects.dtype == np.int64
             and set(np.unique(subjects)).issubset(assigned) and ((0 <= y) & (y < 6)).all(),
             "Prepared role arrays disagree with the nine-column, six-activity protocol")
    support, included = [], []
    for person in assigned:
        class_n = np.bincount(y[subjects == person], minlength=6).tolist()
        if role == "fit":
            eligible = bool(sum(class_n))
        else:
            eligible = min(class_n) >= protocol["design"]["panel_per_subject_class"]
        if eligible:
            included.append(person)
        row = dict(role=role, participant=person, included=eligible)
        row.update({f"prepared_windows_{code}": count for code, count in zip("GHIJKL", class_n)})
        support.append(row)
    # The extractor applies first-contact rules to raw signals and float32 features.
    # Check the final prepared features as a guard against a changed input directory.
    canonical = np.where(x == 0, np.float32(0), x)
    keys = {row.tobytes() for row in canonical}
    pc.check(len(keys) == len(x), "Duplicate prepared feature rows within one role")
    if role != "fit" and set(included) != set(np.unique(subjects)):
        keep = np.isin(subjects, included)
        x, y, subjects = x[keep], y[keep], subjects[keep]
    return (x, y, subjects), support, keys


def training_schedule(plan, train, train_y, seed):
    """Record the public prepared-row positions and fitting-only preprocessing for a cross-phase check."""
    warm, calibration, offers, _, old, arriving, permanent, arrivals = plan
    mean, std = train[warm].mean(0).astype(np.float32), train[warm].std(0).astype(np.float32)
    std[std < 1e-6] = 1
    return dict(seed=seed, warm_fit_ids=warm.tolist(), warm_calibration_ids=calibration.tolist(),
                offer_ids=[ids.tolist() for ids in offers], warm_fit_labels=train_y[warm].tolist(),
                warm_calibration_labels=train_y[calibration].tolist(),
                offer_labels=[train_y[ids].tolist() for ids in offers], old=old.tolist(),
                arriving=arriving.tolist(), permanent=permanent.tolist(), arrival_by_code=[arrivals[c] for c in range(6)],
                warm_mean=mean.tolist(), warm_scale=std.tolist())


def checked_selection(path, protocol):
    locked = read_json(path)
    expected = pc.selection_from_counts(path.with_name("development_counts.csv"), protocol)
    pc.check(locked == expected, "Development lock disagrees with the complete public development counts")
    return locked


def condition_resources(result, design, observer, before_counts, before_timers, wall, cpu,
                        compared_episodes, reference):
    summary = result["subjects"]
    q, old = (pc.mean([Fraction(row[h], row[n]) for row in summary])
              for h, n in (("q_hit", "q_n"), ("old_hit", "old_n")))
    counts = observer.counts - before_counts
    timers = observer.seconds - before_timers
    return dict(schedule=result["seed"], delay=result["delay"], **pc.policy_record((result["arm"], result["ridge"])),
                participants=len(summary), episodes=design["episodes"], q_percent=float(100*q), old_percent=float(100*old),
                gate_reference_arm=reference[0], gate_reference_base=reference[1],
                gate_episodes_compared_to_reference=compared_episodes, gate_mismatches=0,
                head_trajectories=1, head_refits_completed=counts["head_solves"],
                solve_attempts=counts["head_solve_attempts"], solves_completed=counts["head_solves"],
                incremental_svd_attempts=counts["RFD_incremental_SVD_attempts"],
                incremental_svds_completed=counts["RFD_incremental_SVDs"], shadow_svds=counts["RFD_shadow_SVDs"],
                incremental_svd_elapsed_seconds=timers["RFD_incremental_5row_SVD_CPU"],
                solve_elapsed_seconds=timers["FP64_ridge_solve_CPU"], trajectory_wall_seconds=wall,
                trajectory_process_cpu_seconds=cpu, scheduled_state_measurements=2+3*design["episodes"],
                state_cap_bytes=design["state_cap"], peak_state_charge_bytes=result["peak_charge"],
                quality_window_peak_state_charge_bytes=result["quality_window_peak_charge"],
                mean_scheduled_state_charge_bytes=result["scheduled_mean_charge"],
                state_cap_violations=result["state_violations"])


def execute(data, output, protocol, role, selection_path=None):
    from analyses.hapt_multimodal import hapt_readouts as hapt

    output.mkdir(parents=True, exist_ok=False)
    start, cpu_start = time.perf_counter(), time.process_time()
    input_account = dict(array_files_loaded=0, loaded_array_file_bytes=0)
    limits = protocol["phase_limits"][role]
    pc.check(all(type(v) is int and v > 0 for v in limits.values())
             and set(limits) == {"max_seconds", "max_solves", "max_svds"}, "Invalid phase budget")
    design = {**protocol["design"], **limits}
    observer = hapt.BoundedObserver(design)
    observer.started = start
    started = completed = compared = mismatches = state_measurements = 0
    peak_state = observed_episode_peak = observed_cap_violations = 0
    status, active, error, checked_fit_plans = "failed", None, None, 0
    try:
        if role == "held":
            selection = checked_selection(selection_path, protocol)
            previous_plans = read_json(selection_path.with_name("fitting_schedules.json"))
            pc.check(len(previous_plans) == len(design["seeds"]), "Missing developed fitting schedule")
            choices = pc.locked_policies(selection)
            policies = list(dict.fromkeys([pc.REFERENCE, choices["two"], choices["eight"]]))
        else:
            policies = list(dict.fromkeys([pc.REFERENCE, *pc.ALL_POLICIES]))
        # Held files are reachable only after the complete selection has passed the above check.
        train, train_support, fit_keys = load_role(data, "fit", protocol, input_account)
        panel, panel_support, panel_keys = load_role(data, role, protocol, input_account)
        pc.check(not (fit_keys & panel_keys), "Exact fitting/scoring feature contact")
        del fit_keys, panel_keys
        pc.write_csv(output/"eligibility.csv", train_support+panel_support)
        people = [row["participant"] for row in panel_support if row["included"]]
        pc.check(len(people) >= pc.minimum_people(protocol, role), "Too few structurally eligible scoring participants")
        train_x, train_y, _ = train
        panel_x, panel_y, panel_people = panel
        counts_path = output / (role+"_counts.csv")
        fit_plans = []
        with threadpool_limits(limits=1), counts_path.open("x", encoding="utf-8", newline="") as count_file, \
                (output/"conditions.csv").open("x", encoding="utf-8", newline="") as cond_file:
            writer = csv.DictWriter(count_file, fieldnames=pc.COUNT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(dict(role=role, record="structural_exclusion", participant=row["participant"])
                             for row in panel_support if not row["included"])
            cond_writer = None
            for k, seed in enumerate(design["seeds"]):
                plan = hapt.schedule(train_y, panel_y, panel_people, design, seed)
                trace = training_schedule(plan, train_x, train_y, seed)
                if role == "held":
                    pc.check(trace == previous_plans[k], "Fitting positions, labels, classes or normalization changed")
                    checked_fit_plans += 1
                fit_plans.append(trace)
                for delay in design["delays"]:
                    common_gate = None
                    for arm, base in policies:
                        observer.check()
                        active = dict(schedule=seed, delay=delay, arm=arm, base=base)
                        started += 1
                        before_counts, before_timers = observer.counts.copy(), observer.seconds.copy()
                        t, c = time.perf_counter(), time.process_time()

                        def check_episode(row):
                            nonlocal compared, mismatches, observed_episode_peak, observed_cap_violations
                            observed_episode_peak = max(observed_episode_peak,
                                                        max(point["charged"] for point in row["accounts"]))
                            observed_cap_violations += sum(point["over_cap"] for point in row["accounts"])
                            pc.check(not observed_cap_violations, "Learner state exceeded its byte ceiling")
                            if common_gate is not None:
                                compared += 1
                                mismatches += row["gate_digest"] != common_gate[row["episode"]]
                                pc.check(not mismatches,
                                         "Evaluation positions, receipts, admission or gate differ across policies")

                        run = hapt.run_condition(train_x, train_y, panel_x, panel_y, panel_people, plan, design,
                                                 seed, delay, arm, base, observer, within_episode=check_episode)
                        history = run["history"]
                        pc.check([row["episode"] for row in history] == list(range(design["episodes"])),
                                 "Incomplete episode clock")
                        comparisons = 0 if common_gate is None else len(history)
                        if common_gate is None:
                            common_gate = [row["gate_digest"] for row in history]
                        result = hapt.publish_summary(run, {}, design)
                        pc.check(not result["state_violations"], "Learner state exceeded its byte ceiling")
                        pc.check([row["subject"] for row in result["subjects"]] == sorted(people),
                                 "Participant panel changed during a trajectory")
                        resource = condition_resources(result, design, observer, before_counts, before_timers,
                                                       time.perf_counter()-t, time.process_time()-c,
                                                       comparisons, pc.REFERENCE)
                        if cond_writer is None:
                            cond_writer = csv.DictWriter(cond_file, fieldnames=tuple(resource), lineterminator="\n")
                            cond_writer.writeheader()
                        cond_writer.writerow(resource)
                        for row in result["subjects"]:
                            writer.writerow(dict(role=role, record="condition", participant=row["subject"],
                                                 **active, **{k: row[k] for k in pc.Counts._fields}))
                        completed += 1
                        state_measurements += resource["scheduled_state_measurements"]
                        peak_state = max(peak_state, result["peak_charge"])
                        active = None
        pc.write_json(output/"fitting_schedules.json", fit_plans)
        if role == "development":
            selection = pc.selection_from_counts(counts_path, protocol)
            pc.write_csv(output/"development_candidates.csv", selection["candidates"])
            observer.check()
            pc.write_json(output/"selection.json", selection)
        else:
            result, participants = pc.held_from_counts(counts_path, protocol, selection)
            pc.write_csv(output/"held_participants.csv", participants)
            observer.check()
            pc.write_json(output/"held_summary.json", result)
        status = "completed"
    except Exception as exc:
        error = type(exc).__name__
        raise
    finally:
        receipt = dict(role=role, status=status, error_type=error, unfinished_condition=active,
                       phase_limits=limits, blas_threads=1, trajectories_started=started, trajectories_completed=completed,
                       verified_cross_phase_fitting_schedules=checked_fit_plans,
                       gate_episodes_compared_to_fd10=compared, gate_mismatches=mismatches,
                       observed_episode_peak_state_charge_bytes=observed_episode_peak,
                       observed_episode_cap_violations=observed_cap_violations,
                       completed_scheduled_state_measurements=state_measurements,
                       completed_peak_state_charge_bytes=peak_state, state_cap_bytes=design["state_cap"],
                       numerical_workspace_estimate_peak_bytes=observer.workspace_bound_bytes,
                       work_counts=dict(observer.counts), operation_elapsed_seconds=dict(observer.seconds),
                       instrumented_work_bytes=dict(observer.work_bytes), **input_account,
                       output_bytes_before_receipt=sum(p.stat().st_size for p in output.iterdir() if p.is_file()),
                       wall_seconds=time.perf_counter()-start, process_cpu_seconds=time.process_time()-cpu_start)
        pc.write_json(output/"receipt.json", receipt)


def summarize(development_counts, held_counts, output, protocol):
    selection = pc.selection_from_counts(development_counts, protocol)
    result, participants = pc.held_from_counts(held_counts, protocol, selection)
    output.mkdir(parents=True, exist_ok=False)
    pc.write_json(output/"selection.json", selection)
    pc.write_csv(output/"development_candidates.csv", selection["candidates"])
    pc.write_csv(output/"held_participants.csv", participants)
    pc.write_json(output/"held_summary.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("develop", "confirm", "summarize"):
        command = actions.add_parser(name)
        command.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
        command.add_argument("--output", type=Path, required=True)
        if name == "summarize":
            command.add_argument("--development-counts", type=Path, required=True)
            command.add_argument("--held-counts", type=Path, required=True)
        else:
            command.add_argument("--data", type=Path, required=True)
            if name == "confirm":
                command.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = read_protocol(args.protocol)
    if args.action == "summarize":
        summarize(args.development_counts, args.held_counts, args.output, protocol)
    elif args.action == "develop":
        execute(args.data, args.output, protocol, "development")
    else:
        execute(args.data, args.output, protocol, "held", args.selection)


if __name__ == "__main__":
    main()
