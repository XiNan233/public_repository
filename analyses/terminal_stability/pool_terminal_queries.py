"""Reproduce reporting-pair and pooled Image terminal statistics from individual positions."""

import argparse
import csv
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PAIRS = tuple((seed, delay) for seed in (64513, 64514) for delay in (4, 8))
POSITIONS = 800
GAP_FIELDS = ("exact_gap", "signed_gap_change", "absolute_directional_mass", "grouped_signed_change")
ENERGIES = ("query_energy_top", "adjoint_energy_top")
INT_FIELDS = ("seed", "delay", "episode", "position", "accepted", "correct_acceptance_change",
              "dominant_subspace_dimension")
SCORE_FIELDS = ("base_ridge", "moment_score_bound", "max_score_change")
PREFIXES = ("runner", "challenger")
FIELDS = {*INT_FIELDS, *SCORE_FIELDS, *ENERGIES, "rfd_challenger",
          *(f"{p}_{k}" for p in PREFIXES for k in GAP_FIELDS)}
RATIO_FLOOR = 1e-14


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Missing or repeated column name in {path.name}")
        return list(reader)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Expected a finite scalar, or a blank for a documented undefined quantity")
    return number


def read_queries(path):
    pairs = {key: {} for key in PAIRS}
    for row in read_csv(path):
        if set(row) != FIELDS or any(v is None for v in row.values()):
            raise ValueError("Incomplete position record or unexpected columns")
        for name in INT_FIELDS:
            row[name] = int(row[name])
        for name in SCORE_FIELDS:
            row[name] = finite(row[name])
        key, pos = (row["seed"], row["delay"]), row["position"]
        if (key not in pairs or pos not in range(1, POSITIONS + 1) or pos in pairs[key]
                or row["episode"] != 39 or row["base_ridge"] != 100):
            raise ValueError(f"Unexpected or repeated reporting position {key}, {pos}")
        challenger, accepted, change = row["rfd_challenger"], row["accepted"], row["correct_acceptance_change"]
        if (challenger not in ("agreement", "exact_runner_up", "other") or accepted not in (0, 1)
                or change not in (-1, 0, 1) or (change and (not accepted or challenger == "agreement"))
                or min(row["moment_score_bound"], row["max_score_change"]) < 0
                or not 0 <= row["dominant_subspace_dimension"] <= 128):
            raise ValueError(f"Inconsistent decision fields at {key}, {pos}")
        for field in ENERGIES:
            row[field] = finite(row[field]) if row[field] else None
            if row[field] is not None and not 0 <= row[field] <= 1 + 1e-12:
                raise ValueError(f"Invalid energy fraction at {key}, {pos}")
        for prefix in PREFIXES:
            absent = prefix == "challenger" and challenger == "agreement"
            for field in GAP_FIELDS:
                name = f"{prefix}_{field}"
                if (row[name] == "") != absent:
                    raise ValueError(f"Unexpected missing-value pattern for {name} at {key}, {pos}")
                row[name] = None if absent else finite(row[name])
            if absent:
                continue
            gap, signed, mass, net = (row[f"{prefix}_{field}"] for field in GAP_FIELDS)
            if (min(gap, mass) < 0 or abs(net) > mass + 1e-12
                    or not math.isclose(net, signed, rel_tol=1e-9, abs_tol=1e-10)
                    or (prefix == "challenger" and gap + signed > 1e-12)):
                raise ValueError(f"Inconsistent {prefix} contrast at {key}, {pos}")
        if challenger == "exact_runner_up" and any(
                not math.isclose(row[f"runner_{k}"], row[f"challenger_{k}"], rel_tol=1e-9, abs_tol=1e-10)
                for k in GAP_FIELDS):
            raise ValueError(f"Runner-up and RFD-winner contrasts differ at {key}, {pos}")
        pairs[key][pos] = row
    for key, positions in pairs.items():
        if len(positions) != POSITIONS:
            raise ValueError(f"Incomplete reporting pair {key}: {len(positions)} of {POSITIONS} positions")
        if len({r["dominant_subspace_dimension"] for r in positions.values()}) != 1:
            raise ValueError(f"Inconsistent eigenspace dimension in reporting pair {key}")
    return {key: [positions[i] for i in sorted(positions)] for key, positions in pairs.items()}


def distribution(target, name, values):
    ordered = sorted(v for v in values if v is not None)
    target[f"{name}_defined"] = len(ordered)
    for suffix, probability in (("p10", .1), ("median", .5), ("p90", .9)):
        value = None
        if ordered:
            index = (len(ordered) - 1) * probability
            lower, upper = ordered[math.floor(index)], ordered[math.ceil(index)]
            value = lower + (upper - lower) * (index - math.floor(index))
        target[f"{name}_{suffix}"] = value


def cancellation(row, prefix):
    mass = row[f"{prefix}_absolute_directional_mass"]
    if mass is None or mass <= RATIO_FLOOR:
        return None
    return abs(row[f"{prefix}_grouped_signed_change"]) / mass


def summarize(rows, seed=None, delay=None):
    agrees = [r for r in rows if r["rfd_challenger"] == "agreement"]
    flips = [r for r in rows if r["rfd_challenger"] != "agreement"]
    runner_wins = sum(r["rfd_challenger"] == "exact_runner_up" for r in flips)
    margins = []
    for contrast, subset, prefix in (
        ("all_exact_top2", rows, "runner"), ("agree_exact_top2", agrees, "runner"),
        ("flip_exact_top2", flips, "runner"), ("flip_exact_vs_rfd_winner", flips, "challenger"),
    ):
        out = dict(reporting_scope="pooled_reporting" if seed is None else "pair", seed=seed, delay=delay,
                   contrast=contrast, queries=len(subset),
                   rfd_winner_was_exact_runner_up=runner_wins if prefix == "challenger" else None)
        for name in ("exact_gap", "absolute_net_gap_change", "signed_gap_change", "absolute_directional_mass"):
            if name == "absolute_net_gap_change":
                values = [abs(r[f"{prefix}_signed_gap_change"]) for r in subset]
            else:
                values = [r[f"{prefix}_{name}"] for r in subset]
            distribution(out, name, values)
        distribution(out, "cancellation_fraction", (cancellation(r, prefix) for r in subset))
        margins.append(out)

    decision = dict(seed=seed, delay=delay, cohort="reporting", positions=len(rows),
                    accepted_positions=sum(r["accepted"] for r in rows), closed_disagreements=len(flips),
                    accepted_disagreements=sum(r["accepted"] for r in flips),
                    gained_correct_acceptances=sum(r["correct_acceptance_change"] == 1 for r in rows),
                    lost_correct_acceptances=sum(r["correct_acceptance_change"] == -1 for r in rows),
                    net_correct_acceptances=sum(r["correct_acceptance_change"] for r in rows),
                    moment_bound_certified=sum(r["runner_exact_gap"] > 2*r["moment_score_bound"] for r in rows),
                    observed_score_certified=sum(r["runner_exact_gap"] > 2*r["max_score_change"] for r in rows),
                    dominant_subspace_dimension=None if seed is None else rows[0]["dominant_subspace_dimension"])
    distribution(decision, "bound_to_shift_ratio", (r["moment_score_bound"] / r["max_score_change"]
                 for r in rows if r["max_score_change"] > RATIO_FLOOR))
    distribution(decision, "cancellation_ratio", (cancellation(r, "runner") for r in rows))
    distribution(decision, "changed_winner_cancellation", (cancellation(r, "challenger") for r in flips))
    for field in ENERGIES:
        distribution(decision, field, (r[field] for r in rows))
    return margins, decision


def verify(actual, reference, keys):
    def index(rows):
        result = {}
        for row in rows:
            key = tuple("" if row[k] is None else str(row[k]) for k in keys)
            if key in result:
                raise ValueError(f"Repeated reference or result key {key}")
            result[key] = row
        return result

    left, right = index(actual), index(reference)
    if left.keys() != right.keys():
        raise ValueError("Reference and calculated reporting populations differ")
    max_error = 0.0
    for key, row in left.items():
        if row.keys() != right[key].keys():
            raise ValueError(f"Reference schema differs at {key}")
        for field, value in row.items():
            expected = right[key][field]
            if isinstance(value, float):
                target = finite(expected)
                if not math.isclose(value, target, rel_tol=1e-11, abs_tol=1e-13):
                    raise ValueError(f"Reference mismatch at {key}, {field}: {value} vs {target}")
                max_error = max(max_error, abs(value - target))
            elif ("" if value is None else str(value)) != expected:
                raise ValueError(f"Reference mismatch at {key}, {field}: {value} vs {expected}")
    return max_error


def pool(path, output, check_reference):
    pairs = read_queries(path)
    margins, decisions = [], []
    all_positions = [r for group in pairs.values() for r in group]
    for (seed, delay), group in [*pairs.items(), ((None, None), all_positions)]:
        detail, decision = summarize(group, seed, delay)
        margins.extend(detail)
        decisions.append(decision)
    report = dict(pairs=len(pairs), positions=len(all_positions), closed_disagreements=decisions[-1]["closed_disagreements"],
                  exact_runner_up_on_disagreements=margins[-1]["rfd_winner_was_exact_runner_up"],
                  flip_runner_cancellation_median=margins[-2]["cancellation_fraction_median"],
                  flip_rfd_winner_cancellation_median=margins[-1]["cancellation_fraction_median"])
    if check_reference:
        original = read_csv(HERE / "image_terminal_margin_diagnostics.csv")
        report["margin_reference_max_abs_error"] = verify(margins, original, ("reporting_scope", "seed", "delay", "contrast"))
        original = [r for r in read_csv(HERE / "image_terminal_decision_stability.csv") if r["cohort"] == "reporting"]
        report["decision_reference_max_abs_error"] = verify(decisions, original, ("cohort", "seed", "delay"))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "reporting_margins.csv", margins)
    write_csv(output / "reporting_decisions.csv", decisions)
    return report


def from_replay(root, feature_path, output):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from analyze_terminal_pair import calculate, prepare_operands, prepare_queries, read_terminal

    features = np.load(feature_path, allow_pickle=False, mmap_mode="r")
    if features.shape != (10000, 384) or features.dtype != np.float32:
        raise ValueError("Expected the Image validation features with 10,000 rows and 384 float32 coordinates")
    rows = []
    with threadpool_limits(limits=1):
        for seed, delay in PAIRS:
            states, episodes = [], []
            for arm in ("exact_replay", "robust_frequent_directions"):
                folder = root / f"seed_{seed}_delay_{delay}_{arm}_ridge_100"
                meta = json.loads((folder / "computation.json").read_text(encoding="utf-8"))
                if (meta["seed"], meta["delay"], meta["arm"], meta["ridge"], meta["dataset"]) != (
                        seed, delay, arm, 100, "cifar100_dinov2"):
                    raise ValueError(f"Wrong readout identity in {folder.name}")
                state, episode = read_terminal(folder)
                if (episode["episode"] != 39 or episode["known_classes"] != state["known_classes"].tolist()
                        or state["projection"].shape != (128, 384) or state["known_classes"].shape != (80,)):
                    raise ValueError(f"Wrong terminal episode or class map in {folder.name}")
                states.append(state)
                episodes.append(episode)
            first, second = (e["readouts"]["heldout"] for e in episodes)
            ids = first["ids"]
            if (any(len(panel[k]) != POSITIONS for panel in (first, second)
                    for k in ("ids", "truth", "novelty", "open_prediction", "closed_prediction"))
                    or len(set(ids)) != POSITIONS
                    or any(type(i) != int or not 0 <= i < len(features) for i in ids)
                    or first["novelty"] != second["novelty"] or episodes[0]["threshold"] != episodes[1]["threshold"]):
                raise ValueError(f"Incomplete query coverage or different rejection gate for {(seed, delay)}")
            operands = prepare_operands(*states)
            queries = prepare_queries(states[0], episodes, features, 6)
            positions = calculate(operands, queries, states[0]["known_classes"], 100, export_positions=True)
            rows.extend(dict(seed=seed, delay=delay, episode=39, base_ridge=100, **r) for r in positions)
    write_csv(output, rows)
    return dict(pairs=len(PAIRS), positions=len(rows))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    summary = commands.add_parser("summarize", help="Pool per-position scalars and write both reporting tables")
    summary.add_argument("queries", type=Path)
    summary.add_argument("output_directory", type=Path, help="New directory for the two tables")
    summary.add_argument("--verify", action="store_true", help="Compare every reporting field with the archived tables")
    export = commands.add_parser("from-replay", help="Extract per-position scalars from four paired numerical replays")
    export.add_argument("replay_root", type=Path)
    export.add_argument("validation_features", type=Path)
    export.add_argument("output_csv", type=Path, help="New position CSV")
    args = cli.parse_args()
    if args.command == "summarize":
        report = pool(args.queries, args.output_directory, args.verify)
    else:
        report = from_replay(args.replay_root, args.validation_features, args.output_csv)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
