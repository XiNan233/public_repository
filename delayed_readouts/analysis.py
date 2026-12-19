"""Exact class-age summaries, full-grid selection and paired outcomes."""

import csv
from fractions import Fraction
import json
from pathlib import Path

from .stream import save_json, validate_config


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fraction_record(value):
    return dict(numerator=value.numerator, denominator=value.denominator, value=float(value))


def summarize_trajectory(folder, config):
    info = json.loads((folder / "computation.json").read_text(encoding="utf-8"))
    with (folder / "episodes.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if [r["episode"] for r in rows] != list(range(config["episodes"])):
        raise ValueError("Incomplete or duplicated episode sequence")
    primary = [cell for row in rows for cell in row["primary_cells"]]
    keyset = {(c["class_label"], c["arrival_age"]) for c in primary}
    expected_classes = config["classes"] * 3 // 5
    if len(primary) != expected_classes * config["primary_ages"] or len(keyset) != len(primary):
        raise ValueError("Missing or repeated fixed class-age cells")
    for cell in primary:
        fields = ("n", "successes", "wrong_accepts", "rejects", "arrival_age", "class_label")
        if (not all(type(cell[k]) is int and cell[k] >= 0 for k in fields)
                or cell["n"] != config["evaluation_rows_per_class"]
                or cell["successes"] + cell["wrong_accepts"] + cell["rejects"] != cell["n"]
                or cell["arrival_age"] >= config["primary_ages"]
                or cell["class_label"] >= config["classes"]):
            raise ValueError("Invalid fixed-panel counts or class-age position")
    value = sum((Fraction(c["successes"], c["n"]) for c in primary), Fraction()) / len(primary)
    result = {k: info[k] for k in ("dataset", "seed", "delay", "arm", "ridge")}
    result.update(primary_numerator=value.numerator, primary_denominator=value.denominator,
                  primary=float(value), elapsed_seconds=info["elapsed_seconds"],
                  maximum_state_array_bytes=max(r["state_array_bytes"] for r in rows),
                  mean_state_array_bytes=sum(r["state_array_bytes"] for r in rows) / len(rows))
    for scope in ("heldout", "stream"):
        names = rows[0]["readouts"][scope]["metrics"]
        for name in names:
            values = [r["readouts"][scope]["metrics"][name] for r in rows]
            measured = [v for v in values if v is not None]
            result[scope + "_" + name] = sum(measured) / len(measured) if measured else None
            result[scope + "_" + name + "_eligible_episodes"] = len(measured)
    per_class = []
    for label in sorted({c["class_label"] for c in primary}):
        cells = [c for c in primary if c["class_label"] == label]
        mean = sum((Fraction(c["successes"], c["n"]) for c in cells), Fraction()) / len(cells)
        per_class.append(dict(result_identity(result), class_label=label, **fraction_record(mean)))
    outcomes = []
    for label in range(config["classes"]):
        n = correct = wrong = rejected = 0
        for row in rows:
            raw = row["readouts"]["heldout"]
            if len({len(raw[k]) for k in ("ids", "truth", "open_prediction", "closed_prediction", "novelty")}) != 1:
                raise ValueError("Incomplete prediction population")
            for truth, opened in zip(raw["truth"], raw["open_prediction"]):
                if truth == label:
                    n += 1
                    correct += opened == truth
                    wrong += opened != truth and opened != -1
                    rejected += opened == -1
        outcomes.append(dict(result_identity(result), class_label=label, n=n,
                             correct_accept=correct, wrong_accept=wrong, rejected=rejected))
    return result, per_class, outcomes


def result_identity(result):
    return {k: result[k] for k in ("dataset", "seed", "delay", "arm", "ridge")}


def select_ridges(summary, config):
    indices = config.get("selection_seed_indices", [])
    evaluation = config.get("evaluation_seed_indices", [])
    if not indices:
        return []
    seeds = {config["seeds"][i] for i in indices}
    if seeds & {config["seeds"][i] for i in evaluation}:
        raise ValueError("Selection and evaluation seeds overlap")
    selected = []
    for arm in config["arms"]:
        candidates = []
        for ridge in config["ridge_grid"]:
            rows = [r for r in summary if r["arm"] == arm and r["ridge"] == ridge and r["seed"] in seeds]
            if len(rows) != len(seeds) * len(config["delays"]):
                raise ValueError("Incomplete ridge selection population")
            score = sum((Fraction(r["primary_numerator"], r["primary_denominator"]) for r in rows), Fraction()) / len(rows)
            candidates.append((score, -ridge, ridge))
        best, _, ridge = max(candidates)
        held = [r for r in summary if r["arm"] == arm and r["ridge"] == ridge and
                r["seed"] in {config["seeds"][i] for i in evaluation}]
        if len(held) != len(evaluation) * len(config["delays"]):
            raise ValueError("Incomplete selected-policy evaluation population")
        value = sum((Fraction(r["primary_numerator"], r["primary_denominator"]) for r in held), Fraction()) / len(held) if held else None
        selected.append(dict(arm=arm, ridge=ridge, selection_primary=fraction_record(best),
                             evaluation_primary=fraction_record(value) if value is not None else None,
                             selection_seeds=sorted(seeds), evaluation_seeds=[config["seeds"][i] for i in evaluation]))
    return selected


def summarize(run_dir):
    run_dir = Path(run_dir)
    if not (run_dir / "completion.json").exists() or (run_dir / "failure.json").exists():
        raise ValueError("Only complete runs can produce a full summary")
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    expected = validate_config(config)
    completion = json.loads((run_dir / "completion.json").read_text(encoding="utf-8"))
    if completion.get("status") != "complete" or completion.get("cells") != expected:
        raise ValueError("Only complete runs can produce a full summary")
    summary, by_class, outcomes = [], [], []
    folders = sorted(p.parent for p in run_dir.glob("seed_*/computation.json"))
    if len(folders) != expected:
        raise ValueError("Trajectory count differs from the full declared grid")
    for folder in folders:
        row, classes, all_classes = summarize_trajectory(folder, config)
        summary.append(row)
        by_class.extend(classes)
        outcomes.extend(all_classes)
    identities = [(r["seed"], r["delay"], r["ridge"], r["arm"]) for r in summary]
    grid = {(s, d, r, a) for s in config["seeds"] for d in config["delays"]
            for r in config["ridge_grid"] for a in config["arms"]}
    if len(set(identities)) != len(identities) or set(identities) != grid or any(
            r["dataset"] != config["dataset"] for r in summary):
        raise ValueError("Trajectory identities differ from the declared grid")
    paired = []
    lookup = {(r["seed"], r["delay"], r["ridge"], r["arm"]): r for r in summary}
    for row in summary:
        base = lookup.get((row["seed"], row["delay"], row["ridge"], "exact_replay"))
        if base is not None and row["arm"] != "exact_replay":
            delta = Fraction(row["primary_numerator"], row["primary_denominator"]) - Fraction(base["primary_numerator"], base["primary_denominator"])
            paired.append(dict(result_identity(row), baseline="exact_replay", delta_pp=100 * float(delta),
                               delta_numerator=delta.numerator, delta_denominator=delta.denominator))
    write_csv(run_dir / "summary.csv", summary)
    write_csv(run_dir / "primary_by_class.csv", by_class)
    write_csv(run_dir / "class_outcomes.csv", outcomes)
    write_csv(run_dir / "paired_effects.csv", paired)
    save_json(run_dir / "ridge_selection.json", select_ridges(summary, config))
    return summary


def plot(run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = summarize(run_dir)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for arm in sorted({r["arm"] for r in rows}):
        selected = [r for r in rows if r["arm"] == arm]
        axes[0].scatter([r["ridge"] for r in selected], [100 * r["primary"] for r in selected], label=arm, alpha=.75)
        axes[1].scatter([r["maximum_state_array_bytes"] / 1024 for r in selected],
                        [100 * r["primary"] for r in selected], label=arm, alpha=.75)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Base ridge")
    axes[0].set_ylabel("Fixed class-age primary (%)")
    axes[1].set_xlabel("Maximum retained array storage (KiB)")
    axes[1].set_ylabel("Fixed class-age primary (%)")
    axes[0].legend(fontsize=7)
    fig.savefig(Path(run_dir) / "comparison.png", dpi=160)
    plt.close(fig)
