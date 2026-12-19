"""Reduce the archived DSADS policy endpoints and draw the four-arm comparison."""

import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


POLICIES = {
    "exact": ("Exact", "#14628C", "o"),
    "exact_plus_beta": ("Exact + correction", "#1D806A", "s"),
    "fd": ("Sketch", "#B76D12", "^"),
    "fd_plus_beta": ("RFD", "#9E3953", "D"),
}
DEV_GRID = tuple(map(Fraction, (".001", ".01", ".1", "1", "10", "100", "1000", "10000")))
SAVED_GRID = tuple(map(Fraction, (".001", "1", "10")))
CASE_GRID = {(str(seed), str(delay)) for seed in (88601, 88602, 88603) for delay in (4, 8)}
OLD_REFERENCE = ("exact", Fraction(10))
ALLOWED_OLD_LOSS = Fraction(1, 100)


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def mean(values):
    return sum(values, Fraction()) / len(values)


def parsed_rate(payload):
    rate = json.loads(payload)
    if rate["status"] != "OBSERVED":
        raise ValueError("Undefined endpoint in the fixed population")
    return Fraction(int(rate["n"]), int(rate["d"]))


def reduce_endpoints(rows, cohort, bases):
    groups = defaultdict(list)
    for row in rows:
        arm, _, base = row["model"].partition("@")
        if arm not in POLICIES:
            continue
        if cohort == "Development":
            primary = Fraction(int(row["primary_n"]), int(row["primary_d"]))
            old = Fraction(int(row["heldout_old_accuracy_n"]), int(row["heldout_old_accuracy_d"]))
        else:
            primary, old = parsed_rate(row["primary"]), parsed_rate(row["old_accuracy"])
        groups[arm, Fraction(base)].append((row["seed"], row["delay"], primary, old))
    if set(groups) != {(arm, base) for arm in POLICIES for base in bases}:
        raise ValueError(f"Incomplete {cohort} grid")
    result = {}
    for key, group in groups.items():
        if len(group) != len(CASE_GRID) or {(seed, delay) for seed, delay, _, _ in group} != CASE_GRID:
            raise ValueError(f"Incomplete conditions for {cohort}, {key}")
        result[key] = (mean([row[2] for row in group]), mean([row[3] for row in group]))
    return result


def choose_on_development(development, bases):
    floor = development[OLD_REFERENCE][1] - ALLOWED_OLD_LOSS
    choices = {}
    for arm in POLICIES:
        feasible = [base for base in bases if development[arm, base][1] >= floor]
        choices[arm] = min(feasible, key=lambda base: (-development[arm, base][0], base), default=None)
    return choices


def on_front(values, primary, old):
    return not any(q >= primary and a >= old and (q > primary or a > old) for q, a in values.values())


def point_fields(primary, old):
    return dict(q_numerator=primary.numerator, q_denominator=primary.denominator,
                old_numerator=old.numerator, old_denominator=old.denominator,
                q_percent=float(100 * primary), old_percent=float(100 * old))


def make_figure(splits, target, focus=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.55), layout="constrained")
    for axis, (cohort, values, bases) in zip(axes, splits):
        for arm, (_, color, marker) in POLICIES.items():
            points = [values[arm, base] for base in bases]
            axis.plot([100*float(a) for q, a in points], [100*float(q) for q, a in points],
                      marker=marker, color=color, lw=1.18, ms=4)
        for (arm, base), (q, a) in values.items():
            if on_front(values, q, a):
                axis.scatter([100*float(a)], [100*float(q)], facecolors="none", edgecolors="#151515",
                             s=52, lw=.75, zorder=4)
        axis.set_title(cohort if cohort == "Development" else "Archived confirmation", loc="left", fontsize=10)
        axis.set_xlabel("Old-class closed accuracy (%)")
        axis.set_axisbelow(True)
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8.5)
        if focus and cohort == "Development":
            axis.set(xlim=(96.5, 99.8), ylim=(26.8, 28.92))
        if focus and cohort == "Confirmation":
            axis.set(xlim=(88.6, 95.55), ylim=(22.65, 24.15))
    axes[0].set_ylabel("Arriving-class $Q$ (%)")
    handles = [Line2D([0], [0], color=color, label=label, marker=marker, lw=1.2, ms=4)
               for label, color, marker in POLICIES.values()]
    handles.append(Line2D([0], [0], color="#151515", marker="o", label="Nondominated",
                          lw=0, markerfacecolor="none", ms=6))
    fig.legend(handles=handles, ncols=5, loc="outside lower center", frameon=False, fontsize=8)
    fig.savefig(target, metadata={"Title": "DSADS arriving and old class trade-offs"})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--results", type=Path)
    inputs.add_argument("--points", type=Path, help="Draw only from an existing scalar result CSV")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.points:
        labels = {label: arm for arm, (label, _, _) in POLICIES.items()}
        tables = defaultdict(dict)
        for row in read_table(args.points):
            tables[row["cohort"]][labels[row["arm"]], Fraction(row["base"])] = (
                Fraction(int(row["q_numerator"]), int(row["q_denominator"])),
                Fraction(int(row["old_numerator"]), int(row["old_denominator"])))
        make_figure([(cohort, tables[cohort], grid) for cohort, grid in
                     (("Development", DEV_GRID), ("Confirmation", SAVED_GRID))], args.output, focus=True)
        return
    development = reduce_endpoints(read_table(args.results / "development" / "all_ridge_endpoints.csv"),
                                   "Development", DEV_GRID)
    chosen = choose_on_development(development, DEV_GRID)
    confirmation = reduce_endpoints([r for r in read_table(args.results / "confirmation" / "all_frozen_policy_endpoints.csv")
                                     if r["population"] == "eligible"], "Confirmation", SAVED_GRID)
    individuals = read_table(args.results / "confirmation" / "person_endpoints.csv")
    cuts = [("Development", development, DEV_GRID), ("Confirmation", confirmation, SAVED_GRID)]
    rows = [dict(cohort=cohort, arm=POLICIES[arm][0], base=str(float(base)),
                 **point_fields(primary, old), nondominated=on_front(values, primary, old))
            for cohort, values, _ in cuts for (arm, base), (primary, old) in values.items()]
    constraints = []
    for arm, base in chosen.items():
        row = dict(arm=POLICIES[arm][0], development_conditions=6, selected_base=None)
        if base is not None:
            row.update(selected_base=str(float(base)), development=point_fields(*development[arm, base]))
            if (arm, base) in confirmation:
                row["archived_confirmation"] = point_fields(*confirmation[arm, base])
                row["archived_confirmation_old_difference_pp"] = float(100*(confirmation[arm, base][1] - confirmation[OLD_REFERENCE][1]))
                member_rows = [r for r in individuals if r["model"] == f"{arm}@{float(base):g}" and r["population"] == "eligible"]
                people = []
                for subject in ("7", "8"):
                    group = [r for r in member_rows if r["subject"] == subject]
                    if len(group) != len(CASE_GRID) or {(r["seed"], r["delay"]) for r in group} != CASE_GRID:
                        raise ValueError("Incomplete archived participant support")
                    q = mean([parsed_rate(r["primary"]) for r in group])
                    old = mean([parsed_rate(r["old_accuracy"]) for r in group])
                    people.append(dict(participant=int(subject)-6, **point_fields(q, old)))
                row["archived_confirmation_participants"] = people
            else:
                row["archived_confirmation"] = None
        constraints.append(row)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "sensor_pareto.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(criterion="Within each arm maximize development Q at a one-percentage-point old-accuracy loss limit versus Exact at lambda=10 on development. Exact Q ties choose smaller base ridge.",
                   development_old_reference_percent=float(100*development[OLD_REFERENCE][1]),
                   development_old_floor_percent=float(100 * (development[OLD_REFERENCE][1]-ALLOWED_OLD_LOSS)),
                   evidence_scope="Retrospective selection sensitivity. Existing archived confirmation evaluations only; no new independent confirmation.",
                   choices=constraints)
    (args.output / "sensor_constraint.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    make_figure(cuts, args.output / "sensor_pareto.pdf")
    make_figure(cuts, args.output / "sensor_pareto_focus.pdf", focus=True)


if __name__ == "__main__":
    main()
