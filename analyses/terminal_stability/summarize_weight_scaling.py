"""Decompose the archived Image weight difference into scaling and a residual."""

import argparse
import csv
import math
from pathlib import Path


def decompose(row):
    exact, sketch, difference = (float(row[key]) for key in ("norm_WE", "norm_WR", "norm_dW"))
    alpha = (exact**2 + sketch**2 - difference**2) / (2 * exact**2)
    residual_fraction = max(0, (sketch / exact)**2 - alpha**2)
    return {
        "seed": row["seed"],
        "delay": row["delay"],
        "base_ridge": row["base_lambda"],
        "positive_rescaling": alpha,
        "relative_residual_frobenius": math.sqrt(residual_fraction),
        "relative_full_weight_difference": difference / exact,
        "fraction_of_squared_difference_explained_by_scaling": (1 - alpha)**2 / (difference / exact)**2,
    }


def summarize(rows):
    metrics = [key for key in rows[0] if key not in ("seed", "delay", "base_ridge")]
    summary = []
    for cohort, selection in (
        ("all", rows), ("reporting", [r for r in rows if int(r["seed"]) in (64513, 64514)])
    ):
        for metric in metrics:
            values = [float(r[metric]) for r in selection]
            summary.append({
                "cohort": cohort, "pairs": len(selection), "metric": metric,
                "minimum": min(values), "maximum": max(values),
            })
    return summary


def write_rows(path, rows):
    with path.open("x", encoding="utf-8", newline="") as destination:
        out = csv.DictWriter(destination, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["domain"] == "Image" and float(r["base_lambda"]) == 100]
    if {(r["seed"], r["delay"]) for r in rows} != {
        (str(seed), str(delay)) for seed in range(64511, 64515) for delay in (4, 8)
    } or len(rows) != 8:
        raise ValueError("The eight archived terminal Image pairs are required")
    results = [decompose(row) for row in rows]
    write_rows(args.output, results)
    if args.summary is not None:
        write_rows(args.summary, summarize(results))


if __name__ == "__main__":
    main()
