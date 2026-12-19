"""Fixed beta-phase reductions of already recorded diagnostic counts."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import time
from .numerics import require

COUNTS = ("n", "disagreement_n", "accepted_disagreement_n",
          "actual_score_condition_covered_n", "moment_condition_covered_n",
          "original_top_two_pair_strict_crossing_n", "original_winner_any_rival_strict_crossing_n")


def coverage_rows(episodes):
    """Sum prediction positions, retaining a separate zero/positive beta stratum."""
    groups = defaultdict(lambda: defaultdict(int))
    for episode in episodes:
        beta = episode["mechanism"]["beta"]
        require(beta >= 0, "Nonnegative recorded correction")
        for row in episode["diagnostics"]:
            key = (row["scope"], row.get("population", "development_panel" if row["scope"] == "heldout" else "same_original_stream"),
                   row.get("subject"), row.get("base", row.get("base_ridge")), row["edge"], beta > 0)
            require(row["actual_score_condition_covered_disagreements"] == 0
                    and row["moment_condition_covered_disagreements"] == 0, "Recorded covered disagreements must be zero")
            for field in COUNTS:
                require(isinstance(row[field], int) and row[field] >= 0, "Nonnegative recorded diagnostic count")
                groups[key][field] += row[field]
    result = []
    for key, counts in sorted(groups.items(), key=lambda value: str(value[0])):
        scope, population, subject, base, edge, positive = key
        n = counts["n"]
        require(counts["moment_condition_covered_n"] <= n
                and counts["actual_score_condition_covered_n"] <= n, "Coverage does not exceed support")
        result.append(dict(scope=scope, population=population, subject=subject, base=base, edge=edge,
            positive_beta=positive, **counts,
            actual_score_coverage=None if not n else counts["actual_score_condition_covered_n"]/n,
            moment_coverage=None if not n else counts["moment_condition_covered_n"]/n,
            status="OBSERVED" if n else "NULL_REQUIRED"))
    return result


def summarize(source, output):
    source, output = Path(source), Path(output)
    start, cpu = time.perf_counter(), time.process_time()
    read_bytes = 0
    def read(path):
        nonlocal read_bytes
        data = path.read_bytes(); read_bytes += len(data)
        return json.loads(data)
    done = read(source/"completion.json")
    require(done["status"] in ("complete_development_only", "complete_frozen_confirmation"),
            "A complete source run is required for fixed coverage reduction")
    design = read(source/"design.json") if done["status"] == "complete_development_only" else read(source/"study_protocol.json")["confirmation_parameters"]
    records = []
    for seed in design["seeds"]:
        for delay in design["delays"]:
            for episode in range(design["episodes"]):
                record = read(source/f"seed_{seed}/delay_{delay}/episode_{episode:02d}.json")
                require((record["seed"], record["delay"], record["episode"]) == (seed, delay, episode),
                        "All scheduled episode identities must agree")
                records.append(record)
    rows = coverage_rows(records)
    require(rows, "Diagnostic groups required")
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    receipt = dict(status="complete_fixed_scalar_reduction", episodes=len(records), rows=len(rows),
        logical_bytes_read=read_bytes, output_bytes=output.stat().st_size,
        wall_seconds=time.perf_counter()-start, worker_CPU_seconds=time.process_time()-cpu,
        feature_or_model_array_reads=0, new_fits=0, solves=0, SVDs=0, selection_changed=False,
        physical_IO_bytes_measured=False)
    with output.with_suffix(output.suffix+".receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2); stream.write("\n")
    return output
