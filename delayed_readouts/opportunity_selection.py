"""Four finite opportunity-selection policies from published CSV outcomes.

No feature/model access. The optional CLI performs actual lightweight policy
fitting, distinct from refitting ridge heads. Exact fractions retain their own
population definitions; evaluation data never select the policy.
"""
import csv
from fractions import Fraction
import io
import json
from pathlib import Path
import re
import sys
import time
from ._csv_tools import CsvRun, write_tables

LAMBDAS = tuple(map(Fraction, (".001", ".01", ".1", "1", "10", "100")))
METHODS = ("Exact ridge", "Robust Frequent Directions ridge")
DOMAINS = ("Image", "Audio", "Text")
CLASS_COUNTS = {"Image": 60, "Audio": 30, "Text": 12}
SEEDS = {"Image": (64511,64512,64513,64514), "Audio": (64611,64612,64613,64614), "Text": (64611,64612,64613,64614)}
DELAYS = (4,8)
RULES = ("raw_mean_Q", "normalized_mean_q", "raw_minimax_regret", "normalized_minimax_regret")

def integer(text):
    if not re.fullmatch(r"-?\d+", text):
        raise ValueError("Expected integer field")
    return int(text)

def rational(n, d):
    denominator = integer(d)
    if denominator <= 0:
        raise ValueError("Nonpositive rational denominator")
    return Fraction(integer(n), denominator)

def optional_rate(row):
    n, d = row["n"], row["d"]
    if n == "NULL" or d == "NULL":
        if (n, d) != ("NULL", "NULL"):
            raise ValueError("Partially NULL rational")
        return None
    result = rational(n, d)
    if not 0 <= result <= 1:
        raise ValueError("Endpoint outside [0,1]")
    return result

def avg(values):
    return sum(values, Fraction(0)) / len(values)

def nullable_avg(values):
    return None if any(value is None for value in values) else avg(values)

def rate_fields(prefix, value, multiplier=1):
    if value is None:
        return {prefix + "_n": "NULL", prefix + "_d": "NULL", prefix + "_value": "NULL"}
    value *= multiplier
    return {prefix + "_n": str(value.numerator), prefix + "_d": str(value.denominator),
            prefix + "_value": format(float(value), ".17g")}

def csv_payload(rows):
    if not rows:
        raise ValueError("Refusing an empty output table")
    fields = list(rows[0])
    if not all(list(row) == fields for row in rows):
        raise ValueError("Inconsistent output schema")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")

def load_inputs(experiment, input_dir):
    started = time.perf_counter()
    cells, by_key = {}, {}
    for row in experiment.read_csv(input_dir, "ridge_sensitivity_cells.csv", (
            "cell_id", "domain", "method", "base_lambda", "seed", "delay", "seed_role",
            "primary_n", "primary_d", "peak_state_bytes", "snapshot_mean_n", "snapshot_mean_d",
            "snapshots", "availability_json")):
        cell_id, domain, method = row["cell_id"], row["domain"], row["method"]
        experiment.require(domain in DOMAINS and method in METHODS, "Unknown domain/family")
        lam, seed, delay = Fraction(row["base_lambda"]), integer(row["seed"]), integer(row["delay"])
        experiment.require(lam in LAMBDAS and seed in SEEDS[domain] and delay in DELAYS,
                           "Unknown candidate/seed/delay")
        role = "selection" if seed in SEEDS[domain][:2] else "evaluation"
        experiment.require(row["seed_role"] == role, "Seed-role mismatch")
        key = domain, method, lam, seed, delay
        experiment.require(cell_id not in cells and key not in by_key, "Duplicate cell identity")
        cell = {"id": cell_id, "domain": domain, "method": method, "lambda": lam,
                "seed": seed, "delay": delay, "role": role, "raw": row,
                "Q": rational(row["primary_n"], row["primary_d"]),
                "peak": integer(row["peak_state_bytes"]),
                "mean_state": rational(row["snapshot_mean_n"], row["snapshot_mean_d"]),
                "classes": {}}
        experiment.require(0 <= cell["Q"] <= 1 and 0 <= cell["mean_state"] <= cell["peak"],
                           "Invalid Q or state summary")
        json.loads(row["availability_json"])
        cells[cell_id], by_key[key] = cell, cell
    expected = {(d, m, a, s, t) for d in DOMAINS for m in METHODS for a in LAMBDAS
                for s in SEEDS[d] for t in DELAYS}
    experiment.require(len(cells) == 288 and set(by_key) == expected, "Incomplete 288-cell grid")

    row_count = 0
    for row in experiment.read_csv(input_dir, "ridge_sensitivity_primary_positions.csv", (
            "cell_id", "class_label", "age", "successes", "wrong", "rejected", "positions")):
        row_count += 1
        experiment.require(row["cell_id"] in cells, "Primary row has no cell mapping")
        cell = cells[row["cell_id"]]
        label, age = integer(row["class_label"]), integer(row["age"])
        success, wrong, rejected, positions = (integer(row[field]) for field in
                                               ("successes", "wrong", "rejected", "positions"))
        experiment.require(0 <= age < 12 and positions == 8, "Invalid age or fixed positions")
        experiment.require(min(success, wrong, rejected) >= 0 and success + wrong + rejected == 8,
                           "Primary outcome counts do not partition eight positions")
        experiment.require(age >= cell["delay"] or success == 0, "Structural pre-delay success")
        record = cell["classes"].setdefault(label, {"mask": 0, "successes": 0, "positions": 0})
        experiment.require(not record["mask"] & (1 << age), "Duplicate class-age cell")
        record["mask"] |= 1 << age
        record["successes"] += success
        record["positions"] += positions
    experiment.require(row_count == 117504, "Primary-position row count changed")
    for cell in cells.values():
        experiment.check_time()
        count = CLASS_COUNTS[cell["domain"]]
        experiment.require(len(cell["classes"]) == count, "Arriving-class count mismatch")
        for record in cell["classes"].values():
            experiment.require(record["mask"] == (1 << 12) - 1 and record["positions"] == 96,
                               "Incomplete class-age support")
            record["q"] = Fraction(record["successes"], 8 * (12 - cell["delay"]))
            experiment.require(0 <= record["q"] <= 1, "Reachable-opportunity rate outside [0,1]")
        reconstructed_Q = Fraction(sum(r["successes"] for r in cell["classes"].values()), count * 96)
        experiment.require(reconstructed_Q == cell["Q"], "Positions disagree with primary_n/d")
    # Class identity and the full 12-age/96-position support must agree across
    # both families and all six candidates within a seed/delay cohort.
    for domain in DOMAINS:
        for seed in SEEDS[domain]:
            for delay in DELAYS:
                reference = by_key[domain, METHODS[0], LAMBDAS[0], seed, delay]["classes"]
                for method in METHODS:
                    for lam in LAMBDAS:
                        current = by_key[domain, method, lam, seed, delay]["classes"]
                        experiment.require(set(current) == set(reference), "Candidate class identity mismatch")
                        experiment.require(all((r["mask"], r["positions"]) ==
                                               (reference[c]["mask"], reference[c]["positions"])
                                               for c, r in current.items()), "Candidate support mismatch")

    endpoints = {cell_id: {} for cell_id in cells}
    for row in experiment.read_csv(input_dir, "ridge_sensitivity_endpoints.csv", (
            "cell_id", "endpoint", "n", "d", "percent", "missing_type", "own_Em_available",
            "own_Em_json", "historical_secondary_eligible_json")):
        cell_id, name = row["cell_id"], row["endpoint"]
        experiment.require(cell_id in cells and name not in endpoints[cell_id], "Duplicate/unknown endpoint")
        value = optional_rate(row)
        experiment.require(row["own_Em_available"] in ("True", "False"), "Invalid own-Em availability")
        if row["own_Em_available"] == "True":
            json.loads(row["own_Em_json"])
        endpoints[cell_id][name] = {"raw": row, "value": value}
    names = set(next(iter(endpoints.values())))
    experiment.require(len(names) == 15 and "primary" in names, "Expected fifteen endpoints including primary")
    for cell_id, entries in endpoints.items():
        experiment.require(set(entries) == names, "Inconsistent endpoint inventory")
        experiment.require(entries["primary"]["value"] == cells[cell_id]["Q"], "Endpoint primary mismatch")
    experiment.stage_seconds["input_validation"] = time.perf_counter() - started
    return cells, by_key, endpoints, sorted(names)

def analyze(a, exp, by_key, endpoints, endpoint_names):
    started = time.perf_counter()
    raw_oracle, normalized_oracle = {}, {}
    choices, candidates = {}, []
    for domain in a.DOMAINS:
        for method in a.METHODS:
            for seed in a.SEEDS[domain]:
                for delay in a.DELAYS:
                    cells = [by_key[domain, method, lam, seed, delay] for lam in a.LAMBDAS]
                    raw_oracle[domain, method, seed, delay] = {
                        c: max(Fraction(cell["classes"][c]["successes"], 96) for cell in cells)
                        for c in cells[0]["classes"]}
                    normalized_oracle[domain, method, seed, delay] = {
                        c: max(cell["classes"][c]["q"] for cell in cells) for c in cells[0]["classes"]}
            scores = {}
            for lam in a.LAMBDAS:
                exp.check_time()
                selection = [by_key[domain, method, lam, seed, delay]
                             for seed in a.SEEDS[domain][:2] for delay in a.DELAYS]
                raw_Q = a.avg([a.avg([by_key[domain, method, lam, seed, delay]["Q"] for delay in a.DELAYS])
                               for seed in a.SEEDS[domain][:2]])
                normalized_mean = a.avg([a.avg([
                    a.avg([r["q"] for r in by_key[domain, method, lam, seed, delay]["classes"].values()])
                    for delay in a.DELAYS]) for seed in a.SEEDS[domain][:2]])
                raw_worst = max(raw_oracle[domain, method, cell["seed"], cell["delay"]][label]
                                - Fraction(r["successes"], 96)
                                for cell in selection for label, r in cell["classes"].items())
                norm_worst = max(normalized_oracle[domain, method, cell["seed"], cell["delay"]][label] - r["q"]
                                 for cell in selection for label, r in cell["classes"].items())
                scores[lam] = {"raw_Q": raw_Q, "normalized_mean_q": normalized_mean,
                               "raw_max_regret": raw_worst, "normalized_max_regret": norm_worst}
            for rule in RULES:
                if rule == "raw_mean_Q":
                    key = lambda lam: (-scores[lam]["raw_Q"], -scores[lam]["raw_Q"], lam)
                elif rule == "normalized_mean_q":
                    key = lambda lam: (-scores[lam]["normalized_mean_q"], -scores[lam]["raw_Q"], lam)
                elif rule == "raw_minimax_regret":
                    key = lambda lam: (scores[lam]["raw_max_regret"], -scores[lam]["raw_Q"], lam)
                else:
                    key = lambda lam: (scores[lam]["normalized_max_regret"], -scores[lam]["raw_Q"], lam)
                choices[domain, method, rule] = min(a.LAMBDAS, key=key)
            for lam in a.LAMBDAS:
                candidates.append({"domain": domain, "method": method, "base_lambda": str(lam),
                    **{k: v for name, value in scores[lam].items() for k, v in a.rate_fields(name, value).items()},
                    **{rule + "_selected": choices[domain, method, rule] == lam for rule in RULES}})

    cell_rows, seed_rows, domain_rows, endpoint_rows, endpoint_aggregates = [], [], [], [], []
    class_rows, tail_rows, outcomes = [], [], {}
    for domain in a.DOMAINS:
        for method in a.METHODS:
            baseline_lambda = choices[domain, method, "raw_mean_Q"]
            for rule in RULES:
                lam = choices[domain, method, rule]
                per_seed, all_raw, all_norm, peaks = [], [], [], []
                for seed in a.SEEDS[domain][2:]:
                    per_delay = []
                    for delay in a.DELAYS:
                        exp.check_time()
                        cell = by_key[domain, method, lam, seed, delay]
                        raw_regrets = [raw_oracle[domain, method, seed, delay][c] - Fraction(r["successes"], 96)
                                       for c, r in cell["classes"].items()]
                        norm_regrets = [normalized_oracle[domain, method, seed, delay][c] - r["q"]
                                        for c, r in cell["classes"].items()]
                        metrics = {"Q": cell["Q"],
                                   "normalized_mean_q": a.avg([r["q"] for r in cell["classes"].values()]),
                                   "raw_cohort_worst_regret": max(raw_regrets),
                                   "normalized_cohort_worst_regret": max(norm_regrets),
                                   "raw_mean_class_regret": a.avg(raw_regrets),
                                   "normalized_mean_class_regret": a.avg(norm_regrets),
                                   "mean_state_bytes": cell["mean_state"]}
                        exp.require(a.avg([Fraction(r["successes"], 96) for r in cell["classes"].values()])
                                    == cell["Q"], "Class raw mean disagrees with Q")
                        per_delay.append(metrics)
                        all_raw.extend(raw_regrets)
                        all_norm.extend(norm_regrets)
                        peaks.append(cell["peak"])
                        cell_rows.append({"domain": domain, "method": method, "rule": rule,
                            "lambda": str(lam), "seed": seed, "delay": delay,
                            **{k: v for name, value in metrics.items() for k, v in a.rate_fields(name, value).items()},
                            "peak_state_bytes": cell["peak"], "availability_json": cell["raw"]["availability_json"]})
                        for endpoint in endpoint_names:
                            raw = endpoints[cell["id"]][endpoint]["raw"]
                            endpoint_rows.append({"domain": domain, "method": method, "rule": rule,
                                "lambda": str(lam), "seed": seed, "delay": delay,
                                "endpoint": endpoint, "n": raw["n"], "d": raw["d"], "percent": raw["percent"],
                                "missing_type": raw["missing_type"], "own_Em_available": raw["own_Em_available"],
                                "own_Em_json": raw["own_Em_json"],
                                "historical_secondary_eligible_json": raw["historical_secondary_eligible_json"]})
                        if rule != "raw_mean_Q":
                            baseline = by_key[domain, method, baseline_lambda, seed, delay]
                            differences = []
                            for label in sorted(cell["classes"]):
                                old = baseline["classes"][label]["successes"]
                                new = cell["classes"][label]["successes"]
                                differences.append(new - old)
                                class_rows.append({"domain": domain, "method": method, "rule": rule,
                                    "seed": seed, "delay": delay, "class_label": label,
                                    "baseline_lambda": str(baseline_lambda), "lambda": str(lam),
                                    "fixed_positions": 96, "reachable_positions": 8 * (12 - delay),
                                    "baseline_successes": old, "successes": new, "success_change": new - old,
                                    **a.rate_fields("raw_q_change", Fraction(new - old, 96)),
                                    **a.rate_fields("normalized_q_change", Fraction(new - old, 8 * (12 - delay))),
                                    "direction": "gain" if new > old else "harm" if new < old else "zero"})
                            tail_rows.append({"domain": domain, "method": method, "rule": rule,
                                "seed": seed, "delay": delay, "class_records": len(differences),
                                "gains": sum(x > 0 for x in differences), "harms": sum(x < 0 for x in differences),
                                "zeros": sum(x == 0 for x in differences),
                                "largest_harm_successes_or_zero": min([0] + differences),
                                "largest_gain_successes_or_zero": max([0] + differences)})
                    seed_metrics = {name: a.avg([entry[name] for entry in per_delay]) for name in per_delay[0]}
                    per_seed.append(seed_metrics)
                    seed_rows.append({"domain": domain, "method": method, "rule": rule, "lambda": str(lam),
                        "seed": seed,
                        **{k: v for name, value in seed_metrics.items() for k, v in a.rate_fields(name, value).items()},
                        "weighting": "equal delays within protocol seed"})
                aggregate = {name: a.avg([entry[name] for entry in per_seed]) for name in per_seed[0]}
                aggregate.update({"raw_global_worst_regret": max(all_raw),
                                  "normalized_global_worst_regret": max(all_norm),
                                  "peak_state_min_bytes": Fraction(min(peaks)),
                                  "peak_state_max_bytes": Fraction(max(peaks))})
                outcomes[domain, method, rule] = aggregate
                domain_rows.append({"domain": domain, "method": method, "rule": rule, "lambda": str(lam),
                    **{k: v for name, value in aggregate.items() for k, v in a.rate_fields(name, value).items()},
                    "weighting": "mean delay then mean seed; global maxima across all classes/seeds/delays are separate"})
                for endpoint in endpoint_names:
                    value = a.nullable_avg([a.nullable_avg([
                        endpoints[by_key[domain, method, lam, seed, delay]["id"]][endpoint]["value"]
                        for delay in a.DELAYS]) for seed in a.SEEDS[domain][2:]])
                    endpoint_aggregates.append({"domain": domain, "method": method, "rule": rule,
                        "lambda": str(lam), "endpoint": endpoint, **a.rate_fields("rate", value),
                        **a.rate_fields("percent", value, 100),
                        "population_scope": "published own-population means; required NULL propagates; no support imputation"})

    rule_contrasts, attribution = [], []
    effects = (
        ("normalization_at_mean", "normalized_mean_q", "raw_mean_Q"),
        ("worst_operator_at_raw", "raw_minimax_regret", "raw_mean_Q"),
        ("normalization_at_minimax", "normalized_minimax_regret", "raw_minimax_regret"),
        ("worst_operator_at_normalized", "normalized_minimax_regret", "normalized_mean_q"),
    )
    for domain in a.DOMAINS:
        for method in a.METHODS:
            baseline = outcomes[domain, method, "raw_mean_Q"]
            for rule in RULES[1:]:
                result = outcomes[domain, method, rule]
                delta = {name: result[name] - baseline[name] for name in baseline}
                rule_contrasts.append({"domain": domain, "method": method, "rule": rule,
                    "baseline_lambda": str(choices[domain, method, "raw_mean_Q"]),
                    "lambda": str(choices[domain, method, rule]),
                    **{k: v for name, value in delta.items() for k, v in a.rate_fields(name + "_change", value).items()},
                    **a.rate_fields("Q_change_pp", delta["Q"], 100)})
            for name, left, right in effects:
                delta = {key: outcomes[domain, method, left][key] - outcomes[domain, method, right][key]
                         for key in baseline}
                attribution.append({"domain": domain, "method": method, "effect": name,
                    "left_rule": left, "right_rule": right,
                    **{k: v for key, value in delta.items() for k, v in a.rate_fields(key + "_change", value).items()},
                    "interpretation": "deterministic selected-policy contrast on fixed exposed assets, not a causal population effect"})
            delta = {key: outcomes[domain, method, "normalized_minimax_regret"][key]
                          - outcomes[domain, method, "raw_minimax_regret"][key]
                          - outcomes[domain, method, "normalized_mean_q"][key]
                          + outcomes[domain, method, "raw_mean_Q"][key] for key in baseline}
            attribution.append({"domain": domain, "method": method, "effect": "operator_normalization_interaction",
                "left_rule": "normalized_minimax - raw_minimax", "right_rule": "normalized_mean - raw_mean",
                **{k: v for key, value in delta.items() for k, v in a.rate_fields(key + "_change", value).items()},
                "interpretation": "finite difference of discrete selection outcomes; no mechanism or generalization identification"})
    exp.stage_seconds["four_rule_fraction_analysis"] = time.perf_counter() - started
    return {
        "selection_candidates.csv": candidates, "evaluation_cells.csv": cell_rows,
        "evaluation_seed_results.csv": seed_rows, "evaluation_domain_results.csv": domain_rows,
        "evaluation_rule_contrasts.csv": rule_contrasts, "attribution_contrasts.csv": attribution,
        "evaluation_class_effects.csv": class_rows, "evaluation_class_tails.csv": tail_rows,
        "evaluation_endpoints_own_population.csv": endpoint_rows,
        "evaluation_endpoint_aggregates.csv": endpoint_aggregates,
    }, choices


def run(input_dir, output_dir, max_seconds=120):
    context = CsvRun(input_dir, max_seconds)
    try:
        context.require(not Path(output_dir).exists(), "Fresh output directory required before policy fitting")
        _, cells, endpoints, names = load_inputs(context, Path(input_dir))
        tables, choices = analyze(sys.modules[__name__], context, cells, endpoints, names)
        policy_count = len(choices)
        tables["costs.csv"] = [context.costs(policy_count)]
        tables = {"opportunity_selection_" + name: rows for name, rows in tables.items()}
        written = write_tables(output_dir, tables)
        return dict(tables=len(tables), output_payload_bytes=written,
                    policy_selections=policy_count, ridge_or_encoder_model_fits=0)
    finally:
        context.close()
