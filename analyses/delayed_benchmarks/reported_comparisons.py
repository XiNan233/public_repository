"""Derive the paper's contrasts from exported scores, without model or feature I/O.

Run with --output TABLE_DIR. Only CSV files inside TABLE_DIR are written.
All rates in the inputs and differences in the outputs use percent and
percentage points, respectively. A row for a view is not a different cohort.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def load_panels():
    sensor, deep = [json.loads((HERE / f).read_text(encoding="utf-8")) for f in
                    ("sensor_stats_and_realism.json", "deep_clean_benchmarks.json")]
    panels = {"HAPT_" + k: v for k, v in sensor["hapt"]["views"].items()}
    panels["WISDM"] = sensor["wisdm"]
    panels.update({k: v for k, v in deep.items() if not k.startswith("multirank")})
    panels.update({"text_" + k: v for k, v in deep["multirank_ablation_20ng"].items()})
    return panels


def holm_all(family):
    """Holm step-down over every planned method versus one reference."""
    tests = {**family["holm_vs_ref"], **family["selector_holm_vs_ref"]}
    result, previous = {}, 0.
    for i, name in enumerate(sorted(tests, key=lambda k: tests[k]["wilcoxon_p"])):
        raw = tests[name]["wilcoxon_p"]
        previous = min(1., max(previous, (len(tests) - i) * raw))
        result[name] = previous
    return result


def paired(panel, method, ref, metric):
    key = ("per_user_" if "users" in panel else "per_seed_") + metric
    units = panel["users"] if "users" in panel else panel["held_seeds"]
    x, y = (np.asarray(panel[key][k], dtype=float) for k in (method, ref))
    if x.shape != y.shape or x.shape != (len(units),) or len(set(units)) != len(units):
        raise ValueError("Unpaired rows")
    if not np.isfinite(x - y).all() or len(units) < 2:
        raise ValueError("Incomplete contrasts")
    return x - y


def peak_pairs(cifar):
    result = {}
    for row in cifar["storage_reversals"]:
        if row["prec"] != "fp64":
            continue
        key = (row["seed"], row["delay"])
        if key in result:
            raise ValueError("Duplicate storage pair")
        result[key] = tuple(row["pk_rfd_" + w] - row["pk_rep_" + w] for w in ("q", "f"))
    expected = {(u, d) for u in cifar["held_seeds"] for d in cifar["delays"]}
    if not result or set(result) != expected:
        raise ValueError("Incomplete storage pairs")
    return result


def storage_comparisons(cifar):
    """Window peaks and the first instantaneous replay excess at constant delay.

    The crossing is recorded during the stream. It cannot be interpolated
    from the two pairs of maxima. An empty crossing denotes no observed event.
    """
    pairs = peak_pairs(cifar)
    cross = {(row["seed"], row["delay"]): row["cross_ep"]
             for row in cifar["storage_reversals"] if row["prec"] == "fp64"}
    records = []
    for (seed, delay), (scoring, full) in pairs.items():
        episode = cross[seed, delay]
        if episode is not None and (type(episode) is not int or episode < delay or episode > 39):
            raise ValueError("Invalid crossover episode")
        records.append(dict(seed=seed, delay=delay, delta_0_19_bytes=scoring,
                            delta_0_39_bytes=full, cross_ep=episode,
                            request_ep=None if episode is None else episode - delay))
    return records


def terminal_summary(cifar):
    """Summarize terminal decisions separately from arriving-class outcomes."""
    records = cifar["ep39_flip_diags"]
    pairs = {(row["seed"], row["delay"]) for row in records}
    if pairs != set(peak_pairs(cifar)) or len(records) != len(pairs):
        raise ValueError("Unpaired terminal diagnostics")
    if any(not 0 <= r["n_flips"] <= r["n_queries"] for r in records):
        raise ValueError("Invalid disagreement counts")

    def median(key):
        return float(np.median([r[key] for r in records]))

    weights = [r["rel_weight_frob_pct"] for r in records]
    return dict(episode=39, pairs=len(records),
                queries=sum(r["n_queries"] for r in records),
                disagreements=sum(r["n_flips"] for r in records),
                min_weight_pct=min(weights), max_weight_pct=max(weights),
                median_scale_explained_pct=median("scale_explained_pct"),
                median_of_median_margins=median("median_margin_all"),
                median_of_median_disagreement_margins=median("median_margin_flips"))


def selected_setting(panel, method):
    """Return component and numeric base, even for composite selection rules."""
    records = panel["prospective_locked"] if "users" in panel else panel["methods"]
    row = records[method]
    value = str(row["locked_lam"])
    if "@" in value:
        component, value = value.split("@")
    else:
        component = row.get("locked_family", method)
    base = "" if method in ("ncm", "cos_ncm") else float(value)
    return dict(component=component, penalty=base)


def interaction(values):
    e, g, f, r = values
    return dict(exact=e, exact_shift=g, fd=f, rfd=r, shift_on_exact=g-e,
                compression_plain=f-e, compression_matched=r-g,
                total=r-e, interaction=(r-g)-(f-e))



def delay_opportunities():
    """Exact admission probabilities before gating, with uniform independent draws."""
    result = []
    waves = (2, 5, 8)
    for rule in ("fixed", "geometric"):
        first, any_request = [], []
        for wave in waves:
            n = [40 + 20 * sum(v <= wave + age for v in waves) for age in range(12)]
            for age in range(12):
                unseen = no_receipt = 1.
                p = 0.
                for u in range(age + 1):
                    elapsed = age - u
                    prob = (float(elapsed >= 8) if rule == "fixed" else 1. - (7. / 8.) ** elapsed)
                    miss = (1. - 1. / n[u]) ** 24
                    p += unseen * (1. - miss) * prob
                    unseen *= miss
                    no_receipt *= (1. - prob / n[u]) ** 24
                first.append(p)
                any_request.append(1. - no_receipt)
        result.append(dict(rule=rule, first_request_pct=100 * np.mean(first),
                           all_requests_pct=100 * np.mean(any_request)))
    return result


def development_geometry():
    """Average six paired schedule/delay cells from published HAPT development counts."""
    with (HERE.parent / "shift_geometry/exp2_conditions.csv").open(encoding="utf-8-sig", newline="") as fp:
        cells = {}
        for row in csv.DictReader(fp):
            key = (row["modality"], int(row["width"]), int(row["rank"]), float(row["base"]))
            block = cells.setdefault(key, {}).setdefault((int(row["seed"]), int(row["delay"])), {})
            if row["arm"] in block:
                raise ValueError("Duplicate development cell")
            block[row["arm"]] = 100. * int(row["q_hit"]) / int(row["q_n"])
    table = []
    for (view, p, r, base), group in sorted(cells.items()):
        if set(group) != {(u, d) for u in (81241, 81247, 81257) for d in (4, 8)}:
            raise ValueError("Incomplete schedule pairs")
        arms = ['exact', 'exact_plus_beta', 'fd', 'rfd']
        means = [np.mean([scores[m] for scores in group.values()]) for m in arms]
        table.append(dict(view=view, p=p, r=r, base=base, **interaction(means)))
    return table


def build(out):
    panels = load_panels()
    out.mkdir(parents=True, exist_ok=True)

    def export(name, rows):
        with (out / (name + ".csv")).open("w", newline="", encoding="utf-8") as fp:
            w = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            w.writeheader()
            w.writerows(rows)

    tests, diffs, paths, selection = [], [], [], []
    for name, panel in panels.items():
        if name.startswith("HAPT_"):
            for lam, av in panel["fixed_means"].items():
                paths.append(dict(panel=name, base=lam, **interaction(
                    [av[m + "_q"] for m in ("exact", "exact_beta", "fd", "rfd")])))
        elif name != "WISDM":
            delta = interaction([panel["methods"][m]["weak_q_mean"]
                                 for m in ("exact", "exact_beta", "fd", "rfd")])
            if abs(delta["interaction"] - panel["iq_weak_held"]["mean_diff"]) > 1.e-9:
                raise ValueError(name)
            paths.append(dict(panel=name, base=.001, **delta))
        vect = panel.get("per_user_q", panel.get("per_seed_q"))
        for metric in ("q", "old"):
            for ref in ("rfd", "exact"):
                family = panel["friedman_holm_" + metric + ("_vs_exact" if ref == "exact" else "")]
                stored = {**family["holm_vs_ref"], **family["selector_holm_vs_ref"]}
                if set(stored) != set(vect) - {ref}:
                    raise ValueError("Mismatch in named methods")
                for method, adjusted in holm_all(family).items():
                    data = stored[method]
                    if abs(data["holm_p"] - adjusted) > 1.e-12:
                        raise ValueError("Inconsistent correction family")
                    tests.append(dict(panel=name, endpoint=metric, ref=ref, method=method,
                                      size=len(stored), raw=data["wilcoxon_p"], adjusted=adjusted))
        mu = {m: np.array([panel[("per_user_" if "users" in panel else "per_seed_") + k][m]
                           for k in ("q", "old")]).mean(axis=1) for m in vect}
        for m in vect:
            diag = panel["dev_selection_diagnostics"][m]
            dominators = [k for k in mu if np.all(mu[k] >= mu[m]-1e-10)
                          and np.any(mu[k] > mu[m]+1e-10)]
            selection.append(dict(panel=name, method=m, q=mu[m][0], old=mu[m][1],
                                  dominators="|".join(dominators),
                                  **selected_setting(panel, m), **diag))
            for ref in ("rfd", "fd", "exact", "pareto_25"):
                if ref == m:
                    continue
                q, old = (paired(panel, m, ref, k) for k in ("q", "old"))
                for metric, val in (("q", q), ("old", old)):
                    diffs.append(dict(panel=name, method=m, ref=ref, endpoint=metric, n=len(val),
                                      mean=val.mean(), se=val.std(ddof=1)/np.sqrt(len(val)),
                                      wins=int((val > 1.e-10).sum()),
                                      losses=int((val < -1.e-10).sum()),
                                      both=int(((q > 1.e-10) & (old > 1.e-10)).sum())))
    ds = HERE.parent / "sensor_study/results/confirmation_summary/factorial_primary_means.csv"
    with ds.open(encoding="utf-8-sig", newline="") as fp:
        for r in csv.DictReader(fp):
            if r["population"] == "eligible":
                paths.append(dict(panel="DSADS", base=r["base"], **interaction(
                    [float(r[m + "_pp"]) for m in ("exact", "matched", "sketch", "rfd")])))
    export("development_geometry", development_geometry())
    export("admission", delay_opportunities())
    export("four_arm_q", paths)
    export("paired", diffs)
    export("families", tests)
    export("selection", selection)
    export("terminal_margins", [terminal_summary(panels["cifar100_p128_bal"])])
    export("peaks", storage_comparisons(panels["cifar100_p128_bal"]))

    views = [v for k, v in panels.items() if k.startswith("HAPT_")]
    if len(views) != 3 or any(v["users"] != views[0]["users"] for v in views):
        raise ValueError("View membership or ordering differs")
    rng = np.random.default_rng(61213)
    n = len(views[0]["users"])
    idx = rng.integers(0, n, (30000, n))
    within = []
    for method, refs in [("pareto_dev", ("rfd", "exact", "fd", "pareto_25")),
                         ("pareto_25", ("rfd", "exact"))]:
        for ref in refs:
            for k in ("q", "old"):
                delta = np.mean([paired(v, method, ref, k) for v in views], axis=0)
                lo, hi = np.percentile(delta[idx].mean(axis=1), [2.5, 97.5])
                within.append(dict(method=method, ref=ref, endpoint=k, n=n, mean=delta.mean(),
                                   low=lo, high=hi, wins=int((delta > 1.e-10).sum())))
    export("participant_average", within)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
