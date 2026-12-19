"""Full and input-only eligible reductions of one set of computed predictions."""
from fractions import Fraction
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from .development_analysis import SECONDARY, factorial_values
from .numerics import require


def fraction_record(value):
    return dict(value=None if value is None else float(value),
                n=None if value is None else str(value.numerator),
                d=None if value is None else str(value.denominator),
                status="NULL_REQUIRED" if value is None else "OBSERVED")


def strict_mean(values):
    values = list(values)
    return None if not values or any(v is None for v in values) else sum(values)/len(values)


def metric_block(truth, closed, opened, novelty, known, plan, e, original_truth):
    unknown = ~np.isin(truth, known); target = np.where(unknown, -1, truth)
    original_target = np.where(~np.isin(original_truth, known), -1, original_truth)
    arrived = [int(c) for c in plan.arriving if e >= plan.arrivals[int(c)]]
    sets = {"old_class_f1": list(map(int, plan.old)), "arriving_class_f1": arrived,
            "open_world_f1": list(map(int, np.unique(original_target)))}
    values, missing = {}, {}
    for metric, labels in sets.items():
        y = target if metric == "open_world_f1" else truth
        missing[metric] = [c for c in labels if not np.any(y == c)]
        values[metric] = None if not labels or missing[metric] else float(
            f1_score(y, opened, labels=labels, average="macro", zero_division=0))
    old = np.isin(truth, plan.old)
    new = np.isin(truth, plan.arriving) & np.isin(truth, known)
    permanent = np.isin(truth, plan.permanent)
    old_correct, old_n = int(np.sum(closed[old] == truth[old])), int(old.sum())
    values.update(old_accuracy=old_correct/old_n if old_n else None,
        new_accuracy=float(np.mean(closed[new] == truth[new])) if new.any() else None,
        permanent_unknown_false_accept_rate=float(np.mean(opened[permanent] != -1)) if permanent.any() else None,
        unknown_auroc=float(roc_auc_score(unknown, novelty)) if unknown.any() and (~unknown).any() else None)
    old_complete = all(np.any(truth == c) for c in plan.old)
    return dict(metrics=values, missing_target_labels=missing, n=len(truth),
        old_n=old_n, old_correct=old_correct, old_activity_support_complete=bool(old_complete))


def prediction_populations(truth, closed, opened, novelty, ids, subjects, eligible,
                           known, plan, e, config):
    """Does not predict, fit, reproject, read a file, or alter shared state."""
    require(all(len(a) == len(truth) for a in (closed, opened, novelty, ids, subjects, eligible))
            and eligible.dtype == np.bool_, "Aligned full vectors and True=eligible mask")
    output = {}
    for population in ("full", "eligible"):
        keep = np.ones(len(truth), bool) if population == "full" else eligible
        block = metric_block(truth[keep], closed[keep], opened[keep], novelty[keep],
                             known, plan, e, truth)
        people = {}
        for subject in config["validation_subjects"]:
            original = subjects == subject; selected = keep & original
            person = metric_block(truth[selected], closed[selected], opened[selected],
                                  novelty[selected], known, plan, e, truth[original])
            cells, primary_ids = [], []
            for c in plan.arriving:
                age = e-plan.arrivals[int(c)]
                if 0 <= age < config["primary_ages"]:
                    use = selected & (truth == c)
                    n = int(use.sum()); admitted = int(c) in known
                    correct = int(np.sum(opened[use] == c)) if admitted else 0
                    unadmitted = n if not admitted else 0
                    rejected = int(np.sum(opened[use] == -1)) if admitted else 0
                    wrong = int(np.sum((opened[use] != c) & (opened[use] != -1))) if admitted else 0
                    require(unadmitted+rejected+wrong+correct == n, "Four shared-opportunity partitions conserve the same n")
                    H = wrong+correct
                    cells.append(dict(class_label=int(c), age=int(age), n=n, successes=correct,
                        unadmitted=unadmitted, admitted_rejected=rejected, accepted_wrong=wrong, accepted_correct=correct,
                        H_n=H, H_over_N=fraction_record(Fraction(H, n) if n else None),
                        Accuracy_H=fraction_record(Fraction(correct, H) if H else None),
                        Q_cell=fraction_record(Fraction(correct, n) if n else None),
                        status="OBSERVED" if n else "NULL_REQUIRED",
                        H_status="OBSERVED" if H else "NULL_CONDITIONAL" if n else "NULL_REQUIRED"))
                    primary_ids += ids[use].tolist()
            person.update(primary_cells=cells, primary_ids=primary_ids,
                          old_ids=ids[selected & np.isin(truth, plan.old)].tolist())
            people[str(subject)] = person
        block["persons"] = people
        output[population] = block
    return output


def _time_average(full, current, metric):
    eligible = [e for e, row in enumerate(full) if row["metrics"][metric] is not None]
    missing = [e for e in eligible if current[e]["metrics"][metric] is None]
    value = None if not eligible or missing else sum(current[e]["metrics"][metric] for e in eligible)/len(eligible)
    return value, dict(original_eligible_episodes=eligible, additional_missing_episodes=missing,
                       status="NULL_REQUIRED" if value is None else "OBSERVED")


def aggregate(rows, model, plan, config, identity):
    wanted = {(int(c), age) for c in plan.arriving for age in range(config["primary_ages"])}
    people, summaries = [], []
    for population in ("full", "eligible"):
        person_summaries = []
        full_global = [r["models"][model]["full"] for r in rows]
        current_global = [r["models"][model][population] for r in rows]
        global_values = {}
        for metric in SECONDARY:
            value, support = _time_average(full_global, current_global, metric)
            global_values[metric] = value
            global_values[metric+"_support"] = support
        for subject in config["validation_subjects"]:
            full = [r["models"][model]["full"]["persons"][str(subject)] for r in rows]
            current = [r["models"][model][population]["persons"][str(subject)] for r in rows]
            cells = [c for r in current for c in r["primary_cells"]]
            require(len(cells) == len(wanted) and {(c["class_label"], c["age"]) for c in cells} == wanted,
                    "Every person/activity/age cell required, including zero-support cells")
            missing = [dict(class_label=c["class_label"], age=c["age"]) for c in cells if c["n"] == 0]
            q = None if missing else sum((Fraction(c["successes"], c["n"]) for c in cells), Fraction())/len(cells)
            old_correct, old_n = sum(r["old_correct"] for r in current), sum(r["old_n"] for r in current)
            old = Fraction(old_correct, old_n) if old_n else None
            person = dict(identity, model=model, population=population, subject=subject, unit="person",
                primary=fraction_record(q), missing_primary_class_ages=missing,
                primary_successes=sum(c["successes"] for c in cells),
                primary_prediction_opportunities=sum(c["n"] for c in cells),
                primary_unique_segments=len({i for r in current for i in r["primary_ids"]}),
                old_accuracy=fraction_record(old), old_correct=old_correct, old_n=old_n,
                old_unique_segments=len({i for r in current for i in r["old_ids"]}),
                old_activity_support_complete=all(r["old_activity_support_complete"] for r in current))
            for metric in SECONDARY:
                value, support = _time_average(full, current, metric)
                person[metric+"_time_mean"] = value; person[metric+"_support"] = support
            if old is not None:
                require(abs(float(old)-person["old_accuracy_time_mean"]) <= 1e-12,
                        "Fixed old-person panel preserves the original pooled accuracy definition")
            person_summaries.append(person); people.append(person)
        q_values = [None if p["primary"]["n"] is None else Fraction(int(p["primary"]["n"]), int(p["primary"]["d"])) for p in person_summaries]
        q = None if any(v is None for v in q_values) else sum(q_values, Fraction())/len(q_values)
        if population == "full" and q is not None:
            successes = sum(p["primary_successes"] for p in person_summaries)
            positions = sum(p["primary_prediction_opportunities"] for p in person_summaries)
            require(q == Fraction(successes, positions), "Equal full person/activity panels match the original primary formula")
        old_correct, old_n = sum(p["old_correct"] for p in person_summaries), sum(p["old_n"] for p in person_summaries)
        old = Fraction(old_correct, old_n) if old_n else None
        summary = dict(global_values)
        summary.update(identity, model=model, population=population, unit="two_persons",
            primary=fraction_record(q), old_accuracy=fraction_record(old),
            old_accuracy_equal_person_descriptive=strict_mean([p["old_accuracy"]["value"] for p in person_summaries]),
            old_activity_support_complete=all(p["old_activity_support_complete"] for p in person_summaries),
            person_primary_statuses=[dict(subject=p["subject"], status=p["primary"]["status"]) for p in person_summaries],
            primary_successes=sum(p["primary_successes"] for p in person_summaries),
            primary_prediction_opportunities=sum(p["primary_prediction_opportunities"] for p in person_summaries),
            old_correct=old_correct, old_n=old_n)
        # Keep original pooled old accuracy numeric value, not a new activity macro.
        summary["old_accuracy_time_mean"] = global_values["old_accuracy"]
        summary["old_accuracy"] = fraction_record(old)
        for metric in SECONDARY:
            stream_blocks = [dict(metrics=r["models"][model]["stream"]) for r in rows]
            value, support = _time_average(stream_blocks, stream_blocks, metric)
            summary["stream/"+metric] = value; summary["stream/"+metric+"_support"] = support
        summaries.append(summary)
    return summaries, people


def _q(record):
    return None if record["n"] is None else Fraction(int(record["n"]), int(record["d"]))


def comparison_rows(summaries, persons, policy, config):
    references = (policy["principal_reference"], "mean", "dynamic_classes", "dynamic_trace")
    banks = [summaries, persons]; output = []
    for rows in banks:
        index = {(r["seed"], r["delay"], r["population"], r.get("subject"), r["model"]): r for r in rows}
        for seed in config["seeds"]:
            for delay in config["delays"]:
                for population in ("eligible", "full"):
                    units = [None] if rows is summaries else config["validation_subjects"]
                    for subject in units:
                        candidate = index[seed, delay, population, subject, policy["principal_candidate"]]
                        for reference in references:
                            ref = index[seed, delay, population, subject, reference]
                            qa, qb, oa, ob = [_q(v) for v in (candidate["primary"], ref["primary"], candidate["old_accuracy"], ref["old_accuracy"])]
                            q = None if qa is None or qb is None else qa-qb
                            old = None if oa is None or ob is None else oa-ob
                            guard = candidate["old_activity_support_complete"] and ref["old_activity_support_complete"]
                            marker = None if q is None or old is None or not guard else (
                                q > Fraction(str(config["practical_primary_improvement_strictly_greater_than"]))
                                and old >= -Fraction(str(config["practical_maximum_old_accuracy_loss"])))
                            output.append(dict(seed=seed, delay=delay, subject=subject, population=population,
                                candidate=policy["principal_candidate"], reference=reference,
                                primary_difference=fraction_record(q), old_accuracy_difference=fraction_record(old),
                                activity_support_complete=guard, practical_marker=marker,
                                practical_status="UNDEFINED_REQUIRED_SUPPORT" if marker is None else "MET" if marker else "NOT_MET",
                                interpretation="Frozen paired tradeoff; no heldout selection or winner declaration"))
    return output


def condition_means(comparisons, policy, config):
    """Six fixed protocol conditions per person, never six new subjects."""
    expected = {(seed, delay) for seed in config["seeds"] for delay in config["delays"]}
    output = []
    for population in ("eligible", "full"):
        for subject in [None]+config["validation_subjects"]:
            for reference in (policy["principal_reference"], "mean", "dynamic_classes", "dynamic_trace"):
                rows = [r for r in comparisons if r["population"] == population and r["subject"] == subject
                        and r["reference"] == reference]
                require(len(rows) == len(expected) and {(r["seed"], r["delay"]) for r in rows} == expected,
                        "Every fixed seed/delay condition must remain in the person summary")
                q, old = strict_mean(_q(r["primary_difference"]) for r in rows), strict_mean(_q(r["old_accuracy_difference"]) for r in rows)
                guard = all(r["activity_support_complete"] for r in rows)
                marker = None if q is None or old is None or not guard else (
                    q > Fraction(str(config["practical_primary_improvement_strictly_greater_than"]))
                    and old >= -Fraction(str(config["practical_maximum_old_accuracy_loss"])))
                output.append(dict(population=population, subject=subject, candidate=policy["principal_candidate"],
                    reference=reference, mean_primary_difference=fraction_record(q),
                    mean_old_accuracy_difference=fraction_record(old), activity_support_complete=guard,
                    practical_marker=marker,
                    practical_status="UNDEFINED_REQUIRED_SUPPORT" if marker is None else "MET" if marker else "NOT_MET",
                    protocol_conditions=len(expected), persons=2 if subject is None else 1,
                    protocol_conditions_are_not_independent_persons=True,
                    missing_conditions=[dict(seed=r["seed"], delay=r["delay"]) for r in rows
                        if r["primary_difference"]["status"] == "NULL_REQUIRED" or not r["activity_support_complete"]]))
    return output


def factorial_rows(summaries, persons, policy, config):
    output = []
    for rows in (summaries, persons):
        index = {(r["seed"], r["delay"], r["population"], r.get("subject"), r["model"]): r for r in rows}
        for seed in config["seeds"]:
            for delay in config["delays"]:
                for population in ("eligible", "full"):
                    units = [None] if rows is summaries else config["validation_subjects"]
                    for subject in units:
                        for base in policy["bases"]:
                            four = [index[seed, delay, population, subject, f"{arm}@{base:g}"]
                                    for arm in ("exact", "exact_plus_beta", "fd", "fd_plus_beta")]
                            endpoints = ["primary"]+list(SECONDARY)
                            if rows is summaries: endpoints += ["stream/"+m for m in SECONDARY]
                            for endpoint in endpoints:
                                if endpoint in ("primary", "old_accuracy"):
                                    values = [_q(r[endpoint]) for r in four]
                                    result = {key: fraction_record(value) for key, value in factorial_values(*values).items()}
                                else:
                                    key = endpoint if rows is summaries else endpoint+"_time_mean"
                                    values = [r[key] for r in four]
                                    result = factorial_values(*values)
                                output.append(dict(seed=seed, delay=delay, population=population, subject=subject,
                                    base=base, endpoint=endpoint, status="NULL_REQUIRED" if any(
                                        value is None for value in values) else "OBSERVED", **result,
                                    interpretation="Both conditional paths, never unique attribution"))
    return output
