"""Prediction-level mechanism diagnostics and fixed development reductions."""
from fractions import Fraction
import math

import numpy as np
from .numerics import require
from .engine import ARMS, EDGES, model_key

SECONDARY = ("open_world_f1", "old_class_f1", "arriving_class_f1", "old_accuracy",
             "new_accuracy", "permanent_unknown_false_accept_rate", "unknown_auroc")
ENDPOINTS = ("primary",) + tuple(scope+"/"+name for scope in ("heldout", "stream")
                                 for name in SECONDARY)


def distribution(values):
    values = np.asarray(values, np.float64)
    if not len(values):
        return dict(n=0, minimum=None, mean=None, median=None, q90=None, maximum=None)
    require(np.isfinite(values).all(), "Finite diagnostic distribution")
    return dict(n=len(values), minimum=float(values.min()), mean=float(values.mean()),
                median=float(np.median(values)), q90=float(np.quantile(values, .9)),
                maximum=float(values.max()))


def score_edge(reference, candidate, phi_norm, truth, known, accepted,
               coefficient_bound, tolerance):
    """Finite computed-score diagnostics, not a certified FP64 theorem check."""
    reference, candidate = np.asarray(reference), np.asarray(candidate)
    n, k = reference.shape
    require(candidate.shape == reference.shape and k >= 2
            and np.isfinite(reference).all() and np.isfinite(candidate).all(),
            "Paired finite scores on the identical legal output coordinates")
    rwin, cwin = reference.argmax(1), candidate.argmax(1)
    rank = np.argsort(reference, axis=1, kind="stable")
    top2 = np.sort(reference, axis=1)[:, -2:]
    gap = top2[:, 1] - top2[:, 0]
    delta = np.max(np.abs(candidate-reference), axis=1)
    delta_l2 = np.linalg.norm(candidate-reference, axis=1)
    bound = np.asarray(phi_norm)*coefficient_bound
    roundoff = tolerance*(1+np.maximum(np.max(np.abs(reference), axis=1),
                                       np.max(np.abs(candidate), axis=1)))
    score_cover = gap > 2*delta+roundoff
    operator_cover = gap > 2*bound+roundoff
    disagree = rwin != cwin
    # A covered prediction change is a hard stop, not a reason to loosen tolerance.
    require(not np.any(score_cover & disagree), "Computed-score sufficient condition contradicted")
    require(not np.any(operator_cover & disagree), "Moment-bound sufficient condition contradicted")
    old_winner_margin = np.empty(n)
    top2_margin = np.empty(n)
    for i in range(n):
        k0 = int(rwin[i])
        other = np.arange(k) != k0
        old_winner_margin[i] = candidate[i, k0]-candidate[i, other].max()
        rivals = [j for j in rank[i, ::-1] if j != k0]
        top2_margin[i] = candidate[i, k0]-candidate[i, rivals[0]]
    rpred, cpred = known[rwin], known[cwin]
    rc, cc = rpred == truth, cpred == truth
    admitted = np.isin(truth, known)
    return dict(
        n=n, accepted_n=int(np.sum(accepted)), admitted_n=int(np.sum(admitted)),
        reference_tie_n=int(np.sum(gap == 0)), disagreement_n=int(disagree.sum()),
        accepted_disagreement_n=int(np.sum(disagree & accepted)),
        correct_to_wrong_n=int(np.sum(rc & ~cc)), wrong_to_correct_n=int(np.sum(~rc & cc)),
        accepted_correct_to_wrong_n=int(np.sum(rc & ~cc & accepted)),
        accepted_wrong_to_correct_n=int(np.sum(~rc & cc & accepted)),
        reference_top_two_margin=distribution(gap),
        actual_score_linf_perturbation=distribution(delta),
        actual_score_l2_perturbation=distribution(delta_l2),
        nominal_operator_score_bound=distribution(bound),
        numerical_bound_excess=distribution(np.maximum(delta-bound, 0)),
        numerical_bound_excess_above_tolerance_n=int(np.sum(delta > bound+roundoff)),
        actual_score_condition_covered_n=int(score_cover.sum()),
        moment_condition_covered_n=int(operator_cover.sum()),
        actual_score_condition_covered_disagreements=0,
        moment_condition_covered_disagreements=0,
        uncovered_disagreement_n=int(np.sum(~operator_cover & disagree)),
        candidate_original_winner_margin=distribution(old_winner_margin),
        original_top_two_pair_strict_crossing_n=int(np.sum((gap > 0) & (top2_margin < 0))),
        original_top_two_pair_tie_n=int(np.sum((gap > 0) & (top2_margin == 0))),
        original_winner_any_rival_strict_crossing_n=int(np.sum((gap > 0) & (old_winner_margin < 0))),
        numerical_condition_scope="Computed FP64 operands/scores; no universal or formal FP64 certificate")


def all_edge_diagnostics(scores, phi, snapshot, ridges, truth, accepted, tolerance):
    rows = []
    norms = np.linalg.norm(phi, axis=1)
    for lam in ridges:
        for edge, reference, candidate in EDGES:
            if edge.startswith("compression"):
                gamma = lam + (snapshot["beta"] if reference == "exact_plus_beta" else 0)
                coefficient_bound = snapshot["eps"]*snapshot["B_operator"]/(gamma*gamma)
            else:
                coefficient_bound = snapshot["beta"]*snapshot["B_operator"]/(lam*(lam+snapshot["beta"]))
            result = score_edge(scores[model_key(reference, lam)],
                                scores[model_key(candidate, lam)], norms, truth,
                                snapshot["known"], accepted, coefficient_bound, tolerance)
            rows.append(dict(base_ridge=lam, edge=edge, reference=reference,
                             candidate=candidate, coefficient_bound=coefficient_bound, **result))
    return rows


def primary_cells(truth, opened, plan, episode, ages):
    cells = []
    for c in plan.arriving:
        age = episode-plan.arrivals[int(c)]
        if 0 <= age < ages:
            selected = truth == c
            cells.append(dict(class_label=int(c), age=int(age), n=int(selected.sum()),
                              successes=int(np.sum(opened[selected] == c))))
    return cells


def subject_observations(truth, closed, opened, ids, subjects, plan, episode, design):
    result = {}
    is_primary = np.array([int(c) in set(map(int, plan.arriving))
        and 0 <= episode-plan.arrivals[int(c)] < design["primary_ages"] for c in truth])
    for subject in design["development_validation_subjects"]:
        member = subjects == subject
        cells = primary_cells(truth[member], opened[member], plan, episode, design["primary_ages"])
        old = member & np.isin(truth, plan.old)
        result[str(subject)] = dict(primary_cells=cells,
            primary_ids=ids[member & is_primary].tolist(), old_ids=ids[old].tolist(),
            old_n=int(old.sum()), old_correct=int(np.sum(closed[old] == truth[old])))
    return result


def aggregate_model(rows, key, plan, design):
    cells = [c for row in rows for c in row["models"][key]["primary_cells"]]
    wanted = {(int(c), a) for c in plan.arriving for a in range(design["primary_ages"])}
    seen = {(c["class_label"], c["age"]) for c in cells}
    mode = design["evaluation_rows_per_class"]
    require(len(cells) == len(seen) and seen == wanted and all(c["n"] > 0 for c in cells)
            and (mode == "all" or all(c["n"] == mode for c in cells)),
            "All original fixed-window class-age positions required; no support dropping")
    primary = sum((Fraction(c["successes"], c["n"]) for c in cells), Fraction())/len(cells)
    result = dict(model=key, primary=float(primary), primary_n=str(primary.numerator),
                  primary_d=str(primary.denominator), primary_positions=sum(c["n"] for c in cells),
                  primary_cells=len(cells), primary_event_successes=sum(c["successes"] for c in cells))
    for scope in ("heldout", "stream"):
        for metric in SECONDARY:
            values = [(i, row["models"][key][scope][metric]) for i, row in enumerate(rows)]
            eligible = [(i, value) for i, value in values if value is not None]
            result[scope+"/"+metric] = sum(v for _, v in eligible)/len(eligible) if eligible else None
            result[scope+"/"+metric+"_eligible_episodes"] = [i for i, _ in eligible]
    persons = []
    for subject in design["development_validation_subjects"]:
        observations = [r["models"][key]["subjects"][str(subject)] for r in rows]
        scells = [c for r in observations for c in r["primary_cells"]]
        require({(c["class_label"], c["age"]) for c in scells} == wanted
                and len(scells) == len(wanted), "Every person's fixed class-age cells retained")
        missing = [dict(class_label=c["class_label"], age=c["age"]) for c in scells if not c["n"]]
        value = None if missing else sum((Fraction(c["successes"], c["n"]) for c in scells), Fraction())/len(scells)
        old_n, old_correct = sum(o["old_n"] for o in observations), sum(o["old_correct"] for o in observations)
        persons.append(dict(subject=subject, primary=None if value is None else float(value),
            primary_n=None if value is None else str(value.numerator),
            primary_d=None if value is None else str(value.denominator),
            missing_class_ages=missing, primary_event_successes=sum(c["successes"] for c in scells),
            primary_event_opportunities=sum(c["n"] for c in scells),
            primary_unique_segments=len({i for o in observations for i in o["primary_ids"]}),
            old_accuracy=old_correct/old_n if old_n else None,
            old_closed_event_correct=old_correct, old_closed_event_opportunities=old_n,
            old_unique_segments=len({i for o in observations for i in o["old_ids"]}),
            unit="person; protocol seed/delay are repeated conditions, not independent subjects"))
    result["subjects"] = persons
    old_correct = sum(s["old_closed_event_correct"] for s in persons)
    old_n = sum(s["old_closed_event_opportunities"] for s in persons)
    result["heldout_old_accuracy_n"] = str(old_correct) if old_n else None
    result["heldout_old_accuracy_d"] = str(old_n) if old_n else None
    if old_n:
        require(abs(old_correct/old_n-result["heldout/old_accuracy"]) <= 1e-12,
                "Fixed-panel old event accuracy equals the original episode mean")
    return result


def factorial_values(q00, q01, q10, q11):
    if any(x is None for x in (q00, q01, q10, q11)):
        return dict(interaction=None, total=None, correction_on_exact=None,
                    compression_after_correction=None, compression_before_correction=None,
                    correction_on_fd=None)
    return dict(interaction=q11-q10-q01+q00, total=q11-q00,
                correction_on_exact=q01-q00, compression_after_correction=q11-q01,
                compression_before_correction=q10-q00, correction_on_fd=q11-q10)


def factorial_rows(summary, design):
    lookup = {(r["seed"], r["delay"], r["model"]): r for r in summary}
    out = []
    for seed in design["seeds"]:
        for delay in design["delays"]:
            for lam in design["ridge_grid"]:
                four = [lookup[seed, delay, model_key(arm, lam)] for arm in ARMS]
                for endpoint in ENDPOINTS:
                    # ARMS are Q00, Q01, Q10, Q11, respectively.
                    values = [Fraction(int(r["primary_n"]), int(r["primary_d"]))
                              if endpoint == "primary" else r[endpoint] for r in four]
                    if endpoint != "primary":
                        supports = [r[endpoint+"_eligible_episodes"] for r in four]
                        require(all(v == supports[0] for v in supports),
                                "Factorial endpoint eligibility changed across readouts")
                    f = factorial_values(*values)
                    out.append(dict(seed=seed, delay=delay, base_ridge=lam, endpoint=endpoint,
                        Q00=float(values[0]) if values[0] is not None else None,
                        Q01=float(values[1]) if values[1] is not None else None,
                        Q10=float(values[2]) if values[2] is not None else None,
                        Q11=float(values[3]) if values[3] is not None else None,
                        **{k: float(v) if v is not None else None for k, v in f.items()},
                        interaction_n=str(f["interaction"].numerator) if isinstance(f["interaction"], Fraction) else None,
                        interaction_d=str(f["interaction"].denominator) if isinstance(f["interaction"], Fraction) else None,
                        interpretation="Two conditional paths; no unique allocation or universal correction superiority"))
    return out


def select_development(summary, design):
    """All development seeds/delays, exact primary, common grid, fixed 0.5pp band."""
    expected = {(s, d) for s in design["seeds"] for d in design["delays"]}
    result = []
    for arm in ARMS:
        scores = []
        for lam in design["ridge_grid"]:
            members = [r for r in summary if r["model"] == model_key(arm, lam)]
            require(len(members) == len(expected)
                    and {(r["seed"], r["delay"]) for r in members} == expected,
                    "Complete development seed-delay grid required for selection")
            value = sum((Fraction(int(r["primary_n"]), int(r["primary_d"]))
                         for r in members), Fraction())/len(expected)
            scores.append((float(lam), value))
        best = max(value for _, value in scores)
        selected = min(lam for lam, value in scores if value == best)
        band = Fraction(str(design["near_optimal_primary_tolerance"]))
        result.append(dict(arm=arm, selected_base=selected,
                           selected_at_grid_boundary=selected in (min(design["ridge_grid"]), max(design["ridge_grid"])),
                           selection_primary=float(best), near_optimal_tolerance_rate=float(band),
                           near_optimal_bases=[lam for lam, value in scores if value >= best-band],
                           candidate_scores=[dict(base=lam, n=str(v.numerator), d=str(v.denominator),
                                                  primary=float(v)) for lam, v in scores],
                           scope="Development description/selection only; no confirmatory inference"))
    common = sorted(set.intersection(*(set(r["near_optimal_bases"]) for r in result)))
    anchor = next(r["selected_base"] for r in result if r["arm"] == "exact")
    return dict(per_arm=result, common_near_optimal_bases=common,
                empty_intersection_is_reported=True, fixed_ridge=design["fixed_ridge_baseline"],
                mean_baseline="B; no ridge parameter", selection_uses_all_development_seeds=True,
                dynamic_exact_anchor=anchor,
                dynamic_anchor_rule="Ordinary Exact winner only; dynamic outcomes never select an anchor",
                confirmation_run_by_this_code=False)


def baseline_references(design, anchor):
    return list(dict.fromkeys((model_key("exact", design["fixed_ridge_baseline"]), "mean",
        model_key("exact", anchor), "dynamic_classes", "dynamic_trace")))


def baseline_rows(summary, design, anchor):
    lookup = {(r["seed"], r["delay"], r["model"]): r for r in summary}
    rows = []
    for r in summary:
        for reference in baseline_references(design, anchor):
            other = lookup[r["seed"], r["delay"], reference]
            for endpoint in ENDPOINTS:
                a, b = r[endpoint], other[endpoint]
                if endpoint == "primary":
                    a = Fraction(int(r["primary_n"]), int(r["primary_d"]))
                    b = Fraction(int(other["primary_n"]), int(other["primary_d"]))
                elif endpoint == "heldout/old_accuracy" and r["heldout_old_accuracy_n"] is not None and other["heldout_old_accuracy_n"] is not None:
                    a = Fraction(int(r["heldout_old_accuracy_n"]), int(r["heldout_old_accuracy_d"]))
                    b = Fraction(int(other["heldout_old_accuracy_n"]), int(other["heldout_old_accuracy_d"]))
                difference = None if a is None or b is None else a-b
                rows.append(dict(seed=r["seed"], delay=r["delay"], model=r["model"],
                    reference=reference, endpoint=endpoint,
                    difference=None if difference is None else float(difference),
                    difference_n=str(difference.numerator) if isinstance(difference, Fraction) else None,
                    difference_d=str(difference.denominator) if isinstance(difference, Fraction) else None,
                    scope="Development paired effects on the original fixed populations"))
    return rows


def practical_summaries(baselines, design):
    grouped = {}
    for row in baselines:
        if row["endpoint"] in ("primary", "heldout/old_accuracy"):
            grouped.setdefault((row["model"], row["reference"]), {}).setdefault(row["endpoint"], []).append(row)
    result = []
    expected = {(s, d) for s in design["seeds"] for d in design["delays"]}
    for (model, reference), metrics in grouped.items():
        means = {}
        for name in ("primary", "heldout/old_accuracy"):
            members = metrics[name]
            require(len(members) == len(expected)
                    and {(r["seed"], r["delay"]) for r in members} == expected, "Practical criterion complete grid")
            means[name] = None if any(r["difference"] is None for r in members) else sum(
                (Fraction(int(r["difference_n"]), int(r["difference_d"])) for r in members), Fraction())/len(members)
        q, old = means["primary"], means["heldout/old_accuracy"]
        result.append(dict(model=model, reference=reference, mean_primary_difference=None if q is None else float(q),
            mean_old_closed_accuracy_difference=None if old is None else float(old),
            primary_strict_threshold=design["practical_primary_improvement_strictly_greater_than"],
            maximum_old_accuracy_loss=design["practical_maximum_old_accuracy_loss"],
            practical_flag=None if q is None or old is None else
                q > Fraction(str(design["practical_primary_improvement_strictly_greater_than"]))
                and old >= -Fraction(str(design["practical_maximum_old_accuracy_loss"])),
            interpretation="Descriptive joint tradeoff marker, not a declared winner or inferential test"))
    return result


def summarize_factorial(rows, design):
    """All three seeds, both delays retained; no outcome-selected summaries."""
    components = ("interaction", "total", "correction_on_exact", "compression_after_correction",
                  "compression_before_correction", "correction_on_fd")
    out = []
    for lam in design["ridge_grid"]:
        for endpoint in ENDPOINTS:
            for delay in list(design["delays"])+[None]:
                selected = [r for r in rows if r["base_ridge"] == lam and r["endpoint"] == endpoint
                            and (delay is None or r["delay"] == delay)]
                expected = len(design["seeds"])*(len(design["delays"]) if delay is None else 1)
                require(len(selected) == expected, "Complete factorial summary grid")
                for component in components:
                    values = [r[component] for r in selected]
                    missing = [dict(seed=r["seed"], delay=r["delay"]) for r in selected if r[component] is None]
                    out.append(dict(base_ridge=lam, endpoint=endpoint, delay=delay, component=component,
                        mean=None if missing else sum(values)/len(values),
                        minimum=None if missing else min(values), maximum=None if missing else max(values),
                        positive=sum(v > 0 for v in values if v is not None),
                        zero=sum(v == 0 for v in values if v is not None),
                        negative=sum(v < 0 for v in values if v is not None), missing_cells=missing,
                        expected_cells=expected, aggregation="Equal seeds; when delay=null, equal delays within each seed"))
    return out
