"""Two-margin ledger selection, fixed predicted-class routing and sharp gaps.

Decimal CSV numerals are interpreted as exact rationals, not FP error intervals.
The fusion envelope is not measured interior-fusion accuracy. The fixed router
uses U's predicted class and a fitting-class effect table; nominal truth never
routes. Centered-score ensembles and the elementary lower bound are established.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
import math
from pathlib import Path
from ._csv_tools import CsvRun, fraction_fields, write_tables, require

FILES = {"pairs":"readout_geometry_margin_pairs.csv", "classes":"readout_geometry_margin_classes.csv", "nominal":"readout_geometry_nominal_rows.csv"}
EXPECTED_SEEDS = {"Image":(64511,64512,64513,64514), "Audio":(64611,64612,64613,64614), "Text":(64611,64612,64613,64614)}
EXPECTED_POPULATIONS = {"Image":(80000,64000,16000),"Audio":(3200,2256,944),"Text":(18104,14600,3504)}
NULL_STRINGS = {"", "null", "none", "nan", "undefined", "unavailable"}


def nonwinner_gap_infimum(a):
    """Real formula evaluated numerically, for K>=4 and a unique wrong winner.

    Feasible a is [-sqrt(2),0). The result is an attained minimum only below
    -sqrt(3/2); elsewhere it is an unattained infimum. This float helper is not
    an interval certificate and does not describe nonunique anchor winners.
    """
    require(-math.sqrt(2) <= a < 0, "Negative feasible truth margin")
    return max(a, (a - math.sqrt(max(0.0, 6 - 3*a*a))) / 2)


def sharp_wrong_winner_gap(a, b, theta):
    """Independent K>=4 completions, distinct unique wrong winner labels.

    Target: unrenormalized gap of (1-theta)u+theta*v, not its normalized g.
    The caller must establish the class/winner hypotheses. Additional ridge
    coupling can shrink the completion class; that is outside this formula.
    """
    require(0 <= theta <= 1, "Convex mixture weight")
    return min((1-theta)*a + theta*nonwinner_gap_infimum(b),
               (1-theta)*nonwinner_gap_infimum(a) + theta*b)


def csv_rows(key, budget):
    return budget.rows(FILES[key])

def q(value):
    """Exact rational interpretation of the written CSV numeral, never float."""
    text = str(value).strip()
    return None if text.lower() in NULL_STRINGS else F(text)

def integer(value):
    text = str(value).strip()
    return None if text.lower() in NULL_STRINGS else int(text)

def average(values):
    return None if not values or any(v is None for v in values) else sum(values, F(0)) / len(values)

def load_pairs(budget):
    pairs = {}
    rows = 0
    for row in csv_rows("pairs", budget):
        rows += 1
        study, domain, pair = row["study"], row["domain"], int(row["pair_index"])
        require(study in {"stored_ridge_geometry", "fitting_anchor_geometry", "nominal_anchor_geometry"} and domain in EXPECTED_SEEDS,
                "Declared pair study/domain")
        key = (study, pair)
        require(key not in pairs, "Unique study/pair metadata")
        pairs[key] = dict(domain=domain, pair_index=pair,
                          seed=int(row["seed"]), delay=int(row["delay"]),
                          population=row["population"], contrast=row["contrast"],
                          reported_effect=q(row["effect"]))
    require(rows == 72, "Exactly 72 pair metadata records")
    split = {}
    for domain, expected in EXPECTED_SEEDS.items():
        nominal = [v for (study, _), v in pairs.items()
                   if study == "nominal_anchor_geometry" and v["domain"] == domain]
        observed = sorted({v["seed"] for v in nominal})
        require(tuple(observed) == expected, "Pair-confirmed domain seed identities")
        require(len(nominal) == 8, "Eight nominal pairs per domain")
        for seed in observed:
            require(sorted(v["delay"] for v in nominal if v["seed"] == seed) == [4, 8],
                    "Exactly two paired delays per seed")
        split[domain] = dict(selection=observed[:2], evaluation=observed[2:])
        for meta in nominal:
            peer = pairs[("fitting_anchor_geometry", meta["pair_index"])]
            require(all(peer[k] == meta[k] for k in ("domain", "seed", "delay")),
                    "Fitting and nominal pair metadata align")
    return pairs, split

def load_classes(budget, pairs):
    nominal = {}
    fitting = {}
    counts = Counter()
    for row in csv_rows("classes", budget):
        study, pair, label = row["study"], int(row["pair_index"]), int(row["class_label"])
        require((study, pair) in pairs, "Class record has declared pair")
        require(row["domain"] == pairs[(study, pair)]["domain"], "Class domain agrees")
        counts[study] += 1
        target = nominal if study == "nominal_anchor_geometry" else fitting if study == "fitting_anchor_geometry" else None
        if target is not None:
            key = (pair, label)
            require(key not in target, "Unique pair/class record")
            support = int(row["support"])
            require(support > 0, "Positive declared class support")
            effect = q(row["effect"])
            target[key] = dict(support=support, effect=effect,
                               route_R=(effect is not None and effect > 0))
    require(dict(counts) == {"stored_ridge_geometry": 1050, "fitting_anchor_geometry": 1050, "nominal_anchor_geometry": 1050},
            "All three complete 1050-class-record populations")
    for pair in range(24):
        require(sum(k[0] == pair for k in nominal) > 0,
                "Each nominal pair has a nonempty declared supported head")
    return nominal, fitting, counts

def class_accumulator():
    return dict(n=0, null=0, strict_U=0, strict_R=0,
                correct_U=0, correct_R=0, unique_U=0, unique_R=0,
                unscorable_U=0, unscorable_R=0,
                gate_correct=0, gate_unique=0, gate_unscorable=0,
                sign_label_mismatches_U=0, sign_label_mismatches_R=0,
                sum_g_U=F(0), sum_g_R=F(0), events=defaultdict(lambda: [0, 0]),
                identical_zero=0)

def is_headout(row):
    status = " ".join(row.get(k, "") for k in
                      ("population_status", "R_status_name", "U_status_name")).lower()
    return "headout" in status or "head_out" in status or "head-out" in status

def numeric_anchor_null(row, head):
    # A truth-headout status is NOT an anchor numerical NULL and must not change
    # the route. g and population_status are deliberately absent from this test.
    name = row.get(head + "_status_name", "").strip().upper()
    if any(word in name for word in ("HEADOUT", "HEAD_OUT", "HEAD-OUT")):
        return False
    return any(word in name for word in
               ("ZERO", "NULL", "NONFINITE", "NON_FINITE", "INVALID", "UNDEFINED"))

def choose_gate(row, pair, fitting, label_U, label_R, ties_U, ties_R):
    """Routing uses predictions + trained fitting lookup, never nominal truth."""
    if (label_U is None or label_R is None or ties_U is None or ties_R is None
            or numeric_anchor_null(row, "U") or numeric_anchor_null(row, "R")):
        return "U", label_U, ties_U, "numerical_NULL_or_missing_label_default_U"
    learned = fitting.get((pair, label_U))
    if learned is None:
        return "U", label_U, ties_U, "unseen_U_predicted_class_default_U"
    if learned["effect"] is None:
        return "U", label_U, ties_U, "fitting_NULL_default_U"
    if learned["route_R"]:
        return "R", label_R, ties_R, "positive_fitting_class_margin_effect"
    return "U", label_U, ties_U, "nonpositive_fitting_class_margin_effect"

def five_cell(label_candidate, label_reference, truth):
    if label_candidate is None or label_reference is None:
        return "unscorable_NULL_label"
    correct_candidate = label_candidate == truth
    correct_reference = label_reference == truth
    if correct_candidate and correct_reference:
        return "both_correct"
    if correct_candidate:
        return "candidate_only_correct"
    if correct_reference:
        return "reference_only_correct"
    return "both_wrong_same_label" if label_candidate == label_reference else "both_wrong_different_label"

def load_nominal(budget, pairs, nominal, fitting):
    classes = defaultdict(class_accumulator)
    pair_info = {}
    for pair in range(24):
        pair_info[pair] = dict(total=0, finite_represented=0, NULL_represented=0,
                               headout=0, status_counts=Counter(), routes=Counter(),
                               gate_ties=Counter(), represented_gate_vs_U=Counter(),
                               represented_gate_vs_R=Counter(), headout_gate_vs_U=Counter(),
                               headout_gate_vs_R=Counter(), seen_VALID=set(),
                               represented_ties=Counter(), headout_ties=Counter(),
                               eligible_for_primary_flags=Counter())
    total = 0
    for row in csv_rows("nominal", budget):
        total += 1
        require(row["study"] == "nominal_anchor_geometry", "Nominal evaluation comparison only")
        pair = int(row["pair_index"])
        require(("nominal_anchor_geometry", pair) in pairs, "Nominal pair exists")
        meta = pairs[("nominal_anchor_geometry", pair)]
        require(row["domain"] == meta["domain"] and int(row["seed"]) == meta["seed"]
                and int(row["delay"]) == meta["delay"], "Nominal row matches pair metadata")
        info = pair_info[pair]
        valid_row = int(row["VALID_row"])
        require(valid_row not in info["seen_VALID"], "Unique pair-local VALID position")
        info["seen_VALID"].add(valid_row)
        info["total"] += 1
        info["status_counts"][row["population_status"] + "|" + row["R_status_name"]
                              + "|" + row["U_status_name"]] += 1
        info["eligible_for_primary_flags"][row["eligible_for_primary"]] += 1
        truth = int(row["truth"])
        label_U, label_R = integer(row["U_label"]), integer(row["R_label"])
        ties_U, ties_R = integer(row["U_ties"]), integer(row["R_ties"])
        require(ties_U is None or ties_U >= 1, "U tie count positive when observed")
        require(ties_R is None or ties_R >= 1, "R tie count positive when observed")
        chosen, label_gate, ties_gate, reason = choose_gate(
            row, pair, fitting, label_U, label_R, ties_U, ties_R)
        info["routes"][chosen + "|" + reason] += 1
        info["gate_ties"]["NULL" if ties_gate is None else "unique" if ties_gate == 1 else "tied"] += 1
        # Population membership is reconstructed from the recorded nominal class
        # support, and is used ONLY for scoring/reporting after routing.
        headout = (pair, truth) not in nominal
        if is_headout(row):
            require(headout, "Declared headout status agrees with class support")
        prefix = "headout" if headout else "represented"
        for head, ties in (("U", ties_U), ("R", ties_R), ("gate", ties_gate)):
            tie_name = "NULL" if ties is None else "unique" if ties == 1 else "tied"
            info[prefix + "_ties"][head + "|" + tie_name] += 1
        info[prefix + "_gate_vs_U"][five_cell(label_gate, label_U, truth)] += 1
        info[prefix + "_gate_vs_R"][five_cell(label_gate, label_R, truth)] += 1
        a, b = q(row["g_U"]), q(row["g_R"])
        if headout:
            info["headout"] += 1
            require(a is None and b is None, "Headout truth margins are NULL")
            continue
        require((pair, truth) in nominal, "Represented truth has nominal class support")
        c = classes[(pair, truth)]
        c["n"] += 1
        c["correct_U"] += label_U == truth
        c["correct_R"] += label_R == truth
        c["unscorable_U"] += label_U is None
        c["unscorable_R"] += label_R is None
        c["unique_U"] += label_U == truth and ties_U == 1
        c["unique_R"] += label_R == truth and ties_R == 1
        c["gate_correct"] += label_gate == truth
        c["gate_unique"] += label_gate == truth and ties_gate == 1
        c["gate_unscorable"] += label_gate is None
        if a is None or b is None:
            c["null"] += 1
            info["NULL_represented"] += 1
            continue
        info["finite_represented"] += 1
        c["sum_g_U"] += a
        c["sum_g_R"] += b
        c["strict_U"] += a > 0
        c["strict_R"] += b > 0
        c["sign_label_mismatches_U"] += (a > 0) != (label_U == truth and ties_U == 1)
        c["sign_label_mismatches_R"] += (b > 0) != (label_R == truth and ties_R == 1)
        if a == 0 and b == 0:
            c["identical_zero"] += 1
        if a <= 0 < b:
            c["events"][-a / (b - a)][0] += 1  # rising; strict only AFTER root
        elif b <= 0 < a:
            c["events"][-a / (b - a)][1] += 1  # falling; false AT root
    require(total == 101304, "Complete 101304-row nominal population")
    for key, declared in nominal.items():
        require(key in classes and classes[key]["n"] == declared["support"],
                "Every nominal class and original support retained")
    for domain, expected in EXPECTED_POPULATIONS.items():
        infos = [pair_info[p] for p in range(24) if pairs[("nominal_anchor_geometry", p)]["domain"] == domain]
        observed = (sum(i["total"] for i in infos),
                    sum(i["finite_represented"] + i["NULL_represented"] for i in infos),
                    sum(i["headout"] for i in infos))
        require(observed == expected, "Complete domain represented/headout population")
    return classes, pair_info, total

def class_bound_count(c, theta):
    if c["null"]:
        return None
    count = c["strict_U"]
    for root, (rising, falling) in c["events"].items():
        count += rising * (theta > root) - falling * (theta >= root)
    return count

def select_theta(domain, classes, pairs, split, budget):
    selected_pairs = [p for (study, p), meta in pairs.items()
                      if study == "nominal_anchor_geometry" and meta["domain"] == domain
                      and meta["seed"] in split[domain]["selection"]]
    require(len(selected_pairs) == 4, "Four selection pairs")
    curve = []
    if any(c["null"] for (p, _), c in classes.items() if p in selected_pairs):
        return dict(theta=F(0), status="SELECTION_BOUND_NULL_DEFAULT_U",
                    maximum=None, curve=curve, strict_candidate_rule="theta0 fallback only")
    event_weights = defaultdict(lambda: [F(0), F(0)])
    value_zero = F(0)
    for pair in selected_pairs:
        members = [c for (p, _), c in classes.items() if p == pair]
        for c in members:
            weight = F(1, 4 * len(members) * c["n"])
            value_zero += weight * c["strict_U"]
            for root, (rise, fall) in c["events"].items():
                require(0 <= root <= 1, "Every nonconstant in-range zero is in[0,1]")
                event_weights[root][0] += weight * rise
                event_weights[root][1] += weight * fall
    boundaries = sorted(set(event_weights) | {F(0), F(1)})
    open_value = value_zero
    for index, root in enumerate(boundaries):
        if index % 64 == 0:
            budget.check()
        rise, fall = event_weights[root]
        at_root = value_zero if root == 0 else open_value - fall
        curve.append(dict(kind="zero_or_endpoint", theta=root, value=at_root,
                          rising_weight=rise, falling_weight=fall))
        if index + 1 < len(boundaries):
            next_root = boundaries[index + 1]
            open_value = at_root + rise
            curve.append(dict(kind="open_interval_midpoint", theta=(root + next_root) / 2,
                              left=root, right=next_root, value=open_value))
    maximum = max(item["value"] for item in curve)
    best = min((item for item in curve if item["value"] == maximum),
               key=lambda item: (item["theta"] != 0, item["theta"]))
    theta = best["theta"]
    independently_reduced = average([
        average([F(class_bound_count(c, theta), c["n"])
                 for (p, _), c in classes.items() if p == pair])
        for pair in selected_pairs])
    require(maximum == independently_reduced, "Event sweep matches direct selected-theta class reduction")
    return dict(theta=theta, status="SELECTED_FROM_SELECTION_ONLY", maximum=maximum,
                curve=curve, nonconstant_root_count=len(set(event_weights)),
                candidate_count=len(curve), strict_candidate_rule="All in-range nonconstant roots,0,1 and exact midpoint of each open interval. Constant-zero lines never certify. Max selection class-balanced bound; ties prefer theta0, then smaller tested theta.")

def pair_record(pair, classes, pairs, chosen, nominal):
    meta = pairs[("nominal_anchor_geometry", pair)]
    theta = chosen[meta["domain"]]["theta"]
    members = [(label, c) for (p, label), c in classes.items() if p == pair]
    defined = not any(c["null"] for _, c in members)
    lower_counts = [class_bound_count(c, theta) for _, c in members]
    bound = average([F(count, c["n"]) if count is not None else None
                     for count, (_, c) in zip(lower_counts, members)])
    endpoint_U = average([None if c["null"] else F(c["strict_U"], c["n"])
                          for _, c in members])
    endpoint_R = average([None if c["null"] else F(c["strict_R"], c["n"])
                          for _, c in members])
    gate = average([None if c["gate_unscorable"] else F(c["gate_correct"], c["n"])
                    for _, c in members])
    gate_unique = average([None if c["gate_unscorable"] else F(c["gate_unique"], c["n"])
                           for _, c in members])
    recorded_U = average([None if c["unscorable_U"] else F(c["correct_U"], c["n"])
                           for _, c in members])
    recorded_R = average([None if c["unscorable_R"] else F(c["correct_R"], c["n"])
                           for _, c in members])
    margin_difference = average([None if c["null"] else
                                 (c["sum_g_R"] - c["sum_g_U"]) / c["n"]
                                 for _, c in members])
    per_class = []
    for (label, c), count in zip(members, lower_counts):
        per_class.append(dict(class_label=label, n=c["n"], anchor_NULL_count=c["null"],
                              bound_selected_count=count, strict_U_count=c["strict_U"],
                              strict_R_count=c["strict_R"], recorded_U_correct=c["correct_U"],
                              recorded_R_correct=c["correct_R"], gate_correct=c["gate_correct"],
                              unscorable_U=c["unscorable_U"], unscorable_R=c["unscorable_R"],
                              gate_unique_correct=c["gate_unique"], gate_unscorable=c["gate_unscorable"],
                              sign_label_mismatches_U=c["sign_label_mismatches_U"],
                              sign_label_mismatches_R=c["sign_label_mismatches_R"],
                              nominal_margin_effect_written=nominal[(pair, label)]["effect"],
                              nominal_margin_effect_from_printed_rows=None if c["null"] else
                              (c["sum_g_R"] - c["sum_g_U"]) / c["n"]))
    return dict(pair_index=pair, domain=meta["domain"], seed=meta["seed"], delay=meta["delay"],
                theta=theta, class_count=len(members), bound_defined=defined,
                represented_count=sum(c["n"] for _, c in members),
                bound_class_macro=bound, endpoint_U_strict_macro=endpoint_U,
                endpoint_R_strict_macro=endpoint_R,
                bound_minus_U=None if bound is None else bound - endpoint_U,
                bound_minus_R=None if bound is None else bound - endpoint_R,
                unweighted_bound_count=None if not defined else sum(lower_counts),
                unweighted_U_strict_count=sum(c["strict_U"] for _, c in members),
                unweighted_R_strict_count=sum(c["strict_R"] for _, c in members),
                unweighted_U_recorded_label_correct=sum(c["correct_U"] for _, c in members),
                unweighted_R_recorded_label_correct=sum(c["correct_R"] for _, c in members),
                gate_recorded_label_macro=gate, gate_unique_correct_macro=gate_unique,
                recorded_U_label_macro=recorded_U, recorded_R_label_macro=recorded_R,
                gate_minus_U=None if gate is None or recorded_U is None else gate - recorded_U,
                gate_minus_R=None if gate is None or recorded_R is None else gate - recorded_R,
                unweighted_gate_correct_count=sum(c["gate_correct"] for _, c in members),
                unweighted_gate_unique_count=sum(c["gate_unique"] for _, c in members),
                printed_margin_delta_class_macro=margin_difference,
                nominal_pair_effect=meta["reported_effect"], classes=per_class)

def hierarchy(records, domain, seeds):
    selected = [r for r in records if r["domain"] == domain and r["seed"] in seeds]
    names = ("bound_class_macro", "endpoint_U_strict_macro", "endpoint_R_strict_macro",
             "bound_minus_U", "bound_minus_R", "gate_recorded_label_macro",
             "gate_unique_correct_macro", "recorded_U_label_macro", "recorded_R_label_macro",
             "gate_minus_U", "gate_minus_R")
    by_seed = []
    for seed in seeds:
        cells = [r for r in selected if r["seed"] == seed]
        require(sorted(r["delay"] for r in cells) == [4, 8], "Reduction uses both delays")
        by_seed.append(dict(seed=seed, metrics={name: average([r[name] for r in cells])
                                              for name in names}))
    means = {name: average([r["metrics"][name] for r in by_seed]) for name in names}
    bound = means["bound_class_macro"]
    return dict(aggregation="Within each pair equal classes; first mean delays4/8 within seed, then equal seeds.",
                seeds=list(seeds), seed_means=by_seed, means=means,
                bound_strictly_above_both_endpoints=None if bound is None else
                (means["bound_minus_U"] > 0 and means["bound_minus_R"] > 0),
                gate_strictly_above_both_recorded_endpoints=None if means["gate_minus_U"] is None or means["gate_minus_R"] is None else
                (means["gate_minus_U"] > 0 and means["gate_minus_R"] > 0),
                unweighted_counts={name: None if any(r[name] is None for r in selected)
                                   else sum(r[name] for r in selected) for name in
                                   ("represented_count", "unweighted_bound_count",
                                    "unweighted_U_strict_count", "unweighted_R_strict_count",
                                    "unweighted_U_recorded_label_correct", "unweighted_R_recorded_label_correct",
                                    "unweighted_gate_correct_count", "unweighted_gate_unique_count")})


def _rate(value):
    return None if value is None else F(str(value))


def public_tables(primary, populations, trained_rules):
    """Whitelist scientific fields; never serialize an input execution manifest."""
    selection, curve, summary, pairs, classes, transitions, rules = [], [], [], [], [], [], []
    for domain, selected in primary["selected"].items():
        selection.append(dict(domain=domain, **fraction_fields("theta", _rate(selected["theta"])),
                              **fraction_fields("selection_bound", _rate(selected["maximum"])),
                              status=selected["status"], candidates=selected.get("candidate_count",0)))
        for point in selected["curve"]:
            curve.append(dict(domain=domain, kind=point["kind"],
                              **fraction_fields("theta",_rate(point["theta"])),
                              **fraction_fields("bound",_rate(point["value"]))))
        for split, reduced in primary["hierarchical_reductions"][domain].items():
            for metric, value in reduced["means"].items():
                summary.append(dict(domain=domain, split=split, metric=metric,
                                    **fraction_fields("rate",_rate(value))))
    rational_names = ("theta","bound_class_macro","endpoint_U_strict_macro","endpoint_R_strict_macro",
                      "bound_minus_U","bound_minus_R","gate_recorded_label_macro","gate_unique_correct_macro",
                      "recorded_U_label_macro","recorded_R_label_macro","gate_minus_U","gate_minus_R")
    count_names = ("represented_count","unweighted_bound_count","unweighted_U_strict_count",
                   "unweighted_R_strict_count","unweighted_U_recorded_label_correct",
                   "unweighted_R_recorded_label_correct","unweighted_gate_correct_count",
                   "unweighted_gate_unique_count")
    for pair in primary["pairs"]:
        base={key:pair[key] for key in ("domain","pair_index","seed","delay")}
        record=dict(base)
        for name in rational_names:record.update(fraction_fields(name,_rate(pair[name])))
        for name in count_names:record[name]=pair[name]
        pairs.append(record)
        for c in pair["classes"]:
            # Count effects retain all gains, harms and ties, not only rescues.
            classes.append(dict(base, class_label=c["class_label"], support=c["n"],
                                anchor_NULL_count=c["anchor_NULL_count"],
                                bound_count=c["bound_selected_count"], U_strict_count=c["strict_U_count"],
                                R_strict_count=c["strict_R_count"], U_correct=c["recorded_U_correct"],
                                R_correct=c["recorded_R_correct"], gate_correct=c["gate_correct"],
                                gate_unique_correct=c["gate_unique_correct"],
                                gate_unscorable=c["gate_unscorable"]))
    for pop in populations:
        base={key:pop[key] for key in ("domain","pair_index","seed","delay")}
        for name in ("total","finite_represented","NULL_represented","headout"):
            transitions.append(dict(base,population="all",comparison="population",cell=name,count=pop[name]))
        for name in ("routes","represented_ties","headout_ties","represented_gate_vs_U",
                     "represented_gate_vs_R","headout_gate_vs_U","headout_gate_vs_R"):
            counts = dict(pop[name])
            if "_gate_vs_" in name:
                cells = ("both_correct","candidate_only_correct","reference_only_correct",
                         "both_wrong_same_label","both_wrong_different_label","unscorable_NULL_label")
            elif name.endswith("_ties"):
                cells = tuple(head+"|"+status for head in ("U","R","gate")
                              for status in ("NULL","unique","tied"))
            else:
                cells = tuple(counts)
            for cell in cells:
                count = counts.get(cell,0)
                transitions.append(dict(base,population="headout" if name.startswith("headout") else
                                        "represented" if name.startswith("represented") else "all",
                                        comparison=name,cell=cell,count=count))
    for rule in trained_rules:
        rules.append(dict(pair_index=rule["pair_index"],class_label=rule["class_label"],support=rule["support"],
                          **fraction_fields("fitting_mean_delta_margin",_rate(rule["fitting_mean_delta_g_R_minus_U"])),
                          route=rule["route"]))
    return {"score_information_selection.csv":selection,"score_information_curve.csv":curve,
            "score_information_summary.csv":summary,"score_information_pairs.csv":pairs,
            "score_information_classes.csv":classes,"score_information_transitions.csv":transitions,
            "score_information_gate_rules.csv":rules}


def run(input_dir, output_dir, max_seconds=120):
    context=CsvRun(input_dir,max_seconds)
    try:
        require(not Path(output_dir).exists(), "Fresh output directory required before policy fitting")
        pair_metadata,split=load_pairs(context)
        declared,fitting,_=load_classes(context,pair_metadata)
        grouped,info,_=load_nominal(context,pair_metadata,declared,fitting)
        chosen={domain:select_theta(domain,grouped,pair_metadata,split,context) for domain in EXPECTED_SEEDS}
        records=[pair_record(pair,grouped,pair_metadata,chosen,declared) for pair in range(24)]
        primary=dict(selected=chosen,pairs=records,
                     hierarchical_reductions={domain:{part:hierarchy(records,domain,seeds)
                                                     for part,seeds in split[domain].items()}
                                             for domain in EXPECTED_SEEDS})
        populations=[]
        for pair in range(24):
            record={key:value for key,value in info[pair].items() if key!="seen_VALID"}
            record.update(pair_index=pair,**{key:pair_metadata[("nominal_anchor_geometry",pair)][key] for key in ("domain","seed","delay")})
            populations.append(record)
        learned=[dict(pair_index=pair,class_label=label,support=entry["support"],
                      fitting_mean_delta_g_R_minus_U=entry["effect"],route="R" if entry["route_R"] else "U")
                 for (pair,label),entry in sorted(fitting.items())]
        tables=public_tables(primary,populations,learned)
        tables["score_information_costs.csv"]=[context.costs(3,24,len(learned))]
        written=write_tables(output_dir,tables)
        return dict(tables=len(tables),output_payload_bytes=written,policy_selections=3,
                    fitting_class_gate_tables=24,fitting_class_gate_rules=len(learned),ridge_or_encoder_model_fits=0)
    finally:
        context.close()
