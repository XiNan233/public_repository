"""Select the WISDM policies and estimate held effects from participant counts."""

import csv
from fractions import Fraction
from itertools import product
import json
from math import lcm
from typing import NamedTuple

import numpy as np


ARMS = ("fd", "fd_plus_beta")
TWO = (.001, 10.)
EIGHT = (.001, .01, .1, .3, 1., 3., 10., 30.)
REFERENCE = ("fd", 10.)
ALL_POLICIES = tuple((arm, base) for base in EIGHT for arm in ARMS)
ONE_PP = Fraction(1, 100)
BOOTSTRAP_SEED = 20261127
BOOTSTRAP_DRAWS = 10000


class Counts(NamedTuple):
    q_hit: int
    q_n: int
    old_hit: int
    old_n: int
    known_accepted: int
    known_n: int
    unknown_accepted: int
    unknown_n: int


COUNT_COLUMNS = ("role", "record", "participant", "schedule", "delay", "arm", "base", *Counts._fields)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def conditions(protocol):
    d = protocol["design"]
    return list(product(d["seeds"], d["delays"]))


def minimum_people(protocol, role):
    return protocol["features"][f"minimum_{role}_people"]


def mean(values):
    return sum(values, Fraction()) / len(values)


def policy_record(policy):
    return dict(arm=policy[0], base=policy[1])


def locked_policies(selection):
    return {name: (row["arm"], row["base"]) for name, row in selection["policies"].items()}


def read_counts(path, protocol, role, policies):
    """Validate every assigned person's exclusion or complete, paired condition grid."""
    d = protocol["design"]
    n = d["panel_per_subject_class"]
    q_n = d["arriving"] * d["ages"] * n
    old_n = d["old"] * d["episodes"] * n
    unknown_n = (d["classes"] - d["old"] - d["arriving"]) * d["episodes"] * n
    assigned = set(protocol["participants"][role])
    schedules = conditions(protocol)
    counts, gates, people, excluded = {}, {}, set(), set()
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        check(reader.fieldnames == list(COUNT_COLUMNS), "Unrecognized participant count columns")
        for row in reader:
            person = int(row["participant"])
            check(None not in row and None not in row.values() and row["role"] == role
                  and person in assigned, "Wrong count role, column count or participant")
            if row["record"] == "structural_exclusion":
                check(person not in excluded and not any(row[k] for k in COUNT_COLUMNS[3:]),
                      "Duplicate or nonempty structural exclusion")
                excluded.add(person)
                continue
            check(row["record"] == "condition", "Unrecognized count record")
            schedule, delay = int(row["schedule"]), int(row["delay"])
            policy = row["arm"], float(row["base"])
            key = person, schedule, delay, policy
            check(key not in counts and (schedule, delay) in schedules and policy in policies,
                  "Duplicate or off-protocol participant condition")
            value = Counts(*(int(row[k]) for k in Counts._fields))
            check((value.q_n, value.old_n, value.unknown_n) == (q_n, old_n, unknown_n)
                  and 0 <= value.q_hit <= q_n and 0 <= value.old_hit <= old_n
                  and old_n <= value.known_n <= old_n + d["arriving"] * d["episodes"] * n
                  and 0 <= value.known_accepted <= value.known_n
                  and 0 <= value.unknown_accepted <= unknown_n, "Invalid fixed-panel counts")
            gate = value[4:]
            check(gates.setdefault((person, schedule, delay), gate) == gate,
                  "Shared gate counts differ across paired readouts")
            counts[key] = value
            people.add(person)
    check(not (people & excluded) and people | excluded == assigned
          and len(people) >= minimum_people(protocol, role), "Incomplete assigned participant accounting")
    check(len(counts) == len(people) * len(schedules) * len(policies),
          "Incomplete participant by schedule, delay and readout grid")
    return counts, sorted(people), sorted(excluded)


def person_result(counts, person, policy, schedules):
    rows = [counts[person, schedule, delay, policy] for schedule, delay in schedules]
    q = mean([Fraction(v.q_hit, v.q_n) for v in rows])
    old = mean([Fraction(v.old_hit, v.old_n) for v in rows])
    totals = Counts(*map(sum, zip(*rows)))
    return q, old, totals


def selection_from_counts(path, protocol):
    counts, people, excluded = read_counts(path, protocol, "development", ALL_POLICIES)
    schedules = conditions(protocol)
    rates = {}
    for policy in ALL_POLICIES:
        by_person = [person_result(counts, p, policy, schedules) for p in people]
        rates[policy] = (mean([q for q, _, _ in by_person]), mean([old for _, old, _ in by_person]))
    floor = rates[REFERENCE][1] - ONE_PP
    winners = {}
    for name, grid in (("two", TWO), ("eight", EIGHT)):
        eligible = [pol for pol in ALL_POLICIES if pol[1] in grid and rates[pol][1] >= floor]
        # One shared ordering over both arms. An exactly tied Q first favors smaller ridge.
        winner = max(eligible, key=lambda pol: (rates[pol][0], -pol[1], pol[0] == "fd"))
        winners[name] = policy_record(winner)
    winners["fd10"] = policy_record(REFERENCE)
    table = [
        dict(**policy_record(pol), mean_q_fraction=str(q), mean_old_fraction=str(old),
             mean_q_percent=float(100*q), mean_old_percent=float(100*old), eligible_by_old_floor=old >= floor)
        for pol, (q, old) in rates.items()
    ]
    return dict(role="development", participants=people, structurally_excluded=excluded,
                schedules=protocol["design"]["seeds"], delays=protocol["design"]["delays"],
                development_fd10_old_fraction=str(rates[REFERENCE][1]),
                development_old_floor_fraction=str(floor), development_old_floor_percent=float(100*floor),
                candidates=table, policies=winners)


def paired_intervals(contrasts):
    """Use the same participant resamples for every contrast and exact linear percentiles."""
    n = len(next(iter(contrasts.values())))
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    sample = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    result = {}
    for name, values in contrasts.items():
        den = lcm(*(v.denominator for v in values))
        # Fixed class-age support bounds the common integer scale (Q 2592, old 2880).
        check(len(values) == n and den * n < np.iinfo(np.int64).max, "Invalid bootstrap scale")
        numerators = np.array([v.numerator * (den // v.denominator) for v in values], dtype=np.int64)
        draws = np.sort(numerators[sample].sum(axis=1))
        limits = []
        for probability in (Fraction(1, 40), Fraction(39, 40)):
            position = (BOOTSTRAP_DRAWS - 1) * probability
            lo, remainder = divmod(position.numerator, position.denominator)
            share = Fraction(remainder, position.denominator)
            interpolated = (1-share)*int(draws[lo]) + share*int(draws[lo+1])
            limits.append(interpolated / (den*n))
        point = mean(values)
        result[name] = dict(estimate_pp=float(100*point), estimate_rate_fraction=str(point),
                            percentile95_pp=[float(100*v) for v in limits],
                            percentile95_rate_fraction=[str(v) for v in limits])
    return result


def held_from_counts(path, protocol, selection):
    policies = locked_policies(selection)
    counts, people, excluded = read_counts(path, protocol, "held", set(policies.values()))
    schedules = conditions(protocol)
    per_person, values = [], {name: {} for name in policies}
    contrasts = {k: [] for k in ("q_eight_minus_two", "old_eight_minus_two",
                                  "old_eight_minus_fd10", "old_two_minus_fd10")}
    for person in people:
        row = {"participant": person}
        for name, pol in policies.items():
            q, old, totals = person_result(counts, person, pol, schedules)
            values[name][person] = q, old
            row.update({f"{name}_arm": pol[0], f"{name}_base": pol[1],
                        f"{name}_q_hit": totals.q_hit, f"{name}_q_n": totals.q_n,
                        f"{name}_old_hit": totals.old_hit, f"{name}_old_n": totals.old_n,
                        f"{name}_q_percent": float(100*q), f"{name}_old_percent": float(100*old)})
        q2, o2 = values["two"][person]
        q8, o8 = values["eight"][person]
        old10 = values["fd10"][person][1]
        row["own_fd10_old_floor_percent"] = float(100*(old10-ONE_PP))
        row["two_old_minus_own_floor_pp"] = float(100*(o2-old10+ONE_PP))
        row["eight_old_minus_own_floor_pp"] = float(100*(o8-old10+ONE_PP))
        for key, value in (("q_eight_minus_two", q8-q2), ("old_eight_minus_two", o8-o2),
                           ("old_eight_minus_fd10", o8-old10), ("old_two_minus_fd10", o2-old10)):
            contrasts[key].append(value)
            row[key+"_pp"] = float(100*value)
        per_person.append(row)
    held_floor = mean([v[1] for v in values["fd10"].values()]) - ONE_PP
    levels = {}
    for name, pol in policies.items():
        q, old = (mean(list(column)) for column in zip(*values[name].values()))
        levels[name] = dict(**policy_record(pol), mean_q_percent=float(100*q), mean_old_percent=float(100*old),
                            mean_q_fraction=str(q), mean_old_fraction=str(old),
                            old_minus_aggregate_held_floor_pp=float(100*(old-held_floor)),
                            meets_aggregate_held_floor=old >= held_floor,
                            participants_meeting_own_floor=sum(v[1] >= values["fd10"][p][1]-ONE_PP
                                                              for p, v in values[name].items()))
    intervals = paired_intervals(contrasts)
    lower_q = Fraction(intervals["q_eight_minus_two"]["percentile95_rate_fraction"][0])
    lower_old = Fraction(intervals["old_eight_minus_fd10"]["percentile95_rate_fraction"][0])
    same = policies["eight"] == policies["two"]
    benefit = lower_q > Fraction(1, 200) and lower_old >= -ONE_PP
    summary = dict(role="held", participants=people, structurally_excluded=excluded,
                   schedule_delay_conditions_per_person=len(schedules),
                   aggregate_held_fd10_old_floor_percent=float(100*held_floor),
                   aggregate_held_fd10_old_floor_fraction=str(held_floor), policies=levels,
                   paired_contrasts=intervals, bootstrap_unit="participant",
                   bootstrap_percentile_method="linear", bootstrap_seed=BOOTSTRAP_SEED,
                   bootstrap_draws=BOOTSTRAP_DRAWS, identical_selected_policies=same,
                   decision=dict(q_lower_bound_above_half_pp=lower_q > Fraction(1, 200),
                                 old_lower_bound_at_least_minus_one_pp=lower_old >= -ONE_PP,
                                 practical_benefit=benefit,
                                 outcome=("identical_selected_policies" if same else
                                          "criteria_met" if benefit else "criteria_not_met")))
    return summary, per_person
