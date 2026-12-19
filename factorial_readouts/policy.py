"""Scientific policy selection from the complete development grid."""
from fractions import Fraction
import json
from pathlib import Path
from . import VERSION
from .numerics import require
from .engine import ARMS
from .configuration import confirmation_config, development_config, packaged_json

def derive_policies(selection, config):
    require(selection["selection_uses_all_development_seeds"] is True
            and selection["confirmation_run_by_this_code"] is False,
            "Complete development-only selection required")
    members = selection["per_arm"]
    require(len(members) == 4 and {r["arm"] for r in members} == set(ARMS), "All four DEV families required")
    winners = {}
    for row in members:
        values = row["candidate_scores"]
        require(len(values) == 8 and len({r["base"] for r in values}) == 8
                and sorted(r["base"] for r in values) == config["development_grid"], "Complete unchanged eight-base DEV grid")
        scores = [(r["base"], Fraction(int(r["n"]), int(r["d"]))) for r in values]
        require(all(0 <= score <= 1 for _, score in scores), "Finite legal DEV primary rates")
        best = max(score for _, score in scores)
        winner = min(base for base, score in scores if score == best)
        require(row["selected_base"] == winner, "DEV selected value disagrees with exact fixed tie rule")
        winners[row["arm"]] = winner
    require(selection["dynamic_exact_anchor"] == winners["exact"], "Dynamic anchor must be ordinary Exact winner")
    bases = sorted(set((0.001, winners["exact"], winners["fd_plus_beta"])))
    models = [f"{arm}@{base:g}" for base in bases for arm in ARMS]+["mean", "dynamic_classes", "dynamic_trace"]
    require(len(models) <= 15, "No confirmation expansion beyond frozen policies")
    return dict(version=VERSION, bases=bases, model_order=models, models_per_prefix=len(models),
        ordinary_exact_anchor=winners["exact"], corrected_fd_base=winners["fd_plus_beta"],
        principal_candidate=f"fd_plus_beta@{winners['fd_plus_beta']:g}",
        principal_reference=f"exact@{winners['exact']:g}",
        original_DEV_winners=winners, heldout_selection=False,
        estimator_trajectories=6*len(models), maximum_head_solves=120*(len(models)-1),
        main_population="eligible", sensitivity_population="full")


def study_protocol(policy):
    return dict(schema="factorial-readouts-study-v1", **policy,
        development_parameters=development_config(), confirmation_parameters=confirmation_config(),
        selection_rule=dict(candidates=confirmation_config()["development_grid"],
            criterion="Equal development-seed and delay mean primary", tie="Smallest base at an exact primary tie",
            near_optimal_tolerance_rate=.005, confirmation_selection=False),
        analysis=dict(primary_population="eligible", sensitivity_population="full",
            coverage_strata=["beta == 0", "beta > 0"],
            person_unit="Two confirmation persons; seed, delay, age and segment are repeated conditions",
            required_missing_support="NULL_REQUIRED", old_accuracy="Original pooled numeric definition",
            old_guard="Undefined if any required old activity/person has zero eligible support",
            age_partitions=["unadmitted", "admitted_rejected", "accepted_wrong", "accepted_correct"]))


def freeze(selection_path, output):
    selection = json.loads(Path(selection_path).read_text(encoding="utf-8-sig"))
    protocol = study_protocol(derive_policies(selection, confirmation_config()))
    with Path(output).open("x", encoding="utf-8") as stream:
        json.dump(protocol, stream, indent=2); stream.write("\n")
    return protocol


def load_protocol(path=None):
    raw = packaged_json("study_protocol.json") if path is None else json.loads(Path(path).read_text(encoding="utf-8-sig"))
    require(raw.get("schema") == "factorial-readouts-study-v1", "Expected a scientific study protocol")
    config = confirmation_config()
    require(raw["heldout_selection"] is False and raw["main_population"] == "eligible"
            and raw["sensitivity_population"] == "full", "Published population/selection roles")
    winners = raw["original_DEV_winners"]
    require(set(winners) == set(ARMS) and all(value in config["development_grid"] for value in winners.values()),
            "All four development winners must belong to the fixed grid")
    bases = sorted(set((.001, winners["exact"], winners["fd_plus_beta"])))
    require(raw["bases"] == bases and all(v in config["development_grid"] for v in bases), "Development-derived bounded policy set")
    order = [f"{arm}@{base:g}" for base in bases for arm in ARMS]+["mean", "dynamic_classes", "dynamic_trace"]
    require(raw["model_order"] == order and len(order) <= 15
            and raw["ordinary_exact_anchor"] == winners["exact"]
            and raw["corrected_fd_base"] == winners["fd_plus_beta"], "Consistent scientific policy parameters")
    require(raw["models_per_prefix"] == len(order) and raw["estimator_trajectories"] == 6*len(order)
            and raw["maximum_head_solves"] == 120*(len(order)-1)
            and raw["principal_candidate"] == f"fd_plus_beta@{winners['fd_plus_beta']:g}"
            and raw["principal_reference"] == f"exact@{winners['exact']:g}", "Consistent policy identities and work ceilings")
    require(raw["confirmation_parameters"] == config and raw["development_parameters"] == development_config(),
            "Consistent study preprocessing, metrics, roles and operational defaults")
    # Output only the defined scientific protocol fields.
    fields = ("version", "bases", "model_order", "models_per_prefix", "ordinary_exact_anchor", "corrected_fd_base",
              "principal_candidate", "principal_reference", "original_DEV_winners", "heldout_selection",
              "estimator_trajectories", "maximum_head_solves", "main_population", "sensitivity_population")
    return study_protocol({key: raw[key] for key in fields})

