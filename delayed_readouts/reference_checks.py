"""Offline verification of frozen choices, never policy selection or gate fitting."""
import csv
from fractions import Fraction as F
from pathlib import Path
from ._csv_tools import require, mean


def rows(directory, name):
    with (Path(directory)/name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def rate(row, name):
    return None if row[name+"_n"] == "NULL" else F(int(row[name+"_n"]), int(row[name+"_d"]))


def check_references(directory):
    """Recompute Q/endpoint reductions at already archived lambdas only.

    No search, max-regret selection, margin sweep, nominal-row scan or router
    training is called here. Histories and common populations are not imputed.
    """
    source = rows(directory,"ridge_sensitivity_cells.csv")
    cells = {(r["domain"],r["method"],F(r["base_lambda"]),int(r["seed"]),int(r["delay"])):r
             for r in source}
    summary = rows(directory,"opportunity_selection_evaluation_domain_results.csv")
    for selected in summary:
        cohort = [r for key,r in cells.items() if key[:3] ==
                  (selected["domain"],selected["method"],F(selected["lambda"]))
                  and r["seed_role"] == "evaluation"]
        seeds = sorted({int(r["seed"]) for r in cohort})
        require(len(seeds)==2 and len(cohort)==4,"Four frozen evaluation cells")
        reduced = mean([mean([F(int(r["primary_n"]),int(r["primary_d"])) for r in cohort
                              if int(r["seed"])==seed]) for seed in seeds])
        require(reduced == rate(selected,"Q"),"Frozen chosen-lambda Q matches original cells")
        require(rate(selected,"raw_global_worst_regret") >= rate(selected,"raw_cohort_worst_regret"),
                "Global worst is distinct from the mean cohort worst")
    endpoint_source = {(r["cell_id"],r["endpoint"]):r
                       for r in rows(directory,"ridge_sensitivity_endpoints.csv")}
    endpoints = rows(directory,"opportunity_selection_evaluation_endpoint_aggregates.csv")
    for selected in endpoints:
        cohort = [r for key,r in cells.items() if key[:3] ==
                  (selected["domain"],selected["method"],F(selected["lambda"]))
                  and r["seed_role"] == "evaluation"]
        values=[]
        for r in cohort:
            record=endpoint_source[(r["cell_id"],selected["endpoint"])]
            values.append(None if record["n"]=="NULL" else F(int(record["n"]),int(record["d"])))
        require(mean(values)==rate(selected,"rate"),"Frozen own-population endpoint reduction")
    theta=rows(directory,"score_information_selection.csv")
    require(len(theta)==3 and all(rate(r,"theta")==0 for r in theta),
            "Negative fusion result retained")
    metrics={(r["domain"],r["split"],r["metric"]):rate(r,"rate")
             for r in rows(directory,"score_information_summary.csv")}
    require(metrics[("Image","evaluation","gate_minus_U")]==F(1,32000),"Tiny image gate result")
    require(metrics[("Text","evaluation","gate_minus_U")]==F(1,6976),"Tiny text gate result")
    require(metrics[("Image","selection","gate_minus_U")]<0 and
            metrics[("Text","selection","gate_minus_U")]<0,"Opposite selection directions retained")
    return dict(status="verified_frozen_reductions",chosen_lambda_Q_rows=len(summary),
                own_population_endpoint_rows=len(endpoints),theta_records=len(theta),
                policy_selections=0,fitting_class_gate_tables=0,ridge_or_encoder_model_fits=0,
                scope="Frozen-output verification only; full CSV policy pipelines were not run")
