"""Analytical toy checks only; no dataset arrays or experiment trajectories."""
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from fractions import Fraction
import json
from types import SimpleNamespace
import numpy as np
import pytest
from factorial_readouts.configuration import confirmation_config, development_config
from factorial_readouts.engine import ARMS, SharedStatistics, fit_readouts, fit_dynamic_exact, model_key
from factorial_readouts.numerics import RFDStats
from factorial_readouts.development_analysis import factorial_values, score_edge, select_development, SECONDARY
from factorial_readouts.policy import derive_policies, freeze, load_protocol
from factorial_readouts.protocol import make_schedule
from factorial_readouts.reductions import prediction_populations, aggregate, comparison_rows, fraction_record
from factorial_readouts.coverage import coverage_rows
from factorial_readouts.runtime import Writer


@pytest.fixture(autouse=True)
def no_dataset_loading(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("These checks must not load dataset arrays")
    monkeypatch.setattr(np, "load", forbidden)


class ToyObserver:
    def __init__(self): self.counts, self.work_bytes = Counter(), Counter()
    def add(self, key, amount=1, **unused): self.counts[key] += amount
    def check(self): pass
    @contextmanager
    def timed(self, key): yield


def test_four_arms_have_independent_diagonal_closed_forms():
    # Ten orthogonal rows, two interleaved labels, only two 5-by-32 SVDs.
    p, capacity = 32, 2
    shared = SharedStatistics(np.zeros((p, 3)), np.zeros((p, capacity)),
        np.full(capacity, -1, np.int64), np.zeros(capacity, np.int64),
        np.zeros((capacity, p)), np.zeros((capacity, p, p)),
        RFDStats(np.zeros((capacity, 4, p)), np.zeros(capacity)))
    obs = ToyObserver()
    shared.update_phi(np.eye(p)[:10], np.tile(np.array([0, 18], np.int64), 5), np.array([0, 18]), obs)
    snap = shared.snapshot(np.array([0, 18]), obs)
    assert snap["beta"] == pytest.approx(.2) and snap["trace_loss"] == pytest.approx(2.)
    np.testing.assert_array_equal(snap["low"], np.zeros((p, p)))
    models = fit_readouts(snap, development_config()["ridge_grid"], obs)
    np.testing.assert_array_equal(models["mean"]["W"], snap["B"])
    for lam in development_config()["ridge_grid"]:
        for arm in ARMS:
            diag = np.zeros(p) if arm in ("fd", "fd_plus_beta") else np.r_[np.full(10, .2), np.zeros(p-10)]
            correction = snap["beta"] if arm in ("exact_plus_beta", "fd_plus_beta") else 0.
            expected = snap["B"]/(diag+lam+correction)[:, None]
            np.testing.assert_allclose(models[model_key(arm, lam)]["W"], expected, rtol=2e-13, atol=2e-13)
    dynamic = fit_dynamic_exact(snap["A"], snap["B"], 1., 2, 1, 2., .5, obs)
    for key, ridge in (("dynamic_classes", 2.), ("dynamic_trace", 4.)):
        expected = snap["B"]/(np.r_[np.full(10, .2), np.zeros(p-10)]+ridge)[:, None]
        np.testing.assert_allclose(dynamic[key]["W"], expected, rtol=2e-13, atol=2e-13)
    assert obs.counts["RFD_SVDs"] == 2 and obs.counts["head_solves"] == 34
    assert obs.counts["eigendecompositions"] == 2


def test_two_paths_and_actual_score_crossing():
    values = factorial_values(Fraction(1, 5), Fraction(2, 5), Fraction(3, 10), Fraction(9, 20))
    assert values["interaction"] == Fraction(-1, 20)
    assert values["correction_on_exact"]+values["compression_after_correction"] == values["total"]
    assert values["compression_before_correction"]+values["correction_on_fd"] == values["total"]
    out = score_edge(np.array([[2., 0.], [1.05, 1.], [0., 0.]]),
        np.array([[1.9, .1], [.9, 1.15], [0., 0.]]), np.ones(3), np.array([0, 0, 1]),
        np.array([0, 1]), np.array([True, True, False]), .2, 1e-10)
    assert out["disagreement_n"] == out["original_top_two_pair_strict_crossing_n"] == 1
    assert out["actual_score_condition_covered_n"] == out["moment_condition_covered_n"] == 1
    assert out["moment_condition_covered_disagreements"] == 0


def test_complete_selection_ties_near_optimal_set_and_policy_roundtrip(tmp_path):
    design = development_config()
    values = [Fraction(1, 5), Fraction(201, 1000), Fraction(204, 1000), Fraction(205, 1000),
              Fraction(21, 100), Fraction(21, 100), Fraction(209, 1000), Fraction(208, 1000)]
    rows = [dict(seed=seed, delay=delay, model=model_key(arm, ridge), primary_n=str(q.numerator), primary_d=str(q.denominator))
            for seed in design["seeds"] for delay in design["delays"] for arm in ARMS
            for ridge, q in zip(design["ridge_grid"], values)]
    selected = select_development(rows, design)
    assert selected["dynamic_exact_anchor"] == 10.
    assert selected["common_near_optimal_bases"] == [1., 10., 100., 1000., 10000.]
    with pytest.raises(ValueError, match="Complete development"):
        select_development(rows[1:], design)
    policy = derive_policies(selected, confirmation_config())
    assert policy["bases"] == [.001, 10.] and policy["models_per_prefix"] == 11
    selection = tmp_path/"selection.json"; selection.write_text(json.dumps(selected), encoding="utf-8")
    target = tmp_path/"protocol.json"; freeze(selection, target)
    assert load_protocol(target)["model_order"] == policy["model_order"]
    published = load_protocol()
    assert published["bases"] == [.001, 1., 10.] and published["models_per_prefix"] == 15
    assert published["principal_reference"] == "exact@10" and published["principal_candidate"] == "fd_plus_beta@1"


def toy_results(mask):
    config = dict(confirmation_config(), seeds=[1], delays=[4], primary_ages=2)
    plan = SimpleNamespace(old=np.array([0, 2]), arriving=np.array([1]), permanent=np.array([3]), arrivals={1: 0})
    truth = np.array([0, 2, 1, 3, 0, 2, 1, 3]); closed = np.array([0, 2, 1, 0, 0, 0, 1, 0])
    accepted = truth != 3; opened = np.where(accepted, closed, -1)
    people, ids = np.array([7]*4+[8]*4), np.arange(8)
    rows = []
    for episode in range(2):
        result = prediction_populations(truth, closed, opened, np.where(accepted, .1, .9), ids,
            people, mask, np.array([0, 1, 2]), plan, episode, config)
        result["stream"] = {key: 0. for key in SECONDARY}
        rows.append(dict(models={"toy": result}))
    return aggregate(rows, "toy", plan, config, dict(seed=1, delay=4)), config


def test_mask_preserves_pooled_old_value_but_makes_missing_guard_undefined():
    mask = np.ones(8, bool); mask[4] = False
    (summaries, persons), config = toy_results(mask)
    eligible = next(row for row in summaries if row["population"] == "eligible")
    assert eligible["old_accuracy"]["value"] == pytest.approx(Fraction(2, 3))
    assert eligible["old_activity_support_complete"] is False
    expanded, people = [], []
    for model in ("candidate", "reference", "mean", "dynamic_classes", "dynamic_trace"):
        for out, source in ((expanded, summaries), (people, persons)):
            for row in source:
                item = deepcopy(row); item["model"] = model
                item["primary"] = fraction_record(Fraction(3, 5) if model == "candidate" else Fraction(1, 2))
                out.append(item)
    comparisons = comparison_rows(expanded, people, dict(principal_candidate="candidate", principal_reference="reference"), config)
    row = next(r for r in comparisons if r["population"] == "eligible" and r["subject"] is None and r["reference"] == "reference")
    assert row["primary_difference"]["value"] == .1 and row["practical_marker"] is None
    assert row["practical_status"] == "UNDEFINED_REQUIRED_SUPPORT"
    mask = np.ones(8, bool); mask[6] = False
    (summaries, _), _ = toy_results(mask)
    assert next(r for r in summaries if r["population"] == "eligible")["primary"]["status"] == "NULL_REQUIRED"
    assert next(r for r in summaries if r["population"] == "full")["primary"]["value"] == 1.


def test_age_partitions_prioritize_unadmitted_and_preserve_empty_cells():
    config = dict(confirmation_config(), primary_ages=2)
    plan = SimpleNamespace(old=np.array([0, 2]), arriving=np.array([1]), permanent=np.array([3]), arrivals={1: 0})
    populations = prediction_populations(np.array([1, 1]), np.array([0, 2]), np.array([0, 2]),
        np.array([.1, .2]), np.arange(2), np.array([7, 8]), np.array([True, False]),
        np.array([0, 2]), plan, 0, config)
    cell = populations["full"]["persons"]["7"]["primary_cells"][0]
    assert cell["unadmitted"] == cell["n"] == 1 and cell["accepted_wrong"] == 0
    assert cell["H_status"] == "NULL_CONDITIONAL" and cell["Q_cell"]["value"] == 0.
    empty = populations["eligible"]["persons"]["8"]["primary_cells"][0]
    assert empty["n"] == 0 and empty["status"] == "NULL_REQUIRED"


def test_beta_strata_use_summed_counts_and_keep_zero_support_null():
    def episode(beta, n, covered):
        return dict(mechanism=dict(beta=beta), diagnostics=[dict(scope="heldout", population="eligible", subject=7,
            base=.001, edge="compression_after_correction", n=n, disagreement_n=0, accepted_disagreement_n=0,
            actual_score_condition_covered_n=covered, moment_condition_covered_n=covered,
            original_top_two_pair_strict_crossing_n=0, original_winner_any_rival_strict_crossing_n=0,
            actual_score_condition_covered_disagreements=0, moment_condition_covered_disagreements=0)])
    rows = coverage_rows([episode(0., 3, 3), episode(1., 4, 0), episode(2., 6, 1)])
    zero, positive = sorted(rows, key=lambda row: row["positive_beta"])
    assert zero["moment_coverage"] == 1. and positive["n"] == 10 and positive["moment_coverage"] == .1
    assert coverage_rows([episode(1., 0, 0)])[0]["moment_coverage"] is None


def test_public_cli_metadata_and_writer_need_no_array_loading(tmp_path, capsys):
    from factorial_readouts.cli import main
    main(["plan"])
    assert json.loads(capsys.readouterr().out)["heldout_selection"] is False
    writer = Writer(tmp_path, confirmation_config())
    writer.csv("tiny.csv", [dict(value=1, support="NULL_REQUIRED")])
    writer.json("tiny.json", dict(value=1))
    writer.scores("tiny.npz", dict(scores=np.ones((2, 2))))
    assert writer.file_bytes > 0 and writer.score_member_bytes == 32
    design = development_config(); y = np.repeat(np.arange(19), 140); v = np.repeat(np.arange(19), 12)
    small = make_schedule(y, v, design, design["seeds"][0])
    full = make_schedule(y, v, dict(design, evaluation_rows_per_class="all"), design["seeds"][0])
    assert (len(small.old), len(small.arriving), len(small.permanent)) == (3, 11, 5)
    assert len(full.evaluations[-1]) == 228
    for left, right in zip(small.queries, full.queries): np.testing.assert_array_equal(left, right)
