from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from delayed_readouts.analysis import select_ridges, summarize
from delayed_readouts.data import safe_extract, esc_metadata, esc_group_overlaps, extract
from delayed_readouts.heads import ReplayHead, ShiftedReplayHead, RobustFDHead, TraceWardHead
from delayed_readouts.protocol import schedule
from delayed_readouts.moments import Moments
from delayed_readouts.stream import Observer, initialize, load_features, step, validate_config, array_payload_bytes


PROJECT_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return json.loads((PROJECT_DIR / "configs/smoke.json").read_text())


@pytest.fixture
def arrays(config):
    rng = np.random.default_rng(29)
    y = np.repeat(np.arange(10, dtype=np.int64), 32)
    v = np.repeat(np.arange(10, dtype=np.int64), 8)
    return rng.normal(size=(320, 6)).astype(np.float32), y, rng.normal(size=(80, 6)).astype(np.float32), v


def test_exact_head_matches_class_balanced_ridge():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(24, 6)).astype(np.float32)
    y = np.repeat(np.arange(4, dtype=np.int64), 6)
    classes = np.arange(4, dtype=np.int64)
    head = ReplayHead.create(71, 32, 6, 8)
    head.ridge = .1
    observer = Observer(60)
    head.update(X, y, classes, observer, 32)
    phi = np.maximum(X.astype(np.float64) @ head.projection.T, 0)
    A = .1 * np.eye(32)
    H = []
    for label in classes:
        selected = phi[y == label]
        A += selected.T @ selected / len(selected)
        H.append(selected.mean(0))
    np.testing.assert_allclose(head.weight[:, :4], np.linalg.solve(A, np.asarray(H).T), rtol=1e-9, atol=1e-10)


def test_shadow_and_incremental_corrections_match():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(28, 6)).astype(np.float32)
    y = np.repeat(np.arange(4, dtype=np.int64), 7)
    classes = np.arange(4, dtype=np.int64)
    shifted = ShiftedReplayHead.create(71, 32, 6, 8)
    compact = RobustFDHead.create(71, 32, 6, 8)
    observer = Observer(60)
    left = shifted.update(X, y, classes, observer, 32)
    right = compact.update(X, y, classes, observer, 32)
    np.testing.assert_allclose(left["isotropic_shift"], right["isotropic_shift"], rtol=1e-12, atol=1e-12)
    assert left["RFD_class_alpha"] == pytest.approx(right["RFD_class_alpha"])
    assert left["actual_shadow_SVDs"] == right["actual_incremental_SVDs"] == 12


def test_ward_mass_and_sse_are_preserved():
    rng = np.random.default_rng(1)
    head = TraceWardHead.create(71, 32, 6, 8)
    X = rng.normal(size=(28, 6)).astype(np.float32)
    y = np.repeat(np.arange(4, dtype=np.int64), 7)
    result = head.update(X, y, np.arange(4), Observer(60), 32)
    np.testing.assert_array_equal(head.stats.masses[:4].sum(1), np.repeat(7, 4))
    assert result["actual_merges"] == 12
    assert result["corrected_trace_gap"] == pytest.approx(0, abs=1e-10)


def test_due_first_and_calibration_do_not_fit_early(config, arrays):
    X, y, V, v = arrays
    plan = schedule(y, v, config, "synthetic", 71)
    state = initialize(X, plan, dict(config, train_labels=y), 71, 2, "exact_replay", .001)
    observer = Observer(60)
    first = step(state, X, y, V, v, plan, config, 2, 0, observer)
    weight = state.head.weight.copy()
    second = step(state, X, y, V, v, plan, config, 2, 1, observer)
    assert first["head_update"]["positive_TRAIN_rows"] == len(plan.warm_train)
    assert second["head_update"]["actual_solves"] == 0
    assert second["received_labels"] == []
    np.testing.assert_array_equal(weight, state.head.weight)
    third = step(state, X, y, V, v, plan, config, 2, 2, observer)
    assert {r["id"] for r in third["received_labels"]} == set(plan.queries[0])
    cal_ids = set(plan.calibration_queries[0])
    assert not (set(third["train_ids"]) & cal_ids)


def test_schedule_never_reuses_training_rows(config, arrays):
    _, y, _, v = arrays
    plan = schedule(y, v, config, "synthetic", 71)
    ids = np.concatenate((plan.warm_train, plan.warm_calibration, *plan.streams))
    assert len(ids) == len(np.unique(ids))
    assert set(plan.old).isdisjoint(plan.arriving)
    assert set(plan.permanent).isdisjoint(np.r_[plan.old, plan.arriving])


def test_moments_more_than_five_classes_in_separate_batches():
    rng = np.random.default_rng(17)
    X = rng.normal(size=(32, 3))
    y = np.repeat(np.arange(8), 4)
    moments = Moments.empty(3, .1, 1e-4, class_capacity=10)
    for ids in (np.arange(0, len(y), 2), np.arange(1, len(y), 2)):
        moments.update(X[ids], y[ids])
    assert moments.means.shape == (10, 3)
    assert sorted(moments.labels[moments.counts > 0]) == list(range(8))
    for label in range(8):
        position = np.flatnonzero(moments.labels == label)[0]
        assert moments.counts[position] == 4
        np.testing.assert_allclose(moments.means[position], X[y == label].mean(0), atol=1e-14)
    expected_scatter = sum(((X[y == label] - X[y == label].mean(0)) ** 2).sum(0)
                           for label in range(8))
    np.testing.assert_allclose(moments.within_scatter, expected_scatter, atol=1e-12)


def test_moments_capacity_exhaustion_is_rejected_before_mutation():
    moments = Moments.empty(2, .1, 1e-4, class_capacity=6)
    with pytest.raises(ValueError, match="More admitted classes"):
        moments.update(np.ones((7, 2)), np.arange(7))
    assert not moments.counts.any()
    assert np.all(moments.labels == -1)
    assert not moments.means.any() and not moments.within_scatter.any()


def test_thirty_class_protocol_allocates_and_counts_full_moment_capacity(config):
    config.update(classes=30, queries_per_episode={"synthetic": 12})
    validate_config(config)
    rng = np.random.default_rng(37)
    y = np.repeat(np.arange(30, dtype=np.int64), 32)
    v = np.repeat(np.arange(30, dtype=np.int64), 8)
    X = rng.normal(size=(len(y), config["dimensions"])).astype(np.float32)
    V = rng.normal(size=(len(v), config["dimensions"])).astype(np.float32)
    plan = schedule(y, v, config, "synthetic", 71)
    state = initialize(X, plan, dict(config, train_labels=y), 71, 2, "exact_replay", .001)
    capacity = len(plan.old) + len(plan.arriving)
    assert capacity == 24 and len(plan.old) == 6
    assert state.moments.means.shape == (capacity, config["dimensions"])
    assert array_payload_bytes(state.moments) == capacity * (16 + 8 * config["dimensions"]) + 8 * config["dimensions"]
    observer = Observer(60)
    rows = [step(state, X, y, V, v, plan, config, 2, episode, observer)
            for episode in range(config["episodes"])]
    assert len(rows[0]["known_classes"]) == 6
    assert 6 <= len(state.known) <= capacity
    assert rows[-1]["state_array_bytes"] >= array_payload_bytes(state.moments)


def test_test_arrays_are_not_decoded(tmp_path, config, arrays):
    X, y, V, v = arrays
    path = tmp_path / "features.npz"
    np.savez(path, X_train=X, y_train=y, X_val=V, y_val=v,
             X_test=np.asarray([{"untrusted": "not decoded"}], dtype=object))
    actual = load_features(path, config)
    np.testing.assert_array_equal(actual[0], X)


def test_nonfinite_features_rejected(tmp_path, config, arrays):
    X, y, V, v = arrays
    X[0, 0] = np.nan
    path = tmp_path / "features.npz"
    np.savez(path, X_train=X, y_train=y, X_val=V, y_val=v)
    with pytest.raises(ValueError, match="values"):
        load_features(path, config)


def test_expanded_features_match_bundle_and_ignore_unused_test(tmp_path, config, arrays):
    X, y, V, v = arrays
    bundle = tmp_path / "features.npz"
    np.savez(bundle, X_train=X, y_train=y, X_val=V, y_val=v)
    expanded = tmp_path / "expanded"
    for split, features, labels in (("train", X, y), ("validation", V, v)):
        target = expanded / split
        target.mkdir(parents=True)
        np.save(target / "features.npy", features, allow_pickle=False)
        np.save(target / "labels.npy", labels, allow_pickle=False)
    # An unrelated object array must remain unopened.
    np.save(expanded / "test.npy", np.asarray([{"unused": True}], dtype=object))
    for actual, expected in zip(load_features(expanded, config), load_features(bundle, config)):
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype


def test_expanded_nonfinite_features_rejected(tmp_path, config, arrays):
    X, y, V, v = arrays
    X[0, 0] = np.inf
    for split, features, labels in (("train", X, y), ("validation", V, v)):
        target = tmp_path / split
        target.mkdir()
        np.save(target / "features.npy", features, allow_pickle=False)
        np.save(target / "labels.npy", labels, allow_pickle=False)
    with pytest.raises(ValueError, match="values"):
        load_features(tmp_path, config)


def test_incomplete_expanded_features_rejected(tmp_path, config, arrays):
    (tmp_path / "train").mkdir()
    np.save(tmp_path / "train/features.npy", arrays[0], allow_pickle=False)
    with pytest.raises(FileNotFoundError):
        load_features(tmp_path, config)


@pytest.mark.parametrize("member", ["../escape.txt", "..\\escape.txt", "C:/escape.txt", "/escape.txt"])
def test_archive_traversal_rejected(tmp_path, member):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr(member, "no")
    with pytest.raises(ValueError, match="Unsafe"):
        safe_extract(archive, tmp_path / "raw")
    assert not (tmp_path / "escape.txt").exists()


def test_archive_conflicting_portable_names_rejected(tmp_path):
    archive = tmp_path / "case_conflict.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("data/A.txt", "one")
        stream.writestr("data/a.txt", "two")
    with pytest.raises(ValueError, match="Conflicting"):
        safe_extract(archive, tmp_path / "raw")
    assert not (tmp_path / "raw").exists()


def test_audio_cross_fold_recording_group_rejected(tmp_path):
    import csv
    metadata = tmp_path / "meta/esc50.csv"
    metadata.parent.mkdir()
    rows = [dict(filename=f"{i}.wav", target=i % 50, fold=i // 400 + 1, src_file=f"source_{i}")
            for i in range(2000)]
    rows[1200]["src_file"] = rows[0]["src_file"]
    with metadata.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="training and validation folds"):
        esc_metadata(tmp_path)


def test_unused_test_group_overlap_is_disclosed_not_a_training_leak(tmp_path):
    import csv
    metadata = tmp_path / "meta/esc50.csv"
    metadata.parent.mkdir()
    rows = [dict(filename=f"{i}.wav", target=i % 50, fold=i // 400 + 1, src_file=f"source_{i}")
            for i in range(2000)]
    rows[1600]["src_file"] = rows[1200]["src_file"]
    with metadata.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _, actual = esc_metadata(tmp_path)
    assert esc_group_overlaps(actual) == dict(train_validation=0, train_test=0, validation_test=1)


def test_audio_test_payload_request_fails_before_any_file_or_encoder_read(tmp_path):
    with pytest.raises(ValueError, match="opaque"):
        extract("esc50_ast", tmp_path / "absent_raw", tmp_path / "absent_model",
                tmp_path / "not_written.npz", include_test=True)
    assert not (tmp_path / "not_written.npz").exists()


def test_audio_decoding_resamples_finite_waveform():
    import io
    from scipy.io import wavfile
    from delayed_readouts.encoders import _decode_esc50_waveform
    payload = io.BytesIO()
    wavfile.write(payload, 8000, np.arange(80, dtype=np.int16) * 100)
    decoded = _decode_esc50_waveform(payload.getvalue())
    assert decoded.dtype == np.float32 and decoded.shape == (160,)
    assert np.isfinite(decoded).all() and np.max(np.abs(decoded)) < 1


@pytest.mark.parametrize("wave,expected", [
    (np.asarray([[16384, -16384], [8192, 8192]], dtype=np.int16), [0., .25]),
    (np.asarray([0, 128, 255], dtype=np.uint8), [-1., 0., 127 / 128]),
])
def test_pcm_channel_average_uses_normalized_samples(wave, expected):
    import io
    from scipy.io import wavfile
    from delayed_readouts.encoders import _decode_esc50_waveform
    payload = io.BytesIO()
    wavfile.write(payload, 16000, wave)
    np.testing.assert_allclose(_decode_esc50_waveform(payload.getvalue()), expected, atol=1e-7)


def test_selection_ignores_evaluation_outcomes_and_breaks_exact_ties(config):
    config.update(seeds=[1, 2, 3, 4], delays=[4, 8], arms=["exact_replay"],
                  ridge_grid=[.1, 1.0], selection_seed_indices=[0, 1], evaluation_seed_indices=[2, 3])
    rows = []
    for seed in config["seeds"]:
        for delay in config["delays"]:
            for ridge in config["ridge_grid"]:
                value = Fraction(1, 3) if seed < 3 else Fraction(int(ridge == 1), 1)
                rows.append(dict(seed=seed, delay=delay, arm="exact_replay", ridge=ridge,
                                 primary_numerator=value.numerator, primary_denominator=value.denominator))
    assert select_ridges(rows, config)[0]["ridge"] == .1


def test_incomplete_primary_window_rejected(config):
    config["episodes"] = 19
    with pytest.raises(ValueError, match="observation window"):
        validate_config(config)


def test_incomplete_run_cannot_be_summarized(tmp_path):
    with pytest.raises(ValueError, match="complete runs"):
        summarize(tmp_path)


def test_completion_marker_does_not_override_incomplete_status(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "completion.json").write_text(json.dumps(dict(status="incomplete", cells=4)))
    with pytest.raises(ValueError, match="complete runs"):
        summarize(tmp_path)


@pytest.mark.parametrize("change", [
    {"ridge_grid": []}, {"arms": []}, {"delays": [2, 2]},
    {"selection_seed_indices": [0], "evaluation_seed_indices": [0]},
    {"evaluation_seed_indices": [1]}, {"arrival_episodes": [2, 2, 8]},
])
def test_invalid_grids_and_seed_roles_fail_before_running(config, change):
    config.update(change)
    with pytest.raises(ValueError):
        validate_config(config)


def test_cli_end_to_end_and_no_overwrite(tmp_path):
    output = tmp_path / "smoke"
    command = [sys.executable, "-m", "delayed_readouts", "smoke", "--output", str(output)]
    subprocess.run(command, cwd=PROJECT_DIR, check=True, capture_output=True, timeout=90)
    with (output / "run/summary.csv").open() as stream:
        import csv
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert all(int(r["primary_denominator"]) > 0 for r in rows)
    assert len(list((output / "run").glob("seed_*/model.npz"))) == 4
    repeat = subprocess.run(command, cwd=PROJECT_DIR, capture_output=True, timeout=30)
    assert repeat.returncode != 0
    computation = next((output / "run").glob("seed_*/computation.json"))
    wrong = json.loads(computation.read_text())
    wrong["seed"] = 999
    computation.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="declared grid"):
        summarize(output / "run")


def test_plan_has_no_execution(tmp_path):
    process = subprocess.run([sys.executable, "-m", "delayed_readouts", "plan", "--config", "configs/cifar100_matched.json"],
                             cwd=PROJECT_DIR, check=True, capture_output=True, text=True, timeout=30)
    result = json.loads(process.stdout)
    assert result["cells"] == 32
    assert result["executes"] is False and result["downloads"] is False


@pytest.mark.parametrize("requested,effective", [(16, 4), (3, 1)])
def test_audio_extraction_records_actual_batch_size(tmp_path, monkeypatch, requested, effective):
    from delayed_readouts import data
    import importlib.metadata

    rows = [dict(fold=str(fold), target="0", filename=f"fold{fold}.wav", src_file=f"source{fold}")
            for fold in (1, 4, 5)]
    monkeypatch.setattr(data, "esc_metadata", lambda root: (root, rows))
    calls = []
    def encode(selected, root, model, device, batch):
        calls.append((tuple(int(row["fold"]) for row in selected), batch))
        return np.zeros((len(selected), 3), np.float32)
    monkeypatch.setattr(data, "audio_features", encode)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "synthetic-test")
    model = tmp_path / "model"
    model.mkdir()
    output = tmp_path / "audio.npz"
    data.extract("esc50_ast", tmp_path, model, output, batch_size=requested)
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert calls == [((1,), effective), ((4,), effective)]
    assert metadata["batch_size"] == effective
    assert metadata["requested_batch_size"] == requested
    assert metadata["includes_official_test"] is False
