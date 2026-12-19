"""Exercise the public HAPT runner's receipt with in-memory synthetic inputs."""
import json

import numpy as np
import pytest

from analyses.hapt_multimodal.hapt_readouts import FOUR, run


@pytest.mark.parametrize("solve_limit", [100, 1])
def test_hapt_receipt_records_completion_and_preserves_failure(tmp_path, solve_limit):
    design = {
        "classes": 4, "old": 2, "arriving": 1, "width": 32,
        "episodes": 5, "ages": 3, "rows_per_class": 4,
        "warm_fit": 2, "warm_cal": 2, "panel_per_subject_class": 3,
        "queries_cap": 8, "calibration_capacity": 16, "state_cap": 2359296,
        "max_seconds": 20, "max_solves": solve_limit, "max_svds": 1000,
        "arrivals": [1], "seeds": [712], "delays": [1], "bases": [10.0],
        "monitored_modality": "acc",
    }
    rng = np.random.default_rng(17)
    train_labels = np.repeat(np.arange(4), 24)
    eval_labels = np.repeat(np.arange(4), 3)
    data = (
        rng.normal(size=(len(train_labels), 18)).astype(np.float32),
        train_labels,
        np.ones(len(train_labels), dtype=np.int64),
        rng.normal(size=(len(eval_labels), 18)).astype(np.float32),
        eval_labels,
        np.full(len(eval_labels), 2, dtype=np.int64),
    )

    output = tmp_path / "run"
    if solve_limit == 1:
        with pytest.raises(ValueError, match="Work limit: head_solve_attempts"):
            run(data, design, output)
        status = "failed"
    else:
        run(data, design, output)
        records = [
            json.loads(line)
            for line in (output / "conditions.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert [row["arm"] for row in records] == list(FOUR)
        status = "completed"

    receipt = json.loads((output / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == status
    assert receipt["phase"] == "development"
    assert receipt["modality"] == "acc"
    assert receipt["work_counts"]["head_solves"] > 0
    assert receipt["output_bytes"] == (output / "conditions.jsonl").stat().st_size
