"""Non-pickled split arrays with a public, portable DSADS schema."""
from pathlib import Path
import numpy as np
from .numerics import require


def public_error(error, data_path, output_path):
    message = str(error)
    for path, label in ((data_path, "<data>"), (output_path, "<output>")):
        message = message.replace(str(Path(path).resolve()), label).replace(str(path), label)
    return message


def _split(data_path, split, expected_rows, expected_subjects, observer, with_mask=False):
    base = Path(data_path)
    names = ["features", "labels", "subject_ids"]+(["eligible_mask"] if with_mask else [])
    arrays, schema = [], []
    for name in names:
        relative = f"{split}/{name}.npy"; path = base/relative
        require(path.is_file(), "Missing split array: "+relative)
        a = np.load(path, allow_pickle=False, mmap_mode="r")
        observer.add("split_array_loads")
        observer.work_bytes["input_file_bytes"] += path.stat().st_size
        observer.work_bytes["input_numeric_payload_bytes"] += a.nbytes
        require(np.isfinite(a).all(), "Nonfinite split array: "+relative)
        expected_dtype = "bool" if name == "eligible_mask" else "int64" if name != "features" else "float32"
        require(str(a.dtype) == expected_dtype, "Incorrect dtype: "+relative)
        require(a.shape == ((expected_rows, 135) if name == "features" else (expected_rows,)),
                "Incorrect shape: "+relative)
        arrays.append(a)
        schema.append(dict(array=relative, shape=list(a.shape), dtype=str(a.dtype), numeric_bytes=a.nbytes))
    features, labels, subjects = arrays[:3]
    require(np.array_equal(np.unique(labels), np.arange(19))
            and set(map(int, np.unique(subjects))) == set(expected_subjects), "Complete label/person vocabulary")
    for subject in expected_subjects:
        for activity in range(19):
            require(int(np.sum((subjects == subject) & (labels == activity))) == 60,
                    "Every person/activity must retain all 60 full rows")
    return arrays, schema


def load_development(data_path, design, observer):
    train, a = _split(data_path, "train", 4560, [1, 2, 3, 4], observer)
    development, b = _split(data_path, "development", 2280, [5, 6], observer)
    X, y, _ = train; V, v, subjects = development
    require(sum(r["numeric_bytes"] for r in a+b) <= design["max_input_payload_bytes"], "Input payload ceiling")
    return X, y, V, v, subjects, dict(dataset="DSADS", phase="development", arrays=a+b)


def load_confirmation(data_path, config, observer):
    train, a = _split(data_path, "train", 4560, [1, 2, 3, 4], observer)
    confirmation, b = _split(data_path, "confirmation", 2280, [7, 8], observer, with_mask=True)
    X, y, _ = train; V, v, subjects, eligible = confirmation
    require(sum(r["numeric_bytes"] for r in a+b) <= config["max_input_payload_bytes"], "Input payload ceiling")
    support = []
    for subject in (7, 8):
        for activity in range(19):
            selected = (subjects == subject) & (v == activity)
            n = int(np.sum(selected & eligible))
            support.append(dict(subject=subject, activity=activity, full_n=60, eligible_n=n,
                                status="OBSERVED" if n else "NULL_REQUIRED"))
    return X, y, V, v, subjects, eligible, support, dict(dataset="DSADS", phase="confirmation", arrays=a+b)
