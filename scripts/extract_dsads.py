"""Extract fixed DSADS inputs in separate development and confirmation stages.

Supply the official local ZIP explicitly. This program performs no download
and trains no model. Content digests are internal lookup keys only.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import time
import zipfile

for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np

SOURCE = "https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities"
DOWNLOAD = "https://archive.ics.uci.edu/static/public/256/daily%2Band%2Bsports%2Bactivities.zip"
DOI = "10.24432/C5C59F"
MEMBERSHIP_FIELDS = ["official_row_id", "activity", "label", "subject_id", "segment_id", "split",
                     "source_row_within_split", "exported_row_within_split", "excluded_input_collision",
                     "exclusion_reason", "feature_file", "label_file", "subject_id_file"]
CONFIRMATION_FIELDS = ["full_row_index", "official_row_id", "activity", "label", "subject_id", "segment_id",
                       "raw_exact_development_match", "feature_exact_development_match", "eligible",
                       "exclusion_reason", "raw_matching_development_count", "feature_matching_development_count"]


def member_names(people):
    return [f"data/a{a:02d}/p{p}/s{s:02d}.txt" for a in range(1, 20)
            for p in people for s in range(1, 61)]


def identifiers(name):
    parts = name.split("/")
    return int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:3])


def statistical_feature(raw):
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (125, 45) or not np.isfinite(raw).all():
        raise ValueError("Each segment must contain finite values with shape (125,45)")
    value = np.concatenate((raw.mean(axis=0), raw.std(axis=0, ddof=0),
                            np.sqrt(np.square(raw).mean(axis=0)))).astype(np.float32)
    if not np.isfinite(value).all():
        raise ValueError("The fixed statistical feature is nonfinite")
    return value


def canonical(value, dtype):
    copied = np.array(value, dtype=dtype, order="C", copy=True)
    copied[copied == 0] = 0
    return copied.tobytes(order="C")


def describe_segment(payload):
    if len(payload.splitlines()) != 125:
        raise ValueError("A source segment must contain exactly 125 lines")
    raw = np.loadtxt(io.BytesIO(payload), dtype=np.float64, delimiter=",", comments=None)
    feature = statistical_feature(raw)
    return feature, canonical(raw, "<f8"), canonical(feature, "<f4")


class ExactReference:
    """Hash-assisted exact numeric equality, including signed-zero normalization."""
    def __init__(self):
        self.raw, self.features = {}, {}

    @staticmethod
    def add_one(mapping, value, name):
        key = hashlib.sha256(value).digest()
        if key not in mapping:
            mapping[key] = [value, []]
        if mapping[key][0] != value:
            raise RuntimeError("A content-key hit failed exact byte equality")
        mapping[key][1].append(name)

    def add(self, raw, feature, name):
        self.add_one(self.raw, raw, name)
        self.add_one(self.features, feature, name)

    @staticmethod
    def find(mapping, value):
        record = mapping.get(hashlib.sha256(value).digest())
        if record is None:
            return []
        if record[0] != value:
            raise RuntimeError("A content-key hit failed exact byte equality")
        return record[1]

    def matches(self, raw, feature):
        return self.find(self.raw, raw), self.find(self.features, feature)


class Segments:
    def __init__(self, path, max_bytes):
        self.archive = zipfile.ZipFile(path, "r")
        self.max_bytes, self.bytes_read, self.members_read = max_bytes, 0, 0
        self.features_computed = 0
        infos = self.archive.infolist()
        all_names = [r.filename for r in infos]
        expected = set(member_names(range(1, 9)))
        self.allowed_names = {tuple(range(1, 7)): set(member_names(range(1, 7))),
                              (7, 8): set(member_names((7, 8)))}
        if len(all_names) != len(set(all_names)) or len(all_names) != len({n.casefold() for n in all_names}):
            raise ValueError("Duplicate or case-colliding source member names")
        if {r.filename for r in infos if not r.is_dir()} != expected:
            raise ValueError("The ZIP must contain the complete official 9120-segment file set")
        for name in expected:
            info = self.archive.getinfo(name)
            if info.flag_bits & 1 or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                raise ValueError("Unsupported source compression or encryption")
            if not 0 < info.file_size <= 256 * 1024:
                raise ValueError("Unexpected source segment size")

    def read(self, name, allowed_people):
        if name not in self.allowed_names.get(tuple(allowed_people), set()):
            raise PermissionError("This stage cannot open the requested person's segment")
        extent = self.archive.getinfo(name).file_size
        if self.bytes_read + extent > self.max_bytes:
            raise RuntimeError("Uncompressed source-byte limit exceeded")
        with self.archive.open(name, "r") as inp:
            value = inp.read(extent + 1)
        self.bytes_read += len(value)
        self.members_read += 1
        if len(value) != extent:
            raise ValueError("Incomplete source segment")
        return value

    def close(self):
        self.archive.close()


def development_inputs(segments):
    train_reference, all_development_reference = ExactReference(), ExactReference()
    arrays = {"train": [[], [], []], "development": [[], [], []]}
    membership, support = [], Counter()
    for split, people in (("train", range(1, 5)), ("development", (5, 6))):
        for index, name in enumerate(member_names(people)):
            feature, raw_bytes, feature_bytes = describe_segment(segments.read(name, range(1, 7)))
            segments.features_computed += 1
            raw_match, feature_match = train_reference.matches(raw_bytes, feature_bytes) if split == "development" else ([], [])
            excluded = bool(raw_match or feature_match)
            reasons = (["raw_exact_to_train"] if raw_match else []) + (["feature_exact_to_train"] if feature_match else [])
            activity, subject, segment = identifiers(name)
            exported = "" if excluded else len(arrays[split][0])
            if not excluded:
                arrays[split][0].append(feature)
                arrays[split][1].append(activity - 1)
                arrays[split][2].append(subject)
                support[(split, activity, subject)] += 1
            if split == "train":
                train_reference.add(raw_bytes, feature_bytes, name)
            # Every development-source row is retained in this comparison,
            # including the development rows excluded from exported arrays.
            all_development_reference.add(raw_bytes, feature_bytes, name)
            membership.append(dict(zip(MEMBERSHIP_FIELDS, [name, activity, activity - 1, subject, segment, split,
                index, exported, excluded, "|".join(reasons), f"{split}/features.npy",
                f"{split}/labels.npy", f"{split}/subject_ids.npy"])))
    for activity in range(1, 20):
        for subject in (5, 6):
            if support[("development", activity, subject)] < 8:
                raise RuntimeError("Fewer than eight retained development segments in an activity/person group")
    converted = {split: {"features": np.stack(parts[0]).astype(np.float32),
                         "labels": np.asarray(parts[1], dtype=np.int64),
                         "subject_ids": np.asarray(parts[2], dtype=np.int64)} for split, parts in arrays.items()}
    membership.sort(key=lambda r: (r["activity"], r["subject_id"], r["segment_id"]))
    return converted, membership, all_development_reference


def confirmation_inputs(segments, reference):
    X, y, subjects, eligible, membership = [], [], [], [], []
    support = Counter()
    for index, name in enumerate(member_names((7, 8))):
        feature, raw_bytes, feature_bytes = describe_segment(segments.read(name, (7, 8)))
        segments.features_computed += 1
        raw_match, feature_match = reference.matches(raw_bytes, feature_bytes)
        keep = not (raw_match or feature_match)
        activity, subject, segment = identifiers(name)
        X.append(feature); y.append(activity - 1); subjects.append(subject); eligible.append(keep)
        reasons = (["raw_exact_to_development"] if raw_match else []) + (["feature_exact_to_development"] if feature_match else [])
        membership.append(dict(zip(CONFIRMATION_FIELDS, [index, name, activity, activity - 1, subject, segment,
            bool(raw_match), bool(feature_match), keep, "|".join(reasons), len(raw_match), len(feature_match)])))
        support[(activity, subject, "full")] += 1
        support[(activity, subject, "eligible")] += int(keep)
    arrays = {"features": np.stack(X).astype(np.float32), "labels": np.asarray(y, dtype=np.int64),
              "subject_ids": np.asarray(subjects, dtype=np.int64), "eligible_mask": np.asarray(eligible, dtype=np.bool_)}
    groups = [{"activity": a, "label": a - 1, "subject_id": p, "full_support": support[(a, p, "full")],
               "eligible_support": support[(a, p, "eligible")], "zero_support_NULL_required": support[(a, p, "eligible")] == 0,
               "required_group": True} for a in range(1, 20) for p in (7, 8)]
    return arrays, membership, groups


def write_csv(path, records, fields):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(records)


def write_arrays(directory, arrays):
    directory.mkdir()
    for name, value in arrays.items():
        with (directory / f"{name}.npy").open("xb") as out:
            np.save(out, value, allow_pickle=False)


def check_existing(directory, arrays):
    for name, expected in arrays.items():
        with (directory / f"{name}.npy").open("rb") as inp:
            found = np.load(inp, allow_pickle=False)
        if found.dtype != expected.dtype or found.shape != expected.shape or not np.array_equal(found, expected):
            raise ValueError("Existing development arrays differ from this official ZIP or numerical feature implementation")


def header(path):
    with path.open("rb") as f:
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(f) if version == (1, 0)
                                 else np.lib.format.read_array_header_2_0(f))
    return {"path": path.name, "shape": list(shape), "dtype": dtype.str, "bytes": path.stat().st_size}


def write_manifest(output):
    manifest = {"schema": "dsads-statistical-features-v1", "dataset": "Daily and Sports Activities",
        "source_url": SOURCE, "source_doi": DOI, "official_zip_url": DOWNLOAD,
        "data_license": "CC BY 4.0", "activities": 19, "raw_segment_shape": [125, 45],
        "feature_dimension": 135, "feature_definition": "float64 axis mean45, std45(ddof0), RMS45; concatenate and cast once to float32",
        "row_order": "Activity, subject, segment ascending within each split; source member IDs preserved",
        "partitions": {}, "exact_contact_rule": {
            "development": "Exclude persons5/6 rows whose raw tensor or feature exactly equals any persons1..4 row",
            "confirmation": "Full persons7/8 arrays plus eligible_mask; True iff neither raw nor feature equals any of all 6840 persons1..6 source rows, including excluded development rows",
            "equality": "Exact canonical numeric equality with signed-zero normalization; internal content keys are checked by byte equality",
            "near_duplicates_audited": False},
        "model_interface": "Train remains persons1..4. The confirmation mask changes metric support only; full and masked views use the same predictions and thresholds."}
    for split, people in (("train", [1, 2, 3, 4]), ("development", [5, 6]), ("confirmation", [7, 8])):
        directory = output / split
        if directory.is_dir():
            files = [header(directory / f"{name}.npy") for name in ("features", "labels", "subject_ids")]
            if split == "confirmation": files.append(header(directory / "eligible_mask.npy"))
            for file in files: file["path"] = f"{split}/{file['path']}"
            manifest["partitions"][split] = {"subject_ids": people, "rows": files[0]["shape"][0], "files": files}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "confirmation"))
    parser.add_argument("--zip", required=True, type=Path, help="Official local DSADS ZIP")
    parser.add_argument("--output", required=True, type=Path, help="Dataset directory, such as data/dsads")
    parser.add_argument("--max-uncompressed-bytes", type=int, default=768 * 1024**2)
    args = parser.parse_args()
    output = args.output
    cost_path = output / f"extraction_costs_{args.stage}.json"
    if cost_path.exists(): raise FileExistsError("This stage already has a processing receipt; use a fresh output")
    if args.max_uncompressed_bytes <= 0: raise ValueError("Positive input-byte limit required")
    if args.stage == "development" and any((output / s).exists() for s in ("train", "development", "confirmation")):
        raise FileExistsError("Choose a fresh output for development extraction")
    if args.stage == "confirmation" and ((output / "confirmation").exists() or not all((output / s).is_dir() for s in ("train", "development"))):
        raise FileExistsError("Confirmation requires existing train/development directories and a new confirmation directory")
    output.mkdir(parents=True, exist_ok=True)
    started, cpu = time.perf_counter(), time.process_time()
    segments, status, error = None, "incomplete", None
    try:
        segments = Segments(args.zip, args.max_uncompressed_bytes)
        development, membership, reference = development_inputs(segments)
        if args.stage == "development":
            for split in ("train", "development"): write_arrays(output / split, development[split])
            write_csv(output / "development_membership.csv", membership, MEMBERSHIP_FIELDS)
        else:
            # Rebuild all development reference inputs. No digest cache or
            # external execution record is needed for this separate invocation.
            for split in ("train", "development"): check_existing(output / split, development[split])
            confirmation, membership, support = confirmation_inputs(segments, reference)
            write_arrays(output / "confirmation", confirmation)
            write_csv(output / "confirmation_membership.csv", membership, CONFIRMATION_FIELDS)
            write_csv(output / "confirmation_support.csv", support, list(support[0]))
        write_manifest(output)
        status = "complete"
        print(json.dumps({"stage": args.stage, "segments_processed": segments.features_computed, "model_fits": 0}))
    except BaseException as exception:
        error = type(exception).__name__
        raise
    finally:
        costs = {"stage": args.stage, "status": status, "error_type": error,
                 "wall_seconds": time.perf_counter() - started,
                 "CPU_seconds": time.process_time() - cpu, "uncompressed_source_bytes_read": segments.bytes_read if segments else 0,
                 "source_segments_read": segments.members_read if segments else 0,
                 "segments_parsed_and_fixed_features_computed": segments.features_computed if segments else 0,
                 "NumPy_version": np.__version__, "network_requests": 0, "model_fits": 0,
                 "confirmation_members_read": max(0, segments.members_read - 6840) if segments and args.stage == "confirmation" else 0,
                 "scope": "This invocation recomputes the listed fixed features; confirmation also rebuilds all development reference inputs"}
        cost_path.write_text(json.dumps(costs, indent=2) + "\n", encoding="utf-8")
        if segments: segments.close()


if __name__ == "__main__":
    main()
