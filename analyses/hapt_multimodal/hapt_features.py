"""Reproduce both sensor views from the official HAPT raw archive."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from itertools import zip_longest
import json
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile

import numpy as np


MIB = 1024**2
MAX_ARCHIVE = 90 * MIB
MAX_MEMBER = 8 * MIB
MAX_METADATA = 512 * 1024
MAX_OPENED_TOTAL = 384 * MIB
MAX_LINE = 1024
MAX_ROWS = 100_000
MAX_WINDOWS = 65_536
MAX_PREPARED_NUMERICAL = 8 * MIB
WINDOW = 100
RAW_NAME = re.compile(r"(acc|gyro)_exp([0-9]{2})_user([0-9]{2})\.txt\Z")
MODALITY_COLUMNS = {"accelerometer": (0, 1, 2, 6, 7, 8, 12, 13, 14),
                    "gyroscope": (3, 4, 5, 9, 10, 11, 15, 16, 17),
                    "fused": tuple(range(18))}
PHASE_ROLES = {"development": {"train", "development"}, "confirmation": {"confirmation"}}
SIGNATURE_FIELDS = ("raw_acc", "raw_gyro", "feat_acc", "feat_gyro")


@dataclass(frozen=True)
class Span:
    subject: int
    activity: int
    start: int
    stop: int


@dataclass(frozen=True)
class Window:
    role: str
    experiment: int
    subject: int
    activity: int
    start: int
    stop: int
    digest: str
    features: np.ndarray
    raw_signatures: tuple[str, str]

    def signatures(self) -> tuple[str, str, str, str]:
        channels = (MODALITY_COLUMNS["accelerometer"], MODALITY_COLUMNS["gyroscope"])
        feature_digests = []
        for columns in channels:
            values = self.features[list(columns)].astype("<f4", copy=True)
            values[values == 0] = 0.0
            feature_digests.append(hashlib.sha256(values.tobytes()).hexdigest())
        return (*self.raw_signatures, *feature_digests)


def subject_groups() -> dict[str, frozenset[int]]:
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
    return {role: frozenset(people) for role, people in protocol["participants"].items()}


def raw_directory(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Find one unambiguous RawData directory without opening its raw members."""
    infos = archive.infolist()
    if len(infos) > 512:
        raise ValueError("Too many archive members")
    paths: dict[PurePosixPath, zipfile.ZipInfo] = {}
    lower_names: set[str] = set()
    for info in infos:
        name = info.filename.rstrip("/")
        path = PurePosixPath(name)
        if (
            not name or path.is_absolute() or "\\" in name or ":" in name
            or ".." in path.parts or path.as_posix() != name
        ):
            raise ValueError("Invalid relative archive path")
        if info.is_dir():
            continue
        normalized = name.casefold()
        if normalized in lower_names:
            raise ValueError("Ambiguous archive member")
        lower_names.add(normalized)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError("Archive contains a symbolic link")
        paths[path] = info
    labels_paths = [
        path for path in paths if path.name == "labels.txt" and path.parent.name == "RawData"
    ]
    if len(labels_paths) != 1:
        raise ValueError("Expected exactly one RawData/labels.txt")
    directory = labels_paths[0].parent
    return {path.name: info for path, info in paths.items() if path.parent == directory}


def check_member(info: zipfile.ZipInfo, maximum: int) -> None:
    if not 0 < info.file_size <= maximum:
        raise ValueError("Invalid uncompressed member size")
    if info.file_size > 150 * max(info.compress_size, 1):
        raise ValueError("Archive member compression ratio exceeds ceiling")
    if info.flag_bits & 1:
        raise ValueError("Encrypted archive members are unsupported")


def load_labels(
    archive: zipfile.ZipFile, metadata: zipfile.ZipInfo, digest: str,
) -> dict[int, list[Span]]:
    check_member(metadata, MAX_METADATA)
    with archive.open(metadata) as handle:
        content = handle.read(MAX_METADATA + 1)
    if len(content) != metadata.file_size or hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("HAPT labels metadata does not match the released digest")
    subjects: dict[int, int] = {}
    spans: dict[int, list[Span]] = defaultdict(list)
    lines = [line for line in content.decode("ascii").splitlines() if line.strip()]
    if len(lines) > 4096:
        raise ValueError("HAPT labels metadata exceeds its span bound")
    for line in lines:
        if len(line) > MAX_LINE:
            raise ValueError("HAPT labels metadata exceeds its span bound")
        experiment, subject, activity, start, stop = map(int, line.split())
        if not 1 <= experiment <= 99 or not 1 <= subject <= 30 or not 1 <= activity <= 12:
            raise ValueError("Unexpected HAPT experiment, subject or activity")
        if subjects.setdefault(experiment, subject) != subject:
            raise ValueError("Conflicting subjects in labels metadata for the same experiment")
        if not 0 <= start < stop < MAX_ROWS:
            raise ValueError("Out-of-range HAPT annotation")
        spans[experiment].append(Span(subject, activity, start, stop))
    if not spans:
        raise ValueError("Empty HAPT labels metadata")
    return dict(spans)


def admitted_experiments(
    entries: dict[str, zipfile.ZipInfo], spans: dict[int, list[Span]], phase: str,
) -> dict[int, tuple[str, zipfile.ZipInfo, zipfile.ZipInfo]]:
    """Bind filenames to labelled experiments and select only current roles."""
    groups = subject_groups()
    members: dict[int, dict[str, zipfile.ZipInfo]] = defaultdict(dict)
    for name, info in entries.items():
        match = RAW_NAME.fullmatch(name)
        if match is None:
            if name.lower().startswith(("acc_", "gyro_")):
                raise ValueError("Unexpected raw signal filename")
            continue
        kind, experiment, subject = match.group(1), int(match.group(2)), int(match.group(3))
        if experiment not in spans or spans[experiment][0].subject != subject:
            raise ValueError("Raw filename disagrees with the experiment's subject in labels metadata")
        if kind in members[experiment]:
            raise ValueError("Duplicate signal member for an experiment")
        members[experiment][kind] = info
    result: dict[int, tuple[str, zipfile.ZipInfo, zipfile.ZipInfo]] = {}
    for experiment, annotations in sorted(spans.items()):
        subject = annotations[0].subject
        role = next(role for role, group in groups.items() if subject in group)
        if role not in PHASE_ROLES[phase]:
            continue
        if set(members[experiment]) != {"acc", "gyro"}:
            raise ValueError("Both signals are required for each admitted experiment")
        acc, gyro = members[experiment]["acc"], members[experiment]["gyro"]
        check_member(acc, MAX_MEMBER)
        check_member(gyro, MAX_MEMBER)
        result[experiment] = (role, acc, gyro)
    return result


def disjoint_blocks(spans: list[Span]) -> list[Span]:
    """Use the interior valid under both inclusive index conventions."""
    blocks = []
    for index, span in enumerate(spans):
        if span.activity > 6:
            continue
        others = spans[:index] + spans[index + 1 :]
        for start in range(span.start, span.stop - WINDOW + 1, WINDOW):
            stop = start + WINDOW
            # The union of another annotation's two possible intervals is
            # [start-1, stop+1). Do not assign points in this boundary region.
            if all(other.stop < start or stop < other.start for other in others):
                blocks.append(Span(span.subject, span.activity, start, stop))
    return sorted(blocks, key=lambda span: span.start)


def bounded_lines(handle):
    while line := handle.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE:
            raise ValueError("Oversized raw line")
        yield line


def vector(line: bytes) -> tuple[float, float, float]:
    x, y, z = map(float, line.split())
    return x, y, z


def read_experiment(archive, role, experiment, members, annotated):
    blocks = disjoint_blocks(annotated)
    iterator = iter(blocks)
    block = next(iterator, None)
    raw = np.empty((WINDOW, 6), dtype="<f8")
    rows = 0
    with archive.open(members[0]) as acc, archive.open(members[1]) as gyro:
        paired = zip_longest(bounded_lines(acc), bounded_lines(gyro))
        for i, (row_acc, row_gyro) in enumerate(paired):
            if i >= MAX_ROWS or row_acc is None or row_gyro is None:
                raise ValueError("Unmatched sensor lengths or row limit exceeded")
            rows += 1
            if block is None or i < block.start:
                continue
            raw[i - block.start] = (*vector(row_acc), *vector(row_gyro))
            if i + 1 == block.stop:
                if not np.isfinite(raw).all():
                    raise ValueError("Nonfinite signal in selected block")
                raw[raw == 0.0] = 0.0
                identity = hashlib.sha256(raw.tobytes()).hexdigest()
                raw_signatures = tuple(hashlib.sha256(raw[:, part].tobytes()).hexdigest()
                                       for part in (slice(0, 3), slice(3, 6)))
                features = np.concatenate(
                    (raw.mean(axis=0), raw.std(axis=0), np.sqrt(np.mean(np.square(raw), axis=0))),
                ).astype(np.float32)
                if not np.isfinite(features).all():
                    raise ValueError("Nonfinite extracted features")
                yield Window(role, experiment, block.subject, block.activity - 1,
                             block.start, block.stop, identity, features, raw_signatures)
                block = next(iterator, None)
    if any(span.stop > rows for span in annotated):
        raise ValueError("Annotation extends outside matched signal lengths")


def extract(archive: zipfile.ZipFile, labels_digest: str, phase: str):
    paths = raw_directory(archive)
    labels = load_labels(archive, paths["labels.txt"], labels_digest)
    allowed = admitted_experiments(paths, labels, phase)
    logical_bytes = paths["labels.txt"].file_size + sum(
        acc.file_size + gyro.file_size for _, acc, gyro in allowed.values()
    )
    if not allowed or logical_bytes > MAX_OPENED_TOTAL:
        raise ValueError("Admitted raw members exceed decompression budget")
    windows: list[Window] = []
    for experiment, (role, acc, gyro) in allowed.items():
        for row in read_experiment(archive, role, experiment, (acc, gyro), labels[experiment]):
            if len(windows) >= MAX_WINDOWS:
                raise ValueError("Prepared window count exceeds ceiling")
            windows.append(row)
    return windows, {
        "admitted_experiments": len(allowed),
        "numeric_source_bytes": logical_bytes - paths["labels.txt"].file_size,
        "metadata_bytes": paths["labels.txt"].file_size,
    }


def remove_duplicate_contacts(rows: list[Window], earlier: dict[str, set[str]]):
    """Remove identical raw or model-feature contacts in either sensor view."""
    signature_rows = [row.signatures() for row in rows]
    within = [Counter(column) for column in zip(*signature_rows, strict=True)]
    if not within:
        raise ValueError("No source windows are available for contact auditing")
    same_phase, earlier_phase = [], []
    retained = []
    for row, signatures in zip(rows, signature_rows, strict=True):
        matched_within = any(within[i][sig] > 1 for i, sig in enumerate(signatures))
        matched_earlier = any(sig in earlier.get(field, ())
                              for field, sig in zip(SIGNATURE_FIELDS, signatures, strict=True))
        if matched_within:
            same_phase.append(row)
        if matched_earlier:
            earlier_phase.append(row)
        if not (matched_within or matched_earlier):
            retained.append(row)
    return retained, {field: sorted(counts) for field, counts in zip(SIGNATURE_FIELDS, within, strict=True)}, {
        "candidate_windows": len(rows), "retained_windows": len(retained),
        "excluded_any_exact_contact": len(rows) - len(retained),
        "within_phase_exact_contact_windows": len(same_phase),
        "earlier_phase_exact_contact_windows": len(earlier_phase),
    }


def require_support(rows: list[Window], phase: str) -> None:
    groups = subject_groups()
    vocabulary = set(range(6))
    seen = defaultdict(set)
    counts = Counter()
    for row in rows:
        if row.role not in PHASE_ROLES[phase] or row.subject not in groups[row.role]:
            raise ValueError("Unexpected data scope in extracted membership")
        if row.activity not in vocabulary:
            raise ValueError("Unexpected activity in extracted membership")
        seen[row.role].add(row.subject)
        counts[row.role, row.activity] += 1
        counts[row.role, row.subject, row.activity] += 1
    if any(seen[role] != groups[role] for role in PHASE_ROLES[phase]):
        raise ValueError("Extracted membership does not cover the complete scheduled cohort")
    if phase == "development" and any(counts["train", activity] < 124 for activity in vocabulary):
        raise ValueError("Insufficient fitting windows for the fixed stream design")
    if any(counts[phase, subject, activity] < 12 for subject in groups[phase] for activity in vocabulary):
        raise ValueError("Insufficient evaluation windows for an assigned subject and activity")


def write_role(directory, windows):
    directory.mkdir()
    arrays = {
        "features": np.array([w.features for w in windows], dtype=np.float32).reshape(-1, 18),
        "labels": np.array([w.activity for w in windows], dtype=np.int64),
        "subject_ids": np.array([w.subject for w in windows], dtype=np.int64),
    }
    for name, array in arrays.items():
        np.save(directory / f"{name}.npy", array, allow_pickle=False)
    with (directory / "membership.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("row", "subject", "activity", "experiment",
                         "sample_start_zero_based", "sample_stop_exclusive"))
        for i, row in enumerate(windows):
            writer.writerow((i, row.subject, row.activity, row.experiment, row.start, row.stop))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.archive.stat().st_size <= MAX_ARCHIVE or args.output.exists():
        raise ValueError("Archive exceeds its size limit or output already exists")
    with zipfile.ZipFile(args.archive) as archive:
        meta = raw_directory(archive)["labels.txt"]
        check_member(meta, MAX_METADATA)
        label_digest = hashlib.sha256(archive.read(meta)).hexdigest()
        development, _ = extract(archive, label_digest, "development")
        development, ledger, development_contacts = remove_duplicate_contacts(development, {})
        require_support(development, "development")
        confirmation, _ = extract(archive, label_digest, "confirmation")
        earlier = {key: set(signatures) for key, signatures in ledger.items()}
        confirmation, _, confirmation_contacts = remove_duplicate_contacts(confirmation, earlier)
        require_support(confirmation, "confirmation")
    all_windows = development + confirmation
    if len(all_windows) * (18 * 4 + 2 * 8) > MAX_PREPARED_NUMERICAL:
        raise ValueError("Prepared numeric output exceeds its ceiling")
    args.output.mkdir(exist_ok=False)
    for role in ("train", "development", "confirmation"):
        write_role(args.output / role, [row for row in all_windows if row.role == role])
    report = {"development": development_contacts, "confirmation": confirmation_contacts}
    (args.output / "contacts.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


