"""Extract non-overlapping phone gyroscope windows from the official WISDM archive."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, TemporaryFile
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
PREFIX = "wisdm-dataset/raw/phone/gyro/"
ROLES = ("fit", "development", "held")
COLUMNS = ("subject", "activity", "first_line", "last_line", "first_timestamp_ns", "last_timestamp_ns")


@contextmanager
def sensor_archive(path):
    with ZipFile(path) as outer:
        if any(name.startswith(PREFIX) for name in outer.namelist()):
            yield outer
            return
        nested = [n for n in outer.namelist() if n.rsplit("/", 1)[-1] == "wisdm-dataset.zip"]
        if len(nested) != 1:
            raise ValueError("Expected the original WISDM archive or its nested wisdm-dataset.zip")
        with outer.open(nested[0]) as member, TemporaryFile() as copy:
            shutil.copyfileobj(member, copy)
            copy.seek(0)
            with ZipFile(copy) as inner:
                yield inner


def timestamp(value):
    try:
        return int(value)
    except ValueError:
        ns = Decimal(value)
        if not ns.is_finite() or ns != ns.to_integral_value():
            raise ValueError("Non-integral timestamp")
        return int(ns)


def windows(lines, subject, activities, settings, counts):
    block = []
    previous = None
    activity = None
    for line_no, line in enumerate(lines, 1):
        counts["source_lines"] += 1
        fields = line.strip().rstrip(b";").split(b",")
        try:
            if len(fields) != 6 or int(fields[0]) != subject:
                raise ValueError("Unexpected row")
            code = fields[1].strip().decode("ascii")
            if code not in activities:
                counts["other_activity_lines"] += 1
                counts["discarded_partial_samples"] += len(block)
                block.clear()
                previous = activity = None
                continue
            ns = timestamp(fields[2].strip().decode("ascii"))
            xyz = tuple(float(x) for x in fields[3:])
            if not all(np.isfinite(xyz)):
                raise ValueError("Nonfinite sample")
        except (ValueError, InvalidOperation, OverflowError, UnicodeError):
            counts["invalid_lines"] += 1
            counts["discarded_partial_samples"] += len(block)
            block.clear()
            previous = activity = None
            continue
        if activity != code or (previous is not None and not 0 < ns - previous <= settings["max_gap_nanoseconds"]):
            if activity == code:
                counts["timestamp_breaks"] += 1
            counts["discarded_partial_samples"] += len(block)
            block.clear()
        if not block:
            first, first_ns = line_no, ns
        block.append(xyz)
        activity, previous = code, ns
        if len(block) == settings["samples_per_window"]:
            yield code, first, line_no, first_ns, ns, np.asarray(block, dtype="<f8")
            block.clear()
    counts["discarded_partial_samples"] += len(block)


def signed_zero_key(values):
    return hashlib.sha256(np.where(values == 0, 0, values).tobytes()).hexdigest()


def summarize_xyz(x):
    return np.concatenate((x.mean(axis=0), x.std(axis=0), np.sqrt(np.mean(x*x, axis=0)))).astype("<f4")


def extract_role(zipfile, role, protocol, indexes, output):
    settings = protocol["features"]
    codes = list(protocol["activities"])
    people = protocol["participants"][role]
    raw_index, feature_index = indexes
    counters, exclusions, participants, x, y, subjects, membership = Counter(), {}, {}, [], [], [], []
    for person in sorted(people):
        data = []
        by_class = Counter()
        with zipfile.open(f"{PREFIX}data_{person}_gyro_phone.txt") as stream:
            for code, first, last, first_ns, last_ns, xyz in windows(stream, person, codes, settings, counters):
                features = summarize_xyz(xyz)
                if not np.isfinite(features).all():
                    raise ValueError(f"Nonfinite feature in participant {person}")
                raw_key = signed_zero_key(xyz)
                feature_key = signed_zero_key(features)
                seen_raw, seen_feature = raw_index.get(raw_key), feature_index.get(feature_key)
                if seen_raw is not None or seen_feature is not None:
                    counters["duplicate_windows"] += 1
                    if seen_raw is not None:
                        counters["raw_contact_" + ("within_role" if seen_raw == role else "earlier_role")] += 1
                    if seen_feature is not None:
                        counters["feature_contact_" + ("within_role" if seen_feature == role else "earlier_role")] += 1
                    continue
                raw_index[raw_key] = feature_index[feature_key] = role
                by_class[code] += 1
                data.append((features, codes.index(code), (person, code, first, last, first_ns, last_ns)))
        support = {code:by_class[code] for code in codes}
        participants[str(person)] = support
        if role != "fit" and min(support.values()) < settings["panel_minimum_windows_per_person_activity"]:
            exclusions[str(person)] = support
            continue
        for features, label, member in data:
            x.append(features)
            y.append(label)
            subjects.append(person)
            membership.append(member)
    measured = sorted(set(subjects))
    if role != "fit" and len(measured) < settings[f"minimum_{role}_people"]:
        raise ValueError(f"Insufficient eligible participants for {role}: {measured}; {exclusions}")
    if set(y) != set(range(len(codes))):
        raise ValueError("Incomplete class support")
    output.mkdir()
    for name, values, typ in (("features", x, "<f4"), ("labels", y, "<i8"), ("subject_ids", subjects, "<i8")):
        np.save(output / (name + ".npy"), np.asarray(values, dtype=typ), allow_pickle=False)
    with (output/"membership.csv").open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(membership)
    audit={"role":role,"assigned_participants":people,"included_participants":measured,"retained_windows":len(y),
           "unique_windows_per_subject_activity_before_subject_filter":participants,"excluded_participants":exclusions,
           "source_counts":dict(counters),"rows_by_activity":{c:y.count(i) for i,c in enumerate(codes)}}
    (output/"quality.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("development","held"))
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--protocol",type=Path,default=HERE/"protocol.json")
    parser.add_argument("--output",required=True,type=Path,help="Destination for the role folders")
    parser.add_argument("--index",required=True,type=Path,help="Contact index written on development and read on held extraction")
    args = parser.parse_args()
    protocol=json.loads(args.protocol.read_text(encoding="utf-8"))
    roles = ("fit","development") if args.stage == "development" else ("held",)
    index_path=args.index
    contract=hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    if args.stage=="development":
        if index_path.exists():
            raise FileExistsError(index_path)
        raw_index, feature_index={},{}
    else:
        index=json.loads(index_path.read_text(encoding="utf-8"))
        if index["protocol"]!=contract:
            raise ValueError("Development index uses a different protocol")
        raw_index,feature_index=index["raw"],index["features"]
    args.output.mkdir(parents=True,exist_ok=True)
    if any((args.output/role).exists() for role in roles):
        raise FileExistsError("A destination role folder already exists")
    with TemporaryDirectory(dir=args.output) as scratch, sensor_archive(args.archive) as data:
        temp=Path(scratch)
        for role in roles:
            report=extract_role(data,role,protocol,(raw_index,feature_index),temp/role)
            print(role,len(report["included_participants"]),report["retained_windows"])
        if args.stage=="development":
            index_path.parent.mkdir(parents=True,exist_ok=True)
            with index_path.open("x",encoding="utf-8") as f:
                json.dump(dict(protocol=contract,raw=raw_index,features=feature_index),f,separators=(",",":"))
        for role in roles:
            (temp/role).rename(args.output/role)


if __name__ == "__main__":
    main()

