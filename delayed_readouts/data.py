"""Official-source acquisition and explicit local-encoder feature extraction."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import stat
from collections import Counter, defaultdict
from urllib.request import urlopen
import zipfile

import numpy as np
from sklearn.model_selection import train_test_split

from .stream import save_json


MODEL_IDS = {
    "cifar100_dinov2": "facebook/dinov2-small",
    "esc50_ast": "MIT/ast-finetuned-audioset-10-10-0.4593",
    "twenty_newsgroups_minilm": "sentence-transformers/all-MiniLM-L6-v2",
}


def safe_extract(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as source:
        names = set()
        for item in source.infolist():
            # Use the stricter portable path rules even on POSIX hosts.
            name = item.filename.replace("\\", "/")
            if name.startswith("/") or ":" in name or ".." in name.split("/"):
                raise ValueError("Unsafe archive member")
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Unsafe archive member")
            key = name.rstrip("/").casefold()
            if key in names:
                raise ValueError("Conflicting archive members")
            names.add(key)
        if sum(item.file_size for item in source.infolist()) > 2 * 1024**3:
            raise ValueError("Extracted data exceed the two-GiB limit")
        source.extractall(destination)


def acquire(dataset, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if dataset == "cifar100_dinov2":
        from torchvision.datasets import CIFAR100
        CIFAR100(root / "cifar100", train=True, download=True)
        CIFAR100(root / "cifar100", train=False, download=True)
    elif dataset == "twenty_newsgroups_minilm":
        from sklearn.datasets import fetch_20newsgroups
        for split in ("train", "test"):
            fetch_20newsgroups(subset=split, data_home=str(root / "newsgroups"),
                              remove=("headers", "footers", "quotes"), download_if_missing=True)
    elif dataset == "esc50_ast":
        destination = root / "esc50"
        if (destination / "ESC-50-master/meta/esc50.csv").exists():
            return
        archive = root / "esc50.zip"
        partial = root / "esc50.zip.partial"
        if archive.exists() or partial.exists():
            raise FileExistsError("Existing ESC archive requires inspection before another download")
        url = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
        total = 0
        with urlopen(url, timeout=60) as response, partial.open("xb") as target:
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > 1024**3:
                    raise ValueError("ESC download exceeds one GiB; partial download retained")
                target.write(block)
        partial.rename(archive)
        safe_extract(archive, destination)
        save_json(root / "esc50_source.json", dict(url=url, branch="master",
                  acquired_at_utc=datetime.now(timezone.utc).isoformat(), bytes=total,
                  version_scope="Official branch snapshot at acquisition, not an immutable dataset version"))
    else:
        raise ValueError("Unsupported dataset")


def acquire_model(dataset, revision, output):
    from huggingface_hub import snapshot_download
    if not revision or revision in ("main", "master"):
        raise ValueError("Supply an explicit upstream model version; moving branch defaults are not used")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    snapshot_download(MODEL_IDS[dataset], revision=revision, local_dir=output,
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])


def esc_metadata(root):
    candidates = list(Path(root).glob("**/meta/esc50.csv"))
    if len(candidates) != 1:
        raise ValueError("Expected one official meta/esc50.csv under the ESC data directory")
    with candidates[0].open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 2000 or set(int(r["target"]) for r in rows) != set(range(50)):
        raise ValueError("Incomplete official ESC-50 population")
    if len({r["filename"] for r in rows}) != 2000:
        raise ValueError("Duplicate official audio filename")
    if Counter((int(r["fold"]), int(r["target"])) for r in rows) != Counter(
            {(fold, label): 8 for fold in range(1, 6) for label in range(50)}):
        raise ValueError("Expected eight examples per class in each official fold")
    groups = defaultdict(set)
    for row in rows:
        group, fold = row["src_file"], int(row["fold"])
        if not group.strip():
            raise ValueError("Missing official source recording identity")
        groups[group].add(fold)
        filename = Path(row["filename"])
        if filename.name != row["filename"] or filename.suffix.lower() != ".wav":
            raise ValueError("Invalid official audio filename")
    # Fold 5 is optional, unused test data. Its metadata overlap must not
    # silently turn a valid train/validation split into an unusable command.
    if any(folds.intersection({1, 2, 3}) and 4 in folds for folds in groups.values()):
        raise ValueError("An ESC source recording spans training and validation folds")
    return candidates[0].parent.parent, rows


def esc_group_overlaps(rows):
    groups = {name: {r["src_file"] for r in rows if int(r["fold"]) in folds}
              for name, folds in (("train", {1, 2, 3}), ("val", {4}), ("test", {5}))}
    return {"train_validation": len(groups["train"] & groups["val"]),
            "train_test": len(groups["train"] & groups["test"]),
            "validation_test": len(groups["val"] & groups["test"])}


def audio_features(rows, root, model_dir, device_name, batch_size):
    import torch
    from transformers import AutoFeatureExtractor, AutoModel
    from .encoders import _device, _decode_esc50_waveform, _normalize_rows
    processor = AutoFeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(_device(device_name)).eval()
    features = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            waves = [_decode_esc50_waveform((root / "audio" / r["filename"]).read_bytes())
                     for r in rows[start:start + batch_size]]
            inputs = processor(waves, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            output = model(**inputs)
            pooled = getattr(output, "pooler_output", None)
            if pooled is None:
                raise ValueError("The AST encoder must provide its declared pooler_output")
            features.append(pooled.float().cpu().numpy())
    return _normalize_rows(np.concatenate(features))


def extract(dataset, raw_root, model_dir, output, device="cpu", batch_size=16, include_test=False):
    if dataset == "esc50_ast" and include_test:
        raise ValueError("The ESC test fold remains opaque in this extraction workflow")
    from .encoders import _encode_images, _encode_texts
    raw_root, model_dir, output = Path(raw_root), Path(model_dir), Path(output)
    if not model_dir.is_dir():
        raise FileNotFoundError("A local pretrained model directory is required")
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")
    if output.exists() or output.with_suffix(".json").exists() or output.with_suffix(".csv").exists():
        raise FileExistsError("Feature outputs will not be overwritten")
    arrays, members, overlap = {}, [], None
    effective_batch_size = max(1, batch_size // 4) if dataset == "esc50_ast" else batch_size
    if dataset == "cifar100_dinov2":
        from torchvision.datasets import CIFAR100
        from torch.utils.data import Subset
        source = CIFAR100(raw_root / "cifar100", train=True, download=False)
        labels = np.asarray(source.targets, np.int64)
        train, val = train_test_split(np.arange(len(labels)), test_size=.2,
                                     random_state=20260722, stratify=labels)
        for name, ids in (("train", train), ("val", val)):
            arrays["X_" + name], arrays["y_" + name] = _encode_images(
                Subset(source, ids.tolist()), model_dir, device, batch_size)
            members.extend(dict(sample_id=f"official_train:{int(i)}", split=name,
                                label=int(labels[i]), source_group="", processed_blank="") for i in ids)
        if include_test:
            test = CIFAR100(raw_root / "cifar100", train=False, download=False)
            arrays["X_test"], arrays["y_test"] = _encode_images(test, model_dir, device, batch_size)
            members.extend(dict(sample_id=f"official_test:{i}", split="test", label=int(label),
                                source_group="", processed_blank="") for i, label in enumerate(test.targets))
    elif dataset == "twenty_newsgroups_minilm":
        from sklearn.datasets import fetch_20newsgroups
        options = dict(data_home=str(raw_root / "newsgroups"), remove=("headers", "footers", "quotes"),
                       download_if_missing=False)
        source = fetch_20newsgroups(subset="train", **options)
        labels = np.asarray(source.target, np.int64)
        encoded = _encode_texts(list(source.data), model_dir, device, batch_size)
        train, val = train_test_split(np.arange(len(labels)), test_size=.2,
                                     random_state=20260722, stratify=labels)
        for name, ids in (("train", train), ("val", val)):
            arrays["X_" + name], arrays["y_" + name] = encoded[ids], labels[ids]
            members.extend(dict(sample_id=f"official_train:{int(i)}", split=name,
                                label=int(labels[i]), source_group="", processed_blank=not source.data[i].strip()) for i in ids)
        if include_test:
            test = fetch_20newsgroups(subset="test", **options)
            arrays["X_test"] = _encode_texts(list(test.data), model_dir, device, batch_size)
            arrays["y_test"] = np.asarray(test.target, np.int64)
            members.extend(dict(sample_id=f"official_test:{i}", split="test", label=int(label),
                                source_group="", processed_blank=not test.data[i].strip())
                           for i, label in enumerate(test.target))
    elif dataset == "esc50_ast":
        root, rows = esc_metadata(raw_root / "esc50")
        overlap = esc_group_overlaps(rows)
        for name, folds in (("train", (1, 2, 3)), ("val", (4,)), ("test", (5,))):
            if name == "test":
                continue
            subset = [r for r in rows if int(r["fold"]) in folds]
            arrays["X_" + name] = audio_features(subset, root, model_dir, device, effective_batch_size)
            arrays["y_" + name] = np.asarray([int(r["target"]) for r in subset], np.int64)
            members.extend(dict(sample_id=r["filename"], split=name, label=int(r["target"]),
                                source_group=r["src_file"], processed_blank="") for r in subset)
    else:
        raise ValueError("Unsupported dataset")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write a new bundle rather than modifying any supplied representation.
    with output.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    with output.with_suffix(".csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "split", "label", "source_group", "processed_blank"])
        writer.writeheader()
        writer.writerows(members)
    import importlib.metadata
    environment = {name: importlib.metadata.version(name) for name in ("torch", "transformers", "scikit-learn")}
    save_json(output.with_suffix(".json"), dict(dataset=dataset, encoder=MODEL_IDS[dataset],
              extraction_device=device, batch_size=effective_batch_size, requested_batch_size=batch_size, software=environment,
              acquired_features="New official-source extraction; not asserted identical to historical supplied features",
              splits={k: list(v.shape) for k, v in arrays.items()}, includes_official_test=include_test,
              source_group_overlaps=overlap,
              historical_order_and_batching_reconstructed=False))
    return output
