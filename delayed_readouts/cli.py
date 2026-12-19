"""Command-line entry points; no downloads or experiments at import time."""

import argparse
import json
from pathlib import Path


def read_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="delayed-readouts")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("--config", required=True)
    acquire = commands.add_parser("acquire")
    acquire.add_argument("--dataset", required=True)
    acquire.add_argument("--raw-root", default="data/raw")
    model = commands.add_parser("model")
    model.add_argument("--dataset", required=True)
    model.add_argument("--revision", required=True)
    model.add_argument("--output", required=True)
    features = commands.add_parser("features")
    features.add_argument("--dataset", required=True)
    features.add_argument("--raw-root", default="data/raw")
    features.add_argument("--model-dir", required=True)
    features.add_argument("--output", required=True)
    features.add_argument("--device", default="cpu")
    features.add_argument("--batch-size", type=int, default=16)
    features.add_argument("--include-test", action="store_true")
    execute = commands.add_parser("run")
    execute.add_argument("--config", required=True)
    execute.add_argument("--features", required=True)
    execute.add_argument("--output", required=True)
    for name in ("summarize", "plot"):
        item = commands.add_parser(name)
        item.add_argument("--run", required=True)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--config", default="configs/smoke.json")
    smoke.add_argument("--output", required=True)
    for name in ("opportunity-selection", "score-information"):
        item = commands.add_parser(name, help="Explicit CSV-only policy analysis; no model refits")
        item.add_argument("--input-dir", default="reference_results")
        item.add_argument("--output", required=True)
        item.add_argument("--max-seconds", type=float, default=120)
    check = commands.add_parser("check-references", help="Verify frozen selected-policy summaries without selecting again")
    check.add_argument("--input-dir", default="reference_results")
    geometry = commands.add_parser("recorded-geometry", help="Check recorded moment geometry without refitting")
    geometry.add_argument("--input-dir", default="reference_results")
    geometry.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command in ("opportunity-selection", "score-information"):
        if args.max_seconds <= 0:
            parser.error("--max-seconds must be positive")
        if args.command == "opportunity-selection":
            from .opportunity_selection import run
        else:
            from .score_information import run
        print(json.dumps(run(args.input_dir, args.output, args.max_seconds), indent=2))
    elif args.command == "recorded-geometry":
        from .recorded_geometry import run
        print(json.dumps(run(args.input_dir, args.output), indent=2))
    elif args.command == "check-references":
        from .reference_checks import check_references
        print(json.dumps(check_references(args.input_dir), indent=2))
    elif args.command == "plan":
        from .stream import validate_config
        config = read_config(args.config)
        print(json.dumps(dict(dataset=config["dataset"], cells=validate_config(config),
                              seeds=config["seeds"], delays=config["delays"], arms=config["arms"],
                              ridge_candidates=config["ridge_grid"], max_seconds=config["max_seconds"],
                              executes=False, downloads=False), indent=2))
    elif args.command == "acquire":
        from .data import acquire
        acquire(args.dataset, args.raw_root)
    elif args.command == "model":
        from .data import acquire_model
        acquire_model(args.dataset, args.revision, args.output)
    elif args.command == "features":
        from .data import extract
        extract(args.dataset, args.raw_root, args.model_dir, args.output,
                args.device, args.batch_size, args.include_test)
    elif args.command == "run":
        from .stream import run
        run(read_config(args.config), args.features, args.output)
    elif args.command in ("summarize", "plot"):
        from .analysis import summarize, plot
        (summarize if args.command == "summarize" else plot)(args.run)
    elif args.command == "smoke":
        import numpy as np
        from .stream import run, save_json
        from .analysis import summarize
        config = read_config(args.config)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        rng = np.random.default_rng(19)
        y = np.repeat(np.arange(config["classes"], dtype=np.int64), 32)
        v = np.repeat(np.arange(config["classes"], dtype=np.int64), 8)
        centers = rng.normal(size=(config["classes"], config["dimensions"]))
        X = (centers[y] + rng.normal(size=(len(y), config["dimensions"]))).astype(np.float32)
        V = (centers[v] + rng.normal(size=(len(v), config["dimensions"]))).astype(np.float32)
        bundle = output / "synthetic.npz"
        np.savez_compressed(bundle, X_train=X, y_train=y, X_val=V, y_val=v)
        run(config, bundle, output / "run")
        summarize(output / "run")
        save_json(output / "scope.json", {"synthetic_software_test_only": True, "scientific_replication": False})
    return 0
