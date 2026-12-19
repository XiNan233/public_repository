"""Portable development, scientific policy freezing and confirmation commands."""
import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(description="Factorial delayed class-balanced readouts")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="Show the published scientific protocol without loading data")
    dev = sub.add_parser("develop", help="Run the fixed development grid")
    dev.add_argument("--data", default="data/dsads"); dev.add_argument("--output", required=True)
    dev.add_argument("--max-seconds", type=float)
    freeze = sub.add_parser("freeze", help="Select policies using the complete development grid")
    freeze.add_argument("--selection", required=True); freeze.add_argument("--output", required=True)
    confirm = sub.add_parser("confirm", help="Predict the full confirmation split once and reduce both views")
    confirm.add_argument("--data", default="data/dsads"); confirm.add_argument("--output", required=True)
    confirm.add_argument("--protocol", help="Defaults to the supplied scientific study protocol")
    confirm.add_argument("--max-seconds", type=float)
    coverage = sub.add_parser("coverage", help="Reduce recorded counts by zero/positive correction; no array reads or fitting")
    coverage.add_argument("--source", required=True); coverage.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "plan":
        from .policy import load_protocol
        print(json.dumps(load_protocol(), indent=2))
    elif args.command == "freeze":
        from .policy import freeze as select
        result = select(args.selection, args.output)
        print(json.dumps(dict(output=args.output, policies=result["model_order"]), indent=2))
    elif args.command == "develop":
        from .development import develop
        print(develop(args.data, args.output, args.max_seconds))
    elif args.command == "confirm":
        from .confirmation import confirm as execute
        print(execute(args.data, args.output, args.protocol, args.max_seconds))
    else:
        from .coverage import summarize
        print(summarize(args.source, args.output))
