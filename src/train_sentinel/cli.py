"""Console entrypoint for train-sentinel."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from train_sentinel import __version__
from train_sentinel.report import format_report, report_to_json
from train_sentinel.scenarios import SCENARIOS, run_all_scenarios, run_scenario


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train-sentinel",
        description=(
            "Monitor PyTorch training stability: loss spikes, exploding/vanishing "
            "gradients, NaN/Inf values, dead neurons, and checkpoint rollback advice."
        ),
    )
    parser.add_argument("--version", action="version", version=f"train-sentinel {__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="Run a real CPU PyTorch monitoring scenario.")
    run.add_argument(
        "--scenario",
        choices=sorted(SCENARIOS),
        help="Scenario to execute. Omit with --all to run every scenario.",
    )
    run.add_argument(
        "--all",
        action="store_true",
        help="Run every built-in scenario and print each stability report.",
    )
    run.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Override the default number of training steps.",
    )
    run.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON instead of the text report.",
    )

    sub.add_parser("scenarios", help="List built-in CPU training scenarios.")
    return parser


def _print_report(report_text: str) -> None:
    sys.stdout.write(report_text)
    if not report_text.endswith("\n"):
        sys.stdout.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "scenarios":
        for spec in SCENARIOS.values():
            sys.stdout.write(f"{spec.name}: {spec.description}\n")
        return 0

    if args.command == "run":
        if args.steps is not None and args.steps < 1:
            parser.error("--steps must be >= 1")
        if args.all:
            reports = run_all_scenarios(steps=args.steps)
        elif args.scenario:
            reports = [run_scenario(args.scenario, steps=args.steps)]
        else:
            parser.error("run requires --scenario NAME or --all")
            return 2

        if args.json:
            if len(reports) == 1:
                _print_report(report_to_json(reports[0]))
            else:
                import json

                payload = [report.to_dict() for report in reports]
                _print_report(json.dumps(payload, indent=2, sort_keys=True))
        else:
            chunks = [format_report(report) for report in reports]
            _print_report("\n\n".join(chunks))
        return 0

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
