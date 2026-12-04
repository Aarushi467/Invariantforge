"""Command-line interface for listing scenarios and replaying failure artifacts."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from invariantforge.artifacts import load_failure_artifact, replay_failure_artifact
from invariantforge.scenarios import (
    ScenarioConfig,
    buggy_timeout_payment_scenario,
    constrained_inventory_scenario,
    idempotent_payment_scenario,
)

SCENARIO_REGISTRY: dict[str, Callable[[], ScenarioConfig]] = {
    "buggy_timeout_payment": buggy_timeout_payment_scenario,
    "idempotent_payment": idempotent_payment_scenario,
    "constrained_inventory": constrained_inventory_scenario,
}


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``invariantforge`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="invariantforge",
        description="Replay portable InvariantForge failure artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "scenarios",
        help="List supported built-in scenarios.",
    )

    replay_parser = subparsers.add_parser(
        "replay",
        help="Replay a saved failure artifact against an explicit scenario.",
    )
    replay_parser.add_argument(
        "artifact",
        type=Path,
        help="Path to the JSON failure artifact file.",
    )
    replay_parser.add_argument(
        "--scenario",
        required=True,
        help="Name of the built-in scenario to replay against.",
    )

    return parser


def _cmd_scenarios() -> int:
    for name in sorted(SCENARIO_REGISTRY):
        scenario = SCENARIO_REGISTRY[name]()
        print(f"{scenario.name}: {scenario.description}")
    return 0


def _cmd_replay(artifact_path: Path, scenario_name: str) -> int:
    scenario_factory = SCENARIO_REGISTRY.get(scenario_name)
    if scenario_factory is None:
        available = ", ".join(sorted(SCENARIO_REGISTRY))
        print(
            f"Error: Unknown scenario {scenario_name!r}. "
            f"Available scenarios: {available}.",
            file=sys.stderr,
        )
        return 2

    try:
        artifact = load_failure_artifact(artifact_path)
    except (OSError, ValueError) as exc:
        print(f"Error: Failed to load artifact {artifact_path}: {exc}", file=sys.stderr)
        return 2

    scenario = scenario_factory()
    try:
        report = replay_failure_artifact(artifact, scenario)
    except Exception as exc:
        print(
            f"Error: Replay failed unexpectedly for scenario {scenario.name!r}: {exc}",
            file=sys.stderr,
        )
        return 2

    print(f"Scenario: {scenario.name}")
    print(f"Steps executed: {report.steps_executed}")
    if report.passed:
        print("Result: PASS")
        return 0

    print("Result: FAIL")
    if report.failure is not None:
        print(f"Violated invariant: {report.failure.violated_invariant.invariant_name}")
        print(f"Failure message: {report.failure.violated_invariant.message}")
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``invariantforge`` CLI.

    Exit codes:
        0: Replay passed or ``scenarios`` completed successfully.
        1: Replay completed and detected an invariant violation.
        2: Invalid arguments, unknown scenario, unreadable file, or malformed JSON.
    """
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code
        return 2

    if args.command == "scenarios":
        return _cmd_scenarios()
    if args.command == "replay":
        return _cmd_replay(args.artifact, args.scenario)

    print(f"Error: Unsupported command {args.command!r}.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
