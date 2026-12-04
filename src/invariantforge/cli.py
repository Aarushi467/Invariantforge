"""Command-line interface for listing scenarios, running them, and replaying failure artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from invariantforge.artifacts import (
    load_failure_artifact,
    replay_failure_artifact,
    save_failure_artifact,
)
from invariantforge.scenarios import (
    ScenarioConfig,
    buggy_timeout_payment_scenario,
    constrained_inventory_scenario,
    idempotent_payment_scenario,
    run_scenario,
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
        description="Run scenarios and replay portable InvariantForge failure artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "scenarios",
        help="List supported built-in scenarios.",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Run a built-in stateful scenario and report the result.",
    )
    run_parser.add_argument(
        "scenario",
        help="Name of the built-in scenario to run.",
    )
    run_parser.add_argument(
        "--artifact",
        type=Path,
        default=None,
        help="Optional path to save a JSON failure artifact if the scenario fails.",
    )
    run_parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Output machine-readable JSON to stdout.",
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


def _cmd_run(scenario_name: str, artifact_path: Path | None, as_json: bool) -> int:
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
        scenario = scenario_factory()
        result = run_scenario(scenario)
    except Exception as exc:
        print(
            f"Error: Run failed unexpectedly for scenario {scenario_name!r}: {exc}",
            file=sys.stderr,
        )
        return 2

    saved_artifact_path: Path | None = None
    if (
        artifact_path is not None
        and not result.passed
        and result.failure_report is not None
    ):
        try:
            saved_artifact_path = save_failure_artifact(
                result.failure_report,
                artifact_path,
            )
        except Exception as exc:
            print(
                f"Error: Failed to save failure artifact to {artifact_path}: {exc}",
                file=sys.stderr,
            )
            return 2

    if as_json:
        payload: dict[str, Any] = {
            "scenario": result.scenario_name,
            "passed": result.passed,
            "status": "PASS" if result.passed else "FAIL",
            "failure": (
                result.failure_report.to_dict()
                if result.failure_report is not None
                else None
            ),
            "metrics": (
                result.metrics.to_dict() if result.metrics is not None else None
            ),
        }
        if saved_artifact_path is not None:
            payload["artifact_path"] = str(saved_artifact_path)
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"Scenario: {result.scenario_name}")
        if result.passed:
            print("Result: PASS")
        else:
            print("Result: FAIL")
            if result.failure_report is not None:
                violation = result.failure_report.violated_invariant
                print(f"Violated invariant: {violation.invariant_name}")
                print(f"Failure message: {violation.message}")
                if violation.details:
                    print(
                        "Failure details: "
                        f"{json.dumps(violation.details, sort_keys=True)}"
                    )
                print(
                    "Failing sequence length: "
                    f"{len(result.failure_report.operation_history)} step(s)"
                )
            if saved_artifact_path is not None:
                print(f"Saved artifact: {saved_artifact_path}")

        if result.metrics is not None:
            print(result.metrics.format_summary())

    return 0 if result.passed else 1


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
        0: Scenario run or replay passed, or ``scenarios`` completed successfully.
        1: Scenario run or replay completed and detected an invariant violation.
        2: Invalid arguments, unknown scenario, unreadable/unwritable file,
           malformed JSON, or unexpected runtime error.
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
    if args.command == "run":
        return _cmd_run(args.scenario, args.artifact, args.as_json)
    if args.command == "replay":
        return _cmd_replay(args.artifact, args.scenario)

    print(f"Error: Unsupported command {args.command!r}.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
