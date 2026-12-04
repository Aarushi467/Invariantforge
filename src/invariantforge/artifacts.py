"""Portable versioned JSON failure artifacts with deterministic replay.

Builds on ``FailureReport.to_dict()``, each operation's ``to_dict()``,
``operation_from_dict()``, and ``replay_sequence_for_scenario()`` without
modifying ``FailureReport.to_dict()`` or reconstructing scenarios by name.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from invariantforge.engine import ExecutionReport, FailureReport
from invariantforge.operations import Operation, operation_from_dict
from invariantforge.scenarios import ScenarioConfig, replay_sequence_for_scenario

FAILURE_ARTIFACT_SCHEMA_VERSION: str = "1.0"

_ARTIFACT_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "scenario_name",
        "violated_invariant",
        "all_violations",
        "operations",
        "final_state",
    }
)
_VIOLATED_INVARIANT_KEYS: frozenset[str] = frozenset(
    {
        "invariant_name",
        "message",
        "details",
    }
)


def _check_exact_artifact_keys(
    data: Mapping[str, Any],
    expected_keys: frozenset[str],
    context: str,
) -> None:
    actual_keys = frozenset(data.keys())
    missing = sorted(expected_keys - actual_keys)
    if missing:
        raise ValueError(f"{context} is missing required field(s): {missing}.")
    unexpected = sorted(actual_keys - expected_keys)
    if unexpected:
        raise ValueError(f"{context} has unexpected field(s): {unexpected}.")


@dataclass(frozen=True)
class FailureArtifact:
    """Portable, versioned failure artifact storing a typed operation sequence."""

    schema_version: str
    scenario_name: str
    violated_invariant: str
    violation_message: str
    operations: tuple[Operation, ...]
    violation_details: dict[str, Any] = field(default_factory=dict)
    all_violations: tuple[dict[str, Any], ...] = ()
    final_state: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary using the versioned artifact schema."""
        return {
            "schema_version": self.schema_version,
            "scenario_name": self.scenario_name,
            "violated_invariant": {
                "invariant_name": self.violated_invariant,
                "message": self.violation_message,
                "details": dict(self.violation_details),
            },
            "all_violations": [dict(v) for v in self.all_violations],
            "operations": [op.to_dict() for op in self.operations],
            "final_state": dict(self.final_state),
        }


def failure_artifact_from_report(report: FailureReport) -> FailureArtifact:
    """Build a portable ``FailureArtifact`` from a ``FailureReport``."""
    report_dict = report.to_dict()
    violated_dict = report_dict["violated_invariant"]
    return FailureArtifact(
        schema_version=FAILURE_ARTIFACT_SCHEMA_VERSION,
        scenario_name=report.scenario_name,
        violated_invariant=violated_dict["invariant_name"],
        violation_message=violated_dict["message"],
        violation_details=dict(violated_dict.get("details", {})),
        all_violations=tuple(dict(v) for v in report_dict["all_violations"]),
        operations=report.operation_sequence,
        final_state=dict(report_dict["final_state"]),
    )


def failure_artifact_from_dict(data: Mapping[str, Any]) -> FailureArtifact:
    """Strictly validate and reconstruct a ``FailureArtifact`` from a mapping.

    Raises ``ValueError`` if the payload is malformed, has missing or
    unexpected keys, uses an unsupported ``schema_version``, or contains any
    invalid or unknown operation.
    """
    if not isinstance(data, Mapping):
        raise ValueError(
            f"Failure artifact payload must be a mapping, got {type(data).__name__}."
        )
    _check_exact_artifact_keys(data, _ARTIFACT_TOP_LEVEL_KEYS, "Failure artifact")

    schema_version = data["schema_version"]
    if not isinstance(schema_version, str):
        raise ValueError(
            "Failure artifact 'schema_version' must be a str, "
            f"got {type(schema_version).__name__}."
        )
    if schema_version != FAILURE_ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported failure artifact schema_version {schema_version!r}; "
            f"expected {FAILURE_ARTIFACT_SCHEMA_VERSION!r}."
        )

    scenario_name = data["scenario_name"]
    if not isinstance(scenario_name, str) or not scenario_name:
        raise ValueError("Failure artifact 'scenario_name' must be a non-empty str.")

    violated_raw = data["violated_invariant"]
    if not isinstance(violated_raw, Mapping):
        raise ValueError(
            "Failure artifact 'violated_invariant' must be a mapping, "
            f"got {type(violated_raw).__name__}."
        )
    _check_exact_artifact_keys(
        violated_raw,
        _VIOLATED_INVARIANT_KEYS,
        "Failure artifact 'violated_invariant'",
    )
    invariant_name = violated_raw["invariant_name"]
    if not isinstance(invariant_name, str) or not invariant_name:
        raise ValueError(
            "Failure artifact 'violated_invariant.invariant_name' must be a non-empty str."
        )
    violation_message = violated_raw["message"]
    if not isinstance(violation_message, str):
        raise ValueError(
            "Failure artifact 'violated_invariant.message' must be a str."
        )
    violation_details_raw = violated_raw["details"]
    if not isinstance(violation_details_raw, Mapping):
        raise ValueError(
            "Failure artifact 'violated_invariant.details' must be a mapping."
        )

    operations_raw = data["operations"]
    if not isinstance(operations_raw, list):
        raise ValueError(
            "Failure artifact 'operations' must be a list, "
            f"got {type(operations_raw).__name__}."
        )

    operations: list[Operation] = []
    for index, raw_op in enumerate(operations_raw):
        try:
            operations.append(operation_from_dict(raw_op))
        except ValueError as exc:
            raise ValueError(
                f"Invalid operation at operations[{index}]: {exc}"
            ) from exc

    all_violations_raw = data["all_violations"]
    if not isinstance(all_violations_raw, list) or not all(
        isinstance(item, Mapping) for item in all_violations_raw
    ):
        raise ValueError(
            "Failure artifact 'all_violations' must be a list of mappings."
        )

    final_state_raw = data["final_state"]
    if not isinstance(final_state_raw, Mapping):
        raise ValueError("Failure artifact 'final_state' must be a mapping.")

    return FailureArtifact(
        schema_version=schema_version,
        scenario_name=scenario_name,
        violated_invariant=invariant_name,
        violation_message=violation_message,
        violation_details=dict(violation_details_raw),
        all_violations=tuple(dict(v) for v in all_violations_raw),
        operations=tuple(operations),
        final_state=dict(final_state_raw),
    )


def save_failure_artifact(
    report_or_artifact: FailureReport | FailureArtifact,
    path: str | Path,
) -> Path:
    """Validate and serialize a ``FailureReport`` or ``FailureArtifact`` to JSON."""
    artifact = (
        failure_artifact_from_report(report_or_artifact)
        if isinstance(report_or_artifact, FailureReport)
        else report_or_artifact
    )
    serialized = artifact.to_dict()
    failure_artifact_from_dict(serialized)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(serialized, indent=2, sort_keys=True) + "\n"
    target.write_text(payload, encoding="utf-8")
    return target


def load_failure_artifact(path: str | Path) -> FailureArtifact:
    """Load and strictly validate a ``FailureArtifact`` from a JSON file."""
    source = Path(path)
    raw_text = source.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in failure artifact {source}: {exc}") from exc
    return failure_artifact_from_dict(parsed)


def replay_failure_artifact(
    artifact: FailureArtifact,
    scenario: ScenarioConfig,
    *,
    raise_on_violation: bool = False,
) -> ExecutionReport:
    """Deterministically replay a loaded artifact's operations against ``scenario``.

    Requires an explicitly supplied ``ScenarioConfig``; does not reconstruct
    scenarios automatically from ``artifact.scenario_name``.
    """
    return replay_sequence_for_scenario(
        scenario,
        artifact.operations,
        raise_on_violation=raise_on_violation,
    )
