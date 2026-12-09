"""Generic portable counterexample artifacts for cooperative schedule failures.

Provides a versioned, domain-agnostic JSON artifact format for capturing,
validating, saving, loading, and strictly replaying failing cooperative
schedules produced by ``invariantforge.scheduler`` and minimized by
``invariantforge.shrinking``:

- ``COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION`` (``"1.0"``)
- ``CounterexampleArtifact``: immutable, strictly validated artifact storing
  only generic scheduling data (``adapter_id``, ``operation_ids``,
  ``schedule``, optional ``original_schedule`` and ``shrinking_summary``,
  failure status/signature/message, and optional JSON-safe ``metadata``).
  Never serializes domain state, arbitrary Python objects, or executable code.
- Builders: ``counterexample_from_execution_result``,
  ``counterexample_from_shrink_result``
- JSON persistence & validation: ``counterexample_artifact_from_dict``,
  ``counterexample_artifact_from_json``, ``save_counterexample_artifact``,
  ``load_counterexample_artifact``
- Strict replay: ``replay_counterexample_artifact`` (reuses Phase 11's
  ``replay_schedule()`` and verifies ``adapter_id`` and ``operation_ids``
  compatibility without reconstructing adapters dynamically).

This module is opt-in, uses only Python's standard library plus
``invariantforge.adapter``, ``invariantforge.linearizability``,
``invariantforge.scheduler``, and ``invariantforge.shrinking``, and remains
completely independent of e-commerce models, HTTP adapters, and OS threads.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from invariantforge.adapter import (
    InvariantCheck,
    OpT,
    StateT,
    SystemAdapter,
)
from invariantforge.linearizability import (
    LinearizabilityStatus,
    ResultMatcher,
)
from invariantforge.scheduler import (
    CooperativeAdapter,
    Schedule,
    ScheduledOperation,
    ScheduleExecutionResult,
    ScheduleStatus,
    normalize_operations,
    replay_schedule,
)
from invariantforge.shrinking import (
    FailureSignature,
    ShrinkResult,
    failure_signature,
)

COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION: str = "1.0"

_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "adapter_id",
        "operation_ids",
        "schedule",
        "original_schedule",
        "shrinking_summary",
        "failure_status",
        "failure_signature",
        "failure_message",
        "metadata",
    }
)
_FAILURE_SIGNATURE_KEYS: frozenset[str] = frozenset(
    {
        "status",
        "primary_invariant",
        "linearizability_status",
    }
)
_SHRINKING_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "original_length",
        "reduced_length",
        "decisions_removed",
        "candidates_tested",
        "is_local_minimum",
        "complete",
        "incomplete_reason",
    }
)
_VALID_FAILURE_STATUSES: frozenset[ScheduleStatus] = frozenset(
    {
        ScheduleStatus.INVARIANT_FAILED,
        ScheduleStatus.DEADLOCKED,
        ScheduleStatus.STEP_LIMIT_EXCEEDED,
        ScheduleStatus.WORKER_ERROR,
    }
)


def _check_exact_keys(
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


def _validate_json_value(value: Any, path: str) -> Any:
    """Validate and deep-copy plain JSON-safe primitives (rejects arbitrary objects)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must be a finite float, got {value!r}.")
        return value
    if isinstance(value, list):
        return [_validate_json_value(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(
                    f"{path} keys must be strings, got {type(k).__name__}."
                )
            out[k] = _validate_json_value(v, f"{path}.{k}")
        return out
    raise ValueError(
        f"{path} must contain only JSON-serializable primitives "
        f"(None, bool, int, float, str, list, dict), got {type(value).__name__}."
    )


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}.")
    return value


def _validate_shrinking_summary(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError(
            "Counterexample artifact 'shrinking_summary' must be a mapping or None, "
            f"got {type(raw).__name__}."
        )
    _check_exact_keys(
        raw,
        _SHRINKING_SUMMARY_KEYS,
        "Counterexample artifact 'shrinking_summary'",
    )
    original_length = _validate_non_negative_int(
        raw["original_length"], "shrinking_summary.original_length"
    )
    reduced_length = _validate_non_negative_int(
        raw["reduced_length"], "shrinking_summary.reduced_length"
    )
    decisions_removed = _validate_non_negative_int(
        raw["decisions_removed"], "shrinking_summary.decisions_removed"
    )
    if original_length - reduced_length != decisions_removed:
        raise ValueError(
            "shrinking_summary.decisions_removed must equal "
            "original_length - reduced_length."
        )
    candidates_tested = _validate_non_negative_int(
        raw["candidates_tested"], "shrinking_summary.candidates_tested"
    )
    is_local_minimum = raw["is_local_minimum"]
    if not isinstance(is_local_minimum, bool):
        raise ValueError("shrinking_summary.is_local_minimum must be a bool.")
    complete = raw["complete"]
    if not isinstance(complete, bool):
        raise ValueError("shrinking_summary.complete must be a bool.")
    incomplete_reason = raw["incomplete_reason"]
    if incomplete_reason is not None and not isinstance(incomplete_reason, str):
        raise ValueError(
            "shrinking_summary.incomplete_reason must be a str or None."
        )
    return {
        "original_length": original_length,
        "reduced_length": reduced_length,
        "decisions_removed": decisions_removed,
        "candidates_tested": candidates_tested,
        "is_local_minimum": is_local_minimum,
        "complete": complete,
        "incomplete_reason": incomplete_reason,
    }


def _failure_signature_from_dict(raw: Mapping[str, Any]) -> FailureSignature:
    if not isinstance(raw, Mapping):
        raise ValueError(
            "Counterexample artifact 'failure_signature' must be a mapping or None, "
            f"got {type(raw).__name__}."
        )
    _check_exact_keys(
        raw,
        _FAILURE_SIGNATURE_KEYS,
        "Counterexample artifact 'failure_signature'",
    )
    raw_status = raw["status"]
    if not isinstance(raw_status, str):
        raise ValueError("failure_signature.status must be a str.")
    try:
        status = ScheduleStatus(raw_status)
    except ValueError as exc:
        raise ValueError(
            f"Unknown failure_signature.status {raw_status!r}."
        ) from exc
    if status not in _VALID_FAILURE_STATUSES:
        raise ValueError(
            f"failure_signature.status must be a failure status, got {status.value!r}."
        )

    primary_invariant = raw["primary_invariant"]
    if primary_invariant is not None and (
        not isinstance(primary_invariant, str) or not primary_invariant.strip()
    ):
        raise ValueError(
            "failure_signature.primary_invariant must be a non-empty str or None."
        )

    raw_lin = raw["linearizability_status"]
    lin_status: LinearizabilityStatus | None
    if raw_lin is None:
        lin_status = None
    elif isinstance(raw_lin, str):
        try:
            lin_status = LinearizabilityStatus(raw_lin)
        except ValueError as exc:
            raise ValueError(
                f"Unknown failure_signature.linearizability_status {raw_lin!r}."
            ) from exc
    else:
        raise ValueError(
            "failure_signature.linearizability_status must be a str or None."
        )

    return FailureSignature(
        status=status,
        primary_invariant=primary_invariant,
        linearizability_status=lin_status,
    )


@dataclass(frozen=True)
class CounterexampleArtifact:
    """Portable, versioned JSON counterexample artifact for cooperative schedules.

    Stores generic scheduling and failure metadata without domain-specific
    state snapshots or executable code. Callers explicitly provide the matching
    cooperative operations, initial state factory, and adapter factory at
    replay time.
    """

    schema_version: str
    adapter_id: str
    operation_ids: tuple[str, ...]
    schedule: Schedule
    original_schedule: Schedule | None = None
    shrinking_summary: dict[str, Any] | None = None
    failure_status: ScheduleStatus | None = None
    failure_signature: FailureSignature | None = None
    failure_message: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.schema_version, str):
            raise ValueError("schema_version must be a str.")
        if self.schema_version != COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported counterexample artifact schema_version "
                f"{self.schema_version!r}; expected "
                f"{COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION!r}."
            )
        if not isinstance(self.adapter_id, str) or not self.adapter_id.strip():
            raise ValueError(
                f"adapter_id must be a non-empty string, got {self.adapter_id!r}."
            )

        op_ids = tuple(self.operation_ids)
        seen_op_ids: set[str] = set()
        for idx, op_id in enumerate(op_ids):
            if not isinstance(op_id, str) or not op_id.strip():
                raise ValueError(
                    f"operation_ids[{idx}] must be a non-empty string, got {op_id!r}."
                )
            if op_id in seen_op_ids:
                raise ValueError(f"Duplicate op_id in operation_ids: {op_id!r}.")
            seen_op_ids.add(op_id)
        object.__setattr__(self, "operation_ids", op_ids)

        if not isinstance(self.schedule, Schedule):
            raise ValueError(
                f"schedule must be a Schedule, got {type(self.schedule).__name__}."
            )
        unknown_sched = sorted(set(self.schedule.decisions) - seen_op_ids)
        if unknown_sched:
            raise ValueError(
                f"schedule references op_id(s) not listed in operation_ids: {unknown_sched}."
            )

        if self.original_schedule is not None:
            if not isinstance(self.original_schedule, Schedule):
                raise ValueError(
                    "original_schedule must be a Schedule or None, "
                    f"got {type(self.original_schedule).__name__}."
                )
            unknown_orig = sorted(set(self.original_schedule.decisions) - seen_op_ids)
            if unknown_orig:
                raise ValueError(
                    "original_schedule references op_id(s) not listed in "
                    f"operation_ids: {unknown_orig}."
                )

        if self.shrinking_summary is not None:
            validated_summary = _validate_shrinking_summary(self.shrinking_summary)
            object.__setattr__(self, "shrinking_summary", validated_summary)

        if self.failure_status is not None:
            if not isinstance(self.failure_status, ScheduleStatus):
                raise ValueError("failure_status must be a ScheduleStatus or None.")
            if self.failure_status not in _VALID_FAILURE_STATUSES:
                raise ValueError(
                    "failure_status must be a failure status, "
                    f"got {self.failure_status.value!r}."
                )

        if self.failure_signature is not None:
            if not isinstance(self.failure_signature, FailureSignature):
                raise ValueError(
                    "failure_signature must be a FailureSignature or None."
                )
            if self.failure_signature.status not in _VALID_FAILURE_STATUSES:
                raise ValueError(
                    "failure_signature.status must be a failure status, "
                    f"got {self.failure_signature.status.value!r}."
                )
            if (
                self.failure_status is not None
                and self.failure_signature.status != self.failure_status
            ):
                raise ValueError(
                    f"failure_status ({self.failure_status.value!r}) conflicts with "
                    f"failure_signature.status ({self.failure_signature.status.value!r})."
                )

        if self.failure_message is not None and not isinstance(self.failure_message, str):
            raise ValueError("failure_message must be a str or None.")

        if not isinstance(self.metadata, Mapping):
            raise ValueError("metadata must be a mapping.")
        validated_meta = _validate_json_value(self.metadata, "metadata")
        object.__setattr__(self, "metadata", validated_meta)

    def matches_failure_signature(
        self,
        result: ScheduleExecutionResult[Any, Any],
    ) -> bool:
        """Return True if ``result`` reproduces this artifact's recorded failure signature."""
        if self.failure_signature is not None:
            return failure_signature(result) == self.failure_signature
        if self.failure_status is not None:
            return result.status == self.failure_status
        return not result.passed and result.status != ScheduleStatus.INVALID_SCHEDULE

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary using the versioned artifact schema."""
        return {
            "schema_version": self.schema_version,
            "adapter_id": self.adapter_id,
            "operation_ids": list(self.operation_ids),
            "schedule": self.schedule.to_dict(),
            "original_schedule": (
                self.original_schedule.to_dict()
                if self.original_schedule is not None
                else None
            ),
            "shrinking_summary": (
                dict(self.shrinking_summary)
                if self.shrinking_summary is not None
                else None
            ),
            "failure_status": (
                self.failure_status.value if self.failure_status is not None else None
            ),
            "failure_signature": (
                self.failure_signature.to_dict()
                if self.failure_signature is not None
                else None
            ),
            "failure_message": self.failure_message,
            "metadata": _validate_json_value(self.metadata, "metadata"),
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize this artifact to deterministic JSON text."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CounterexampleArtifact:
        """Strictly validate and reconstruct a ``CounterexampleArtifact`` from a mapping."""
        return counterexample_artifact_from_dict(data)

    @classmethod
    def from_json(cls, raw_json: str) -> CounterexampleArtifact:
        """Parse and strictly validate a ``CounterexampleArtifact`` from JSON text."""
        return counterexample_artifact_from_json(raw_json)

    def format_summary(self) -> str:
        """Render a concise human-readable summary of this counterexample artifact."""
        lines = [
            f"=== Portable Counterexample Artifact (v{self.schema_version}) ===",
            f"Adapter ID: {self.adapter_id}",
            f"Operation IDs ({len(self.operation_ids)}): {list(self.operation_ids)}",
            f"Schedule ({len(self.schedule.decisions)} decisions): {list(self.schedule.decisions)}",
        ]
        if self.original_schedule is not None:
            lines.append(
                f"Original schedule ({len(self.original_schedule.decisions)} decisions): "
                f"{list(self.original_schedule.decisions)}"
            )
        if self.failure_status is not None:
            lines.append(f"Failure status: {self.failure_status.value}")
        if self.failure_signature is not None:
            lines.append(
                f"Failure signature: status={self.failure_signature.status.value}, "
                f"primary_invariant={self.failure_signature.primary_invariant}, "
                f"linearizability={self.failure_signature.linearizability_status.value if self.failure_signature.linearizability_status else None}"
            )
        if self.failure_message is not None:
            lines.append(f"Failure message: {self.failure_message}")
        if self.metadata:
            lines.append(f"Metadata: {json.dumps(self.metadata, sort_keys=True)}")
        return "\n".join(lines)


def _extract_failure_message(result: ScheduleExecutionResult[Any, Any]) -> str:
    if result.violations:
        return result.violations[0].message
    if result.linearizability_result is not None:
        return result.linearizability_result.message
    return f"Cooperative schedule failed with status {result.status.value}."


def _resolve_operation_ids(
    result: ScheduleExecutionResult[Any, Any],
    operations: Sequence[ScheduledOperation[Any] | Any] | None,
) -> tuple[str, ...]:
    if operations is not None:
        return tuple(op.op_id for op in normalize_operations(operations))
    return tuple(sorted(result.outcomes.keys()))


def counterexample_from_execution_result(
    result: ScheduleExecutionResult[Any, Any],
    *,
    adapter_id: str,
    operations: Sequence[ScheduledOperation[Any] | Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> CounterexampleArtifact:
    """Capture a portable ``CounterexampleArtifact`` from a failing ``ScheduleExecutionResult``."""
    sig = failure_signature(result)
    if sig is None:
        raise ValueError(
            "Cannot create a CounterexampleArtifact from a non-failing or invalid "
            f"ScheduleExecutionResult (status={result.status.value})."
        )
    return CounterexampleArtifact(
        schema_version=COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION,
        adapter_id=adapter_id,
        operation_ids=_resolve_operation_ids(result, operations),
        schedule=result.schedule,
        original_schedule=None,
        shrinking_summary=None,
        failure_status=result.status,
        failure_signature=sig,
        failure_message=_extract_failure_message(result),
        metadata=dict(metadata) if metadata is not None else {},
    )


def counterexample_from_shrink_result(
    shrink_result: ShrinkResult[Any, Any],
    *,
    adapter_id: str,
    operations: Sequence[ScheduledOperation[Any] | Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> CounterexampleArtifact:
    """Capture a portable ``CounterexampleArtifact`` from a ``ShrinkResult``."""
    if not shrink_result.failure_preserved:
        raise ValueError(
            "Cannot create a CounterexampleArtifact from a ShrinkResult whose "
            "original schedule did not preserve a failure."
        )
    reduced_res = shrink_result.reduced_result
    sig = shrink_result.target_signature or failure_signature(reduced_res)
    if sig is None:
        raise ValueError(
            "Cannot create a CounterexampleArtifact: reduced_result has no valid "
            f"failure signature (status={reduced_res.status.value})."
        )
    return CounterexampleArtifact(
        schema_version=COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION,
        adapter_id=adapter_id,
        operation_ids=_resolve_operation_ids(reduced_res, operations),
        schedule=shrink_result.reduced_schedule,
        original_schedule=shrink_result.original_schedule,
        shrinking_summary={
            "original_length": shrink_result.original_length,
            "reduced_length": shrink_result.reduced_length,
            "decisions_removed": shrink_result.decisions_removed,
            "candidates_tested": shrink_result.candidates_tested,
            "is_local_minimum": shrink_result.is_local_minimum,
            "complete": shrink_result.complete,
            "incomplete_reason": shrink_result.incomplete_reason,
        },
        failure_status=reduced_res.status,
        failure_signature=sig,
        failure_message=_extract_failure_message(reduced_res),
        metadata=dict(metadata) if metadata is not None else {},
    )


def counterexample_artifact_from_dict(data: Mapping[str, Any]) -> CounterexampleArtifact:
    """Strictly validate and reconstruct a ``CounterexampleArtifact`` from a mapping."""
    if not isinstance(data, Mapping):
        raise ValueError(
            "Counterexample artifact payload must be a mapping, "
            f"got {type(data).__name__}."
        )
    _check_exact_keys(data, _TOP_LEVEL_KEYS, "Counterexample artifact")

    schema_version = data["schema_version"]
    if not isinstance(schema_version, str):
        raise ValueError(
            "Counterexample artifact 'schema_version' must be a str, "
            f"got {type(schema_version).__name__}."
        )
    if schema_version != COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported counterexample artifact schema_version {schema_version!r}; "
            f"expected {COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION!r}."
        )

    adapter_id = data["adapter_id"]
    if not isinstance(adapter_id, str) or not adapter_id.strip():
        raise ValueError(
            "Counterexample artifact 'adapter_id' must be a non-empty str."
        )

    raw_op_ids = data["operation_ids"]
    if not isinstance(raw_op_ids, list):
        raise ValueError(
            "Counterexample artifact 'operation_ids' must be a list of strings, "
            f"got {type(raw_op_ids).__name__}."
        )

    raw_schedule = data["schedule"]
    try:
        schedule = Schedule.from_dict(raw_schedule)
    except ValueError as exc:
        raise ValueError(
            f"Invalid counterexample artifact 'schedule': {exc}"
        ) from exc

    raw_orig = data["original_schedule"]
    original_schedule: Schedule | None
    if raw_orig is None:
        original_schedule = None
    else:
        try:
            original_schedule = Schedule.from_dict(raw_orig)
        except ValueError as exc:
            raise ValueError(
                f"Invalid counterexample artifact 'original_schedule': {exc}"
            ) from exc

    raw_shrink = data["shrinking_summary"]
    shrinking_summary = (
        _validate_shrinking_summary(raw_shrink) if raw_shrink is not None else None
    )

    raw_status = data["failure_status"]
    failure_status: ScheduleStatus | None
    if raw_status is None:
        failure_status = None
    elif isinstance(raw_status, str):
        try:
            failure_status = ScheduleStatus(raw_status)
        except ValueError as exc:
            raise ValueError(
                f"Unknown counterexample artifact 'failure_status': {raw_status!r}."
            ) from exc
    else:
        raise ValueError(
            "Counterexample artifact 'failure_status' must be a str or None."
        )

    raw_sig = data["failure_signature"]
    sig = _failure_signature_from_dict(raw_sig) if raw_sig is not None else None

    failure_message = data["failure_message"]
    if failure_message is not None and not isinstance(failure_message, str):
        raise ValueError(
            "Counterexample artifact 'failure_message' must be a str or None."
        )

    raw_meta = data["metadata"]
    if not isinstance(raw_meta, Mapping):
        raise ValueError(
            "Counterexample artifact 'metadata' must be a mapping, "
            f"got {type(raw_meta).__name__}."
        )

    return CounterexampleArtifact(
        schema_version=schema_version,
        adapter_id=adapter_id,
        operation_ids=tuple(raw_op_ids),
        schedule=schedule,
        original_schedule=original_schedule,
        shrinking_summary=shrinking_summary,
        failure_status=failure_status,
        failure_signature=sig,
        failure_message=failure_message,
        metadata=dict(raw_meta),
    )


def counterexample_artifact_from_json(raw_json: str) -> CounterexampleArtifact:
    """Parse and strictly validate a ``CounterexampleArtifact`` from JSON text."""
    if not isinstance(raw_json, str):
        raise ValueError(
            f"Counterexample JSON payload must be a str, got {type(raw_json).__name__}."
        )
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in counterexample artifact: {exc}") from exc
    return counterexample_artifact_from_dict(parsed)


def save_counterexample_artifact(
    artifact: CounterexampleArtifact,
    path: str | Path,
) -> Path:
    """Validate and write a ``CounterexampleArtifact`` to a JSON file."""
    if not isinstance(artifact, CounterexampleArtifact):
        raise TypeError(
            "artifact must be a CounterexampleArtifact, "
            f"got {type(artifact).__name__}."
        )
    serialized = artifact.to_dict()
    counterexample_artifact_from_dict(serialized)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(serialized, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def load_counterexample_artifact(path: str | Path) -> CounterexampleArtifact:
    """Load and strictly validate a ``CounterexampleArtifact`` from a JSON file."""
    source = Path(path)
    raw_text = source.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in counterexample artifact {source}: {exc}"
        ) from exc
    return counterexample_artifact_from_dict(parsed)


def replay_counterexample_artifact(
    artifact: CounterexampleArtifact,
    operations: Sequence[ScheduledOperation[OpT] | OpT],
    *,
    create_state: Callable[[], StateT],
    create_adapter: Callable[[], CooperativeAdapter[StateT, OpT]],
    expected_adapter_id: str | None = None,
    verify_operation_ids: bool = True,
    use_original_schedule: bool = False,
    invariants: Sequence[InvariantCheck[StateT]] = (),
    check_invariants_each_step: bool = False,
    linearizability_spec: SystemAdapter[StateT, OpT] | None = None,
    result_matcher: ResultMatcher | None = None,
    max_linearizability_states: int = 10_000,
    max_steps: int | None = None,
) -> ScheduleExecutionResult[StateT, OpT]:
    """Strictly replay a loaded ``CounterexampleArtifact`` via Phase 11 ``replay_schedule()``.

    Compatibility checks performed before replay:
    - If ``expected_adapter_id`` is provided and differs from
      ``artifact.adapter_id``, raises ``ValueError``.
    - If ``verify_operation_ids=True`` (default), verifies that the supplied
      ``operations`` expose the exact set of ``operation_ids`` recorded in the
      artifact (raising ``ValueError`` on mismatch). Set
      ``verify_operation_ids=False`` to defer directly to ``replay_schedule()``
      strict decision validation (which still reports ``INVALID_SCHEDULE`` on
      any unknown or non-runnable decision).
    - If ``use_original_schedule=True``, replays ``artifact.original_schedule``
      instead of ``artifact.schedule`` (raising ``ValueError`` if absent).
    """
    if not isinstance(artifact, CounterexampleArtifact):
        raise TypeError(
            "artifact must be a CounterexampleArtifact, "
            f"got {type(artifact).__name__}."
        )
    if expected_adapter_id is not None and artifact.adapter_id != expected_adapter_id:
        raise ValueError(
            f"Incompatible counterexample artifact: artifact.adapter_id="
            f"{artifact.adapter_id!r} != expected_adapter_id={expected_adapter_id!r}."
        )

    normalized_ops = normalize_operations(operations)
    if verify_operation_ids:
        supplied_ids = {op.op_id for op in normalized_ops}
        expected_ids = set(artifact.operation_ids)
        if supplied_ids != expected_ids:
            missing = sorted(expected_ids - supplied_ids)
            extra = sorted(supplied_ids - expected_ids)
            raise ValueError(
                "Supplied operations do not match artifact operation_ids "
                f"(missing={missing}, extra={extra})."
            )

    if use_original_schedule:
        if artifact.original_schedule is None:
            raise ValueError(
                "Artifact does not contain an original_schedule to replay."
            )
        target_schedule = artifact.original_schedule
    else:
        target_schedule = artifact.schedule

    return replay_schedule(
        normalized_ops,
        target_schedule,
        create_state=create_state,
        create_adapter=create_adapter,
        invariants=invariants,
        check_invariants_each_step=check_invariants_each_step,
        linearizability_spec=linearizability_spec,
        result_matcher=result_matcher,
        max_linearizability_states=max_linearizability_states,
        max_steps=max_steps,
    )


__all__ = [
    "COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION",
    "CounterexampleArtifact",
    "counterexample_artifact_from_dict",
    "counterexample_artifact_from_json",
    "counterexample_from_execution_result",
    "counterexample_from_shrink_result",
    "load_counterexample_artifact",
    "replay_counterexample_artifact",
    "save_counterexample_artifact",
]
