"""Opt-in cooperative controlled interleaving scheduler for InvariantForge.

Provides a generic, single-threaded deterministic scheduler that controls
interleaving strictly at explicit cooperative yield points exposed by a
``CooperativeAdapter``:

- ``YieldPoint`` & ``CooperativeAdapter``: Python-native generator protocol
  where each cooperative operation executes a deterministic segment of work,
  yields a stable label (optionally gated by ``can_resume`` for modeling locks
  or waits), and completes by returning an ``OperationResult``.
- ``Schedule`` & ``ScheduledOperation``: JSON-serializable representation of
  named operations and the exact sequence of ``op_id`` scheduling decisions.
- ``run_schedule`` & ``replay_schedule``: execute or exactly replay a supplied
  ``Schedule``, failing immediately with ``INVALID_SCHEDULE`` (decision index
  and reason) if any decision targets an unknown, completed, or blocked
  operation, or if the schedule ends early or has extra decisions.
- ``explore_schedules``: bounded iterative DFS exploration of distinct valid
  schedules with explicit ``max_schedules`` and ``max_steps`` bounds and honest
  completeness reporting (``complete=False`` whenever bounded or stopped early).
- Direct Phase 10 integration: every run emits ``LinearizabilityEvent`` tuples
  using exact logical invocation/response ticks so histories pass directly into
  ``invariantforge.linearizability.check_linearizability()``.

Scope boundary:
This scheduler controls execution **only** at explicit cooperative yield points
inside instrumented Python adapters. It does not control arbitrary OS threads,
uninstrumented Python bytecode, C extensions, or external HTTP/database servers.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Generic, Protocol

from invariantforge.adapter import (
    InvariantCheck,
    InvariantViolation,
    OpT,
    OperationResult,
    StateFingerprint,
    StateT,
    SystemAdapter,
    evaluate_invariants,
)
from invariantforge.linearizability import (
    LinearizabilityEvent,
    LinearizabilityResult,
    LinearizabilityStatus,
    ResultMatcher,
    check_linearizability,
)


@dataclass(frozen=True)
class YieldPoint:
    """Explicit cooperative pause boundary yielded by a ``CooperativeProgram``.

    - ``label``: stable, non-empty identifier for this yield boundary (e.g.,
      ``"after_read"``, ``"before_write"``, ``"wait_lock"``).
    - ``blocked_reason``: optional human-readable explanation when gated.
    - ``can_resume``: optional zero-arg predicate; while it returns ``False``,
      the operation is paused and NOT runnable (enabling cooperative lock/wait
      modeling and deadlock detection). When ``None``, the operation is
      immediately runnable.
    """

    label: str
    blocked_reason: str | None = None
    can_resume: Callable[[], bool] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(
                f"YieldPoint.label must be a non-empty string, got {self.label!r}."
            )

    def is_runnable(self) -> bool:
        """Return True if this yielded operation is eligible to be resumed."""
        if self.can_resume is None:
            return True
        return bool(self.can_resume())

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this yield point."""
        data: dict[str, Any] = {"label": self.label}
        if self.blocked_reason is not None:
            data["blocked_reason"] = self.blocked_reason
        return data


CooperativeProgram = Generator[YieldPoint | str, None, OperationResult]


class CooperativeAdapter(SystemAdapter[StateT, OpT], Protocol[StateT, OpT]):
    """Opt-in ``SystemAdapter`` extension exposing explicit cooperative yield points."""

    def execute_cooperative(
        self,
        state: StateT,
        operation: OpT,
    ) -> CooperativeProgram:
        """Return a cooperative generator for ``operation`` on ``state``.

        The generator yields ``YieldPoint`` (or non-empty ``str`` label) at
        each explicit pause point and returns an ``OperationResult`` when done.
        """
        ...


def run_cooperative_to_completion(program: CooperativeProgram) -> OperationResult:
    """Exhaust a single cooperative generator sequentially and return its ``OperationResult``."""
    try:
        while True:
            next(program)
    except StopIteration as stop:
        if not isinstance(stop.value, OperationResult):
            raise TypeError(
                "Cooperative program must return an OperationResult, "
                f"got {type(stop.value).__name__}."
            ) from None
        return stop.value


@dataclass(frozen=True)
class ScheduledOperation(Generic[OpT]):
    """One named operation participating in a cooperative scheduler workload."""

    op_id: str
    operation: OpT
    worker_id: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.op_id, str) or not self.op_id.strip():
            raise ValueError(
                f"ScheduledOperation.op_id must be a non-empty string, got {self.op_id!r}."
            )
        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int):
            raise ValueError(
                f"ScheduledOperation.worker_id must be an int, got {self.worker_id!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this scheduled operation."""
        return {
            "op_id": self.op_id,
            "worker_id": self.worker_id,
            "operation": self.operation.to_dict(),
        }


def normalize_operations(
    operations: Sequence[ScheduledOperation[OpT] | OpT],
) -> tuple[ScheduledOperation[OpT], ...]:
    """Normalize raw operations or ``ScheduledOperation``s into uniquely-ID'd tuples."""
    normalized: list[ScheduledOperation[OpT]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(operations):
        sched_op = (
            item
            if isinstance(item, ScheduledOperation)
            else ScheduledOperation(op_id=f"op_{idx}", operation=item, worker_id=idx)
        )
        if sched_op.op_id in seen_ids:
            raise ValueError(f"Duplicate ScheduledOperation op_id: {sched_op.op_id!r}.")
        seen_ids.add(sched_op.op_id)
        normalized.append(sched_op)
    return tuple(normalized)


@dataclass(frozen=True)
class Schedule:
    """Serializable sequence of ``op_id`` scheduling decisions."""

    decisions: tuple[str, ...]

    def __post_init__(self) -> None:
        normalized = tuple(self.decisions)
        for idx, op_id in enumerate(normalized):
            if not isinstance(op_id, str) or not op_id.strip():
                raise ValueError(
                    f"Schedule decision at index {idx} must be a non-empty string, "
                    f"got {op_id!r}."
                )
        object.__setattr__(self, "decisions", normalized)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {"decisions": list(self.decisions)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Schedule:
        """Deserialize and validate a ``Schedule`` from a JSON-compatible mapping."""
        if not isinstance(data, Mapping) or "decisions" not in data:
            raise ValueError("Schedule payload must be a mapping with 'decisions'.")
        raw = data["decisions"]
        if not isinstance(raw, list):
            raise ValueError("Schedule 'decisions' must be a list of strings.")
        return cls(decisions=tuple(raw))


class ScheduleStatus(StrEnum):
    """Terminal status of a single cooperative schedule execution."""

    COMPLETED = "COMPLETED"
    INVARIANT_FAILED = "INVARIANT_FAILED"
    DEADLOCKED = "DEADLOCKED"
    INVALID_SCHEDULE = "INVALID_SCHEDULE"
    STEP_LIMIT_EXCEEDED = "STEP_LIMIT_EXCEEDED"
    WORKER_ERROR = "WORKER_ERROR"


@dataclass(frozen=True)
class TraceStep:
    """One recorded scheduling decision and resulting transition."""

    decision_index: int
    tick: int
    op_id: str
    event: str
    yield_label: str | None = None
    blocked_reason: str | None = None
    outcome: str | None = None
    executed: bool | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this trace step."""
        data: dict[str, Any] = {
            "decision_index": self.decision_index,
            "tick": self.tick,
            "op_id": self.op_id,
            "event": self.event,
        }
        if self.yield_label is not None:
            data["yield_label"] = self.yield_label
        if self.blocked_reason is not None:
            data["blocked_reason"] = self.blocked_reason
        if self.outcome is not None:
            data["outcome"] = self.outcome
        if self.executed is not None:
            data["executed"] = self.executed
        if self.error is not None:
            data["error"] = self.error
        return data


@dataclass(frozen=True)
class ScheduleExecutionResult(Generic[StateT, OpT]):
    """Structured result of executing or replaying one cooperative schedule."""

    status: ScheduleStatus
    schedule: Schedule
    trace: tuple[TraceStep, ...]
    final_state: StateT
    final_fingerprint: StateFingerprint
    outcomes: Mapping[str, OperationResult | None]
    violations: tuple[InvariantViolation, ...]
    linearizability_events: tuple[LinearizabilityEvent[OpT], ...]
    linearizability_result: LinearizabilityResult[OpT] | None = None
    invalid_decision_index: int | None = None
    invalid_reason: str | None = None
    steps_executed: int = 0

    @property
    def passed(self) -> bool:
        """Return True iff all operations completed and all checks passed."""
        return self.status == ScheduleStatus.COMPLETED

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this execution result."""
        return {
            "status": self.status.value,
            "passed": self.passed,
            "schedule": self.schedule.to_dict(),
            "steps_executed": self.steps_executed,
            "trace": [step.to_dict() for step in self.trace],
            "outcomes": {
                op_id: (res.to_dict() if res is not None else None)
                for op_id, res in sorted(self.outcomes.items())
            },
            "violations": [v.to_dict() for v in self.violations],
            "linearizability_events": [
                ev.to_dict() for ev in self.linearizability_events
            ],
            "linearizability_result": (
                self.linearizability_result.to_dict()
                if self.linearizability_result is not None
                else None
            ),
            "invalid_decision_index": self.invalid_decision_index,
            "invalid_reason": self.invalid_reason,
            "final_state": self.final_state.to_dict(),
        }

    def format_report(self) -> str:
        """Render a concise, deterministic human-readable trace and outcome report."""
        lines = [
            f"=== Cooperative Schedule Result ({self.status.value}) ===",
            f"Schedule ({len(self.schedule.decisions)} decisions): {list(self.schedule.decisions)}",
        ]
        if self.invalid_reason is not None:
            lines.append(
                f"Invalid Schedule (decision_index={self.invalid_decision_index}): "
                f"{self.invalid_reason}"
            )
        if self.violations:
            lines.append(
                f"Primary Violation: {self.violations[0].invariant_name}: "
                f"{self.violations[0].message}"
            )
        if self.linearizability_result is not None:
            lines.append(
                f"Linearizability: {self.linearizability_result.status.value} "
                f"(witness={self.linearizability_result.linearization_order})"
            )
        lines.append("")
        lines.append(f"Execution Trace ({len(self.trace)} step(s)):")
        for step in self.trace:
            detail = ""
            if step.event == "YIELDED":
                detail = f" at yield='{step.yield_label}'"
                if step.blocked_reason:
                    detail += f" (blocked: {step.blocked_reason})"
            elif step.event == "COMPLETED":
                detail = f" -> {step.outcome} (executed={step.executed})"
            elif step.error is not None:
                detail = f" -> {step.error}"
            lines.append(
                f"  [{step.decision_index}] tick={step.tick} {step.op_id}: "
                f"{step.event}{detail}"
            )
        lines.append("")
        lines.append("Final State:")
        lines.append(json.dumps(self.final_state.to_dict(), indent=2, sort_keys=True))
        return "\n".join(lines)


@dataclass(frozen=True)
class ExplorationResult(Generic[StateT, OpT]):
    """Aggregated outcome of bounded cooperative schedule exploration."""

    passed: bool
    schedules_explored: int
    completed_schedules: int
    failed_schedules: int
    deadlocked_schedules: int
    step_limit_schedules: int
    complete: bool
    incomplete_reason: str | None
    first_failure: ScheduleExecutionResult[StateT, OpT] | None
    explored_results: tuple[ScheduleExecutionResult[StateT, OpT], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this exploration run."""
        return {
            "passed": self.passed,
            "schedules_explored": self.schedules_explored,
            "completed_schedules": self.completed_schedules,
            "failed_schedules": self.failed_schedules,
            "deadlocked_schedules": self.deadlocked_schedules,
            "step_limit_schedules": self.step_limit_schedules,
            "complete": self.complete,
            "incomplete_reason": self.incomplete_reason,
            "first_failure": (
                self.first_failure.to_dict() if self.first_failure is not None else None
            ),
        }


class _OperationSlot(Generic[OpT]):
    """Internal single-run tracking state for one cooperative operation."""

    __slots__ = (
        "event_id",
        "sched_op",
        "program",
        "current_yield",
        "completed",
        "failed",
        "result",
        "invoke_tick",
        "response_tick",
    )

    def __init__(
        self,
        event_id: int,
        sched_op: ScheduledOperation[OpT],
        program: CooperativeProgram,
    ) -> None:
        self.event_id = event_id
        self.sched_op = sched_op
        self.program = program
        self.current_yield: YieldPoint | None = None
        self.completed: bool = False
        self.failed: bool = False
        self.result: OperationResult | None = None
        self.invoke_tick: int | None = None
        self.response_tick: int | None = None

    @property
    def is_finished(self) -> bool:
        return self.completed or self.failed

    def is_runnable(self) -> bool:
        if self.is_finished:
            return False
        if self.current_yield is None:
            return True
        return self.current_yield.is_runnable()


class _CooperativeSession(Generic[StateT, OpT]):
    """Single deterministic execution session stepping cooperative generators."""

    def __init__(
        self,
        initial_state: StateT,
        adapter: CooperativeAdapter[StateT, OpT],
        operations: tuple[ScheduledOperation[OpT], ...],
        *,
        invariants: Sequence[InvariantCheck[StateT]] = (),
        check_invariants_each_step: bool = False,
        linearizability_spec: SystemAdapter[StateT, OpT] | None = None,
        result_matcher: ResultMatcher | None = None,
        max_linearizability_states: int = 10_000,
    ) -> None:
        self.initial_state: StateT = adapter.snapshot(initial_state)
        self.state: StateT = adapter.snapshot(initial_state)
        self.adapter: CooperativeAdapter[StateT, OpT] = adapter
        self.operations: tuple[ScheduledOperation[OpT], ...] = operations
        self.invariants: tuple[InvariantCheck[StateT], ...] = tuple(invariants)
        self.check_invariants_each_step: bool = check_invariants_each_step
        self.linearizability_spec: SystemAdapter[StateT, OpT] | None = (
            linearizability_spec
        )
        self.result_matcher: ResultMatcher | None = result_matcher
        self.max_linearizability_states: int = max_linearizability_states

        self.slots: dict[str, _OperationSlot[OpT]] = {
            sched_op.op_id: _OperationSlot(
                event_id=idx + 1,
                sched_op=sched_op,
                program=adapter.execute_cooperative(self.state, sched_op.operation),
            )
            for idx, sched_op in enumerate(operations)
        }
        self.op_order: tuple[str, ...] = tuple(op.op_id for op in operations)
        self.decisions: list[str] = []
        self.trace: list[TraceStep] = []
        self.tick: int = 0
        self.violations: list[InvariantViolation] = []
        self.status: ScheduleStatus | None = None
        self.invalid_decision_index: int | None = None
        self.invalid_reason: str | None = None
        self.linearizability_result: LinearizabilityResult[OpT] | None = None

    def unfinished_ids(self) -> list[str]:
        return [op_id for op_id in self.op_order if not self.slots[op_id].is_finished]

    def runnable_ids(self) -> list[str]:
        return [op_id for op_id in self.op_order if self.slots[op_id].is_runnable()]

    def step(self, op_id: str) -> bool:
        """Advance ``op_id`` by one cooperative segment.

        Returns ``True`` if execution may continue, ``False`` if a terminal
        error, invalid decision, or per-step invariant violation halted the run.
        """
        decision_index = len(self.decisions)

        if op_id not in self.slots:
            self.status = ScheduleStatus.INVALID_SCHEDULE
            self.invalid_decision_index = decision_index
            self.invalid_reason = f"Unknown op_id {op_id!r}."
            self.trace.append(
                TraceStep(
                    decision_index=decision_index,
                    tick=self.tick,
                    op_id=op_id,
                    event="INVALID_DECISION",
                    error=self.invalid_reason,
                )
            )
            return False

        slot = self.slots[op_id]
        if slot.is_finished:
            self.status = ScheduleStatus.INVALID_SCHEDULE
            self.invalid_decision_index = decision_index
            self.invalid_reason = (
                f"Operation {op_id!r} is already completed and cannot be scheduled."
            )
            self.trace.append(
                TraceStep(
                    decision_index=decision_index,
                    tick=self.tick,
                    op_id=op_id,
                    event="INVALID_DECISION",
                    error=self.invalid_reason,
                )
            )
            return False

        if not slot.is_runnable():
            reason = (
                slot.current_yield.blocked_reason
                if slot.current_yield is not None and slot.current_yield.blocked_reason
                else "blocked at yield point"
            )
            self.status = ScheduleStatus.INVALID_SCHEDULE
            self.invalid_decision_index = decision_index
            self.invalid_reason = (
                f"Operation {op_id!r} is not runnable ({reason})."
            )
            self.trace.append(
                TraceStep(
                    decision_index=decision_index,
                    tick=self.tick,
                    op_id=op_id,
                    event="INVALID_DECISION",
                    error=self.invalid_reason,
                )
            )
            return False

        self.decisions.append(op_id)
        self.tick += 1
        if slot.invoke_tick is None:
            slot.invoke_tick = self.tick

        try:
            yielded = next(slot.program)
        except StopIteration as stop:
            if not isinstance(stop.value, OperationResult):
                slot.failed = True
                slot.response_tick = self.tick
                err = (
                    f"TypeError: Cooperative operation {op_id!r} returned "
                    f"{type(stop.value).__name__} instead of OperationResult."
                )
                self.status = ScheduleStatus.WORKER_ERROR
                self.trace.append(
                    TraceStep(
                        decision_index=decision_index,
                        tick=self.tick,
                        op_id=op_id,
                        event="ERROR",
                        error=err,
                    )
                )
                self.violations.append(
                    InvariantViolation(
                        invariant_name="cooperative_worker_error",
                        message=err,
                        details={"op_id": op_id, "decision_index": decision_index},
                    )
                )
                return False

            slot.completed = True
            slot.current_yield = None
            slot.result = stop.value
            slot.response_tick = self.tick
            self.trace.append(
                TraceStep(
                    decision_index=decision_index,
                    tick=self.tick,
                    op_id=op_id,
                    event="COMPLETED",
                    outcome=stop.value.outcome.value,
                    executed=stop.value.executed,
                )
            )
        except Exception as exc:
            slot.failed = True
            slot.response_tick = self.tick
            err = f"{type(exc).__name__}: {exc}"
            self.status = ScheduleStatus.WORKER_ERROR
            self.trace.append(
                TraceStep(
                    decision_index=decision_index,
                    tick=self.tick,
                    op_id=op_id,
                    event="ERROR",
                    error=err,
                )
            )
            self.violations.append(
                InvariantViolation(
                    invariant_name="cooperative_worker_error",
                    message=f"Cooperative operation {op_id!r} raised {err}",
                    details={
                        "op_id": op_id,
                        "decision_index": decision_index,
                        "error": err,
                    },
                )
            )
            return False
        else:
            if isinstance(yielded, str):
                try:
                    yp = YieldPoint(label=yielded)
                except ValueError as exc:
                    slot.failed = True
                    slot.response_tick = self.tick
                    err = f"ValueError: {exc}"
                    self.status = ScheduleStatus.WORKER_ERROR
                    self.trace.append(
                        TraceStep(
                            decision_index=decision_index,
                            tick=self.tick,
                            op_id=op_id,
                            event="ERROR",
                            error=err,
                        )
                    )
                    self.violations.append(
                        InvariantViolation(
                            invariant_name="cooperative_worker_error",
                            message=err,
                            details={"op_id": op_id, "decision_index": decision_index},
                        )
                    )
                    return False
            elif isinstance(yielded, YieldPoint):
                yp = yielded
            else:
                slot.failed = True
                slot.response_tick = self.tick
                err = (
                    f"TypeError: Cooperative operation {op_id!r} yielded "
                    f"{type(yielded).__name__}; expected YieldPoint or str."
                )
                self.status = ScheduleStatus.WORKER_ERROR
                self.trace.append(
                    TraceStep(
                        decision_index=decision_index,
                        tick=self.tick,
                        op_id=op_id,
                        event="ERROR",
                        error=err,
                    )
                )
                self.violations.append(
                    InvariantViolation(
                        invariant_name="cooperative_worker_error",
                        message=err,
                        details={"op_id": op_id, "decision_index": decision_index},
                    )
                )
                return False

            slot.current_yield = yp
            self.trace.append(
                TraceStep(
                    decision_index=decision_index,
                    tick=self.tick,
                    op_id=op_id,
                    event="YIELDED",
                    yield_label=yp.label,
                    blocked_reason=yp.blocked_reason,
                )
            )

        if self.check_invariants_each_step:
            step_violations = evaluate_invariants(self.state, self.invariants)
            if step_violations:
                self.violations.extend(step_violations)
                self.status = ScheduleStatus.INVARIANT_FAILED
                return False

        return True

    def build_linearizability_events(self) -> tuple[LinearizabilityEvent[OpT], ...]:
        """Build Phase 10 ``LinearizabilityEvent`` tuples from invoked operations."""
        events: list[LinearizabilityEvent[OpT]] = []
        for op_id in self.op_order:
            slot = self.slots[op_id]
            if slot.invoke_tick is None:
                continue
            events.append(
                LinearizabilityEvent(
                    event_id=slot.event_id,
                    worker_id=slot.sched_op.worker_id,
                    operation=slot.sched_op.operation,
                    result=slot.result if slot.completed else None,
                    invoke_tick=slot.invoke_tick,
                    response_tick=slot.response_tick if slot.completed else None,
                )
            )
        return tuple(events)

    def close_generators(self) -> None:
        """Close any unfinished cooperative generators cleanly."""
        for slot in self.slots.values():
            if not slot.is_finished:
                slot.program.close()

    def finalize(self, status: ScheduleStatus) -> ScheduleExecutionResult[StateT, OpT]:
        """Run end-of-schedule checks (when completed) and build result."""
        self.status = status
        lin_events = self.build_linearizability_events()

        if status == ScheduleStatus.COMPLETED:
            final_violations = evaluate_invariants(self.state, self.invariants)
            if final_violations:
                self.violations.extend(final_violations)
                self.status = ScheduleStatus.INVARIANT_FAILED

            if self.linearizability_spec is not None:
                self.linearizability_result = check_linearizability(
                    lin_events,
                    initial_state=self.initial_state,
                    spec_adapter=self.linearizability_spec,
                    result_matcher=self.result_matcher,
                    max_search_states=self.max_linearizability_states,
                )
                if (
                    self.linearizability_result.status
                    == LinearizabilityStatus.NON_LINEARIZABLE
                ):
                    self.violations.append(
                        InvariantViolation(
                            invariant_name="linearizability",
                            message=self.linearizability_result.message,
                            details=self.linearizability_result.to_dict(),
                        )
                    )
                    self.status = ScheduleStatus.INVARIANT_FAILED

        self.close_generators()

        return ScheduleExecutionResult(
            status=self.status,
            schedule=Schedule(decisions=tuple(self.decisions)),
            trace=tuple(self.trace),
            final_state=self.adapter.snapshot(self.state),
            final_fingerprint=self.adapter.fingerprint(self.state),
            outcomes={
                op_id: self.slots[op_id].result for op_id in sorted(self.op_order)
            },
            violations=tuple(self.violations),
            linearizability_events=lin_events,
            linearizability_result=self.linearizability_result,
            invalid_decision_index=self.invalid_decision_index,
            invalid_reason=self.invalid_reason,
            steps_executed=len(self.decisions),
        )


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return value


def run_schedule(
    operations: Sequence[ScheduledOperation[OpT] | OpT],
    schedule: Schedule | Sequence[str],
    *,
    initial_state: StateT,
    adapter: CooperativeAdapter[StateT, OpT],
    invariants: Sequence[InvariantCheck[StateT]] = (),
    check_invariants_each_step: bool = False,
    linearizability_spec: SystemAdapter[StateT, OpT] | None = None,
    result_matcher: ResultMatcher | None = None,
    max_linearizability_states: int = 10_000,
    max_steps: int | None = None,
) -> ScheduleExecutionResult[StateT, OpT]:
    """Execute an exact supplied ``Schedule`` against a ``CooperativeAdapter``.

    Strictly follows ``schedule.decisions`` without substituting or skipping
    decisions:
    - Selecting an unknown, completed, or non-runnable ``op_id`` immediately
      returns ``ScheduleStatus.INVALID_SCHEDULE`` with ``invalid_decision_index``
      and ``invalid_reason``.
    - Running out of decisions while operations remain unfinished (or having
      extra decisions after all operations complete) returns
      ``ScheduleStatus.INVALID_SCHEDULE`` (or ``ScheduleStatus.DEADLOCKED`` if
      all remaining operations are blocked at the moment the schedule ends).
    """
    sched = (
        schedule
        if isinstance(schedule, Schedule)
        else Schedule(decisions=tuple(schedule))
    )
    if max_steps is not None:
        _validate_positive_int("max_steps", max_steps)

    normalized_ops = normalize_operations(operations)
    session = _CooperativeSession(
        initial_state=initial_state,
        adapter=adapter,
        operations=normalized_ops,
        invariants=invariants,
        check_invariants_each_step=check_invariants_each_step,
        linearizability_spec=linearizability_spec,
        result_matcher=result_matcher,
        max_linearizability_states=max_linearizability_states,
    )

    for idx, op_id in enumerate(sched.decisions):
        if max_steps is not None and len(session.decisions) >= max_steps:
            return session.finalize(ScheduleStatus.STEP_LIMIT_EXCEEDED)

        if not session.unfinished_ids():
            session.invalid_decision_index = idx
            session.invalid_reason = (
                f"Schedule has extra decision {op_id!r} at index {idx} "
                "after all operations already completed."
            )
            session.trace.append(
                TraceStep(
                    decision_index=idx,
                    tick=session.tick,
                    op_id=op_id,
                    event="INVALID_DECISION",
                    error=session.invalid_reason,
                )
            )
            return session.finalize(ScheduleStatus.INVALID_SCHEDULE)

        if not session.step(op_id):
            assert session.status is not None
            return session.finalize(session.status)

    unfinished = session.unfinished_ids()
    if not unfinished:
        return session.finalize(ScheduleStatus.COMPLETED)

    if not session.runnable_ids():
        blocked_desc = {
            op_id: (
                session.slots[op_id].current_yield.blocked_reason
                or session.slots[op_id].current_yield.label
                if session.slots[op_id].current_yield is not None
                else "blocked"
            )
            for op_id in unfinished
        }
        session.violations.append(
            InvariantViolation(
                invariant_name="cooperative_deadlock",
                message=(
                    f"No runnable operations remain; unfinished blocked operations: "
                    f"{blocked_desc}"
                ),
                details={"blocked_operations": blocked_desc},
            )
        )
        return session.finalize(ScheduleStatus.DEADLOCKED)

    session.invalid_decision_index = len(sched.decisions)
    session.invalid_reason = (
        f"Schedule ended at decision index {len(sched.decisions)} while "
        f"unfinished operations remain: {unfinished}."
    )
    return session.finalize(ScheduleStatus.INVALID_SCHEDULE)


def replay_schedule(
    operations: Sequence[ScheduledOperation[OpT] | OpT],
    schedule: Schedule | Sequence[str],
    *,
    create_state: Callable[[], StateT],
    create_adapter: Callable[[], CooperativeAdapter[StateT, OpT]],
    invariants: Sequence[InvariantCheck[StateT]] = (),
    check_invariants_each_step: bool = False,
    linearizability_spec: SystemAdapter[StateT, OpT] | None = None,
    result_matcher: ResultMatcher | None = None,
    max_linearizability_states: int = 10_000,
    max_steps: int | None = None,
) -> ScheduleExecutionResult[StateT, OpT]:
    """Exactly replay a saved ``Schedule`` from a fresh state and adapter."""
    return run_schedule(
        operations,
        schedule,
        initial_state=create_state(),
        adapter=create_adapter(),
        invariants=invariants,
        check_invariants_each_step=check_invariants_each_step,
        linearizability_spec=linearizability_spec,
        result_matcher=result_matcher,
        max_linearizability_states=max_linearizability_states,
        max_steps=max_steps,
    )


def explore_schedules(
    operations: Sequence[ScheduledOperation[OpT] | OpT],
    *,
    create_state: Callable[[], StateT],
    create_adapter: Callable[[], CooperativeAdapter[StateT, OpT]],
    invariants: Sequence[InvariantCheck[StateT]] = (),
    check_invariants_each_step: bool = False,
    linearizability_spec: SystemAdapter[StateT, OpT] | None = None,
    result_matcher: ResultMatcher | None = None,
    max_linearizability_states: int = 10_000,
    max_schedules: int = 256,
    max_steps: int = 64,
    stop_on_first_failure: bool = True,
    seed: int | None = None,
    record_all_results: bool = False,
) -> ExplorationResult[StateT, OpT]:
    """Explore distinct valid cooperative interleavings within explicit bounds.

    Uses iterative LIFO prefix-DFS without recursion: each branch point pushes
    unexplored sibling decision prefixes onto a bounded stack and descends one
    valid path to completion, failure, deadlock, or ``max_steps``.

    Completeness semantics:
    ``ExplorationResult.complete`` is ``True`` **only** when every reachable
    schedule prefix was exhausted without hitting ``max_schedules``, hitting
    ``max_steps``, or stopping early on a failure.
    """
    _validate_positive_int("max_schedules", max_schedules)
    _validate_positive_int("max_steps", max_steps)

    normalized_ops = normalize_operations(operations)
    rng = random.Random(seed) if seed is not None else None

    # Stack of schedule prefixes to explore from fresh state/adapter.
    stack: list[tuple[str, ...]] = [()]
    schedules_explored = 0
    completed_schedules = 0
    failed_schedules = 0
    deadlocked_schedules = 0
    step_limit_schedules = 0
    first_failure: ScheduleExecutionResult[StateT, OpT] | None = None
    explored_results: list[ScheduleExecutionResult[StateT, OpT]] = []
    incomplete_reason: str | None = None

    while stack:
        if schedules_explored >= max_schedules:
            incomplete_reason = (
                f"Reached max_schedules={max_schedules} with "
                f"{len(stack)} unexplored branch prefix(es) remaining."
            )
            break

        prefix = stack.pop()
        session = _CooperativeSession(
            initial_state=create_state(),
            adapter=create_adapter(),
            operations=normalized_ops,
            invariants=invariants,
            check_invariants_each_step=check_invariants_each_step,
            linearizability_spec=linearizability_spec,
            result_matcher=result_matcher,
            max_linearizability_states=max_linearizability_states,
        )

        # Replay the committed prefix cleanly to reach the branch point.
        halted = False
        for op_id in prefix:
            if len(session.decisions) >= max_steps:
                halted = True
                result = session.finalize(ScheduleStatus.STEP_LIMIT_EXCEEDED)
                break
            if not session.step(op_id):
                halted = True
                assert session.status is not None
                result = session.finalize(session.status)
                break

        if not halted:
            while True:
                unfinished = session.unfinished_ids()
                if not unfinished:
                    result = session.finalize(ScheduleStatus.COMPLETED)
                    break

                runnable = session.runnable_ids()
                if not runnable:
                    blocked_desc = {
                        op_id: (
                            session.slots[op_id].current_yield.blocked_reason
                            or session.slots[op_id].current_yield.label
                            if session.slots[op_id].current_yield is not None
                            else "blocked"
                        )
                        for op_id in unfinished
                    }
                    session.violations.append(
                        InvariantViolation(
                            invariant_name="cooperative_deadlock",
                            message=(
                                "No runnable operations remain; unfinished blocked "
                                f"operations: {blocked_desc}"
                            ),
                            details={"blocked_operations": blocked_desc},
                        )
                    )
                    result = session.finalize(ScheduleStatus.DEADLOCKED)
                    break

                if len(session.decisions) >= max_steps:
                    result = session.finalize(ScheduleStatus.STEP_LIMIT_EXCEEDED)
                    break

                if rng is not None and len(runnable) > 1:
                    rng.shuffle(runnable)

                chosen = runnable[0]
                current_prefix = tuple(session.decisions)
                # Push remaining siblings in reverse so deterministic LIFO explores them in order.
                for sibling in reversed(runnable[1:]):
                    stack.append(current_prefix + (sibling,))

                if not session.step(chosen):
                    assert session.status is not None
                    result = session.finalize(session.status)
                    break

        schedules_explored += 1
        if record_all_results:
            explored_results.append(result)

        if result.status == ScheduleStatus.COMPLETED:
            completed_schedules += 1
        elif result.status == ScheduleStatus.DEADLOCKED:
            deadlocked_schedules += 1
            failed_schedules += 1
        elif result.status == ScheduleStatus.STEP_LIMIT_EXCEEDED:
            step_limit_schedules += 1
            failed_schedules += 1
            if incomplete_reason is None:
                incomplete_reason = (
                    f"Schedule exceeded max_steps={max_steps} before completion."
                )
        else:
            failed_schedules += 1

        if not result.passed:
            if first_failure is None:
                first_failure = result
            if stop_on_first_failure:
                if stack and incomplete_reason is None:
                    incomplete_reason = (
                        f"Stopped on first failure ({result.status.value}) with "
                        f"{len(stack)} unexplored branch prefix(es) remaining."
                    )
                break

    complete = (
        not stack
        and step_limit_schedules == 0
        and incomplete_reason is None
    )

    return ExplorationResult(
        passed=(failed_schedules == 0),
        schedules_explored=schedules_explored,
        completed_schedules=completed_schedules,
        failed_schedules=failed_schedules,
        deadlocked_schedules=deadlocked_schedules,
        step_limit_schedules=step_limit_schedules,
        complete=complete,
        incomplete_reason=incomplete_reason,
        first_failure=first_failure,
        explored_results=tuple(explored_results),
    )


__all__ = [
    "CooperativeAdapter",
    "CooperativeProgram",
    "ExplorationResult",
    "Schedule",
    "ScheduleExecutionResult",
    "ScheduleStatus",
    "ScheduledOperation",
    "TraceStep",
    "YieldPoint",
    "explore_schedules",
    "normalize_operations",
    "replay_schedule",
    "run_cooperative_to_completion",
    "run_schedule",
]
