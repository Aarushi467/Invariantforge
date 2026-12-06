"""Core domain-agnostic stateful testing engine for InvariantForge.

Provides:
- ``OperationHistoryEntry``, ``FailureReport``, ``ExecutionReport``: structured
  execution trace and failure report dataclasses.
- ``InvariantEngine``: executes operations sequentially through a
  ``SystemAdapter``, records history, checks invariants after every step,
  enforces rejected-operation state immutability, optionally tracks
  state-transition coverage, halts immediately on the first violation, and
  builds a structured ``FailureReport``.
- ``run_stateful_test``: programmatic entry point delegating to the
  domain-agnostic Hypothesis runner (``invariantforge.runner.run_stateful_test``),
  with lazy compatibility handling for built-in e-commerce machine upgrade flags.

This module has zero top-level imports from any domain module. Legacy
e-commerce state-machine and adapter symbols live in
``invariantforge.domains.ecommerce`` and remain lazily accessible here for
backward compatibility.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, cast

from hypothesis.stateful import RuleBasedStateMachine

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
from invariantforge.metrics import (
    ExplorationMetrics,
    MetricsAccumulator,
    MilestoneExtractor,
    StateTransition,
)
from invariantforge.runner import (
    InvariantStateMachine,
    InvariantViolationError,
    StatefulEngineProtocol,
    StatefulTestResult,
    _UNSET,
    run_stateful_test as _run_generic_stateful_test,
)


@dataclass(frozen=True)
class OperationHistoryEntry(Generic[OpT]):
    """Single recorded step in an engine execution trace."""

    step: int
    operation: OpT
    result: OperationResult

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this history step."""
        return {
            "step": self.step,
            "operation": self.operation.to_dict(),
            "result": self.result.to_dict(),
        }


@dataclass(frozen=True)
class FailureReport(Generic[StateT, OpT]):
    """Structured failure report produced when an invariant is violated."""

    scenario_name: str
    violated_invariant: InvariantViolation
    all_violations: tuple[InvariantViolation, ...]
    operation_history: tuple[OperationHistoryEntry[OpT], ...]
    final_state: StateT

    @property
    def operation_sequence(self) -> tuple[OpT, ...]:
        """Return the exact sequence of operations leading to the violation."""
        return tuple(entry.operation for entry in self.operation_history)

    def to_dict(self) -> dict[str, Any]:
        """Return a structured, JSON-serializable failure report."""
        return {
            "scenario_name": self.scenario_name,
            "violated_invariant": self.violated_invariant.to_dict(),
            "all_violations": [v.to_dict() for v in self.all_violations],
            "operation_sequence": [
                entry.to_dict() for entry in self.operation_history
            ],
            "final_state": self.final_state.to_dict(),
        }

    def format_report(self) -> str:
        """Format the failure report as a readable diagnostic trace."""
        lines = [
            f"=== InvariantForge Failure Report ({self.scenario_name}) ===",
            f"Violated Invariant: {self.violated_invariant.invariant_name}",
            f"Message: {self.violated_invariant.message}",
        ]
        if self.violated_invariant.details:
            lines.append(
                f"Details: {json.dumps(self.violated_invariant.details, sort_keys=True)}"
            )
        lines.append("")
        lines.append(f"Operation Sequence ({len(self.operation_history)} step(s)):")
        for entry in self.operation_history:
            lines.append(
                f"  {entry.step}. {entry.operation} -> "
                f"{entry.result.outcome.value} (executed={entry.result.executed}): "
                f"{entry.result.message}"
            )
        lines.append("")
        lines.append("Final State:")
        lines.append(json.dumps(self.final_state.to_dict(), indent=2, sort_keys=True))
        return "\n".join(lines)


@dataclass(frozen=True)
class ExecutionReport(Generic[StateT, OpT]):
    """Outcome of running a fixed sequence of operations through ``InvariantEngine``."""

    passed: bool
    steps_executed: int
    operation_history: tuple[OperationHistoryEntry[OpT], ...]
    final_state: StateT
    failure: FailureReport[StateT, OpT] | None = None


class InvariantEngine(Generic[StateT, OpT]):
    """Executes operations, records history, and checks invariants after every step.

    Delegates domain-specific snapshotting, operation execution, fingerprinting,
    and rejection hints through a ``SystemAdapter``. When ``adapter`` is omitted,
    lazily falls back to the built-in ``EcommerceAdapter`` for backward
    compatibility with existing e-commerce callers.
    """

    def __init__(
        self,
        initial_state: StateT,
        payment_processor: Any = None,
        *,
        invariants: Sequence[InvariantCheck[StateT]] | None = None,
        scenario_name: str = "default",
        track_transitions: bool = False,
        adapter: SystemAdapter[StateT, OpT] | None = None,
    ) -> None:
        if adapter is not None:
            if payment_processor is not None:
                raise ValueError(
                    "Cannot specify payment_processor when a custom adapter is provided."
                )
            self.adapter: SystemAdapter[StateT, OpT] = adapter
            self.payment_processor: Any = getattr(adapter, "payment_processor", None)
            self.invariants: tuple[InvariantCheck[StateT], ...] = (
                tuple(invariants) if invariants is not None else ()
            )
        else:
            from invariantforge.domains.ecommerce.adapter import (
                EcommerceAdapter,
                _state_fingerprint as default_state_fingerprint,
            )
            from invariantforge.invariants import DEFAULT_INVARIANTS
            from invariantforge.operations import IdempotentPaymentProcessor

            resolved_processor = (
                payment_processor
                if payment_processor is not None
                else IdempotentPaymentProcessor()
            )
            fingerprint_fn = globals().get(
                "_state_fingerprint",
                default_state_fingerprint,
            )
            self.payment_processor = resolved_processor
            self.adapter = cast(
                SystemAdapter[StateT, OpT],
                EcommerceAdapter(
                    payment_processor=resolved_processor,
                    fingerprint_fn=fingerprint_fn,
                ),
            )
            self.invariants = (
                tuple(invariants)
                if invariants is not None
                else cast(tuple[InvariantCheck[StateT], ...], DEFAULT_INVARIANTS)
            )

        self.state: StateT = self.adapter.snapshot(initial_state)
        self.scenario_name: str = scenario_name
        self.track_transitions: bool = track_transitions
        self.history: list[OperationHistoryEntry[OpT]] = []
        self.observed_states: set[StateFingerprint] = (
            {self.adapter.fingerprint(self.state)} if track_transitions else set()
        )
        self.observed_transitions: list[StateTransition] = []
        self.failure_report: FailureReport[StateT, OpT] | None = None

    @property
    def has_failed(self) -> bool:
        """Return True if an invariant violation has stopped this engine."""
        return self.failure_report is not None

    def check_invariants(self) -> list[InvariantViolation]:
        """Run all configured invariant checks against the current state."""
        return evaluate_invariants(self.state, self.invariants)

    def assert_invariants(self) -> None:
        """Verify invariants hold on the current state, raising on failure.

        If the engine has already halted due to an earlier violation, re-raises
        that recorded ``FailureReport``. Otherwise evaluates all configured
        invariants and, if any fail, snapshots state through ``self.adapter``,
        records ``self.failure_report``, and raises ``InvariantViolationError``.
        """
        if self.failure_report is not None:
            raise InvariantViolationError(self.failure_report)
        violations = self.check_invariants()
        if violations:
            report = FailureReport(
                scenario_name=self.scenario_name,
                violated_invariant=violations[0],
                all_violations=tuple(violations),
                operation_history=tuple(self.history),
                final_state=self.adapter.snapshot(self.state),
            )
            self.failure_report = report
            raise InvariantViolationError(report)

    def execute(
        self,
        operation: OpT,
        *,
        raise_on_violation: bool = False,
    ) -> OperationHistoryEntry[OpT]:
        """Execute a single operation, record history, and validate invariants.

        Enforces that **every** rejected operation (``result.executed is False``)
        leaves ``self.state`` completely unchanged. Uses the adapter's
        lightweight immutable fingerprint instead of ``copy.deepcopy`` and skips
        fingerprinting when transition tracking is disabled and
        ``adapter.may_reject(...)`` is ``False``.

        Raises ``RuntimeError`` if called after the engine has already stopped
        due to an earlier invariant violation.
        """
        if self.failure_report is not None:
            raise RuntimeError(
                "Engine already halted after invariant violation "
                f"{self.failure_report.violated_invariant.invariant_name!r}."
            )

        may_reject = self.adapter.may_reject(self.state, operation)
        fingerprint_before = (
            self.adapter.fingerprint(self.state)
            if (self.track_transitions or may_reject)
            else None
        )

        result = self.adapter.execute(self.state, operation)
        entry = OperationHistoryEntry(
            step=len(self.history) + 1,
            operation=operation,
            result=result,
        )
        self.history.append(entry)

        fingerprint_after = (
            self.adapter.fingerprint(self.state)
            if (
                self.track_transitions
                or (not result.executed and fingerprint_before is not None)
            )
            else None
        )

        if (
            self.track_transitions
            and result.executed
            and fingerprint_before is not None
            and fingerprint_after is not None
            and fingerprint_after != fingerprint_before
        ):
            self.observed_states.add(fingerprint_before)
            self.observed_states.add(fingerprint_after)
            self.observed_transitions.append(
                StateTransition(
                    operation_name=type(operation).__name__,
                    before_state=fingerprint_before,
                    after_state=fingerprint_after,
                )
            )

        violations = self.check_invariants()
        if (
            not result.executed
            and fingerprint_before is not None
            and fingerprint_after is not None
            and fingerprint_after != fingerprint_before
        ):
            violations.insert(
                0,
                InvariantViolation(
                    invariant_name="rejected_operation_no_state_mutation",
                    message=(
                        f"Rejected operation {type(operation).__name__} "
                        f"({result.outcome.value}) mutated system state."
                    ),
                    details={
                        "operation": operation.to_dict(),
                        "outcome": result.outcome.value,
                    },
                ),
            )

        if violations:
            report = FailureReport(
                scenario_name=self.scenario_name,
                violated_invariant=violations[0],
                all_violations=tuple(violations),
                operation_history=tuple(self.history),
                final_state=self.adapter.snapshot(self.state),
            )
            self.failure_report = report
            if raise_on_violation:
                raise InvariantViolationError(report)

        return entry

    def run_sequence(
        self,
        operations: Iterable[OpT],
        *,
        raise_on_violation: bool = False,
    ) -> ExecutionReport[StateT, OpT]:
        """Execute operations sequentially, stopping immediately on first violation."""
        for operation in operations:
            self.execute(operation, raise_on_violation=raise_on_violation)
            if self.failure_report is not None:
                break

        return ExecutionReport(
            passed=self.failure_report is None,
            steps_executed=len(self.history),
            operation_history=tuple(self.history),
            final_state=self.adapter.snapshot(self.state),
            failure=self.failure_report,
        )


def run_stateful_test(
    state_machine_cls: type[RuleBasedStateMachine],
    *,
    max_examples: int = 60,
    stateful_step_count: int = 25,
    derandomize: bool = False,
    seed: int | None = None,
    raise_on_violation: bool = False,
    coverage_guided: bool = False,
    enable_negative_probes: bool = False,
    milestone_extractor: MilestoneExtractor | None = _UNSET,
) -> StatefulTestResult:
    """Execute a Hypothesis stateful test run and return a structured result.

    Accepts any ``InvariantStateMachine`` or ``RuleBasedStateMachine`` subclass
    exposing ``self.engine``. When ``coverage_guided`` or
    ``enable_negative_probes`` is requested, lazily delegates machine upgrade
    resolution to the e-commerce reference domain (rejecting those flags for
    custom domains) before invoking ``invariantforge.runner.run_stateful_test``.
    """
    if not (
        isinstance(state_machine_cls, type)
        and issubclass(state_machine_cls, RuleBasedStateMachine)
    ):
        raise TypeError(
            "state_machine_cls must be a RuleBasedStateMachine subclass, "
            f"got {state_machine_cls!r}."
        )

    effective_cls: type[RuleBasedStateMachine] = state_machine_cls
    if coverage_guided or enable_negative_probes:
        from invariantforge.domains.ecommerce.state_machine import (
            resolve_ecommerce_state_machine,
        )

        effective_cls = resolve_ecommerce_state_machine(
            state_machine_cls,
            coverage_guided=coverage_guided,
            enable_negative_probes=enable_negative_probes,
        )

    return _run_generic_stateful_test(
        effective_cls,
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
        derandomize=derandomize,
        seed=seed,
        raise_on_violation=raise_on_violation,
        milestone_extractor=milestone_extractor,
    )


_LEGACY_ECOMMERCE_ADAPTER_EXPORTS: frozenset[str] = frozenset(
    {
        "ECOMMERCE_MILESTONES",
        "EcommerceAdapter",
        "EcommerceMilestoneExtractor",
        "_state_fingerprint",
    }
)
_LEGACY_ECOMMERCE_MACHINE_EXPORTS: frozenset[str] = frozenset(
    {
        "CoverageGuidedStateMachine",
        "EcommerceStateMachine",
        "ProbingCoverageGuidedStateMachine",
        "ProbingEcommerceStateMachine",
        "_BaseEcommerceStateMachine",
        "_MetricsAccumulator",
        "_TRACKED_MILESTONES",
        "create_state_machine",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LEGACY_ECOMMERCE_ADAPTER_EXPORTS:
        from invariantforge.domains.ecommerce import adapter as ecommerce_adapter

        return getattr(ecommerce_adapter, name)
    if name in _LEGACY_ECOMMERCE_MACHINE_EXPORTS:
        from invariantforge.domains.ecommerce import (
            state_machine as ecommerce_state_machine,
        )

        return getattr(ecommerce_state_machine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | _LEGACY_ECOMMERCE_ADAPTER_EXPORTS
        | _LEGACY_ECOMMERCE_MACHINE_EXPORTS
    )


__all__ = [
    "ExecutionReport",
    "ExplorationMetrics",
    "FailureReport",
    "InvariantEngine",
    "InvariantStateMachine",
    "InvariantViolationError",
    "MetricsAccumulator",
    "MilestoneExtractor",
    "OperationHistoryEntry",
    "StateFingerprint",
    "StateTransition",
    "StatefulEngineProtocol",
    "StatefulTestResult",
    "run_stateful_test",
]
