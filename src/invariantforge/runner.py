"""Domain-agnostic Hypothesis stateful runner and base state machine.

This module provides the reusable stateful testing boundary for any domain
backed by ``InvariantEngine`` (or any compatible engine satisfying
``StatefulEngineProtocol``):

- ``InvariantStateMachine``: reusable ``RuleBasedStateMachine`` base class
  handling engine lifecycle, automatic ``@invariant()`` validation, transition
  coverage recording on ``teardown()``, and optional domain milestone extraction.
- ``run_stateful_test``: Hypothesis stateful runner supporting reproducible
  seeds, configurable example/step budgets, shrinking, ``InvariantViolationError``
  capture, and passive ``ExplorationMetrics`` collection.
- ``StatefulTestResult`` & ``InvariantViolationError``: domain-agnostic result
  and failure exception types.

This module intentionally has zero imports from any domain module (such as
e-commerce models, operations, invariants, guidance, probes, or scenarios).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from hypothesis import HealthCheck, seed as hypothesis_seed
from hypothesis import settings as hypothesis_settings
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    run_state_machine_as_test,
)

from invariantforge.metrics import (
    ExplorationMetrics,
    HistoryStep,
    MetricsAccumulator,
    MilestoneExtractor,
    StateFingerprint,
    StateTransition,
)

_UNSET: Any = object()


class StatefulEngineProtocol(Protocol):
    """Minimal engine interface consumed by ``InvariantStateMachine`` and the runner."""

    @property
    def history(self) -> Sequence[HistoryStep]: ...

    @property
    def observed_states(self) -> Iterable[StateFingerprint]: ...

    @property
    def observed_transitions(self) -> Sequence[StateTransition]: ...

    def execute(
        self,
        operation: Any,
        *,
        raise_on_violation: bool = False,
    ) -> Any: ...

    def assert_invariants(self) -> None: ...


@dataclass(frozen=True)
class StatefulTestResult:
    """Outcome of a Hypothesis stateful exploration run.

    When present, ``metrics`` aggregates activity, transition, and milestone
    counts across all state-machine instances observed during the Hypothesis
    run (including exploration, shrinking, and counterexample replay
    instances).
    """

    scenario_name: str
    passed: bool
    failure_report: Any = None
    metrics: ExplorationMetrics | None = None
    seed: int | None = None
    max_examples: int | None = None
    stateful_step_count: int | None = None


class InvariantViolationError(AssertionError):
    """Exception raised when an invariant check fails during execution."""

    def __init__(self, report: Any) -> None:
        self.report: Any = report
        super().__init__(report.format_report())


class InvariantStateMachine(RuleBasedStateMachine):
    """Domain-agnostic Hypothesis ``RuleBasedStateMachine`` backed by an engine.

    Custom domains subclass ``InvariantStateMachine``, implement
    ``create_engine()`` to construct a fresh ``InvariantEngine`` for their
    ``SystemAdapter`` and invariants, and define domain-specific ``@rule`` and
    ``@precondition`` methods calling ``self.execute(operation)`` (or
    ``self.engine.execute(operation, raise_on_violation=True)``).

    Provides:
    - ``self.engine`` initialization per state-machine run
    - automatic ``@invariant()`` verification via ``self.engine.assert_invariants()``
    - automatic transition coverage recording during ``teardown()``
    - optional ``milestone_extractor`` class attribute (``None`` by default)
    """

    scenario_name: str = "stateful_test"
    milestone_extractor: MilestoneExtractor | None = None
    _metrics_accumulator: MetricsAccumulator | None = None

    def __init__(self) -> None:
        super().__init__()
        self.engine: StatefulEngineProtocol = self.create_engine()

    def create_engine(self) -> StatefulEngineProtocol:
        """Construct and return a fresh engine instance for one stateful run."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement create_engine()."
        )

    def execute(self, operation: Any) -> Any:
        """Execute one domain operation on ``self.engine`` and raise on violation."""
        return self.engine.execute(operation, raise_on_violation=True)

    def teardown(self) -> None:
        try:
            engine = getattr(self, "engine", None)
            if self._metrics_accumulator is not None and engine is not None:
                self._metrics_accumulator.record_transitions(
                    engine.observed_states,
                    engine.observed_transitions,
                )
        finally:
            super().teardown()

    @invariant()
    def check_all_invariants_hold(self) -> None:
        """Verify invariants remain valid across every state-machine transition."""
        self.engine.assert_invariants()


def _extract_invariant_error(exc: BaseException) -> InvariantViolationError | None:
    """Recursively locate an ``InvariantViolationError`` (including in ExceptionGroups)."""
    if isinstance(exc, InvariantViolationError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub_exc in exc.exceptions:
            found = _extract_invariant_error(sub_exc)
            if found is not None:
                return found
    return None


def run_stateful_test(
    state_machine_cls: type[RuleBasedStateMachine],
    *,
    max_examples: int = 60,
    stateful_step_count: int = 25,
    derandomize: bool = False,
    seed: int | None = None,
    raise_on_violation: bool = False,
    milestone_extractor: MilestoneExtractor | None = _UNSET,
) -> StatefulTestResult:
    """Execute a domain-agnostic Hypothesis stateful test run.

    Accepts any ``InvariantStateMachine`` subclass (recommended) or plain
    ``RuleBasedStateMachine`` subclass exposing ``self.engine``.

    When Hypothesis detects an ``InvariantViolationError``, it shrinks the
    failing sequence to a minimal counterexample before re-raising. This runner
    captures that shrunk ``FailureReport`` unless ``raise_on_violation=True``.

    When ``seed`` is provided (an integer), it seeds Hypothesis's PRNG for this
    run via ``@hypothesis.seed(seed)`` on an ephemeral state-machine subclass,
    overriding ``derandomize`` for that invocation without mutating global
    Hypothesis state.
    """
    if not (
        isinstance(state_machine_cls, type)
        and issubclass(state_machine_cls, RuleBasedStateMachine)
    ):
        raise TypeError(
            "state_machine_cls must be a RuleBasedStateMachine subclass, "
            f"got {state_machine_cls!r}."
        )
    if (
        isinstance(max_examples, bool)
        or not isinstance(max_examples, int)
        or max_examples < 1
    ):
        raise ValueError(
            f"max_examples must be an integer >= 1, got {max_examples!r}."
        )
    if (
        isinstance(stateful_step_count, bool)
        or not isinstance(stateful_step_count, int)
        or stateful_step_count < 1
    ):
        raise ValueError(
            f"stateful_step_count must be an integer >= 1, got {stateful_step_count!r}."
        )
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}.")

    effective_cls = state_machine_cls
    scenario_name = getattr(effective_cls, "scenario_name", effective_cls.__name__)

    test_settings = hypothesis_settings(
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
        derandomize=derandomize,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    resolved_milestone_extractor: MilestoneExtractor | None = (
        getattr(effective_cls, "milestone_extractor", None)
        if milestone_extractor is _UNSET
        else milestone_extractor
    )
    accumulator = MetricsAccumulator(milestone_extractor=resolved_milestone_extractor)

    if issubclass(effective_cls, InvariantStateMachine):
        class MetricsCollectingStateMachine(effective_cls):  # type: ignore[valid-type, misc]
            def teardown(self) -> None:
                try:
                    accumulator.record_history(self.engine.history)
                finally:
                    super().teardown()

        MetricsCollectingStateMachine.__name__ = effective_cls.__name__
        MetricsCollectingStateMachine._metrics_accumulator = accumulator
        wrapped_cls: type[RuleBasedStateMachine] = MetricsCollectingStateMachine
    else:
        class PlainMetricsCollectingStateMachine(effective_cls):  # type: ignore[valid-type, misc]
            def teardown(self) -> None:
                try:
                    engine = getattr(self, "engine", None)
                    if engine is not None:
                        accumulator.record_history(
                            engine.history,
                            observed_states=getattr(engine, "observed_states", ()),
                            observed_transitions=getattr(
                                engine, "observed_transitions", ()
                            ),
                        )
                finally:
                    super().teardown()

        PlainMetricsCollectingStateMachine.__name__ = effective_cls.__name__
        wrapped_cls = PlainMetricsCollectingStateMachine

    machine_to_run: type[RuleBasedStateMachine] = wrapped_cls
    if seed is not None:
        machine_to_run = hypothesis_seed(seed)(wrapped_cls)

    try:
        run_state_machine_as_test(
            machine_to_run,
            settings=test_settings,
        )
    except BaseException as exc:
        violation_error = _extract_invariant_error(exc)
        if violation_error is None:
            raise
        if raise_on_violation:
            raise violation_error from exc
        return StatefulTestResult(
            scenario_name=scenario_name,
            passed=False,
            failure_report=violation_error.report,
            metrics=accumulator.build(),
            seed=seed,
            max_examples=max_examples,
            stateful_step_count=stateful_step_count,
        )

    return StatefulTestResult(
        scenario_name=scenario_name,
        passed=True,
        failure_report=None,
        metrics=accumulator.build(),
        seed=seed,
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
    )


__all__ = [
    "InvariantStateMachine",
    "InvariantViolationError",
    "StatefulEngineProtocol",
    "StatefulTestResult",
    "run_stateful_test",
]
