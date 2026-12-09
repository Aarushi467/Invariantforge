"""Independent cooperative scheduling example: Shared Counter lost-update race.

Demonstrates Phase 11's Cooperative Controlled Interleaving Scheduler
(``invariantforge.scheduler``) using **zero OS threads** and **zero timing
sleeps** — every race is exposed deterministically at explicit cooperative
``YieldPoint`` boundaries:

1. ``UnsafeCooperativeCounterAdapter``: each ``Increment`` reads ``state.value``,
   yields at ``"after_read"``, computes ``observed + delta``, yields at
   ``"after_compute"``, and writes back — exposing a classic lost-update race.
2. ``SafeCooperativeCounterAdapter``: guards the read-compute-write critical
   section with a cooperative lock (``YieldPoint(..., can_resume=...)``),
   preserving yield points while preventing concurrent critical-section entry.
3. Four stages:
   - Stage 1: ``explore_schedules`` finds a failing interleaving on the unsafe
     counter (violating both the final-sum invariant and Phase 10
     linearizability).
   - Stage 2: Exact schedule serialization (``Schedule.to_dict`` / ``from_dict``)
     and ``replay_schedule`` reproduce the exact trace and failure.
   - Stage 3: Supplying an invalid schedule fails loudly with
     ``ScheduleStatus.INVALID_SCHEDULE`` and the offending decision index.
   - Stage 4: ``explore_schedules`` exhaustively verifies all reachable
     interleavings of the safe locked counter (``complete=True``, ``passed=True``).

Scope boundary:
This scheduler controls interleaving ONLY at the explicit ``yield`` points
written into the cooperative adapter. It does not control arbitrary OS threads,
uninstrumented Python code, or external network/database services.

Run directly from the repository root:

    .venv/bin/python examples/cooperative_counter_domain.py
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from invariantforge.adapter import (
    InvariantViolation,
    OperationResult,
    StateFingerprint,
)
from invariantforge.scheduler import (
    CooperativeProgram,
    ExplorationResult,
    Schedule,
    ScheduledOperation,
    ScheduleExecutionResult,
    ScheduleStatus,
    YieldPoint,
    explore_schedules,
    replay_schedule,
    run_cooperative_to_completion,
)
from invariantforge.shrinking import (
    ShrinkResult,
    match_invariant,
    shrink_failure_result,
)


# ---------------------------------------------------------------------------
# 1. Domain State & Operations
# ---------------------------------------------------------------------------


class CounterOutcome(StrEnum):
    """Structured outcomes for shared counter operations."""

    SUCCEEDED = "SUCCEEDED"


@dataclass
class CounterState:
    """Shared integer counter plus committed-delta ledger and optional lock holder."""

    value: int = 0
    committed_total: int = 0
    locked_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "committed_total": self.committed_total,
            "locked_by": self.locked_by,
        }


@dataclass(frozen=True)
class Increment:
    """Increment the shared counter by ``delta``."""

    delta: int
    actor: str = "worker"

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Increment", "delta": self.delta, "actor": self.actor}


@dataclass(frozen=True)
class ReadCounter:
    """Read the current counter value."""

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "ReadCounter"}


CounterOperation = Increment | ReadCounter


# ---------------------------------------------------------------------------
# 2. Pure Sequential Reference Specification & Result Matcher
# ---------------------------------------------------------------------------


class SequentialCounterSpec:
    """Pure sequential ``SystemAdapter`` used as Phase 10 linearizability oracle."""

    def snapshot(self, state: CounterState) -> CounterState:
        return CounterState(
            value=state.value,
            committed_total=state.committed_total,
            locked_by=state.locked_by,
        )

    def fingerprint(self, state: CounterState) -> StateFingerprint:
        return (state.value,)

    def may_reject(self, state: CounterState, operation: CounterOperation) -> bool:
        return False

    def execute(
        self,
        state: CounterState,
        operation: CounterOperation,
    ) -> OperationResult:
        if isinstance(operation, Increment):
            state.value += operation.delta
            state.committed_total += operation.delta
            return OperationResult(
                executed=True,
                outcome=CounterOutcome.SUCCEEDED,
                message=f"Incremented by {operation.delta} -> {state.value}.",
                details={"new_value": state.value},
            )
        if isinstance(operation, ReadCounter):
            return OperationResult(
                executed=True,
                outcome=CounterOutcome.SUCCEEDED,
                message=f"Read counter -> {state.value}.",
                details={"value": state.value},
            )
        raise TypeError(f"Unsupported operation: {type(operation).__name__}")


def counter_result_matcher(
    observed: OperationResult,
    expected: OperationResult,
) -> bool:
    """Compare outcome semantics plus returned counter values."""
    if observed.executed != expected.executed or observed.outcome != expected.outcome:
        return False
    if "new_value" in expected.details and observed.details.get("new_value") != expected.details.get("new_value"):
        return False
    if "value" in expected.details and observed.details.get("value") != expected.details.get("value"):
        return False
    return True


# ---------------------------------------------------------------------------
# 3. Cooperative Adapters (Unsafe Lost-Update vs. Safe Cooperative Lock)
# ---------------------------------------------------------------------------


class UnsafeCooperativeCounterAdapter(SequentialCounterSpec):
    """Unsafe cooperative counter exposing explicit yield points around read-compute-write."""

    def execute(
        self,
        state: CounterState,
        operation: CounterOperation,
    ) -> OperationResult:
        return run_cooperative_to_completion(self.execute_cooperative(state, operation))

    def execute_cooperative(
        self,
        state: CounterState,
        operation: CounterOperation,
    ) -> CooperativeProgram:
        if isinstance(operation, Increment):
            observed = state.value
            yield YieldPoint("after_read")
            computed = observed + operation.delta
            yield YieldPoint("after_compute")
            state.value = computed
            state.committed_total += operation.delta
            return OperationResult(
                executed=True,
                outcome=CounterOutcome.SUCCEEDED,
                message=f"{operation.actor} wrote {computed} (read {observed}).",
                details={"new_value": computed},
            )
        if isinstance(operation, ReadCounter):
            val = state.value
            yield YieldPoint("after_read")
            return OperationResult(
                executed=True,
                outcome=CounterOutcome.SUCCEEDED,
                message=f"Read counter -> {val}.",
                details={"value": val},
            )
        raise TypeError(f"Unsupported operation: {type(operation).__name__}")


class SafeCooperativeCounterAdapter(SequentialCounterSpec):
    """Synchronized cooperative counter guarding read-compute-write with a cooperative lock."""

    def execute(
        self,
        state: CounterState,
        operation: CounterOperation,
    ) -> OperationResult:
        return run_cooperative_to_completion(self.execute_cooperative(state, operation))

    def execute_cooperative(
        self,
        state: CounterState,
        operation: CounterOperation,
    ) -> CooperativeProgram:
        if isinstance(operation, Increment):
            while state.locked_by is not None:
                yield YieldPoint(
                    label="wait_lock",
                    blocked_reason=f"waiting for lock held by {state.locked_by}",
                    can_resume=lambda: state.locked_by is None,
                )
            state.locked_by = operation.actor
            try:
                observed = state.value
                yield YieldPoint("after_read_locked")
                computed = observed + operation.delta
                yield YieldPoint("after_compute_locked")
                state.value = computed
                state.committed_total += operation.delta
            finally:
                state.locked_by = None
            return OperationResult(
                executed=True,
                outcome=CounterOutcome.SUCCEEDED,
                message=f"{operation.actor} atomically wrote {computed}.",
                details={"new_value": computed},
            )
        if isinstance(operation, ReadCounter):
            while state.locked_by is not None:
                yield YieldPoint(
                    label="wait_lock",
                    blocked_reason=f"waiting for lock held by {state.locked_by}",
                    can_resume=lambda: state.locked_by is None,
                )
            val = state.value
            yield YieldPoint("after_read")
            return OperationResult(
                executed=True,
                outcome=CounterOutcome.SUCCEEDED,
                message=f"Read counter -> {val}.",
                details={"value": val},
            )
        raise TypeError(f"Unsupported operation: {type(operation).__name__}")


# ---------------------------------------------------------------------------
# 4. Invariant & End-to-End 4-Stage Demo
# ---------------------------------------------------------------------------


def make_expected_total_invariant(
    expected_total: int,
):
    """Return an ``InvariantCheck`` asserting ``state.value == expected_total``."""

    def check_expected_total(state: CounterState) -> InvariantViolation | None:
        if state.value != expected_total:
            return InvariantViolation(
                invariant_name="counter_no_lost_update",
                message=(
                    f"Lost update detected: final counter value={state.value}, "
                    f"expected={expected_total}."
                ),
                details={"actual": state.value, "expected": expected_total},
            )
        return None

    return check_expected_total


def check_committed_matches_value(state: CounterState) -> InvariantViolation | None:
    """Per-step invariant: counter ``value`` must match ``committed_total``."""
    if state.value != state.committed_total:
        return InvariantViolation(
            invariant_name="counter_no_lost_update",
            message=(
                f"Lost update detected: counter value={state.value}, "
                f"committed_total={state.committed_total}."
            ),
            details={"actual": state.value, "expected": state.committed_total},
        )
    return None


@dataclass(frozen=True)
class CooperativeCounterDemoResults:
    """Structured results returned by ``run_demo()`` for inspection and testing."""

    unsafe_exploration: ExplorationResult[CounterState, CounterOperation]
    replayed_failure: ScheduleExecutionResult[CounterState, CounterOperation]
    invalid_replay: ScheduleExecutionResult[CounterState, CounterOperation]
    safe_exploration: ExplorationResult[CounterState, CounterOperation]
    shrinking_exploration: ExplorationResult[CounterState, CounterOperation] | None = None
    shrink_result: ShrinkResult[CounterState, CounterOperation] | None = None
    minimized_replay: ScheduleExecutionResult[CounterState, CounterOperation] | None = None


def default_workload() -> tuple[ScheduledOperation[CounterOperation], ...]:
    """Two cooperative increments of +1 and +2 on a counter starting at 0."""
    return (
        ScheduledOperation("inc_a", Increment(delta=1, actor="inc_a"), worker_id=0),
        ScheduledOperation("inc_b", Increment(delta=2, actor="inc_b"), worker_id=1),
    )


def shrinking_workload() -> tuple[ScheduledOperation[CounterOperation], ...]:
    """Four-operation workload with leading/trailing reads around two increments."""
    return (
        ScheduledOperation("audit_pre", ReadCounter(), worker_id=0),
        ScheduledOperation("inc_a", Increment(delta=1, actor="inc_a"), worker_id=1),
        ScheduledOperation("inc_b", Increment(delta=2, actor="inc_b"), worker_id=2),
        ScheduledOperation("audit_post", ReadCounter(), worker_id=3),
    )


def run_demo() -> CooperativeCounterDemoResults:
    """Run all four cooperative-scheduling demonstration stages."""
    workload = default_workload()
    invariants = (make_expected_total_invariant(3),)
    spec = SequentialCounterSpec()

    # Stage 1: Explore interleavings of the unsafe counter until a lost update is found.
    unsafe_exploration = explore_schedules(
        workload,
        create_state=CounterState,
        create_adapter=UnsafeCooperativeCounterAdapter,
        invariants=invariants,
        linearizability_spec=spec,
        result_matcher=counter_result_matcher,
        max_schedules=64,
        max_steps=16,
        stop_on_first_failure=True,
    )
    if unsafe_exploration.first_failure is None:
        raise RuntimeError("Expected unsafe cooperative counter to expose a lost update.")

    # Stage 2: Serialize and exactly replay the failing schedule.
    saved_json = json.dumps(unsafe_exploration.first_failure.schedule.to_dict())
    loaded_schedule = Schedule.from_dict(json.loads(saved_json))
    replayed_failure = replay_schedule(
        workload,
        loaded_schedule,
        create_state=CounterState,
        create_adapter=UnsafeCooperativeCounterAdapter,
        invariants=invariants,
        linearizability_spec=spec,
        result_matcher=counter_result_matcher,
    )

    # Stage 3: Demonstrate strict invalid-schedule rejection (selecting completed op).
    bad_schedule = Schedule(decisions=("inc_a", "inc_a", "inc_a", "inc_a"))
    invalid_replay = replay_schedule(
        workload,
        bad_schedule,
        create_state=CounterState,
        create_adapter=UnsafeCooperativeCounterAdapter,
        invariants=invariants,
    )

    # Stage 4: Exhaustively explore all interleavings of the safe locked counter.
    safe_exploration = explore_schedules(
        workload,
        create_state=CounterState,
        create_adapter=SafeCooperativeCounterAdapter,
        invariants=invariants,
        linearizability_spec=spec,
        result_matcher=counter_result_matcher,
        max_schedules=64,
        max_steps=16,
        stop_on_first_failure=False,
    )

    # Stage 5: Discover a longer failing schedule (with leading read) and shrink it.
    shrink_ops = shrinking_workload()
    shrinking_exploration = explore_schedules(
        shrink_ops,
        create_state=CounterState,
        create_adapter=UnsafeCooperativeCounterAdapter,
        invariants=(check_committed_matches_value,),
        check_invariants_each_step=True,
        max_schedules=64,
        max_steps=20,
        stop_on_first_failure=True,
    )
    if shrinking_exploration.first_failure is None:
        raise RuntimeError("Expected 4-operation workload to expose a lost update.")

    shrink_result = shrink_failure_result(
        shrink_ops,
        shrinking_exploration.first_failure,
        create_state=CounterState,
        create_adapter=UnsafeCooperativeCounterAdapter,
        invariants=(check_committed_matches_value,),
        check_invariants_each_step=True,
        failure_predicate=match_invariant("counter_no_lost_update"),
        max_candidates=64,
    )
    minimized_replay = replay_schedule(
        shrink_ops,
        shrink_result.reduced_schedule,
        create_state=CounterState,
        create_adapter=UnsafeCooperativeCounterAdapter,
        invariants=(check_committed_matches_value,),
        check_invariants_each_step=True,
    )

    return CooperativeCounterDemoResults(
        unsafe_exploration=unsafe_exploration,
        replayed_failure=replayed_failure,
        invalid_replay=invalid_replay,
        safe_exploration=safe_exploration,
        shrinking_exploration=shrinking_exploration,
        shrink_result=shrink_result,
        minimized_replay=minimized_replay,
    )


def main(argv: Sequence[str] | None = None) -> int:
    _ = argv
    results = run_demo()

    print("=== 1. Unsafe Counter Bounded Exploration (Lost-Update Race) ===")
    print(
        f"Passed: {results.unsafe_exploration.passed} "
        f"(schedules_explored={results.unsafe_exploration.schedules_explored}, "
        f"complete={results.unsafe_exploration.complete})"
    )
    if results.unsafe_exploration.first_failure is not None:
        print(results.unsafe_exploration.first_failure.format_report())

    print("\n=== 2. Exact Schedule Replay Verification ===")
    same_trace = (
        results.unsafe_exploration.first_failure is not None
        and results.replayed_failure.trace == results.unsafe_exploration.first_failure.trace
        and results.replayed_failure.final_state == results.unsafe_exploration.first_failure.final_state
    )
    print(
        f"Exact replay status={results.replayed_failure.status.value}, "
        f"identical_trace_and_state={same_trace}"
    )

    print("\n=== 3. Invalid Schedule Detection ===")
    print(
        f"Invalid schedule status={results.invalid_replay.status.value}, "
        f"decision_index={results.invalid_replay.invalid_decision_index}, "
        f"reason={results.invalid_replay.invalid_reason}"
    )

    print("\n=== 4. Safe Cooperative-Lock Counter Exploration ===")
    print(
        f"Passed: {results.safe_exploration.passed} "
        f"(schedules_explored={results.safe_exploration.schedules_explored}, "
        f"complete={results.safe_exploration.complete})"
    )

    if results.shrink_result is not None and results.minimized_replay is not None:
        print("\n=== 5. Cooperative Schedule Shrinking & Minimized Replay ===")
        print(results.shrink_result.format_summary())
        print("")
        print(results.minimized_replay.format_report())
        same_inv = any(
            v.invariant_name == "counter_no_lost_update"
            for v in results.minimized_replay.violations
        )
        print(
            f"Minimized replay status={results.minimized_replay.status.value}, "
            f"reproduces_lost_update={same_inv}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
