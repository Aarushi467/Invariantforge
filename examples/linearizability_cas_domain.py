"""Independent non-commutative linearizability example: Key-Value Register with CAS.

Demonstrates Phase 10's generic history-based linearizability checker
(``invariantforge.linearizability``) on non-commutative concurrent operations
(``Put``, ``Get``, ``CompareAndSwap``) where simple state bounds or
order-independent conservation sums cannot detect correctness violations:

1. Pure in-memory sequential reference specification (``SequentialRegisterSpec``)
   implementing ``SystemAdapter``.
2. Concurrent SUT (``ConcurrentRegisterAdapter``) with ``use_lock=False``
   (non-atomic check-then-act CAS allowing two concurrent CAS calls from the
   same expected value to both claim ``SUCCEEDED``) vs. ``use_lock=True``
   (atomic locked).
3. Semantic ``cas_result_matcher`` checking ``executed``, ``outcome``, and
   return values (``value`` / ``actual`` in ``OperationResult.details``).
4. Four end-to-end demonstration stages:
   - Stage 1: Direct detection of a double-winning CAS history
     (``NON_LINEARIZABLE``).
   - Stage 2: ``run_concurrent_trials`` + ``make_linearizability_invariant``
     discovers a non-linearizable race on the unlocked concurrent register.
   - Stage 3: Locked concurrent register passes all seeded concurrent trials
     and produces a concrete ``LINEARIZABLE`` witness order.
   - Stage 4: Exact-plan replay of the failing plan reproduces on the unlocked
     register and passes all attempts on the locked register.

Run directly from the repository root:

    .venv/bin/python examples/linearizability_cas_domain.py
    .venv/bin/python examples/linearizability_cas_domain.py --seed 42
"""

from __future__ import annotations

import argparse
import random
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from invariantforge.adapter import (
    OperationResult,
    StateFingerprint,
)
from invariantforge.concurrency import (
    ConcurrentBatch,
    ConcurrentTestResult,
    PlanStep,
    replay_concurrent_plan,
    run_concurrent_trials,
)
from invariantforge.linearizability import (
    LinearizabilityEvent,
    LinearizabilityResult,
    LinearizabilityStatus,
    check_linearizability,
    make_linearizability_invariant,
)


# ---------------------------------------------------------------------------
# 1. Domain State & Non-Commutative Operations
# ---------------------------------------------------------------------------


class RegisterOutcome(StrEnum):
    """Structured outcomes for Key-Value Register / CAS operations."""

    SUCCEEDED = "SUCCEEDED"
    CAS_MISMATCH = "CAS_MISMATCH"


@dataclass
class RegisterState:
    """In-memory key-value register mapping string keys to integer values."""

    values: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"values": dict(sorted(self.values.items()))}


@dataclass(frozen=True)
class Put:
    """Unconditionally write ``value`` to ``key``."""

    key: str
    value: int

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Put", "key": self.key, "value": self.value}


@dataclass(frozen=True)
class Get:
    """Read the current value of ``key`` (or ``None`` if absent)."""

    key: str

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Get", "key": self.key}


@dataclass(frozen=True)
class CompareAndSwap:
    """Atomically set ``key`` to ``new_value`` iff current value equals ``expected``."""

    key: str
    expected: int | None
    new_value: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "CompareAndSwap",
            "key": self.key,
            "expected": self.expected,
            "new_value": self.new_value,
        }


RegisterOperation = Put | Get | CompareAndSwap


# ---------------------------------------------------------------------------
# 2. Pure Sequential Reference Specification (SystemAdapter)
# ---------------------------------------------------------------------------


class SequentialRegisterSpec:
    """Pure, deterministic in-memory sequential specification for ``RegisterState``."""

    def snapshot(self, state: RegisterState) -> RegisterState:
        return RegisterState(values=dict(state.values))

    def fingerprint(self, state: RegisterState) -> StateFingerprint:
        return tuple(sorted(state.values.items()))

    def may_reject(
        self,
        state: RegisterState,
        operation: RegisterOperation,
    ) -> bool:
        return isinstance(operation, CompareAndSwap)

    def execute(
        self,
        state: RegisterState,
        operation: RegisterOperation,
    ) -> OperationResult:
        if isinstance(operation, Put):
            state.values[operation.key] = operation.value
            return OperationResult(
                executed=True,
                outcome=RegisterOutcome.SUCCEEDED,
                message=f"Put {operation.key}={operation.value}.",
                details={"value": operation.value},
            )

        if isinstance(operation, Get):
            current = state.values.get(operation.key)
            return OperationResult(
                executed=True,
                outcome=RegisterOutcome.SUCCEEDED,
                message=f"Get {operation.key} -> {current!r}.",
                details={"value": current},
            )

        if isinstance(operation, CompareAndSwap):
            current = state.values.get(operation.key)
            if current != operation.expected:
                return OperationResult(
                    executed=False,
                    outcome=RegisterOutcome.CAS_MISMATCH,
                    message=(
                        f"CAS mismatch on {operation.key}: "
                        f"expected={operation.expected!r}, actual={current!r}."
                    ),
                    details={"swapped": False, "actual": current},
                )
            state.values[operation.key] = operation.new_value
            return OperationResult(
                executed=True,
                outcome=RegisterOutcome.SUCCEEDED,
                message=(
                    f"CAS swapped {operation.key}: "
                    f"{operation.expected!r} -> {operation.new_value}."
                ),
                details={"swapped": True, "value": operation.new_value},
            )

        raise TypeError(f"Unsupported operation: {type(operation).__name__}")


def cas_result_matcher(
    observed: OperationResult,
    expected: OperationResult,
) -> bool:
    """Compare outcome semantics plus returned register values/actuals."""
    if observed.executed != expected.executed or observed.outcome != expected.outcome:
        return False
    if "value" in expected.details and observed.details.get("value") != expected.details.get("value"):
        return False
    if "actual" in expected.details and observed.details.get("actual") != expected.details.get("actual"):
        return False
    return True


# ---------------------------------------------------------------------------
# 3. Concurrent SUT Adapter (Buggy Unlocked vs. Fixed Locked)
# ---------------------------------------------------------------------------


class ConcurrentRegisterAdapter(SequentialRegisterSpec):
    """Concurrent Key-Value / CAS system under test.

    When ``use_lock=False``, ``CompareAndSwap`` yields briefly between reading
    the current register value and writing ``new_value``, allowing two
    concurrent CAS operations from the same expected value to both succeed —
    a classic non-linearizable race even though the final register holds a
    valid value.

    When ``use_lock=True``, all operations execute atomically under ``self._lock``.
    """

    def __init__(
        self,
        *,
        use_lock: bool = True,
        io_yield_seconds: float = 0.002,
    ) -> None:
        self.use_lock = use_lock
        self.io_yield_seconds = io_yield_seconds
        self._lock = threading.Lock()

    def execute(
        self,
        state: RegisterState,
        operation: RegisterOperation,
    ) -> OperationResult:
        if self.use_lock:
            with self._lock:
                return self._execute_impl(state, operation)
        return self._execute_impl(state, operation)

    def _execute_impl(
        self,
        state: RegisterState,
        operation: RegisterOperation,
    ) -> OperationResult:
        if isinstance(operation, CompareAndSwap):
            current = state.values.get(operation.key)
            if current != operation.expected:
                return OperationResult(
                    executed=False,
                    outcome=RegisterOutcome.CAS_MISMATCH,
                    message=(
                        f"CAS mismatch on {operation.key}: "
                        f"expected={operation.expected!r}, actual={current!r}."
                    ),
                    details={"swapped": False, "actual": current},
                )
            if self.io_yield_seconds > 0:
                time.sleep(self.io_yield_seconds)
            state.values[operation.key] = operation.new_value
            return OperationResult(
                executed=True,
                outcome=RegisterOutcome.SUCCEEDED,
                message=(
                    f"CAS swapped {operation.key}: "
                    f"{operation.expected!r} -> {operation.new_value}."
                ),
                details={"swapped": True, "value": operation.new_value},
            )
        return super().execute(state, operation)


# ---------------------------------------------------------------------------
# 4. Seeded Plan Generator & End-to-End Demo
# ---------------------------------------------------------------------------


def build_cas_plan(rng: random.Random) -> tuple[PlanStep[RegisterOperation], ...]:
    """Generate a deterministic mixed sequential + concurrent CAS contention plan."""
    key = rng.choice(["k1", "k2"])
    init_val = rng.randint(0, 5)
    v1 = init_val + 10
    v2 = init_val + 20
    v3 = init_val + 30
    batch_ops: tuple[RegisterOperation, ...] = (
        CompareAndSwap(key=key, expected=init_val, new_value=v1),
        CompareAndSwap(key=key, expected=init_val, new_value=v2),
        Get(key=key),
    )
    if rng.choice([True, False]):
        batch_ops = (
            CompareAndSwap(key=key, expected=init_val, new_value=v1),
            CompareAndSwap(key=key, expected=init_val, new_value=v2),
            CompareAndSwap(key=key, expected=init_val, new_value=v3),
            Get(key=key),
        )
    return (
        Put(key=key, value=init_val),
        ConcurrentBatch(batch_ops, label="concurrent_cas_race"),
        Get(key=key),
    )


@dataclass(frozen=True)
class CasLinearizabilityDemoResults:
    """Structured results returned by ``run_demo()`` for inspection and testing."""

    double_cas_check: LinearizabilityResult[RegisterOperation]
    buggy_concurrent_result: ConcurrentTestResult[RegisterState, RegisterOperation]
    fixed_concurrent_result: ConcurrentTestResult[RegisterState, RegisterOperation]
    sample_valid_witness: LinearizabilityResult[RegisterOperation]
    buggy_replay_result: ConcurrentTestResult[RegisterState, RegisterOperation]
    fixed_replay_result: ConcurrentTestResult[RegisterState, RegisterOperation]


def run_demo(
    *,
    seed: int = 42,
    trials: int = 12,
    replay_attempts: int = 6,
    io_yield_seconds: float = 0.002,
) -> CasLinearizabilityDemoResults:
    """Run all four linearizability demonstration stages."""
    # Stage 1: Direct check on an explicit double-winning CAS history.
    double_cas_events: tuple[LinearizabilityEvent[RegisterOperation], ...] = (
        LinearizabilityEvent(
            event_id=1,
            worker_id=0,
            operation=Put("k", 0),
            result=OperationResult(True, RegisterOutcome.SUCCEEDED, "Put", {"value": 0}),
            invoke_tick=1,
            response_tick=2,
        ),
        LinearizabilityEvent(
            event_id=2,
            worker_id=0,
            operation=CompareAndSwap("k", 0, 1),
            result=OperationResult(True, RegisterOutcome.SUCCEEDED, "CAS", {"swapped": True, "value": 1}),
            invoke_tick=3,
            response_tick=6,
        ),
        LinearizabilityEvent(
            event_id=3,
            worker_id=1,
            operation=CompareAndSwap("k", 0, 2),
            result=OperationResult(True, RegisterOutcome.SUCCEEDED, "CAS", {"swapped": True, "value": 2}),
            invoke_tick=4,
            response_tick=5,
        ),
    )
    double_cas_check = check_linearizability(
        double_cas_events,
        initial_state=RegisterState(),
        spec_adapter=SequentialRegisterSpec(),
        result_matcher=cas_result_matcher,
    )

    # Stage 2: Buggy unlocked concurrent register detected via make_linearizability_invariant.
    lin_invariant = make_linearizability_invariant(
        create_spec_state=RegisterState,
        create_spec_adapter=SequentialRegisterSpec,
        result_matcher=cas_result_matcher,
    )
    buggy_concurrent_result = run_concurrent_trials(
        build_cas_plan,
        create_state=RegisterState,
        create_adapter=lambda: ConcurrentRegisterAdapter(
            use_lock=False,
            io_yield_seconds=io_yield_seconds,
        ),
        history_invariants=(lin_invariant,),
        trials=trials,
        seed=seed,
        scenario_name="cas_register_unlocked",
    )
    if buggy_concurrent_result.failure_report is None:
        raise RuntimeError(
            "Expected unlocked ConcurrentRegisterAdapter to violate linearizability."
        )

    # Stage 3: Locked concurrent register passes and emits a concrete witness order.
    last_witness: list[LinearizabilityResult[RegisterOperation]] = []
    recording_lin_invariant = make_linearizability_invariant(
        create_spec_state=RegisterState,
        create_spec_adapter=SequentialRegisterSpec,
        result_matcher=cas_result_matcher,
        on_result=lambda res: last_witness.append(res),
    )
    fixed_concurrent_result = run_concurrent_trials(
        build_cas_plan,
        create_state=RegisterState,
        create_adapter=lambda: ConcurrentRegisterAdapter(
            use_lock=True,
            io_yield_seconds=io_yield_seconds,
        ),
        history_invariants=(recording_lin_invariant,),
        trials=trials,
        seed=seed,
        scenario_name="cas_register_locked",
    )
    if not last_witness or last_witness[-1].status != LinearizabilityStatus.LINEARIZABLE:
        raise RuntimeError("Expected locked register to produce a LINEARIZABLE witness.")
    sample_valid_witness = last_witness[-1]

    # Stage 4: Exact-plan replay on unlocked (fails) vs. locked (passes).
    failing_plan = buggy_concurrent_result.failure_report.plan
    buggy_replay_result = replay_concurrent_plan(
        failing_plan,
        create_state=RegisterState,
        create_adapter=lambda: ConcurrentRegisterAdapter(
            use_lock=False,
            io_yield_seconds=io_yield_seconds,
        ),
        history_invariants=(lin_invariant,),
        attempts=replay_attempts,
        scenario_name="cas_replay_unlocked",
    )
    fixed_replay_result = replay_concurrent_plan(
        failing_plan,
        create_state=RegisterState,
        create_adapter=lambda: ConcurrentRegisterAdapter(
            use_lock=True,
            io_yield_seconds=io_yield_seconds,
        ),
        history_invariants=(lin_invariant,),
        attempts=replay_attempts,
        scenario_name="cas_replay_locked",
    )

    return CasLinearizabilityDemoResults(
        double_cas_check=double_cas_check,
        buggy_concurrent_result=buggy_concurrent_result,
        fixed_concurrent_result=fixed_concurrent_result,
        sample_valid_witness=sample_valid_witness,
        buggy_replay_result=buggy_replay_result,
        fixed_replay_result=fixed_replay_result,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the InvariantForge KV/CAS linearizability checking example.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Integer seed for deterministic concurrent plan generation (default: 42).",
    )
    args = parser.parse_args(argv)

    results = run_demo(seed=args.seed)

    print("=== 1. Direct Double-CAS History Check ===")
    print(
        f"Status: {results.double_cas_check.status.value} "
        f"(explored_states={results.double_cas_check.explored_states})"
    )

    print("\n=== 2. Concurrent Unlocked CAS Discovery ===")
    print(
        f"Passed: {results.buggy_concurrent_result.passed} "
        f"(trials_run={results.buggy_concurrent_result.trials_run}, seed={args.seed})"
    )
    if results.buggy_concurrent_result.failure_report is not None:
        print(results.buggy_concurrent_result.failure_report.format_report())

    print("\n=== 3. Concurrent Locked CAS & Linearization Witness ===")
    print(
        f"Locked trials passed={results.fixed_concurrent_result.passed} "
        f"(trials_run={results.fixed_concurrent_result.trials_run}, seed={args.seed})"
    )
    print(
        f"Sample valid witness: status={results.sample_valid_witness.status.value}, "
        f"linearization_order={results.sample_valid_witness.linearization_order}, "
        f"explored_states={results.sample_valid_witness.explored_states}"
    )

    print("\n=== 4. Repeated Concurrent Plan Replay ===")
    buggy_inv = (
        results.buggy_replay_result.failure_report.violated_invariant.invariant_name
        if results.buggy_replay_result.failure_report is not None
        else None
    )
    print(
        f"Replay on unlocked register -> passed={results.buggy_replay_result.passed} "
        f"(trials_run={results.buggy_replay_result.trials_run}, violation={buggy_inv})"
    )
    print(
        f"Replay on locked register   -> passed={results.fixed_replay_result.passed} "
        f"(trials_run={results.fixed_replay_result.trials_run})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
