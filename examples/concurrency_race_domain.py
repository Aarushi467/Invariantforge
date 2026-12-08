"""Independent concurrency race-condition example: Event Seat-Pool Allocator.

Demonstrates how InvariantForge's generic concurrency layer
(``invariantforge.concurrency``) catches multi-threaded check-then-act
over-allocation and lost-update races that sequential testing completely misses:

1. Domain state (``SeatPoolState``) and operations (``CreatePool``,
   ``ClaimSeats``, ``ReleaseClaim``) — completely independent of e-commerce,
   wallet, quota, or HTTP modules.
2. ``SeatPoolAdapter`` implementing ``SystemAdapter`` with ``use_lock=False``
   (buggy unsynchronized check-then-act) vs. ``use_lock=True`` (atomic locked).
3. Standard state invariants (``check_pool_capacity_not_exceeded``,
   ``check_active_claims_match_total``) plus a history conservation invariant
   (``check_succeeded_claims_conserved``) that catches lost updates even when
   totals remain below capacity.
4. End-to-end 4-stage demo:
   - Stage 1: Sequential ``InvariantEngine`` passes on the buggy unlocked adapter
     (showing why sequential testing alone cannot detect the race).
   - Stage 2: ``run_concurrent_trials`` discovers the race on the unlocked
     adapter and produces a structured ``ConcurrentFailureReport``.
   - Stage 3: ``replay_concurrent_plan`` performs exact-plan replay across
     repeated OS-scheduled attempts on a fresh unlocked adapter (reproducing
     the failure) and on the locked fix (passing all attempts).
   - Stage 4: ``run_concurrent_trials`` passes all seeded concurrent trials on
     the locked adapter.

Run directly from the repository root:

    .venv/bin/python examples/concurrency_race_domain.py
    .venv/bin/python examples/concurrency_race_domain.py --seed 42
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
    InvariantCheck,
    InvariantViolation,
    OperationResult,
    StateFingerprint,
)
from invariantforge.concurrency import (
    ConcurrentBatch,
    ConcurrentStepEntry,
    ConcurrentTestResult,
    HistoryInvariantCheck,
    PlanStep,
    replay_concurrent_plan,
    run_concurrent_trials,
)
from invariantforge.engine import ExecutionReport, InvariantEngine


# ---------------------------------------------------------------------------
# 1. Domain State & Operations
# ---------------------------------------------------------------------------


class SeatPoolOutcome(StrEnum):
    """Structured outcomes for event seat-pool operations."""

    SUCCEEDED = "SUCCEEDED"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    POOL_NOT_FOUND = "POOL_NOT_FOUND"
    POOL_EXISTS = "POOL_EXISTS"
    INSUFFICIENT_SEATS = "INSUFFICIENT_SEATS"
    CLAIM_EXISTS = "CLAIM_EXISTS"
    CLAIM_NOT_FOUND = "CLAIM_NOT_FOUND"


@dataclass
class SeatPool:
    """Mutable seat inventory for one event pool."""

    pool_id: str
    capacity: int
    claimed_total: int = 0
    active_claims: dict[str, int] = field(default_factory=dict)

    def copy(self) -> SeatPool:
        return SeatPool(
            pool_id=self.pool_id,
            capacity=self.capacity,
            claimed_total=self.claimed_total,
            active_claims=dict(self.active_claims),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "capacity": self.capacity,
            "claimed_total": self.claimed_total,
            "active_claims": dict(sorted(self.active_claims.items())),
        }


@dataclass
class SeatPoolState:
    """Mutable state tracking all event seat pools."""

    pools: dict[str, SeatPool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pools": {
                pid: pool.to_dict() for pid, pool in sorted(self.pools.items())
            }
        }


@dataclass(frozen=True)
class CreatePool:
    """Create a new seat pool with a fixed capacity."""

    pool_id: str
    capacity: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "CreatePool",
            "pool_id": self.pool_id,
            "capacity": self.capacity,
        }


@dataclass(frozen=True)
class ClaimSeats:
    """Attempt to reserve ``count`` seats from ``pool_id`` under ``claim_id``."""

    pool_id: str
    claim_id: str
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "ClaimSeats",
            "pool_id": self.pool_id,
            "claim_id": self.claim_id,
            "count": self.count,
        }


@dataclass(frozen=True)
class ReleaseClaim:
    """Release an existing seat claim back into its pool."""

    pool_id: str
    claim_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "ReleaseClaim",
            "pool_id": self.pool_id,
            "claim_id": self.claim_id,
        }


SeatPoolOperation = CreatePool | ClaimSeats | ReleaseClaim


# ---------------------------------------------------------------------------
# 2. SystemAdapter (Buggy Unlocked vs. Fixed Locked)
# ---------------------------------------------------------------------------


class SeatPoolAdapter:
    """``SystemAdapter`` for the Event Seat-Pool Allocator.

    When ``use_lock=False``, ``ClaimSeats`` executes a non-atomic check-then-act
    sequence with a realistic I/O yield (``io_yield_seconds``) between reading
    remaining capacity and committing the claim. Under sequential execution all
    invariants hold, while concurrent ``ClaimSeats`` calls race and cause
    over-allocation and lost-update counter drift.

    When ``use_lock=True``, all operations serialize cleanly on ``self._lock``.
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

    def snapshot(self, state: SeatPoolState) -> SeatPoolState:
        return SeatPoolState(
            pools={pid: pool.copy() for pid, pool in state.pools.items()}
        )

    def fingerprint(self, state: SeatPoolState) -> StateFingerprint:
        return tuple(
            (
                pid,
                pool.capacity,
                pool.claimed_total,
                tuple(sorted(pool.active_claims.items())),
            )
            for pid, pool in sorted(state.pools.items())
        )

    def may_reject(self, state: SeatPoolState, operation: SeatPoolOperation) -> bool:
        return True

    def execute(
        self,
        state: SeatPoolState,
        operation: SeatPoolOperation,
    ) -> OperationResult:
        if self.use_lock:
            with self._lock:
                return self._execute_unlocked(state, operation)
        return self._execute_unlocked(state, operation)

    def _execute_unlocked(
        self,
        state: SeatPoolState,
        operation: SeatPoolOperation,
    ) -> OperationResult:
        if isinstance(operation, CreatePool):
            if not operation.pool_id or operation.capacity <= 0:
                return OperationResult(
                    executed=False,
                    outcome=SeatPoolOutcome.PRECONDITION_FAILED,
                    message="pool_id must be non-empty and capacity must be > 0.",
                )
            if operation.pool_id in state.pools:
                return OperationResult(
                    executed=False,
                    outcome=SeatPoolOutcome.POOL_EXISTS,
                    message=f"Pool {operation.pool_id} already exists.",
                )
            state.pools[operation.pool_id] = SeatPool(
                pool_id=operation.pool_id,
                capacity=operation.capacity,
            )
            return OperationResult(
                executed=True,
                outcome=SeatPoolOutcome.SUCCEEDED,
                message=f"Created pool {operation.pool_id} (capacity={operation.capacity}).",
            )

        if isinstance(operation, ClaimSeats):
            if not operation.claim_id or operation.count <= 0:
                return OperationResult(
                    executed=False,
                    outcome=SeatPoolOutcome.PRECONDITION_FAILED,
                    message="claim_id must be non-empty and count must be > 0.",
                )
            pool = state.pools.get(operation.pool_id)
            if pool is None:
                return OperationResult(
                    executed=False,
                    outcome=SeatPoolOutcome.POOL_NOT_FOUND,
                    message=f"Pool {operation.pool_id} not found.",
                )
            if operation.claim_id in pool.active_claims:
                return OperationResult(
                    executed=False,
                    outcome=SeatPoolOutcome.CLAIM_EXISTS,
                    message=f"Claim {operation.claim_id} already exists.",
                )

            # Check-then-act window: read claimed_total before simulating I/O latency.
            observed_claimed = pool.claimed_total
            if observed_claimed + operation.count > pool.capacity:
                return OperationResult(
                    executed=False,
                    outcome=SeatPoolOutcome.INSUFFICIENT_SEATS,
                    message=(
                        f"Not enough seats in {operation.pool_id}: "
                        f"requested={operation.count}, "
                        f"remaining={pool.capacity - observed_claimed}."
                    ),
                )

            if self.io_yield_seconds > 0:
                time.sleep(self.io_yield_seconds)

            # Commit claim using the stale observed_claimed value (lost update + over-allocation!).
            pool.active_claims[operation.claim_id] = operation.count
            pool.claimed_total = observed_claimed + operation.count
            return OperationResult(
                executed=True,
                outcome=SeatPoolOutcome.SUCCEEDED,
                message=(
                    f"Claimed {operation.count} seat(s) in {operation.pool_id} "
                    f"under {operation.claim_id}."
                ),
            )

        if isinstance(operation, ReleaseClaim):
            pool = state.pools.get(operation.pool_id)
            if pool is None:
                return OperationResult(
                    executed=False,
                    outcome=SeatPoolOutcome.POOL_NOT_FOUND,
                    message=f"Pool {operation.pool_id} not found.",
                )
            released = pool.active_claims.get(operation.claim_id)
            if released is None:
                return OperationResult(
                    executed=False,
                    outcome=SeatPoolOutcome.CLAIM_NOT_FOUND,
                    message=f"Claim {operation.claim_id} not found in {operation.pool_id}.",
                )

            observed_claimed = pool.claimed_total
            if self.io_yield_seconds > 0:
                time.sleep(self.io_yield_seconds)

            pool.active_claims.pop(operation.claim_id, None)
            pool.claimed_total = observed_claimed - released
            return OperationResult(
                executed=True,
                outcome=SeatPoolOutcome.SUCCEEDED,
                message=f"Released {released} seat(s) for {operation.claim_id}.",
            )

        raise TypeError(f"Unsupported operation: {type(operation).__name__}")


# ---------------------------------------------------------------------------
# 3. Domain State Invariants & History Conservation Invariant
# ---------------------------------------------------------------------------


def check_pool_capacity_not_exceeded(state: SeatPoolState) -> InvariantViolation | None:
    """Active claimed seats and reported claimed_total must stay within [0, capacity]."""
    for pid, pool in sorted(state.pools.items()):
        actual_sum = sum(pool.active_claims.values())
        if pool.claimed_total < 0 or pool.claimed_total > pool.capacity:
            return InvariantViolation(
                invariant_name="pool_capacity_not_exceeded",
                message=(
                    f"Pool {pid} claimed_total={pool.claimed_total} outside "
                    f"[0, {pool.capacity}]."
                ),
                details=pool.to_dict(),
            )
        if actual_sum < 0 or actual_sum > pool.capacity:
            return InvariantViolation(
                invariant_name="pool_capacity_not_exceeded",
                message=(
                    f"Pool {pid} over-allocated: sum(active_claims)={actual_sum} "
                    f"exceeds capacity={pool.capacity}."
                ),
                details=pool.to_dict(),
            )
    return None


def check_active_claims_match_total(state: SeatPoolState) -> InvariantViolation | None:
    """``claimed_total`` must equal the exact sum of ``active_claims`` (catches lost updates)."""
    for pid, pool in sorted(state.pools.items()):
        actual_sum = sum(pool.active_claims.values())
        if pool.claimed_total != actual_sum:
            return InvariantViolation(
                invariant_name="active_claims_match_total",
                message=(
                    f"Pool {pid} counter drift (lost update): "
                    f"claimed_total={pool.claimed_total} != sum(active_claims)={actual_sum}."
                ),
                details=pool.to_dict(),
            )
    return None


def check_succeeded_claims_conserved(
    state: SeatPoolState,
    history: Sequence[ConcurrentStepEntry[SeatPoolOperation]],
) -> InvariantViolation | None:
    """Every acknowledged ClaimSeats/ReleaseClaim must be reflected in final pool state.

    Note: Because ``ConcurrentStepEntry.worker_outcomes`` is ordered by
    ``worker_id`` rather than internal SUT commit order, this check relies on
    concurrent batches using distinct ``claim_id`` values (commutative claims)
    and running ``ReleaseClaim`` in a separate sequential step.
    """
    expected_claims: dict[str, dict[str, int]] = {}
    for entry in history:
        for wo in entry.worker_outcomes:
            if wo.result is None or not wo.result.executed:
                continue
            op = wo.operation
            if isinstance(op, CreatePool):
                expected_claims.setdefault(op.pool_id, {})
            elif isinstance(op, ClaimSeats):
                expected_claims.setdefault(op.pool_id, {})[op.claim_id] = op.count
            elif isinstance(op, ReleaseClaim):
                expected_claims.get(op.pool_id, {}).pop(op.claim_id, None)

    for pid, expected_map in sorted(expected_claims.items()):
        pool = state.pools.get(pid)
        actual_map = pool.active_claims if pool is not None else None
        if actual_map != expected_map:
            return InvariantViolation(
                invariant_name="succeeded_claims_conserved",
                message=(
                    f"Pool {pid} active claims diverged from acknowledged operations."
                ),
                details={
                    "pool_id": pid,
                    "expected_claims": dict(sorted(expected_map.items())),
                    "actual_claims": (
                        dict(sorted(actual_map.items()))
                        if actual_map is not None
                        else None
                    ),
                },
            )
    return None


SEAT_POOL_INVARIANTS: tuple[InvariantCheck[SeatPoolState], ...] = (
    check_pool_capacity_not_exceeded,
    check_active_claims_match_total,
)

SEAT_POOL_HISTORY_INVARIANTS: tuple[
    HistoryInvariantCheck[SeatPoolState, SeatPoolOperation], ...
] = (check_succeeded_claims_conserved,)


# ---------------------------------------------------------------------------
# 4. Seeded Concurrent Plan Generator & End-to-End Demo
# ---------------------------------------------------------------------------


def build_concurrent_plan(rng: random.Random) -> tuple[PlanStep[SeatPoolOperation], ...]:
    """Generate a deterministic mixed sequential + concurrent seat-contention plan."""
    capacity = rng.choice([2, 3, 4])
    pool_id = rng.choice(["CONCERT-VIP", "WORKSHOP-A"])
    # Pick worker claim counts that each fit individually, but together exceed capacity.
    worker_count = rng.choice([3, 4])
    claims = tuple(
        ClaimSeats(
            pool_id=pool_id,
            claim_id=f"claim-{idx + 1}",
            count=rng.randint(1, capacity),
        )
        for idx in range(worker_count)
    )
    return (
        CreatePool(pool_id=pool_id, capacity=capacity),
        ConcurrentBatch(claims, label="simultaneous_seat_claims"),
        ReleaseClaim(pool_id=pool_id, claim_id="claim-1"),
    )


@dataclass(frozen=True)
class ConcurrencyDemoResults:
    """Structured results returned by ``run_demo()`` for inspection and testing."""

    sequential_buggy_report: ExecutionReport[SeatPoolState, SeatPoolOperation]
    concurrent_buggy_result: ConcurrentTestResult[SeatPoolState, SeatPoolOperation]
    buggy_replay_result: ConcurrentTestResult[SeatPoolState, SeatPoolOperation]
    fixed_replay_result: ConcurrentTestResult[SeatPoolState, SeatPoolOperation]
    concurrent_fixed_result: ConcurrentTestResult[SeatPoolState, SeatPoolOperation]


def run_demo(
    *,
    seed: int = 42,
    trials: int = 15,
    replay_attempts: int = 8,
    io_yield_seconds: float = 0.002,
) -> ConcurrencyDemoResults:
    """Run all four concurrency-testing demonstration stages."""
    # Stage 1: Sequential check passes even on the buggy unlocked adapter.
    sequential_ops: tuple[SeatPoolOperation, ...] = (
        CreatePool(pool_id="CONCERT-VIP", capacity=3),
        ClaimSeats(pool_id="CONCERT-VIP", claim_id="claim-1", count=2),
        ClaimSeats(pool_id="CONCERT-VIP", claim_id="claim-2", count=2),
        ReleaseClaim(pool_id="CONCERT-VIP", claim_id="claim-1"),
        ClaimSeats(pool_id="CONCERT-VIP", claim_id="claim-3", count=3),
    )
    seq_engine = InvariantEngine(
        initial_state=SeatPoolState(),
        adapter=SeatPoolAdapter(use_lock=False, io_yield_seconds=0.0),
        invariants=SEAT_POOL_INVARIANTS,
        scenario_name="seat_pool_sequential_buggy",
    )
    sequential_buggy_report = seq_engine.run_sequence(sequential_ops)

    # Stage 2: Concurrent trials discover the race condition on the unlocked adapter.
    concurrent_buggy_result = run_concurrent_trials(
        build_concurrent_plan,
        create_state=SeatPoolState,
        create_adapter=lambda: SeatPoolAdapter(
            use_lock=False,
            io_yield_seconds=io_yield_seconds,
        ),
        invariants=SEAT_POOL_INVARIANTS,
        history_invariants=SEAT_POOL_HISTORY_INVARIANTS,
        trials=trials,
        seed=seed,
        scenario_name="seat_pool_concurrent_unlocked",
    )
    if concurrent_buggy_result.failure_report is None:
        raise RuntimeError(
            "Expected unlocked SeatPoolAdapter to fail under concurrent contention."
        )

    failing_plan = concurrent_buggy_result.failure_report.plan

    # Stage 3: Replay exact failing plan against fresh unlocked (fails) and locked (passes).
    buggy_replay_result = replay_concurrent_plan(
        failing_plan,
        create_state=SeatPoolState,
        create_adapter=lambda: SeatPoolAdapter(
            use_lock=False,
            io_yield_seconds=io_yield_seconds,
        ),
        invariants=SEAT_POOL_INVARIANTS,
        history_invariants=SEAT_POOL_HISTORY_INVARIANTS,
        attempts=replay_attempts,
        scenario_name="seat_pool_replay_unlocked",
    )
    fixed_replay_result = replay_concurrent_plan(
        failing_plan,
        create_state=SeatPoolState,
        create_adapter=lambda: SeatPoolAdapter(
            use_lock=True,
            io_yield_seconds=io_yield_seconds,
        ),
        invariants=SEAT_POOL_INVARIANTS,
        history_invariants=SEAT_POOL_HISTORY_INVARIANTS,
        attempts=replay_attempts,
        scenario_name="seat_pool_replay_locked",
    )

    # Stage 4: Full seeded concurrent trials pass on the locked adapter.
    concurrent_fixed_result = run_concurrent_trials(
        build_concurrent_plan,
        create_state=SeatPoolState,
        create_adapter=lambda: SeatPoolAdapter(
            use_lock=True,
            io_yield_seconds=io_yield_seconds,
        ),
        invariants=SEAT_POOL_INVARIANTS,
        history_invariants=SEAT_POOL_HISTORY_INVARIANTS,
        trials=trials,
        seed=seed,
        scenario_name="seat_pool_concurrent_locked",
    )

    return ConcurrencyDemoResults(
        sequential_buggy_report=sequential_buggy_report,
        concurrent_buggy_result=concurrent_buggy_result,
        buggy_replay_result=buggy_replay_result,
        fixed_replay_result=fixed_replay_result,
        concurrent_fixed_result=concurrent_fixed_result,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the InvariantForge concurrency race-condition example.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Integer seed for deterministic concurrent plan generation (default: 42).",
    )
    args = parser.parse_args(argv)

    results = run_demo(seed=args.seed)

    print("=== 1. Sequential Baseline (Buggy Unlocked Adapter) ===")
    print(
        f"Sequential run passed={results.sequential_buggy_report.passed} "
        f"(steps={results.sequential_buggy_report.steps_executed})"
    )

    print("\n=== 2. Concurrent Race Discovery (Unlocked Adapter) ===")
    print(
        f"Passed: {results.concurrent_buggy_result.passed} "
        f"(trials_run={results.concurrent_buggy_result.trials_run}, seed={args.seed})"
    )
    if results.concurrent_buggy_result.failure_report is not None:
        print(results.concurrent_buggy_result.failure_report.format_report())

    print("\n=== 3. Repeated Concurrent Plan Replay ===")
    buggy_inv = (
        results.buggy_replay_result.failure_report.violated_invariant.invariant_name
        if results.buggy_replay_result.failure_report is not None
        else None
    )
    print(
        f"Replay on unlocked adapter -> passed={results.buggy_replay_result.passed} "
        f"(trials_run={results.buggy_replay_result.trials_run}, violation={buggy_inv})"
    )
    print(
        f"Replay on locked adapter   -> passed={results.fixed_replay_result.passed} "
        f"(trials_run={results.fixed_replay_result.trials_run})"
    )

    print("\n=== 4. Concurrent Exploration (Locked Fixed Adapter) ===")
    print(
        f"Locked adapter trials -> passed={results.concurrent_fixed_result.passed} "
        f"(trials_run={results.concurrent_fixed_result.trials_run}, seed={args.seed})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
