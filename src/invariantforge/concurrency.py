"""Generic multi-threaded concurrency and race-condition testing layer.

Provides a minimal, domain-agnostic concurrent execution engine built directly
on InvariantForge's ``SystemAdapter`` and ``InvariantCheck`` contracts without
importing any domain or HTTP modules:

- ``ConcurrentBatch``: declarative burst of ``>= 2`` operations released
  simultaneously across worker threads via ``threading.Barrier``.
- ``ConcurrentEngine``: executes mixed sequential and concurrent plans, joins
  worker threads up to a shared ``worker_timeout_seconds`` deadline, captures
  barrier timeouts, worker timeouts/deadlocks, and unhandled exceptions,
  enforces rejected-operation immutability on sequential steps, and evaluates
  standard state ``invariants`` plus optional ``history_invariants`` after
  every step.
- ``run_concurrent_trials`` & ``replay_concurrent_plan``: seeded concurrent
  trial runner and exact-plan replay helper for surfacing race conditions on
  buggy targets and verifying fixes on synchronized targets.

Scheduling & Replay Semantics:
- ``threading.Barrier`` synchronizes worker start only; there is no controlled
  thread scheduler. Actual interleaving is governed by the OS and Python runtime.
- Seeded plan generation can be deterministic, whereas concurrent execution
  order is not guaranteed deterministic.
- ``replay_concurrent_plan`` repeats the exact operation plan across
  ``attempts``; it does not replay a captured thread schedule.
- Timed-out worker threads are daemon threads and are NOT cancelled or
  terminated (Python cannot safely kill a running thread); a timed-out adapter
  call may continue executing and mutating shared or external state.

History Invariant Semantics:
- ``ConcurrentStepEntry.worker_outcomes`` is ordered by ``worker_id``.
- ``WorkerOutcome.start_order`` and ``finish_order`` record harness-observed
  ordering around ``adapter.execute()``, not internal SUT commit or
  linearization order.
- ``HistoryInvariantCheck`` callbacks must not assume ``worker_outcomes`` is a
  valid serialized history for non-commutative concurrent operations; use
  order-independent checks or a custom linearizability-aware oracle.

This module uses only Python's standard library plus ``invariantforge.adapter``
and is opt-in so the sequential generic core remains completely unaffected.
"""

from __future__ import annotations

import json
import math
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic

from invariantforge.adapter import (
    InvariantCheck,
    InvariantViolation,
    OpT,
    OperationResult,
    StateT,
    SystemAdapter,
    evaluate_invariants,
)


@dataclass(frozen=True)
class ConcurrentBatch(Generic[OpT]):
    """Declarative batch of operations executed simultaneously across workers."""

    operations: tuple[OpT, ...]
    label: str | None = None

    def __post_init__(self) -> None:
        ops = tuple(self.operations)
        if len(ops) < 2:
            raise ValueError(
                f"ConcurrentBatch requires at least 2 operations, got {len(ops)}."
            )
        object.__setattr__(self, "operations", ops)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this concurrent batch."""
        data: dict[str, Any] = {
            "kind": "concurrent_batch",
            "operations": [op.to_dict() for op in self.operations],
        }
        if self.label is not None:
            data["label"] = self.label
        return data


@dataclass(frozen=True)
class WorkerOutcome(Generic[OpT]):
    """Recorded execution result from one worker in a sequential or concurrent step.

    ``start_order`` and ``finish_order`` reflect harness-observed ordering around
    ``adapter.execute()`` rather than internal SUT commit or linearization order.
    """

    worker_id: int
    operation: OpT
    result: OperationResult | None
    error: str | None = None
    start_order: int | None = None
    finish_order: int | None = None
    timed_out: bool = False
    invoke_seq: int | None = None
    response_seq: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this worker outcome."""
        return {
            "worker_id": self.worker_id,
            "operation": self.operation.to_dict(),
            "result": self.result.to_dict() if self.result is not None else None,
            "error": self.error,
            "start_order": self.start_order,
            "finish_order": self.finish_order,
            "timed_out": self.timed_out,
            "invoke_seq": self.invoke_seq,
            "response_seq": self.response_seq,
        }


@dataclass(frozen=True)
class ConcurrentStepEntry(Generic[OpT]):
    """One recorded sequential or concurrent step in a ``ConcurrentEngine`` run.

    ``worker_outcomes`` is always ordered by ``worker_id`` (``0..N-1``), not
    by internal SUT execution or commit order.
    """

    step: int
    is_concurrent: bool
    operations: tuple[OpT, ...]
    worker_outcomes: tuple[WorkerOutcome[OpT], ...]
    label: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this step."""
        data: dict[str, Any] = {
            "step": self.step,
            "is_concurrent": self.is_concurrent,
            "operations": [op.to_dict() for op in self.operations],
            "worker_outcomes": [wo.to_dict() for wo in self.worker_outcomes],
        }
        if self.label is not None:
            data["label"] = self.label
        return data


HistoryInvariantCheck = Callable[
    [StateT, Sequence[ConcurrentStepEntry[OpT]]],
    InvariantViolation | None,
]

PlanStep = OpT | ConcurrentBatch[OpT]


@dataclass(frozen=True)
class ConcurrentFailureReport(Generic[StateT, OpT]):
    """Reproducible failure report captured when a concurrent run violates an invariant."""

    scenario_name: str
    violated_invariant: InvariantViolation
    all_violations: tuple[InvariantViolation, ...]
    step_history: tuple[ConcurrentStepEntry[OpT], ...]
    final_state: StateT
    trial: int = 1
    seed: int | None = None
    plan: tuple[PlanStep[OpT], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the failure report."""
        return {
            "scenario_name": self.scenario_name,
            "trial": self.trial,
            "seed": self.seed,
            "violated_invariant": self.violated_invariant.to_dict(),
            "all_violations": [v.to_dict() for v in self.all_violations],
            "step_history": [entry.to_dict() for entry in self.step_history],
            "plan": [step.to_dict() for step in self.plan],
            "final_state": self.final_state.to_dict(),
        }

    def format_report(self) -> str:
        """Render a concise, human-readable failure report."""
        lines = [
            f"=== InvariantForge Concurrent Failure Report ({self.scenario_name}) ===",
            f"Trial: {self.trial}" + (f" (seed={self.seed})" if self.seed is not None else ""),
            f"Violated Invariant: {self.violated_invariant.invariant_name}",
            f"Message: {self.violated_invariant.message}",
        ]
        if self.violated_invariant.details:
            lines.append(
                "Details: "
                + json.dumps(self.violated_invariant.details, sort_keys=True)
            )
        lines.append("")
        lines.append(f"Step History ({len(self.step_history)} step(s)):")
        for entry in self.step_history:
            if entry.is_concurrent:
                label_suffix = f" [{entry.label}]" if entry.label else ""
                lines.append(
                    f"  {entry.step}. CONCURRENT({len(entry.worker_outcomes)} workers)"
                    f"{label_suffix}:"
                )
                for wo in entry.worker_outcomes:
                    if wo.error is not None:
                        lines.append(
                            f"     - worker {wo.worker_id}: {wo.operation} -> ERROR: {wo.error}"
                        )
                    elif wo.result is not None:
                        lines.append(
                            f"     - worker {wo.worker_id}: {wo.operation} -> "
                            f"{wo.result.outcome.value} (executed={wo.result.executed}): "
                            f"{wo.result.message}"
                        )
            else:
                wo = entry.worker_outcomes[0]
                if wo.error is not None:
                    lines.append(f"  {entry.step}. {wo.operation} -> ERROR: {wo.error}")
                elif wo.result is not None:
                    lines.append(
                        f"  {entry.step}. {wo.operation} -> "
                        f"{wo.result.outcome.value} (executed={wo.result.executed}): "
                        f"{wo.result.message}"
                    )
        lines.append("")
        lines.append("Final State:")
        lines.append(json.dumps(self.final_state.to_dict(), indent=2, sort_keys=True))
        return "\n".join(lines)


@dataclass(frozen=True)
class ConcurrentExecutionReport(Generic[StateT, OpT]):
    """Outcome of running one mixed sequential/concurrent plan."""

    passed: bool
    steps_executed: int
    step_history: tuple[ConcurrentStepEntry[OpT], ...]
    final_state: StateT
    failure: ConcurrentFailureReport[StateT, OpT] | None = None


@dataclass(frozen=True)
class ConcurrentTestResult(Generic[StateT, OpT]):
    """Aggregated outcome of running multiple concurrent trials or replay attempts."""

    scenario_name: str
    passed: bool
    trials_run: int
    failed_trials: int
    failure_report: ConcurrentFailureReport[StateT, OpT] | None = None
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this concurrent test result."""
        return {
            "scenario_name": self.scenario_name,
            "passed": self.passed,
            "trials_run": self.trials_run,
            "failed_trials": self.failed_trials,
            "seed": self.seed,
            "failure_report": (
                self.failure_report.to_dict()
                if self.failure_report is not None
                else None
            ),
        }


class ConcurrentEngine(Generic[StateT, OpT]):
    """Executes sequential and barrier-synchronized concurrent steps with invariants.

    Works with any ``SystemAdapter[StateT, OpT]`` and any standard
    ``InvariantCheck[StateT]`` functions, plus optional ``history_invariants``
    that inspect both final step state and recorded worker outcomes (ordered by
    ``worker_id``; use order-independent checks or a custom linearizability-aware
    oracle for non-commutative concurrent operations).

    ``barrier_timeout_seconds`` bounds only waiting at the start barrier
    (reported as ``barrier_timeout``). ``worker_timeout_seconds`` (default
    ``30.0``; pass ``None`` to disable) sets one shared monotonic join deadline
    across all worker threads in a batch. If any worker remains alive past the
    deadline, ``worker_timeout_or_deadlock`` is recorded; because Python cannot
    safely kill a running thread, timed-out daemon workers may still be
    executing and affecting shared or external state.

    For external-service adapters (such as HTTP or database adapters) where
    concurrent workers should not mutate the same client-side state object in
    parallel, pass ``isolate_worker_state=True`` together with a
    ``sync_state(state)`` callback that refreshes ``state`` from the remote
    service after workers join.
    """

    def __init__(
        self,
        initial_state: StateT,
        adapter: SystemAdapter[StateT, OpT],
        *,
        invariants: Sequence[InvariantCheck[StateT]] = (),
        history_invariants: Sequence[HistoryInvariantCheck[StateT, OpT]] = (),
        scenario_name: str = "concurrent",
        barrier_timeout_seconds: float = 5.0,
        worker_timeout_seconds: float | None = 30.0,
        isolate_worker_state: bool = False,
        sync_state: Callable[[StateT], None] | None = None,
        trial: int = 1,
        seed: int | None = None,
    ) -> None:
        if (
            isinstance(barrier_timeout_seconds, bool)
            or not isinstance(barrier_timeout_seconds, (int, float))
            or not math.isfinite(barrier_timeout_seconds)
            or barrier_timeout_seconds <= 0
        ):
            raise ValueError(
                "barrier_timeout_seconds must be a positive finite number, "
                f"got {barrier_timeout_seconds!r}."
            )
        if worker_timeout_seconds is not None and (
            isinstance(worker_timeout_seconds, bool)
            or not isinstance(worker_timeout_seconds, (int, float))
            or not math.isfinite(worker_timeout_seconds)
            or worker_timeout_seconds <= 0
        ):
            raise ValueError(
                "worker_timeout_seconds must be a positive finite number or None, "
                f"got {worker_timeout_seconds!r}."
            )
        self.adapter: SystemAdapter[StateT, OpT] = adapter
        self.invariants: tuple[InvariantCheck[StateT], ...] = tuple(invariants)
        self.history_invariants: tuple[HistoryInvariantCheck[StateT, OpT], ...] = tuple(
            history_invariants
        )
        self.scenario_name: str = scenario_name
        self.barrier_timeout_seconds: float = float(barrier_timeout_seconds)
        self.worker_timeout_seconds: float | None = (
            float(worker_timeout_seconds)
            if worker_timeout_seconds is not None
            else None
        )
        self.isolate_worker_state: bool = isolate_worker_state
        self.sync_state: Callable[[StateT], None] | None = sync_state
        self.trial: int = trial
        self.seed: int | None = seed

        self.state: StateT = self.adapter.snapshot(initial_state)
        self.history: list[ConcurrentStepEntry[OpT]] = []
        self.plan_history: list[PlanStep[OpT]] = []
        self.failure_report: ConcurrentFailureReport[StateT, OpT] | None = None
        self._event_seq_lock = threading.Lock()
        self._event_seq: int = 0

    def _next_event_seq(self) -> int:
        """Advance and return the engine-wide monotonic invocation/response clock."""
        with self._event_seq_lock:
            self._event_seq += 1
            return self._event_seq

    @property
    def has_failed(self) -> bool:
        """Return True once an invariant violation has halted this engine."""
        return self.failure_report is not None

    def _evaluate_all_invariants(
        self,
        extra_violations: Sequence[InvariantViolation] = (),
    ) -> list[InvariantViolation]:
        violations = list(extra_violations)
        violations.extend(evaluate_invariants(self.state, self.invariants))
        for check in self.history_invariants:
            violation = check(self.state, self.history)
            if violation is not None:
                violations.append(violation)
        return violations

    def _record_failure(self, violations: Sequence[InvariantViolation]) -> None:
        self.failure_report = ConcurrentFailureReport(
            scenario_name=self.scenario_name,
            violated_invariant=violations[0],
            all_violations=tuple(violations),
            step_history=tuple(self.history),
            final_state=self.adapter.snapshot(self.state),
            trial=self.trial,
            seed=self.seed,
            plan=tuple(self.plan_history),
        )

    def execute_sequential(self, operation: OpT) -> ConcurrentStepEntry[OpT]:
        """Execute one operation sequentially and check invariants."""
        if self.has_failed:
            raise RuntimeError(
                "ConcurrentEngine has already halted after an invariant violation."
            )

        pre_fp = (
            self.adapter.fingerprint(self.state)
            if self.adapter.may_reject(self.state, operation)
            else None
        )
        extra_violations: list[InvariantViolation] = []
        result: OperationResult | None = None
        error_msg: str | None = None

        invoke_seq = self._next_event_seq()
        try:
            result = self.adapter.execute(self.state, operation)
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            extra_violations.append(
                InvariantViolation(
                    invariant_name="worker_unhandled_exception",
                    message=(
                        f"Sequential step raised {type(exc).__name__}: {exc}"
                    ),
                    details={"operation": operation.to_dict(), "error": error_msg},
                )
            )
        response_seq = self._next_event_seq()

        if result is not None and not result.executed and pre_fp is not None:
            post_fp = self.adapter.fingerprint(self.state)
            if post_fp != pre_fp:
                extra_violations.append(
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
                    )
                )

        entry = ConcurrentStepEntry(
            step=len(self.history) + 1,
            is_concurrent=False,
            operations=(operation,),
            worker_outcomes=(
                WorkerOutcome(
                    worker_id=0,
                    operation=operation,
                    result=result,
                    error=error_msg,
                    start_order=1,
                    finish_order=1,
                    invoke_seq=invoke_seq,
                    response_seq=response_seq,
                ),
            ),
        )
        self.history.append(entry)
        self.plan_history.append(operation)

        violations = self._evaluate_all_invariants(extra_violations)
        if violations:
            self._record_failure(violations)
        return entry

    def execute_concurrent(
        self,
        batch: ConcurrentBatch[OpT],
    ) -> ConcurrentStepEntry[OpT]:
        """Execute a ``ConcurrentBatch`` across barrier-synchronized worker threads."""
        if self.has_failed:
            raise RuntimeError(
                "ConcurrentEngine has already halted after an invariant violation."
            )

        step_num = len(self.history) + 1
        worker_count = len(batch.operations)
        barrier = threading.Barrier(
            worker_count,
            timeout=self.barrier_timeout_seconds,
        )
        order_lock = threading.Lock()
        start_seq = 0
        finish_seq = 0
        outcomes: list[WorkerOutcome[OpT] | None] = [None] * worker_count
        barrier_broken: list[bool] = [False] * worker_count
        invoke_seqs: list[int | None] = [None] * worker_count

        worker_states: list[StateT] = (
            [self.adapter.snapshot(self.state) for _ in range(worker_count)]
            if self.isolate_worker_state
            else [self.state] * worker_count
        )

        def _worker(worker_id: int, op: OpT, worker_state: StateT) -> None:
            nonlocal start_seq, finish_seq
            start_order: int | None = None
            finish_order: int | None = None
            try:
                barrier.wait()
            except threading.BrokenBarrierError as exc:
                barrier_broken[worker_id] = True
                outcomes[worker_id] = WorkerOutcome(
                    worker_id=worker_id,
                    operation=op,
                    result=None,
                    error=f"BrokenBarrierError: {exc}",
                )
                return

            with order_lock:
                start_seq += 1
                start_order = start_seq

            invoke_seq = self._next_event_seq()
            invoke_seqs[worker_id] = invoke_seq

            try:
                res = self.adapter.execute(worker_state, op)
            except Exception as exc:
                response_seq = self._next_event_seq()
                with order_lock:
                    finish_seq += 1
                    finish_order = finish_seq
                outcomes[worker_id] = WorkerOutcome(
                    worker_id=worker_id,
                    operation=op,
                    result=None,
                    error=f"{type(exc).__name__}: {exc}",
                    start_order=start_order,
                    finish_order=finish_order,
                    invoke_seq=invoke_seq,
                    response_seq=response_seq,
                )
                return

            response_seq = self._next_event_seq()
            with order_lock:
                finish_seq += 1
                finish_order = finish_seq
            outcomes[worker_id] = WorkerOutcome(
                worker_id=worker_id,
                operation=op,
                result=res,
                error=None,
                start_order=start_order,
                finish_order=finish_order,
                invoke_seq=invoke_seq,
                response_seq=response_seq,
            )

        threads = [
            threading.Thread(
                target=_worker,
                args=(idx, op, worker_states[idx]),
                name=f"invariantforge-worker-{step_num}-{idx}",
                daemon=True,
            )
            for idx, op in enumerate(batch.operations)
        ]

        try:
            for thread in threads:
                thread.start()
        except Exception:
            barrier.abort()
            raise
        finally:
            deadline = (
                time.monotonic() + self.worker_timeout_seconds
                if self.worker_timeout_seconds is not None
                else None
            )
            for thread in threads:
                if thread.is_alive() or thread.ident is not None:
                    if deadline is None:
                        thread.join()
                    else:
                        remaining = max(0.0, deadline - time.monotonic())
                        thread.join(timeout=remaining)

        timed_out_flags = [thread.is_alive() for thread in threads]
        finalized_outcomes_list: list[WorkerOutcome[OpT]] = []
        for idx, op in enumerate(batch.operations):
            if timed_out_flags[idx]:
                finalized_outcomes_list.append(
                    WorkerOutcome(
                        worker_id=idx,
                        operation=op,
                        result=None,
                        error=(
                            "TimeoutError: Worker remained alive after shared "
                            f"worker_timeout_seconds={self.worker_timeout_seconds}s "
                            "deadline (daemon thread was not terminated and may "
                            "still be executing)."
                        ),
                        timed_out=True,
                        invoke_seq=invoke_seqs[idx],
                        response_seq=None,
                    )
                )
            else:
                wo = outcomes[idx]
                if wo is not None:
                    finalized_outcomes_list.append(wo)
                else:
                    finalized_outcomes_list.append(
                        WorkerOutcome(
                            worker_id=idx,
                            operation=op,
                            result=None,
                            error="RuntimeError: Worker exited without recording an outcome.",
                        )
                    )
        finalized_outcomes = tuple(finalized_outcomes_list)

        extra_violations: list[InvariantViolation] = []
        for idx, wo in enumerate(finalized_outcomes):
            if wo.timed_out:
                extra_violations.append(
                    InvariantViolation(
                        invariant_name="worker_timeout_or_deadlock",
                        message=(
                            f"Concurrent worker {wo.worker_id} did not finish within "
                            f"worker_timeout_seconds={self.worker_timeout_seconds}s "
                            "(possible deadlock or hung adapter call; daemon thread "
                            "was not terminated and may still be running)."
                        ),
                        details={
                            "worker_id": wo.worker_id,
                            "operation": wo.operation.to_dict(),
                            "worker_timeout_seconds": self.worker_timeout_seconds,
                            "thread_still_alive": True,
                        },
                    )
                )
            elif barrier_broken[idx]:
                extra_violations.append(
                    InvariantViolation(
                        invariant_name="barrier_timeout",
                        message=(
                            f"Concurrent worker {wo.worker_id} failed at start barrier "
                            f"(barrier_timeout_seconds={self.barrier_timeout_seconds}s): "
                            f"{wo.error}"
                        ),
                        details={
                            "worker_id": wo.worker_id,
                            "operation": wo.operation.to_dict(),
                            "barrier_timeout_seconds": self.barrier_timeout_seconds,
                            "error": wo.error,
                        },
                    )
                )
            elif wo.error is not None:
                extra_violations.append(
                    InvariantViolation(
                        invariant_name="worker_unhandled_exception",
                        message=(
                            f"Concurrent worker {wo.worker_id} failed: {wo.error}"
                        ),
                        details={
                            "worker_id": wo.worker_id,
                            "operation": wo.operation.to_dict(),
                            "error": wo.error,
                        },
                    )
                )

        if self.sync_state is not None:
            try:
                self.sync_state(self.state)
            except Exception as exc:
                extra_violations.append(
                    InvariantViolation(
                        invariant_name="sync_state_error",
                        message=f"Post-batch sync_state failed: {type(exc).__name__}: {exc}",
                        details={"error": f"{type(exc).__name__}: {exc}"},
                    )
                )

        entry = ConcurrentStepEntry(
            step=step_num,
            is_concurrent=True,
            operations=batch.operations,
            worker_outcomes=finalized_outcomes,
            label=batch.label,
        )
        self.history.append(entry)
        self.plan_history.append(batch)

        violations = self._evaluate_all_invariants(extra_violations)
        if violations:
            self._record_failure(violations)
        return entry

    def execute(self, step: PlanStep[OpT]) -> ConcurrentStepEntry[OpT]:
        """Execute either a sequential operation or a ``ConcurrentBatch``."""
        if isinstance(step, ConcurrentBatch):
            return self.execute_concurrent(step)
        return self.execute_sequential(step)

    def run_plan(
        self,
        plan: Sequence[PlanStep[OpT]],
    ) -> ConcurrentExecutionReport[StateT, OpT]:
        """Run a mixed sequential/concurrent plan, halting on the first violation."""
        for step in plan:
            self.execute(step)
            if self.has_failed:
                break
        return ConcurrentExecutionReport(
            passed=not self.has_failed,
            steps_executed=len(self.history),
            step_history=tuple(self.history),
            final_state=self.adapter.snapshot(self.state),
            failure=self.failure_report,
        )


def run_concurrent_trials(
    plan_or_factory: (
        Sequence[PlanStep[OpT]]
        | Callable[[random.Random], Sequence[PlanStep[OpT]]]
    ),
    *,
    create_state: Callable[[], StateT],
    create_adapter: Callable[[], SystemAdapter[StateT, OpT]],
    invariants: Sequence[InvariantCheck[StateT]] = (),
    history_invariants: Sequence[HistoryInvariantCheck[StateT, OpT]] = (),
    trials: int = 20,
    seed: int | None = None,
    scenario_name: str = "concurrent_test",
    stop_on_first_failure: bool = True,
    barrier_timeout_seconds: float = 5.0,
    worker_timeout_seconds: float | None = 30.0,
    isolate_worker_state: bool = False,
    sync_state: Callable[[StateT, SystemAdapter[StateT, OpT]], None] | None = None,
    teardown_adapter: Callable[[SystemAdapter[StateT, OpT]], None] | None = None,
) -> ConcurrentTestResult[StateT, OpT]:
    """Run repeated fresh concurrent trials to surface race conditions.

    ``plan_or_factory`` may be either a fixed sequence of sequential operations
    and ``ConcurrentBatch`` steps, or a callable accepting a seeded
    ``random.Random`` instance and returning a plan for each trial. Seeded plan
    generation is deterministic; actual thread interleaving is governed by the
    OS and Python runtime.

    ``worker_timeout_seconds`` (default ``30.0``; ``None`` disables the join
    timeout) bounds how long each concurrent batch waits for its worker threads
    using one shared monotonic deadline.
    """
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError(f"trials must be an integer >= 1, got {trials!r}.")

    rng = random.Random(seed)
    trials_run = 0
    failed_trials = 0
    first_failure: ConcurrentFailureReport[StateT, OpT] | None = None

    for trial_idx in range(1, trials + 1):
        plan = (
            tuple(plan_or_factory(rng))
            if callable(plan_or_factory)
            else tuple(plan_or_factory)
        )
        state = create_state()
        adapter = create_adapter()
        try:
            bound_sync = (
                (lambda current_state: sync_state(current_state, adapter))
                if sync_state is not None
                else None
            )
            engine = ConcurrentEngine(
                initial_state=state,
                adapter=adapter,
                invariants=invariants,
                history_invariants=history_invariants,
                scenario_name=scenario_name,
                barrier_timeout_seconds=barrier_timeout_seconds,
                worker_timeout_seconds=worker_timeout_seconds,
                isolate_worker_state=isolate_worker_state,
                sync_state=bound_sync,
                trial=trial_idx,
                seed=seed,
            )
            report = engine.run_plan(plan)
        finally:
            if teardown_adapter is not None:
                teardown_adapter(adapter)

        trials_run += 1
        if not report.passed:
            failed_trials += 1
            if first_failure is None:
                first_failure = report.failure
            if stop_on_first_failure:
                break

    return ConcurrentTestResult(
        scenario_name=scenario_name,
        passed=(failed_trials == 0),
        trials_run=trials_run,
        failed_trials=failed_trials,
        failure_report=first_failure,
        seed=seed,
    )


def replay_concurrent_plan(
    plan: Sequence[PlanStep[OpT]],
    *,
    create_state: Callable[[], StateT],
    create_adapter: Callable[[], SystemAdapter[StateT, OpT]],
    invariants: Sequence[InvariantCheck[StateT]] = (),
    history_invariants: Sequence[HistoryInvariantCheck[StateT, OpT]] = (),
    attempts: int = 10,
    scenario_name: str = "concurrent_replay",
    barrier_timeout_seconds: float = 5.0,
    worker_timeout_seconds: float | None = 30.0,
    isolate_worker_state: bool = False,
    sync_state: Callable[[StateT, SystemAdapter[StateT, OpT]], None] | None = None,
    teardown_adapter: Callable[[SystemAdapter[StateT, OpT]], None] | None = None,
) -> ConcurrentTestResult[StateT, OpT]:
    """Perform exact-plan replay of a captured concurrent plan across ``attempts``.

    Replays the exact operation plan (sequential steps and ``ConcurrentBatch``
    groups) across fresh OS-scheduled executions; does not replay a captured
    thread interleaving.
    """
    return run_concurrent_trials(
        tuple(plan),
        create_state=create_state,
        create_adapter=create_adapter,
        invariants=invariants,
        history_invariants=history_invariants,
        trials=attempts,
        scenario_name=scenario_name,
        stop_on_first_failure=True,
        barrier_timeout_seconds=barrier_timeout_seconds,
        worker_timeout_seconds=worker_timeout_seconds,
        isolate_worker_state=isolate_worker_state,
        sync_state=sync_state,
        teardown_adapter=teardown_adapter,
    )


__all__ = [
    "ConcurrentBatch",
    "ConcurrentEngine",
    "ConcurrentExecutionReport",
    "ConcurrentFailureReport",
    "ConcurrentStepEntry",
    "ConcurrentTestResult",
    "HistoryInvariantCheck",
    "PlanStep",
    "WorkerOutcome",
    "replay_concurrent_plan",
    "run_concurrent_trials",
]
