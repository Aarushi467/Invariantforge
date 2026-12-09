"""Tests for the Phase 11 Cooperative Controlled Interleaving Scheduler."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from invariantforge.adapter import (
    GenericOutcome,
    InvariantViolation,
    OperationResult,
    StateFingerprint,
)
from invariantforge.linearizability import (
    LinearizabilityStatus,
    check_linearizability,
)
from invariantforge.scheduler import (
    CooperativeProgram,
    Schedule,
    ScheduledOperation,
    ScheduleStatus,
    YieldPoint,
    explore_schedules,
    normalize_operations,
    replay_schedule,
    run_cooperative_to_completion,
    run_schedule,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEDULER_MODULE_PATH = REPO_ROOT / "src" / "invariantforge" / "scheduler.py"
COUNTER_EXAMPLE_PATH = REPO_ROOT / "examples" / "cooperative_counter_domain.py"


def _load_counter_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "cooperative_counter_domain_example",
        COUNTER_EXAMPLE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Minimal domain fixtures for unit tests
# ---------------------------------------------------------------------------


@dataclass
class _MiniState:
    log: list[str] = field(default_factory=list)
    locks: dict[str, str] = field(default_factory=dict)
    balance: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "log": list(self.log),
            "locks": dict(sorted(self.locks.items())),
            "balance": self.balance,
        }


@dataclass(frozen=True)
class _MiniOp:
    kind: str
    arg: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "arg": self.arg}


class _MiniCooperativeAdapter:
    def snapshot(self, state: _MiniState) -> _MiniState:
        return _MiniState(
            log=list(state.log),
            locks=dict(state.locks),
            balance=state.balance,
        )

    def fingerprint(self, state: _MiniState) -> StateFingerprint:
        return (tuple(state.log), tuple(sorted(state.locks.items())), state.balance)

    def may_reject(self, state: _MiniState, operation: _MiniOp) -> bool:
        return False

    def execute(self, state: _MiniState, operation: _MiniOp) -> OperationResult:
        return run_cooperative_to_completion(self.execute_cooperative(state, operation))

    def execute_cooperative(
        self,
        state: _MiniState,
        operation: _MiniOp,
    ) -> CooperativeProgram:
        if operation.kind == "two_step":
            state.log.append(f"{operation.arg}:start")
            yield "mid"
            state.log.append(f"{operation.arg}:end")
            return OperationResult(True, GenericOutcome.SUCCEEDED, f"{operation.arg} done")

        if operation.kind == "lock_pair":
            first, second = operation.arg.split(",")
            while first in state.locks:
                yield YieldPoint(
                    f"wait_{first}",
                    blocked_reason=f"waiting on {first}",
                    can_resume=lambda lock_name=first: lock_name not in state.locks,
                )
            state.locks[first] = operation.arg
            yield YieldPoint(f"acquired_{first}")
            while second in state.locks:
                yield YieldPoint(
                    f"wait_{second}",
                    blocked_reason=f"waiting on {second}",
                    can_resume=lambda lock_name=second: lock_name not in state.locks,
                )
            state.locks[second] = operation.arg
            state.log.append(f"both:{operation.arg}")
            del state.locks[second]
            del state.locks[first]
            return OperationResult(True, GenericOutcome.SUCCEEDED, "released both")

        if operation.kind == "transient_negative":
            state.balance -= 5
            yield YieldPoint("mid_negative")
            state.balance += 5
            return OperationResult(True, GenericOutcome.SUCCEEDED, "restored")

        if operation.kind == "infinite_yield":
            while True:
                yield "spin"

        if operation.kind == "raise_error":
            yield "before_boom"
            raise RuntimeError("boom in cooperative op")

        if operation.kind == "bad_return":
            yield "before_bad_return"
            return "not-an-OperationResult"  # type: ignore[return-value]

        if operation.kind == "bad_yield":
            yield 123  # type: ignore[misc]
            return OperationResult(True, GenericOutcome.SUCCEEDED, "unreachable")

        raise ValueError(f"Unknown kind: {operation.kind!r}")


# ---------------------------------------------------------------------------
# 1. Domain-agnosticism, import isolation & input validation
# ---------------------------------------------------------------------------


def test_scheduler_module_is_domain_agnostic_stdlib_only_and_isolated() -> None:
    source = SCHEDULER_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.add(node.module)

    assert imports == {
        "__future__",
        "collections.abc",
        "dataclasses",
        "enum",
        "invariantforge.adapter",
        "invariantforge.linearizability",
        "json",
        "random",
        "typing",
    }

    code_identifiers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            code_identifiers.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            code_identifiers.add(node.attr.lower())
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            code_identifiers.add(node.name.lower())

    forbidden_terms = {
        "order",
        "payment",
        "refund",
        "reservation",
        "ecommerce",
        "quota",
        "wallet",
        "seatpool",
        "compareandswap",
        "threading",
    }
    assert code_identifiers.isdisjoint(forbidden_terms)

    # Subprocess runtime isolation: running the cooperative counter example loads
    # zero e-commerce, HTTP, or threaded concurrency modules.
    probe = f"""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("coop_probe", {str(COUNTER_EXAMPLE_PATH)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

res = mod.run_demo()
loaded = sorted(m for m in sys.modules if m.startswith("invariantforge"))
print(json.dumps({{
    "unsafe_passed": res.unsafe_exploration.passed,
    "safe_passed": res.safe_exploration.passed,
    "safe_complete": res.safe_exploration.complete,
    "loaded": loaded,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["unsafe_passed"] is False
    assert payload["safe_passed"] is True
    assert payload["safe_complete"] is True
    assert set(payload["loaded"]) == {
        "invariantforge",
        "invariantforge.adapter",
        "invariantforge.engine",
        "invariantforge.linearizability",
        "invariantforge.metrics",
        "invariantforge.runner",
        "invariantforge.scheduler",
        "invariantforge.shrinking",
    }


def test_schedule_and_operation_validation() -> None:
    with pytest.raises(ValueError, match="label"):
        YieldPoint(label="   ")
    with pytest.raises(ValueError, match="op_id"):
        ScheduledOperation(op_id="", operation=_MiniOp("two_step", "A"))
    with pytest.raises(ValueError, match="Duplicate"):
        normalize_operations(
            (
                ScheduledOperation("dup", _MiniOp("two_step", "A")),
                ScheduledOperation("dup", _MiniOp("two_step", "B")),
            )
        )
    with pytest.raises(ValueError, match="non-empty string"):
        Schedule(decisions=("ok", ""))
    with pytest.raises(ValueError, match="decisions"):
        Schedule.from_dict({"wrong": []})

    sched = Schedule(decisions=("a", "b", "a"))
    assert Schedule.from_dict(json.loads(json.dumps(sched.to_dict()))) == sched


# ---------------------------------------------------------------------------
# 2. Basic execution, switching, determinism & exact replay
# ---------------------------------------------------------------------------


def test_cooperative_switching_determinism_and_exact_replay() -> None:
    ops = (_MiniOp("two_step", "A"), _MiniOp("two_step", "B"))
    interleaved = Schedule(decisions=("op_0", "op_1", "op_0", "op_1"))

    res1 = run_schedule(
        ops,
        interleaved,
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    res2 = replay_schedule(
        ops,
        interleaved,
        create_state=_MiniState,
        create_adapter=_MiniCooperativeAdapter,
    )

    assert res1.status == ScheduleStatus.COMPLETED
    assert res1.passed is True
    assert res1.final_state.log == ["A:start", "B:start", "A:end", "B:end"]
    assert res1.outcomes["op_0"] is not None and res1.outcomes["op_0"].executed is True
    assert res1.outcomes["op_1"] is not None and res1.outcomes["op_1"].executed is True
    assert [step.event for step in res1.trace] == [
        "YIELDED",
        "YIELDED",
        "COMPLETED",
        "COMPLETED",
    ]
    assert [step.yield_label for step in res1.trace] == ["mid", "mid", None, None]

    # Exact replay produces byte-identical trace, fingerprint, and serialized payload.
    assert res2.to_dict() == res1.to_dict()
    assert res2.final_fingerprint == res1.final_fingerprint

    # Different schedule yields a different deterministic log.
    sequential = Schedule(decisions=("op_0", "op_0", "op_1", "op_1"))
    res_seq = run_schedule(
        ops,
        sequential,
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert res_seq.passed is True
    assert res_seq.final_state.log == ["A:start", "A:end", "B:start", "B:end"]


# ---------------------------------------------------------------------------
# 3. Strict invalid-schedule detection (never silently skips or substitutes)
# ---------------------------------------------------------------------------


def test_invalid_schedule_decisions_are_rejected_with_index_and_reason() -> None:
    ops = (
        ScheduledOperation("a", _MiniOp("two_step", "A"), worker_id=0),
        ScheduledOperation("b", _MiniOp("two_step", "B"), worker_id=1),
    )

    # 1. Unknown op_id
    unknown = run_schedule(
        ops,
        ("a", "nonexistent", "a", "b", "b"),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert unknown.status == ScheduleStatus.INVALID_SCHEDULE
    assert unknown.invalid_decision_index == 1
    assert unknown.invalid_reason is not None and "Unknown op_id" in unknown.invalid_reason

    # 2. Selecting already-completed operation
    already_done = run_schedule(
        ops,
        ("a", "a", "a", "b", "b"),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert already_done.status == ScheduleStatus.INVALID_SCHEDULE
    assert already_done.invalid_decision_index == 2
    assert already_done.invalid_reason is not None and "already completed" in already_done.invalid_reason

    # 3. Truncated schedule (ends while runnable ops remain)
    truncated = run_schedule(
        ops,
        ("a", "b"),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert truncated.status == ScheduleStatus.INVALID_SCHEDULE
    assert truncated.invalid_decision_index == 2
    assert truncated.invalid_reason is not None and "unfinished operations remain" in truncated.invalid_reason

    # 4. Extra decision after all operations completed
    extra = run_schedule(
        ops,
        ("a", "a", "b", "b", "a"),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert extra.status == ScheduleStatus.INVALID_SCHEDULE
    assert extra.invalid_decision_index == 4
    assert extra.invalid_reason is not None and "extra decision" in extra.invalid_reason

    # 5. Selecting a currently blocked (non-runnable) operation
    lock_ops = (
        ScheduledOperation("t1", _MiniOp("lock_pair", "L1,L2"), worker_id=0),
        ScheduledOperation("t2", _MiniOp("lock_pair", "L1,L2"), worker_id=1),
    )
    # t1 acquires L1 and yields; t2 tries to acquire L1 and yields blocked wait_L1;
    # trying to schedule t2 again at index 2 MUST fail with INVALID_SCHEDULE!
    blocked_pick = run_schedule(
        lock_ops,
        ("t1", "t2", "t2"),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert blocked_pick.status == ScheduleStatus.INVALID_SCHEDULE
    assert blocked_pick.invalid_decision_index == 2
    assert blocked_pick.invalid_reason is not None and "not runnable" in blocked_pick.invalid_reason


# ---------------------------------------------------------------------------
# 4. Worker errors, deadlocks, step limits & per-step invariants
# ---------------------------------------------------------------------------


def test_worker_errors_deadlock_and_step_limit_handling() -> None:
    # 1. Unhandled exception inside cooperative generator
    err_res = run_schedule(
        (_MiniOp("raise_error"),),
        ("op_0", "op_0"),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert err_res.status == ScheduleStatus.WORKER_ERROR
    assert err_res.violations[0].invariant_name == "cooperative_worker_error"
    assert "boom in cooperative op" in err_res.violations[0].message

    # 2. Invalid return type (non-OperationResult) and invalid yield type
    bad_ret = run_schedule(
        (_MiniOp("bad_return"),),
        ("op_0", "op_0"),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert bad_ret.status == ScheduleStatus.WORKER_ERROR

    bad_yield = run_schedule(
        (_MiniOp("bad_yield"),),
        ("op_0",),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert bad_yield.status == ScheduleStatus.WORKER_ERROR

    # 3. Cooperative AB-BA lock inversion deadlock detected in both run_schedule & explore_schedules
    deadlock_ops = (
        ScheduledOperation("t1", _MiniOp("lock_pair", "L1,L2"), worker_id=0),
        ScheduledOperation("t2", _MiniOp("lock_pair", "L2,L1"), worker_id=1),
    )
    # t1 acquires L1, t2 acquires L2, t1 blocks waiting for L2, t2 blocks waiting for L1 -> DEADLOCKED!
    dl_run = run_schedule(
        deadlock_ops,
        ("t1", "t2", "t1", "t2"),
        initial_state=_MiniState(),
        adapter=_MiniCooperativeAdapter(),
    )
    assert dl_run.status == ScheduleStatus.DEADLOCKED
    assert dl_run.violations[0].invariant_name == "cooperative_deadlock"

    dl_explore = explore_schedules(
        deadlock_ops,
        create_state=_MiniState,
        create_adapter=_MiniCooperativeAdapter,
        max_schedules=32,
        max_steps=16,
        stop_on_first_failure=False,
    )
    assert dl_explore.passed is False
    assert dl_explore.deadlocked_schedules >= 1
    assert dl_explore.completed_schedules >= 1
    assert dl_explore.complete is True

    # 4. Step limit exceeded on infinite cooperative yield loop
    spin_explore = explore_schedules(
        (_MiniOp("infinite_yield"),),
        create_state=_MiniState,
        create_adapter=_MiniCooperativeAdapter,
        max_schedules=4,
        max_steps=5,
    )
    assert spin_explore.passed is False
    assert spin_explore.step_limit_schedules == 1
    assert spin_explore.complete is False
    assert spin_explore.incomplete_reason is not None and "max_steps=5" in spin_explore.incomplete_reason

    # 5. Per-step invariant checking catches transient mid-operation violation
    def check_non_negative(state: _MiniState) -> InvariantViolation | None:
        if state.balance < 0:
            return InvariantViolation("non_negative", f"balance={state.balance} < 0")
        return None

    end_only = run_schedule(
        (_MiniOp("transient_negative"),),
        ("op_0", "op_0"),
        initial_state=_MiniState(balance=0),
        adapter=_MiniCooperativeAdapter(),
        invariants=(check_non_negative,),
        check_invariants_each_step=False,
    )
    assert end_only.passed is True

    each_step = run_schedule(
        (_MiniOp("transient_negative"),),
        ("op_0", "op_0"),
        initial_state=_MiniState(balance=0),
        adapter=_MiniCooperativeAdapter(),
        invariants=(check_non_negative,),
        check_invariants_each_step=True,
    )
    assert each_step.status == ScheduleStatus.INVARIANT_FAILED
    assert each_step.violations[0].invariant_name == "non_negative"


# ---------------------------------------------------------------------------
# 5. Bounded exploration, distinctness, completeness & budget exhaustion
# ---------------------------------------------------------------------------


def test_bounded_exploration_distinct_schedules_and_incomplete_budget_reporting() -> None:
    counter = _load_counter_example()
    workload = counter.default_workload()

    # Unsafe counter has 2 ops each taking 3 steps (2 yields + completion) => C(6, 3) = 20 distinct schedules!
    full = explore_schedules(
        workload,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        max_schedules=64,
        max_steps=16,
        stop_on_first_failure=False,
        record_all_results=True,
    )
    assert full.complete is True
    assert full.incomplete_reason is None
    assert full.schedules_explored == 20
    unique_schedules = {res.schedule.decisions for res in full.explored_results}
    assert len(unique_schedules) == 20

    # Budget of max_schedules=5 stops at 5 and MUST report complete=False!
    bounded = explore_schedules(
        workload,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        max_schedules=5,
        max_steps=16,
        stop_on_first_failure=False,
        record_all_results=True,
    )
    assert bounded.schedules_explored == 5
    assert bounded.complete is False
    assert bounded.incomplete_reason is not None and "max_schedules=5" in bounded.incomplete_reason
    assert len({res.schedule.decisions for res in bounded.explored_results}) == 5

    # Seeded bounded exploration is deterministic across identical runs.
    seeded_1 = explore_schedules(
        workload,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        max_schedules=5,
        max_steps=16,
        stop_on_first_failure=False,
        seed=99,
        record_all_results=True,
    )
    seeded_2 = explore_schedules(
        workload,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        max_schedules=5,
        max_steps=16,
        stop_on_first_failure=False,
        seed=99,
        record_all_results=True,
    )
    assert [r.schedule for r in seeded_1.explored_results] == [
        r.schedule for r in seeded_2.explored_results
    ]


# ---------------------------------------------------------------------------
# 6. Lost-update example, exact counterexample replay & Phase 10 linearizability
# ---------------------------------------------------------------------------


def test_cooperative_counter_example_counterexample_replay_and_cli() -> None:
    counter = _load_counter_example()
    results = counter.run_demo()

    # 1. Unsafe counter finds a lost update + NON_LINEARIZABLE history.
    assert results.unsafe_exploration.passed is False
    assert results.unsafe_exploration.complete is False
    failure = results.unsafe_exploration.first_failure
    assert failure is not None
    assert failure.status == ScheduleStatus.INVARIANT_FAILED
    assert any(v.invariant_name == "counter_no_lost_update" for v in failure.violations)
    assert failure.linearizability_result is not None
    assert failure.linearizability_result.status == LinearizabilityStatus.NON_LINEARIZABLE

    # Verify linearizability_events integrate directly with standalone check_linearizability().
    standalone_lin = check_linearizability(
        failure.linearizability_events,
        initial_state=counter.CounterState(),
        spec_adapter=counter.SequentialCounterSpec(),
        result_matcher=counter.counter_result_matcher,
    )
    assert standalone_lin.status == LinearizabilityStatus.NON_LINEARIZABLE

    # 2. Replaying the exact failing schedule reproduces the identical trace and failure.
    assert results.replayed_failure.status == ScheduleStatus.INVARIANT_FAILED
    assert results.replayed_failure.schedule == failure.schedule
    assert results.replayed_failure.trace == failure.trace
    assert results.replayed_failure.final_state == failure.final_state
    assert results.replayed_failure.final_fingerprint == failure.final_fingerprint

    # 3. Invalid schedule rejected cleanly.
    assert results.invalid_replay.status == ScheduleStatus.INVALID_SCHEDULE
    assert results.invalid_replay.invalid_decision_index == 3

    # 4. Safe locked counter passes exhaustive exploration (complete=True).
    assert results.safe_exploration.passed is True
    assert results.safe_exploration.complete is True
    assert results.safe_exploration.schedules_explored == 6
    assert results.safe_exploration.failed_schedules == 0

    # 5. CLI execution works cleanly from repository root.
    proc = subprocess.run(
        [sys.executable, "examples/cooperative_counter_domain.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Cooperative counter example failed:\n{proc.stderr}"
    assert "1. Unsafe Counter Bounded Exploration (Lost-Update Race)" in proc.stdout
    assert "Primary Violation: counter_no_lost_update" in proc.stdout
    assert "Linearizability: NON_LINEARIZABLE" in proc.stdout
    assert "Exact replay status=INVARIANT_FAILED, identical_trace_and_state=True" in proc.stdout
    assert "Invalid schedule status=INVALID_SCHEDULE, decision_index=3" in proc.stdout
    assert "Passed: True (schedules_explored=6, complete=True)" in proc.stdout
