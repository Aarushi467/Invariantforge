"""Tests for Phase 12 Generic Cooperative Schedule Shrinking (``invariantforge.shrinking``)."""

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
from invariantforge.scheduler import (
    CooperativeProgram,
    Schedule,
    ScheduledOperation,
    ScheduleStatus,
    YieldPoint,
    explore_schedules,
    replay_schedule,
    run_cooperative_to_completion,
)
from invariantforge.shrinking import (
    failure_signature,
    match_invariant,
    match_non_linearizable,
    match_status,
    shrink_failure_result,
    shrink_schedule,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SHRINKING_MODULE_PATH = REPO_ROOT / "src" / "invariantforge" / "shrinking.py"
COUNTER_EXAMPLE_PATH = REPO_ROOT / "examples" / "cooperative_counter_domain.py"


def _load_counter_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "cooperative_counter_domain_shrink_test",
        COUNTER_EXAMPLE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Minimal domain fixture for generic shrinking tests
# ---------------------------------------------------------------------------


@dataclass
class _ShrinkTestState:
    events: list[str] = field(default_factory=list)
    locks: dict[str, str] = field(default_factory=dict)
    flag_a: bool = False
    flag_b: bool = False
    step_counter: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "events": list(self.events),
            "locks": dict(sorted(self.locks.items())),
            "flag_a": self.flag_a,
            "flag_b": self.flag_b,
            "step_counter": self.step_counter,
        }


@dataclass(frozen=True)
class _ShrinkTestOp:
    kind: str
    arg: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "arg": self.arg}


class _ShrinkTestAdapter:
    def snapshot(self, state: _ShrinkTestState) -> _ShrinkTestState:
        return _ShrinkTestState(
            events=list(state.events),
            locks=dict(state.locks),
            flag_a=state.flag_a,
            flag_b=state.flag_b,
            step_counter=state.step_counter,
        )

    def fingerprint(self, state: _ShrinkTestState) -> StateFingerprint:
        return (
            tuple(state.events),
            tuple(sorted(state.locks.items())),
            state.flag_a,
            state.flag_b,
            state.step_counter,
        )

    def may_reject(self, state: _ShrinkTestState, operation: _ShrinkTestOp) -> bool:
        return False

    def execute(self, state: _ShrinkTestState, operation: _ShrinkTestOp) -> OperationResult:
        return run_cooperative_to_completion(self.execute_cooperative(state, operation))

    def execute_cooperative(
        self,
        state: _ShrinkTestState,
        operation: _ShrinkTestOp,
    ) -> CooperativeProgram:
        if operation.kind == "noop":
            state.step_counter += 1
            state.events.append(f"noop:{operation.arg}:1")
            yield "noop_mid"
            state.step_counter += 1
            state.events.append(f"noop:{operation.arg}:2")
            return OperationResult(True, GenericOutcome.SUCCEEDED, "noop done")

        if operation.kind == "trigger_a":
            state.step_counter += 1
            yield "before_a"
            state.flag_a = True
            return OperationResult(True, GenericOutcome.SUCCEEDED, "triggered a")

        if operation.kind == "trigger_b_if_no_prefix":
            # Triggers inv_b if executed without prefix op "guard", else succeeds cleanly!
            state.step_counter += 1
            yield "before_b"
            if "noop:guard:2" not in state.events:
                state.flag_b = True
            return OperationResult(True, GenericOutcome.SUCCEEDED, "checked b")

        if operation.kind == "crash":
            yield "before_crash"
            raise RuntimeError("unrelated crash")

        if operation.kind == "lock_pair":
            first, second = operation.arg.split(",")
            while first in state.locks:
                yield YieldPoint(
                    f"wait_{first}",
                    blocked_reason=f"waiting for {first}",
                    can_resume=lambda lock_name=first: lock_name not in state.locks,
                )
            state.locks[first] = operation.arg
            yield YieldPoint(f"held_{first}")
            while second in state.locks:
                yield YieldPoint(
                    f"wait_{second}",
                    blocked_reason=f"waiting for {second}",
                    can_resume=lambda lock_name=second: lock_name not in state.locks,
                )
            state.locks[second] = operation.arg
            del state.locks[second]
            del state.locks[first]
            return OperationResult(True, GenericOutcome.SUCCEEDED, "locks released")

        raise ValueError(f"Unknown kind: {operation.kind!r}")


def _check_inv_a(state: _ShrinkTestState) -> InvariantViolation | None:
    if state.flag_a:
        return InvariantViolation("inv_a", "Flag A tripped.")
    return None


def _check_inv_b(state: _ShrinkTestState) -> InvariantViolation | None:
    if state.flag_b:
        return InvariantViolation("inv_b", "Flag B tripped.")
    return None


# ---------------------------------------------------------------------------
# 1. Domain agnosticism, import isolation & input validation
# ---------------------------------------------------------------------------


def test_shrinking_module_is_domain_agnostic_and_validates_inputs() -> None:
    source = SHRINKING_MODULE_PATH.read_text(encoding="utf-8")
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
        "invariantforge.adapter",
        "invariantforge.linearizability",
        "invariantforge.scheduler",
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
        "counterstate",
        "threading",
    }
    assert code_identifiers.isdisjoint(forbidden_terms)

    for bad_budget in (0, -3, True, False):
        with pytest.raises(ValueError, match="max_candidates"):
            shrink_schedule(
                (),
                (),
                create_state=_ShrinkTestState,
                create_adapter=_ShrinkTestAdapter,
                max_candidates=bad_budget,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match="invariant_name"):
        match_invariant("   ")
    with pytest.raises(ValueError, match="failure status"):
        match_status(ScheduleStatus.COMPLETED)
    with pytest.raises(ValueError, match="failure status"):
        match_status(ScheduleStatus.INVALID_SCHEDULE)


# ---------------------------------------------------------------------------
# 2. Reduction, replay preservation, immutability & fresh executions
# ---------------------------------------------------------------------------


def test_shrink_schedule_reduces_schedule_preserves_original_and_uses_fresh_runs() -> None:
    ops = (
        ScheduledOperation("n1", _ShrinkTestOp("noop", "1"), worker_id=0),
        ScheduledOperation("n2", _ShrinkTestOp("noop", "2"), worker_id=1),
        ScheduledOperation("trig", _ShrinkTestOp("trigger_a"), worker_id=2),
        ScheduledOperation("n3", _ShrinkTestOp("noop", "3"), worker_id=3),
    )
    original = Schedule(decisions=("n1", "n1", "n2", "n2", "trig", "trig"))

    state_creations = 0
    adapter_creations = 0
    created_states: list[_ShrinkTestState] = []

    def _create_state() -> _ShrinkTestState:
        nonlocal state_creations
        state_creations += 1
        s = _ShrinkTestState()
        created_states.append(s)
        return s

    def _create_adapter() -> _ShrinkTestAdapter:
        nonlocal adapter_creations
        adapter_creations += 1
        return _ShrinkTestAdapter()

    res = shrink_schedule(
        ops,
        original,
        create_state=_create_state,
        create_adapter=_create_adapter,
        invariants=(_check_inv_a,),
        check_invariants_each_step=True,
        max_candidates=64,
    )

    assert res.failure_preserved is True
    assert res.is_local_minimum is True
    assert res.complete is True
    assert res.incomplete_reason is None
    assert res.original_schedule == original
    assert original.decisions == ("n1", "n1", "n2", "n2", "trig", "trig")
    assert res.original_length == 6
    assert res.reduced_length == 2
    assert res.decisions_removed == 4
    assert res.reduced_schedule == Schedule(decisions=("trig", "trig"))
    assert res.target_signature is not None
    assert res.target_signature.primary_invariant == "inv_a"

    # Every candidate + initial baseline verification used fresh state and adapter instances.
    assert state_creations == 1 + res.candidates_tested
    assert adapter_creations == 1 + res.candidates_tested
    assert all(s.step_counter == 0 for s in created_states)  # original snapshots untouched

    # Strict replay of the reduced schedule reproduces the exact same failure.
    replayed = replay_schedule(
        ops,
        res.reduced_schedule,
        create_state=_ShrinkTestState,
        create_adapter=_ShrinkTestAdapter,
        invariants=(_check_inv_a,),
        check_invariants_each_step=True,
    )
    assert replayed.status == ScheduleStatus.INVARIANT_FAILED
    assert replayed.violations[0].invariant_name == "inv_a"
    assert json.loads(json.dumps(res.to_dict()))["reduced_length"] == 2


# ---------------------------------------------------------------------------
# 3. Invalid candidates rejected & unrelated failures never accepted
# ---------------------------------------------------------------------------


def test_invalid_candidates_and_unrelated_failures_are_strictly_rejected() -> None:
    ops = (
        ScheduledOperation("guard", _ShrinkTestOp("noop", "guard"), worker_id=0),
        ScheduledOperation("maybe_b", _ShrinkTestOp("trigger_b_if_no_prefix"), worker_id=1),
        ScheduledOperation("trig_a", _ShrinkTestOp("trigger_a"), worker_id=2),
    )
    # Schedule runs guard -> maybe_b (passes!) -> trig_a (fails with inv_a!).
    # If the shrinker removes ("guard", "guard"), maybe_b trips inv_b instead of inv_a!
    # The shrinker MUST NOT accept inv_b when shrinking inv_a!
    original = Schedule(decisions=("guard", "guard", "maybe_b", "maybe_b", "trig_a", "trig_a"))

    res = shrink_schedule(
        ops,
        original,
        create_state=_ShrinkTestState,
        create_adapter=_ShrinkTestAdapter,
        invariants=(_check_inv_a, _check_inv_b),
        check_invariants_each_step=True,
        max_candidates=64,
    )
    assert res.failure_preserved is True
    assert res.reduced_result.status == ScheduleStatus.INVARIANT_FAILED
    assert res.reduced_result.violations[0].invariant_name == "inv_a"
    assert res.reduced_schedule == Schedule(decisions=("trig_a", "trig_a"))

    # Even with an overly permissive predicate (lambda r: not r.passed),
    # INVALID_SCHEDULE candidates are ALWAYS rejected!
    counter = _load_counter_example()
    two_ops = counter.default_workload()
    # 6-decision schedule is already minimal for 2 ops with end-of-schedule checking;
    # every shorter schedule is INVALID_SCHEDULE and must be rejected.
    min_sched = Schedule(decisions=("inc_a", "inc_a", "inc_b", "inc_a", "inc_b", "inc_b"))
    res_strict = shrink_schedule(
        two_ops,
        min_sched,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        invariants=(counter.make_expected_total_invariant(3),),
        failure_predicate=lambda r: not r.passed,
        max_candidates=64,
    )
    assert res_strict.failure_preserved is True
    assert res_strict.reduced_schedule == min_sched
    assert res_strict.reduced_result.status == ScheduleStatus.INVARIANT_FAILED
    assert res_strict.is_local_minimum is True


# ---------------------------------------------------------------------------
# 4. Local minimum, budget exhaustion, deadlock shrinking & non-failing inputs
# ---------------------------------------------------------------------------


def test_local_minimum_budget_exhaustion_status_matching_and_non_failing_inputs() -> None:
    # 1. WORKER_ERROR shrinking via match_status: leading irrelevant noop removed.
    err_ops = (
        ScheduledOperation("n1", _ShrinkTestOp("noop", "1"), worker_id=0),
        ScheduledOperation("n2", _ShrinkTestOp("noop", "2"), worker_id=1),
        ScheduledOperation("boom", _ShrinkTestOp("crash"), worker_id=2),
    )
    err_orig = Schedule(decisions=("n1", "n1", "n2", "n2", "boom", "boom"))
    err_res = shrink_schedule(
        err_ops,
        err_orig,
        create_state=_ShrinkTestState,
        create_adapter=_ShrinkTestAdapter,
        failure_predicate=match_status(ScheduleStatus.WORKER_ERROR),
        max_candidates=64,
    )
    assert err_res.failure_preserved is True
    assert err_res.is_local_minimum is True
    assert err_res.complete is True
    assert err_res.reduced_schedule == Schedule(decisions=("boom", "boom"))
    assert err_res.reduced_result.status == ScheduleStatus.WORKER_ERROR

    # 2. Already at local minimum (AB-BA deadlock with no extraneous decisions):
    #    reports 0 decisions removed, is_local_minimum=True, complete=True.
    dl_ops = (
        ScheduledOperation("t1", _ShrinkTestOp("lock_pair", "L1,L2"), worker_id=0),
        ScheduledOperation("t2", _ShrinkTestOp("lock_pair", "L2,L1"), worker_id=1),
    )
    dl_min = Schedule(decisions=("t1", "t2", "t1", "t2"))
    already_min = shrink_schedule(
        dl_ops,
        dl_min,
        create_state=_ShrinkTestState,
        create_adapter=_ShrinkTestAdapter,
        failure_predicate=match_status(ScheduleStatus.DEADLOCKED),
        max_candidates=64,
    )
    assert already_min.failure_preserved is True
    assert already_min.decisions_removed == 0
    assert already_min.is_local_minimum is True
    assert already_min.complete is True
    assert already_min.reduced_result.status == ScheduleStatus.DEADLOCKED

    # 3. Budget exhaustion: max_candidates=1 cannot finish shrinking -> complete=False, is_local_minimum=False.
    budget_limited = shrink_schedule(
        err_ops,
        err_orig,
        create_state=_ShrinkTestState,
        create_adapter=_ShrinkTestAdapter,
        max_candidates=1,
    )
    assert budget_limited.failure_preserved is True
    assert budget_limited.candidates_tested == 1
    assert budget_limited.complete is False
    assert budget_limited.is_local_minimum is False
    assert budget_limited.incomplete_reason is not None
    assert "max_candidates=1" in budget_limited.incomplete_reason

    # 4. Non-failing (COMPLETED) input schedule handled cleanly.
    passing_ops = (ScheduledOperation("n1", _ShrinkTestOp("noop", "1"), worker_id=0),)
    passing_res = shrink_schedule(
        passing_ops,
        ("n1", "n1"),
        create_state=_ShrinkTestState,
        create_adapter=_ShrinkTestAdapter,
    )
    assert passing_res.failure_preserved is False
    assert passing_res.is_local_minimum is False
    assert passing_res.complete is True
    assert passing_res.candidates_tested == 0
    assert passing_res.reduced_schedule == Schedule(decisions=("n1", "n1"))
    assert failure_signature(passing_res.original_result) is None

    # 5. Invalid input schedule handled cleanly.
    invalid_res = shrink_schedule(
        passing_ops,
        ("n1",),
        create_state=_ShrinkTestState,
        create_adapter=_ShrinkTestAdapter,
    )
    assert invalid_res.failure_preserved is False
    assert invalid_res.original_result.status == ScheduleStatus.INVALID_SCHEDULE
    assert invalid_res.candidates_tested == 0

    # 6. Failing input that does NOT satisfy caller failure_predicate handled cleanly.
    mismatch_pred = shrink_schedule(
        dl_ops,
        dl_min,
        create_state=_ShrinkTestState,
        create_adapter=_ShrinkTestAdapter,
        failure_predicate=match_invariant("some_other_invariant"),
    )
    assert mismatch_pred.failure_preserved is False
    assert mismatch_pred.candidates_tested == 0


# ---------------------------------------------------------------------------
# 5. Counter example shrinking, non-linearizable predicate & CLI verification
# ---------------------------------------------------------------------------


def test_counter_example_demonstrates_shrunk_reproducible_lost_update() -> None:
    counter = _load_counter_example()
    results = counter.run_demo()

    assert results.shrinking_exploration is not None
    assert results.shrinking_exploration.first_failure is not None
    assert results.shrink_result is not None
    assert results.minimized_replay is not None

    shrink = results.shrink_result
    assert shrink.failure_preserved is True
    assert shrink.original_length == 8
    assert shrink.reduced_length == 6
    assert shrink.decisions_removed == 2
    assert shrink.is_local_minimum is True
    assert shrink.complete is True
    assert shrink.reduced_schedule == Schedule(
        decisions=("inc_a", "inc_a", "inc_b", "inc_a", "inc_b", "inc_b")
    )

    # Minimized replay confirms identical lost-update invariant failure.
    assert results.minimized_replay.status == ScheduleStatus.INVARIANT_FAILED
    assert results.minimized_replay.violations[0].invariant_name == "counter_no_lost_update"
    assert results.minimized_replay.final_state.value == 2
    assert results.minimized_replay.final_state.committed_total == 3

    # Safe counter still passes exhaustive exploration.
    assert results.safe_exploration.passed is True
    assert results.safe_exploration.complete is True
    assert results.safe_exploration.schedules_explored == 6

    # Also verify shrink_failure_result + match_non_linearizable() on 2-op counter.
    lin_exploration = explore_schedules(
        counter.default_workload(),
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        linearizability_spec=counter.SequentialCounterSpec(),
        result_matcher=counter.counter_result_matcher,
        max_schedules=32,
        max_steps=16,
        stop_on_first_failure=True,
    )
    assert lin_exploration.first_failure is not None
    lin_shrink = shrink_failure_result(
        counter.default_workload(),
        lin_exploration.first_failure,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        linearizability_spec=counter.SequentialCounterSpec(),
        result_matcher=counter.counter_result_matcher,
        failure_predicate=match_non_linearizable(),
        max_candidates=32,
    )
    assert lin_shrink.failure_preserved is True
    assert lin_shrink.is_local_minimum is True

    # CLI output includes Stage 5 shrinking summary and minimized replay.
    proc = subprocess.run(
        [sys.executable, "examples/cooperative_counter_domain.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Counter example CLI failed:\n{proc.stderr}"
    assert "5. Cooperative Schedule Shrinking & Minimized Replay" in proc.stdout
    assert "Original length: 8 -> Reduced length: 6 (removed 2 decision(s))" in proc.stdout
    assert "Local minimum (1-minimal): True, Complete: True" in proc.stdout
    assert "Minimized replay status=INVARIANT_FAILED, reproduces_lost_update=True" in proc.stdout
