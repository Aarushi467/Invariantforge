"""Tests for the generic history-based linearizability checker (``invariantforge.linearizability``)."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from invariantforge.adapter import (
    GenericOutcome,
    OperationResult,
    StateFingerprint,
    SystemAdapter,
)
from invariantforge.concurrency import (
    ConcurrentBatch,
    ConcurrentEngine,
    ConcurrentStepEntry,
    WorkerOutcome,
)
from invariantforge.linearizability import (
    LinearizabilityEvent,
    LinearizabilityResult,
    LinearizabilityStatus,
    ResultMatcher,
    check_linearizability,
    default_result_matcher,
    events_from_concurrent_history,
    make_linearizability_invariant,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
LINEARIZABILITY_MODULE_PATH = REPO_ROOT / "src" / "invariantforge" / "linearizability.py"
CAS_EXAMPLE_PATH = REPO_ROOT / "examples" / "linearizability_cas_domain.py"


def _load_cas_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "linearizability_cas_domain_example",
        CAS_EXAMPLE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _assert_witness_valid(
    events: Sequence[LinearizabilityEvent[Any]],
    result: LinearizabilityResult[Any],
    *,
    initial_state: Any,
    spec_adapter: SystemAdapter[Any, Any],
    result_matcher: ResultMatcher = default_result_matcher,
) -> None:
    """Independently verify that a LINEARIZABLE witness respects real-time order and spec."""
    assert result.status == LinearizabilityStatus.LINEARIZABLE
    assert result.linearizable is True
    assert result.linearization_order is not None

    by_id = {ev.event_id: ev for ev in events}
    witness = result.linearization_order
    # No duplicates; all completed events included; only known event IDs present.
    assert len(witness) == len(set(witness))
    assert set(witness) <= set(by_id.keys())
    for ev in events:
        if ev.is_completed:
            assert ev.event_id in witness

    # Real-time precedence: if A precedes B in real time (A.response_tick < B.invoke_tick),
    # B must never appear before A in the witness (and if A was completed, A appears before B).
    pos = {eid: idx for idx, eid in enumerate(witness)}
    for a in events:
        for b in events:
            if a.event_id == b.event_id:
                continue
            if a.response_tick is not None and a.response_tick < b.invoke_tick:
                if a.event_id in pos and b.event_id in pos:
                    assert pos[a.event_id] < pos[b.event_id], (
                        f"Witness {witness} violated real-time precedence: "
                        f"event {a.event_id} finished before event {b.event_id} started."
                    )

    # Sequential replay against reference specification matches every completed result.
    state = spec_adapter.snapshot(initial_state)
    for eid in witness:
        ev = by_id[eid]
        expected = spec_adapter.execute(state, ev.operation)
        if ev.is_completed:
            assert ev.result is not None
            assert result_matcher(ev.result, expected), (
                f"Witness replay mismatch on event {eid}: "
                f"observed={ev.result!r}, expected={expected!r}"
            )


# ---------------------------------------------------------------------------
# 1. Domain-agnosticism, import isolation & input validation
# ---------------------------------------------------------------------------


def test_linearizability_module_is_domain_agnostic_stdlib_only_and_isolated() -> None:
    source = LINEARIZABILITY_MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            top_level_imports.add(node.module)

    assert top_level_imports == {
        "__future__",
        "collections.abc",
        "dataclasses",
        "enum",
        "invariantforge.adapter",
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
    }
    assert code_identifiers.isdisjoint(forbidden_terms)

    # Subprocess runtime isolation: running the CAS example loads zero e-commerce or HTTP modules.
    probe = f"""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("cas_probe", {str(CAS_EXAMPLE_PATH)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

res = mod.run_demo(seed=42, trials=6, replay_attempts=4, io_yield_seconds=0.002)
loaded = sorted(m for m in sys.modules if m.startswith("invariantforge"))
print(json.dumps({{
    "double_cas": res.double_cas_check.status.value,
    "buggy_passed": res.buggy_concurrent_result.passed,
    "fixed_passed": res.fixed_concurrent_result.passed,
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
    assert payload["double_cas"] == "NON_LINEARIZABLE"
    assert payload["buggy_passed"] is False
    assert payload["fixed_passed"] is True
    assert set(payload["loaded"]) == {
        "invariantforge",
        "invariantforge.adapter",
        "invariantforge.concurrency",
        "invariantforge.engine",
        "invariantforge.linearizability",
        "invariantforge.metrics",
        "invariantforge.runner",
    }


def test_linearizability_event_and_checker_input_validation() -> None:
    cas = _load_cas_example()
    ok = OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1})

    with pytest.raises(ValueError, match="response_tick"):
        LinearizabilityEvent(1, 0, cas.Put("k", 1), ok, invoke_tick=5, response_tick=4)

    with pytest.raises(ValueError, match="completed events must record response_tick"):
        LinearizabilityEvent(1, 0, cas.Put("k", 1), ok, invoke_tick=1, response_tick=None)

    with pytest.raises(ValueError, match="event_id"):
        LinearizabilityEvent(True, 0, cas.Put("k", 1), ok, invoke_tick=1, response_tick=2)  # type: ignore[arg-type]

    dup_events = (
        LinearizabilityEvent(1, 0, cas.Put("k", 1), ok, invoke_tick=1, response_tick=2),
        LinearizabilityEvent(1, 1, cas.Put("k", 2), ok, invoke_tick=3, response_tick=4),
    )
    with pytest.raises(ValueError, match="Duplicate event_id"):
        check_linearizability(
            dup_events,
            initial_state=cas.RegisterState(),
            spec_adapter=cas.SequentialRegisterSpec(),
        )

    for bad_budget in (0, -1, True, False):
        with pytest.raises(ValueError, match="max_search_states"):
            check_linearizability(
                (),
                initial_state=cas.RegisterState(),
                spec_adapter=cas.SequentialRegisterSpec(),
                max_search_states=bad_budget,  # type: ignore[arg-type]
            )

    # Empty history is trivially linearizable.
    empty = check_linearizability(
        (),
        initial_state=cas.RegisterState(),
        spec_adapter=cas.SequentialRegisterSpec(),
    )
    assert empty.status == LinearizabilityStatus.LINEARIZABLE
    assert empty.linearization_order == ()


# ---------------------------------------------------------------------------
# 2. Core linearizability semantics (precedence, stale reads, CAS, matcher)
# ---------------------------------------------------------------------------


def test_valid_overlapping_non_commutative_history_and_deterministic_witness() -> None:
    cas = _load_cas_example()
    spec = cas.SequentialRegisterSpec()
    initial = cas.RegisterState()

    # Worker 0: Put(k, 1) [1, 4]
    # Worker 1: Put(k, 2) [2, 5]
    # Worker 2: Get(k) -> 1 [6, 7]  (must linearize Put(k, 2) BEFORE Put(k, 1)!)
    events = (
        LinearizabilityEvent(
            1, 0, cas.Put("k", 1),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1}),
            invoke_tick=1, response_tick=4,
        ),
        LinearizabilityEvent(
            2, 1, cas.Put("k", 2),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 2}),
            invoke_tick=2, response_tick=5,
        ),
        LinearizabilityEvent(
            3, 2, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1}),
            invoke_tick=6, response_tick=7,
        ),
    )

    res1 = check_linearizability(
        events,
        initial_state=initial,
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    # Initial state must never be mutated in place.
    assert initial.values == {}
    _assert_witness_valid(
        events, res1, initial_state=initial, spec_adapter=spec, result_matcher=cas.cas_result_matcher
    )
    assert res1.linearization_order == (2, 1, 3)

    # Shuffled input order produces the exact same deterministic witness.
    res2 = check_linearizability(
        (events[2], events[0], events[1]),
        initial_state=initial,
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    assert res2.linearization_order == res1.linearization_order


def test_real_time_precedence_and_stale_read_detection() -> None:
    cas = _load_cas_example()
    spec = cas.SequentialRegisterSpec()

    # Put(k, 1) [1, 2] strictly precedes Put(k, 2) [3, 4] strictly precedes Get(k) -> 1 [5, 6]
    # Reading 1 after Put(k, 2) completed is a classic stale-read linearizability violation.
    stale_events = (
        LinearizabilityEvent(
            1, 0, cas.Put("k", 1),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1}),
            invoke_tick=1, response_tick=2,
        ),
        LinearizabilityEvent(
            2, 1, cas.Put("k", 2),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 2}),
            invoke_tick=3, response_tick=4,
        ),
        LinearizabilityEvent(
            3, 2, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1}),
            invoke_tick=5, response_tick=6,
        ),
    )

    stale_res = check_linearizability(
        stale_events,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    assert stale_res.status == LinearizabilityStatus.NON_LINEARIZABLE
    assert stale_res.linearizable is False
    assert stale_res.linearization_order is None

    # Default matcher ignores details["value"], so without custom matcher Get->1 vs Get->2 looks identical!
    default_res = check_linearizability(
        stale_events,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
    )
    assert default_res.status == LinearizabilityStatus.LINEARIZABLE


def test_double_success_cas_is_non_linearizable_while_single_winner_is_linearizable() -> None:
    cas = _load_cas_example()
    spec = cas.SequentialRegisterSpec()

    put_ev = LinearizabilityEvent(
        1, 0, cas.Put("k", 0),
        OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 0}),
        invoke_tick=1, response_tick=2,
    )
    cas_a_ok = LinearizabilityEvent(
        2, 0, cas.CompareAndSwap("k", 0, 10),
        OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"swapped": True, "value": 10}),
        invoke_tick=3, response_tick=6,
    )
    cas_b_ok = LinearizabilityEvent(
        3, 1, cas.CompareAndSwap("k", 0, 20),
        OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"swapped": True, "value": 20}),
        invoke_tick=4, response_tick=5,
    )
    cas_b_fail = LinearizabilityEvent(
        3, 1, cas.CompareAndSwap("k", 0, 20),
        OperationResult(False, cas.RegisterOutcome.CAS_MISMATCH, "mismatch", {"swapped": False, "actual": 10}),
        invoke_tick=4, response_tick=5,
    )

    # Double-winner CAS -> NON_LINEARIZABLE
    bad = check_linearizability(
        (put_ev, cas_a_ok, cas_b_ok),
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    assert bad.status == LinearizabilityStatus.NON_LINEARIZABLE

    # Single-winner CAS -> LINEARIZABLE with verified witness (1, 2, 3)
    good_events = (put_ev, cas_a_ok, cas_b_fail)
    good = check_linearizability(
        good_events,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    _assert_witness_valid(
        good_events,
        good,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    assert good.linearization_order == (1, 2, 3)


# ---------------------------------------------------------------------------
# 3. Incomplete & timed-out operations (Herlihy & Wing semantics)
# ---------------------------------------------------------------------------


def test_incomplete_and_indeterminate_operations_semantics() -> None:
    cas = _load_cas_example()
    spec = cas.SequentialRegisterSpec()

    # Case 1: Pending Put(k, 1) [invoke=1, response=None] DID take effect before Get(k)->1 [2, 3].
    took_effect_events = (
        LinearizabilityEvent(1, 0, cas.Put("k", 1), None, invoke_tick=1, response_tick=None),
        LinearizabilityEvent(
            2, 1, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1}),
            invoke_tick=2, response_tick=3,
        ),
    )
    res_took = check_linearizability(
        took_effect_events,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    _assert_witness_valid(
        took_effect_events,
        res_took,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    assert res_took.linearization_order == (1, 2)

    # Case 2: Pending Put(k, 1) [invoke=1, response=None] did NOT take effect (Get(k)->None [2, 3]).
    no_effect_events = (
        LinearizabilityEvent(1, 0, cas.Put("k", 1), None, invoke_tick=1, response_tick=None),
        LinearizabilityEvent(
            2, 1, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": None}),
            invoke_tick=2, response_tick=3,
        ),
    )
    res_none = check_linearizability(
        no_effect_events,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    _assert_witness_valid(
        no_effect_events,
        res_none,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    assert res_none.linearization_order == (2,)

    # Case 3: Pending Put(k, 1) invoked AFTER Get(k)->1 completed CANNOT retroactively explain it.
    future_pending = (
        LinearizabilityEvent(
            1, 0, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1}),
            invoke_tick=1, response_tick=2,
        ),
        LinearizabilityEvent(2, 1, cas.Put("k", 1), None, invoke_tick=3, response_tick=None),
    )
    res_future = check_linearizability(
        future_pending,
        initial_state=cas.RegisterState(),
        spec_adapter=spec,
        result_matcher=cas.cas_result_matcher,
    )
    assert res_future.status == LinearizabilityStatus.NON_LINEARIZABLE

    # Case 4: Pending Put(k, 1) cannot explain Get->1 strictly followed by Get->None.
    contradictory = (
        LinearizabilityEvent(1, 0, cas.Put("k", 1), None, invoke_tick=1, response_tick=None),
        LinearizabilityEvent(
            2, 1, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1}),
            invoke_tick=2, response_tick=3,
        ),
        LinearizabilityEvent(
            3, 2, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": None}),
            invoke_tick=4, response_tick=5,
        ),
    )
    assert (
        check_linearizability(
            contradictory,
            initial_state=cas.RegisterState(),
            spec_adapter=spec,
            result_matcher=cas.cas_result_matcher,
        ).status
        == LinearizabilityStatus.NON_LINEARIZABLE
    )

    # Case 5: Indeterminate crashed Put(k, 1) [1, 2] (response_tick=2, result=None)
    # CANNOT take effect *after* Get->None [3, 4] to make Get->1 [5, 6] succeed!
    crashed_early = (
        LinearizabilityEvent(1, 0, cas.Put("k", 1), None, invoke_tick=1, response_tick=2),
        LinearizabilityEvent(
            2, 1, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": None}),
            invoke_tick=3, response_tick=4,
        ),
        LinearizabilityEvent(
            3, 2, cas.Get("k"),
            OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1}),
            invoke_tick=5, response_tick=6,
        ),
    )
    assert (
        check_linearizability(
            crashed_early,
            initial_state=cas.RegisterState(),
            spec_adapter=spec,
            result_matcher=cas.cas_result_matcher,
        ).status
        == LinearizabilityStatus.NON_LINEARIZABLE
    )


# ---------------------------------------------------------------------------
# 4. Memoization & search-budget INCONCLUSIVE semantics
# ---------------------------------------------------------------------------


@dataclass
class _IncState:
    total: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"total": self.total}


@dataclass(frozen=True)
class _IncOp:
    delta: int

    def to_dict(self) -> dict[str, Any]:
        return {"delta": self.delta}


class _IncSpec:
    def snapshot(self, state: _IncState) -> _IncState:
        return _IncState(total=state.total)

    def fingerprint(self, state: _IncState) -> StateFingerprint:
        return (state.total,)

    def may_reject(self, state: _IncState, operation: _IncOp) -> bool:
        return False

    def execute(self, state: _IncState, operation: _IncOp) -> OperationResult:
        state.total += operation.delta
        return OperationResult(True, GenericOutcome.SUCCEEDED, "ok", {"total": state.total})


def test_memoization_prunes_factorial_blowup_and_budget_exhaustion_is_inconclusive() -> None:
    # 6 concurrent +1 increments followed by an impossible +0 read claiming total=999.
    # Without memoization, 6! = 720 permutations are explored; with (remaining_mask, fingerprint)
    # memoization, at most 2^6 = 64 distinct subset states are visited!
    events = [
        LinearizabilityEvent(
            i + 1, i, _IncOp(1),
            OperationResult(True, GenericOutcome.SUCCEEDED, "ok"),
            invoke_tick=1, response_tick=10,
        )
        for i in range(6)
    ]
    events.append(
        LinearizabilityEvent(
            7, 0, _IncOp(0),
            OperationResult(True, GenericOutcome.SUCCEEDED, "ok", {"total": 999}),
            invoke_tick=11, response_tick=12,
        )
    )

    def _match_read(obs: OperationResult, exp: OperationResult) -> bool:
        if "total" in obs.details:
            return obs.details["total"] == exp.details.get("total")
        return default_result_matcher(obs, exp)

    # Full search proves NON_LINEARIZABLE in <= 64 states (far below 6! = 720).
    full_res = check_linearizability(
        events,
        initial_state=_IncState(),
        spec_adapter=_IncSpec(),
        result_matcher=_match_read,
        max_search_states=500,
    )
    assert full_res.status == LinearizabilityStatus.NON_LINEARIZABLE
    assert full_res.explored_states <= 64

    # Tight budget returns INCONCLUSIVE — never falsely claims NON_LINEARIZABLE!
    budget_res = check_linearizability(
        events,
        initial_state=_IncState(),
        spec_adapter=_IncSpec(),
        result_matcher=_match_read,
        max_search_states=5,
    )
    assert budget_res.status == LinearizabilityStatus.INCONCLUSIVE
    assert budget_res.linearizable is False
    assert budget_res.linearization_order is None
    assert budget_res.explored_states == 5

    # make_linearizability_invariant respects fail_on_inconclusive=False vs True.
    dummy_history = (
        ConcurrentStepEntry(
            step=1,
            is_concurrent=True,
            operations=tuple(e.operation for e in events[:6]),
            worker_outcomes=tuple(
                WorkerOutcome(i, e.operation, e.result, invoke_seq=1, response_seq=10)
                for i, e in enumerate(events[:6])
            ),
        ),
        ConcurrentStepEntry(
            step=2,
            is_concurrent=False,
            operations=(events[6].operation,),
            worker_outcomes=(
                WorkerOutcome(0, events[6].operation, events[6].result, invoke_seq=11, response_seq=12),
            ),
        ),
    )

    inv_lenient = make_linearizability_invariant(
        create_spec_state=_IncState,
        create_spec_adapter=_IncSpec,
        result_matcher=_match_read,
        max_search_states=5,
        fail_on_inconclusive=False,
    )
    assert inv_lenient(_IncState(), dummy_history) is None

    inv_strict = make_linearizability_invariant(
        create_spec_state=_IncState,
        create_spec_adapter=_IncSpec,
        result_matcher=_match_read,
        max_search_states=5,
        fail_on_inconclusive=True,
    )
    strict_violation = inv_strict(_IncState(), dummy_history)
    assert strict_violation is not None
    assert strict_violation.invariant_name == "linearizability_inconclusive"


# ---------------------------------------------------------------------------
# 5. Phase 9 WorkerOutcome compatibility & real-time event extraction
# ---------------------------------------------------------------------------


def test_worker_outcome_backward_compatibility_and_event_extraction() -> None:
    cas = _load_cas_example()
    ok_put = OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1})
    ok_get = OperationResult(True, cas.RegisterOutcome.SUCCEEDED, "ok", {"value": 1})

    # Legacy positional & keyword WorkerOutcome construction without invoke_seq/response_seq still works.
    legacy_wo = WorkerOutcome(0, cas.Put("k", 1), ok_put)
    assert legacy_wo.invoke_seq is None
    assert legacy_wo.response_seq is None
    assert legacy_wo.timed_out is False
    assert "invoke_seq" in legacy_wo.to_dict()
    assert "response_seq" in legacy_wo.to_dict()

    # Step-level fallback when invoke_seq/response_seq are absent; BrokenBarrierError skipped.
    legacy_history = (
        ConcurrentStepEntry(
            step=1,
            is_concurrent=False,
            operations=(cas.Put("k", 1),),
            worker_outcomes=(legacy_wo,),
        ),
        ConcurrentStepEntry(
            step=2,
            is_concurrent=True,
            operations=(cas.Get("k"), cas.Get("k")),
            worker_outcomes=(
                WorkerOutcome(0, cas.Get("k"), ok_get),
                WorkerOutcome(1, cas.Get("k"), None, error="BrokenBarrierError: timeout"),
            ),
        ),
    )
    fallback_events = events_from_concurrent_history(legacy_history)
    assert len(fallback_events) == 2
    assert fallback_events[0].invoke_tick == 2
    assert fallback_events[0].response_tick == 3
    assert fallback_events[1].invoke_tick == 4
    assert fallback_events[1].response_tick == 5

    # Fine-grained single monotonic clock recorded by ConcurrentEngine.
    engine = ConcurrentEngine(
        cas.RegisterState(),
        cas.ConcurrentRegisterAdapter(use_lock=True, io_yield_seconds=0.001),
        scenario_name="clock_check",
    )
    report = engine.run_plan(
        (
            cas.Put("k", 0),
            ConcurrentBatch(
                (cas.CompareAndSwap("k", 0, 1), cas.CompareAndSwap("k", 0, 2)),
            ),
            cas.Get("k"),
        )
    )
    assert report.passed is True
    fine_events = events_from_concurrent_history(report.step_history)
    assert len(fine_events) == 4
    # Step 1 strictly precedes step 2 workers; step 2 workers strictly precede step 3.
    assert fine_events[0].response_tick is not None
    assert fine_events[0].response_tick < fine_events[1].invoke_tick
    assert fine_events[0].response_tick < fine_events[2].invoke_tick
    assert fine_events[1].response_tick is not None
    assert fine_events[2].response_tick is not None
    assert fine_events[1].response_tick < fine_events[3].invoke_tick
    assert fine_events[2].response_tick < fine_events[3].invoke_tick

    lin = check_linearizability(
        fine_events,
        initial_state=cas.RegisterState(),
        spec_adapter=cas.SequentialRegisterSpec(),
        result_matcher=cas.cas_result_matcher,
    )
    _assert_witness_valid(
        fine_events,
        lin,
        initial_state=cas.RegisterState(),
        spec_adapter=cas.SequentialRegisterSpec(),
        result_matcher=cas.cas_result_matcher,
    )


def test_events_from_timed_out_concurrent_engine_worker_are_incomplete() -> None:
    cas = _load_cas_example()
    release_event = threading.Event()

    class _SlowPutAdapter(cas.ConcurrentRegisterAdapter):
        def execute(self, state: Any, operation: Any) -> OperationResult:
            if isinstance(operation, cas.Put) and operation.value == 99:
                release_event.wait(timeout=5.0)
            return super().execute(state, operation)

    threads_before = {t.name for t in threading.enumerate()}
    engine = ConcurrentEngine(
        cas.RegisterState(),
        _SlowPutAdapter(use_lock=True, io_yield_seconds=0.0),
        worker_timeout_seconds=0.1,
    )
    try:
        report = engine.run_plan(
            (ConcurrentBatch((cas.Put("k", 99), cas.Get("k"))),)
        )
        assert report.passed is False
        extracted = events_from_concurrent_history(report.step_history)
        assert len(extracted) == 2
        timed_out_ev = extracted[0]
        fast_ev = extracted[1]
        assert timed_out_ev.response_tick is None
        assert timed_out_ev.result is None
        assert timed_out_ev.is_completed is False
        assert fast_ev.is_completed is True

        # History is still linearizable (pending Put(99) didn't take effect before Get->None).
        lin = check_linearizability(
            extracted,
            initial_state=cas.RegisterState(),
            spec_adapter=cas.SequentialRegisterSpec(),
            result_matcher=cas.cas_result_matcher,
        )
        _assert_witness_valid(
            extracted,
            lin,
            initial_state=cas.RegisterState(),
            spec_adapter=cas.SequentialRegisterSpec(),
            result_matcher=cas.cas_result_matcher,
        )
    finally:
        release_event.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            lingering = [
                t
                for t in threading.enumerate()
                if t.name not in threads_before
                and t.name.startswith("invariantforge-worker-")
            ]
            if not lingering:
                break
            for t in lingering:
                t.join(timeout=0.05)


# ---------------------------------------------------------------------------
# 6. End-to-end KV/CAS example & CLI tests
# ---------------------------------------------------------------------------


def test_linearizability_cas_example_and_cli() -> None:
    cas = _load_cas_example()
    results = cas.run_demo(seed=42, trials=10, replay_attempts=5, io_yield_seconds=0.002)

    assert results.double_cas_check.status == LinearizabilityStatus.NON_LINEARIZABLE
    assert results.buggy_concurrent_result.passed is False
    assert results.buggy_concurrent_result.failure_report is not None
    assert (
        results.buggy_concurrent_result.failure_report.violated_invariant.invariant_name
        == "linearizability"
    )
    assert results.fixed_concurrent_result.passed is True
    assert results.sample_valid_witness.status == LinearizabilityStatus.LINEARIZABLE
    assert results.sample_valid_witness.linearization_order is not None
    assert results.buggy_replay_result.passed is False
    assert results.fixed_replay_result.passed is True
    assert json.loads(json.dumps(results.sample_valid_witness.to_dict()))["linearizable"] is True

    proc = subprocess.run(
        [sys.executable, "examples/linearizability_cas_domain.py", "--seed", "42"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"CAS example failed:\n{proc.stderr}"
    assert "1. Direct Double-CAS History Check" in proc.stdout
    assert "Status: NON_LINEARIZABLE" in proc.stdout
    assert "2. Concurrent Unlocked CAS Discovery" in proc.stdout
    assert "Violated Invariant: linearizability" in proc.stdout
    assert "3. Concurrent Locked CAS & Linearization Witness" in proc.stdout
    assert "Locked trials passed=True" in proc.stdout
    assert "4. Repeated Concurrent Plan Replay" in proc.stdout
    assert "Replay on unlocked register -> passed=False" in proc.stdout
    assert "Replay on locked register   -> passed=True" in proc.stdout
