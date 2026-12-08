"""Tests for generic concurrency and race-condition testing (``invariantforge.concurrency``)."""

from __future__ import annotations

import ast
import http.server
import importlib.util
import json
import random
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlparse

import pytest

import invariantforge.concurrency as concurrency_module
from invariantforge.adapter import (
    GenericOutcome,
    InvariantViolation,
    OperationResult,
    StateFingerprint,
)
from invariantforge.concurrency import (
    ConcurrentBatch,
    ConcurrentEngine,
    ConcurrentStepEntry,
    replay_concurrent_plan,
    run_concurrent_trials,
)
from invariantforge.http_adapter import (
    BaseHttpApiAdapter,
    HttpOutcome,
    HttpRequest,
    HttpRequestError,
    HttpResponse,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONCURRENCY_MODULE_PATH = REPO_ROOT / "src" / "invariantforge" / "concurrency.py"
CONCURRENCY_EXAMPLE_PATH = REPO_ROOT / "examples" / "concurrency_race_domain.py"


def _load_concurrency_example() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "concurrency_race_domain_example",
        CONCURRENCY_EXAMPLE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Domain-agnosticism & import-boundary tests
# ---------------------------------------------------------------------------


def test_concurrency_module_is_domain_agnostic_stdlib_only_and_isolated() -> None:
    source = CONCURRENCY_MODULE_PATH.read_text(encoding="utf-8")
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
        "json",
        "math",
        "random",
        "threading",
        "time",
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
        "claimseats",
    }
    assert code_identifiers.isdisjoint(forbidden_terms)

    # Subprocess runtime check: running the concurrency example loads zero e-commerce or HTTP modules.
    probe = f"""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("conc_probe", {str(CONCURRENCY_EXAMPLE_PATH)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

res = mod.run_demo(seed=42, trials=6, replay_attempts=4, io_yield_seconds=0.002)
loaded = sorted(m for m in sys.modules if m.startswith("invariantforge"))
print(json.dumps({{
    "seq_passed": res.sequential_buggy_report.passed,
    "buggy_passed": res.concurrent_buggy_result.passed,
    "buggy_replay_passed": res.buggy_replay_result.passed,
    "fixed_replay_passed": res.fixed_replay_result.passed,
    "fixed_passed": res.concurrent_fixed_result.passed,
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
    assert payload["seq_passed"] is True
    assert payload["buggy_passed"] is False
    assert payload["buggy_replay_passed"] is False
    assert payload["fixed_replay_passed"] is True
    assert payload["fixed_passed"] is True
    assert set(payload["loaded"]) == {
        "invariantforge",
        "invariantforge.adapter",
        "invariantforge.concurrency",
        "invariantforge.engine",
        "invariantforge.metrics",
        "invariantforge.runner",
    }


# ---------------------------------------------------------------------------
# 2. Input validation, error capture, thread hygiene & lost-update detection
# ---------------------------------------------------------------------------


@dataclass
class _CounterState:
    value: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value}


@dataclass(frozen=True)
class _CounterOp:
    action: str
    amount: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "amount": self.amount}


class _CounterAdapter:
    def __init__(self, *, use_lock: bool = True, yield_seconds: float = 0.002) -> None:
        self.use_lock = use_lock
        self.yield_seconds = yield_seconds
        self._lock = threading.Lock()

    def snapshot(self, state: _CounterState) -> _CounterState:
        return _CounterState(value=state.value)

    def fingerprint(self, state: _CounterState) -> StateFingerprint:
        return (state.value,)

    def may_reject(self, state: _CounterState, operation: _CounterOp) -> bool:
        return True

    def execute(self, state: _CounterState, operation: _CounterOp) -> OperationResult:
        if self.use_lock:
            with self._lock:
                return self._run(state, operation)
        return self._run(state, operation)

    def _run(self, state: _CounterState, operation: _CounterOp) -> OperationResult:
        if operation.action == "crash":
            raise RuntimeError("boom in worker")
        if operation.action == "buggy_reject":
            state.value += 99
            return OperationResult(
                executed=False,
                outcome=GenericOutcome.REJECTED,
                message="Rejected but mutated state.",
            )
        if operation.action == "decrement":
            current = state.value
            if current < operation.amount:
                return OperationResult(
                    executed=False,
                    outcome=GenericOutcome.PRECONDITION_FAILED,
                    message="Insufficient value.",
                )
            if self.yield_seconds > 0:
                time.sleep(self.yield_seconds)
            state.value = current - operation.amount
            return OperationResult(
                executed=True,
                outcome=GenericOutcome.SUCCEEDED,
                message=f"Decremented by {operation.amount}.",
            )
        raise ValueError(f"Unknown action {operation.action!r}")


def test_concurrent_batch_and_engine_input_validation() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        ConcurrentBatch((_CounterOp("decrement"),))

    adapter = _CounterAdapter()
    for bad_timeout in (0, -1.0, True, False, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="barrier_timeout_seconds"):
            ConcurrentEngine(
                _CounterState(),
                adapter,
                barrier_timeout_seconds=bad_timeout,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="worker_timeout_seconds"):
            ConcurrentEngine(
                _CounterState(),
                adapter,
                worker_timeout_seconds=bad_timeout,  # type: ignore[arg-type]
            )

    # worker_timeout_seconds=None explicitly disables the worker join timeout.
    no_timeout_engine = ConcurrentEngine(
        _CounterState(),
        adapter,
        worker_timeout_seconds=None,
    )
    assert no_timeout_engine.worker_timeout_seconds is None

    for bad_trials in (0, -5, True, False):
        with pytest.raises(ValueError, match="trials"):
            run_concurrent_trials(
                (),
                create_state=_CounterState,
                create_adapter=_CounterAdapter,
                trials=bad_trials,  # type: ignore[arg-type]
            )


def test_concurrent_engine_catches_illegal_rejection_worker_crash_and_sync_error() -> None:
    threads_before = {t.name for t in threading.enumerate()}

    # 1. Sequential rejected mutation triggers rejected_operation_no_state_mutation
    rej_engine = ConcurrentEngine(
        _CounterState(value=10),
        _CounterAdapter(),
        scenario_name="seq_rejected_mutation",
    )
    rej_report = rej_engine.run_plan((_CounterOp("buggy_reject"),))
    assert rej_report.passed is False
    assert rej_report.failure is not None
    assert (
        rej_report.failure.violated_invariant.invariant_name
        == "rejected_operation_no_state_mutation"
    )
    with pytest.raises(RuntimeError, match="already halted"):
        rej_engine.execute(_CounterOp("decrement"))

    # 2. Unhandled worker exception inside ConcurrentBatch is captured cleanly
    crash_engine = ConcurrentEngine(
        _CounterState(value=10),
        _CounterAdapter(),
        scenario_name="worker_crash_test",
    )
    crash_report = crash_engine.run_plan(
        (ConcurrentBatch((_CounterOp("decrement", 1), _CounterOp("crash")), label="crash_batch"),)
    )
    assert crash_report.passed is False
    assert crash_report.failure is not None
    assert (
        crash_report.failure.violated_invariant.invariant_name
        == "worker_unhandled_exception"
    )
    serialized = json.dumps(crash_report.failure.to_dict())
    assert "boom in worker" in serialized
    assert "CONCURRENT(2 workers) [crash_batch]" in crash_report.failure.format_report()

    # 3. Post-batch sync_state failure is reported as sync_state_error
    def _failing_sync(_state: _CounterState) -> None:
        raise RuntimeError("sync failed")

    sync_engine = ConcurrentEngine(
        _CounterState(value=10),
        _CounterAdapter(yield_seconds=0.0),
        sync_state=_failing_sync,
        scenario_name="sync_error_test",
    )
    sync_report = sync_engine.run_plan(
        (ConcurrentBatch((_CounterOp("decrement", 1), _CounterOp("decrement", 1))),)
    )
    assert sync_report.passed is False
    assert sync_report.failure is not None
    assert sync_report.failure.violated_invariant.invariant_name == "sync_state_error"

    # Zero leaked worker threads
    threads_after = {t.name for t in threading.enumerate()}
    leaked = [
        name
        for name in (threads_after - threads_before)
        if name.startswith("invariantforge-worker-")
    ]
    assert leaked == []


def test_worker_timeout_uses_shared_deadline_and_barrier_timeout_is_distinct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release_event = threading.Event()
    blocked_entered = threading.Event()

    class _BlockingAdapter(_CounterAdapter):
        def _run(self, state: _CounterState, operation: _CounterOp) -> OperationResult:
            if operation.action == "block":
                blocked_entered.set()
                release_event.wait(timeout=5.0)
                return OperationResult(
                    executed=True,
                    outcome=GenericOutcome.SUCCEEDED,
                    message="Released.",
                )
            return super()._run(state, operation)

    threads_before = {t.name for t in threading.enumerate()}
    engine = ConcurrentEngine(
        _CounterState(value=10),
        _BlockingAdapter(use_lock=False, yield_seconds=0.0),
        scenario_name="blocked_worker_timeout_test",
        barrier_timeout_seconds=5.0,
        worker_timeout_seconds=0.12,
    )

    try:
        start = time.monotonic()
        # Two blocked workers + one fast worker must share ONE ~0.12s deadline.
        report = engine.run_plan(
            (
                ConcurrentBatch(
                    (
                        _CounterOp("decrement", 1),
                        _CounterOp("block"),
                        _CounterOp("block"),
                    ),
                    label="blocked_batch",
                ),
            )
        )
        elapsed = time.monotonic() - start
        assert blocked_entered.is_set()
        assert 0.08 <= elapsed < 0.45
        assert report.passed is False
        assert report.failure is not None
        assert (
            report.failure.violated_invariant.invariant_name
            == "worker_timeout_or_deadlock"
        )
        assert report.failure.violated_invariant.details["thread_still_alive"] is True
        assert "not terminated" in report.failure.violated_invariant.message

        step_outcomes = report.step_history[0].worker_outcomes
        assert step_outcomes[0].timed_out is False
        assert step_outcomes[0].result is not None
        assert step_outcomes[0].result.executed is True
        assert step_outcomes[1].timed_out is True
        assert step_outcomes[1].result is None
        assert step_outcomes[2].timed_out is True
        assert step_outcomes[2].result is None
        assert json.loads(json.dumps(report.failure.to_dict()))["violated_invariant"][
            "invariant_name"
        ] == "worker_timeout_or_deadlock"
    finally:
        # Release blocked daemon workers so no threads linger after the test.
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

    assert [
        t.name
        for t in threading.enumerate()
        if t.name not in threads_before
        and t.name.startswith("invariantforge-worker-")
    ] == []

    # Distinct barrier_timeout violation when start barrier breaks/times out.
    class _BrokenBarrier:
        def __init__(self, parties: int, timeout: float | None = None) -> None:
            self.parties = parties
            self.timeout = timeout

        def wait(self) -> int:
            raise threading.BrokenBarrierError("simulated barrier timeout")

        def abort(self) -> None:
            return

    monkeypatch.setattr(concurrency_module.threading, "Barrier", _BrokenBarrier)
    barrier_engine = ConcurrentEngine(
        _CounterState(value=10),
        _CounterAdapter(yield_seconds=0.0),
        scenario_name="barrier_timeout_test",
        barrier_timeout_seconds=0.05,
        worker_timeout_seconds=5.0,
    )
    barrier_report = barrier_engine.run_plan(
        (ConcurrentBatch((_CounterOp("decrement", 1), _CounterOp("decrement", 1))),)
    )
    assert barrier_report.passed is False
    assert barrier_report.failure is not None
    assert (
        barrier_report.failure.violated_invariant.invariant_name == "barrier_timeout"
    )


def test_history_invariant_catches_lost_update_even_when_state_stays_in_bounds() -> None:
    initial_value = 10

    def check_non_negative(state: _CounterState) -> InvariantViolation | None:
        if state.value < 0:
            return InvariantViolation("non_negative", f"value={state.value} < 0")
        return None

    def check_conservation(
        state: _CounterState,
        history: Sequence[ConcurrentStepEntry[_CounterOp]],
    ) -> InvariantViolation | None:
        total_succeeded = sum(
            wo.operation.amount
            for entry in history
            for wo in entry.worker_outcomes
            if wo.result is not None
            and wo.result.executed
            and wo.operation.action == "decrement"
        )
        expected = initial_value - total_succeeded
        if state.value != expected:
            return InvariantViolation(
                "decrement_conservation",
                f"Lost update: expected value={expected}, actual={state.value}.",
                details={"expected": expected, "actual": state.value},
            )
        return None

    plan = (
        ConcurrentBatch(
            (_CounterOp("decrement", 1), _CounterOp("decrement", 1), _CounterOp("decrement", 1)),
            label="lost_update_burst",
        ),
    )

    # Unlocked counter stays >= 0 (passes check_non_negative) but fails check_conservation!
    buggy_res = run_concurrent_trials(
        plan,
        create_state=lambda: _CounterState(value=initial_value),
        create_adapter=lambda: _CounterAdapter(use_lock=False, yield_seconds=0.002),
        invariants=(check_non_negative,),
        history_invariants=(check_conservation,),
        trials=10,
        scenario_name="lost_update_buggy",
    )
    assert buggy_res.passed is False
    assert buggy_res.failure_report is not None
    assert (
        buggy_res.failure_report.violated_invariant.invariant_name
        == "decrement_conservation"
    )
    assert buggy_res.failure_report.final_state.value >= 0

    # Locked counter passes all replay attempts cleanly.
    fixed_res = replay_concurrent_plan(
        plan,
        create_state=lambda: _CounterState(value=initial_value),
        create_adapter=lambda: _CounterAdapter(use_lock=True, yield_seconds=0.002),
        invariants=(check_non_negative,),
        history_invariants=(check_conservation,),
        attempts=8,
        scenario_name="lost_update_fixed",
    )
    assert fixed_res.passed is True
    assert fixed_res.trials_run == 8
    assert fixed_res.failed_trials == 0


# ---------------------------------------------------------------------------
# 3. Independent Event Seat-Pool example tests
# ---------------------------------------------------------------------------


def test_concurrency_race_example_stages_determinism_and_cli() -> None:
    example = _load_concurrency_example()

    # Seeded plan generator is completely deterministic for a given seed.
    plan_a = example.build_concurrent_plan(random.Random(42))
    plan_b = example.build_concurrent_plan(random.Random(42))
    assert plan_a == plan_b

    results = example.run_demo(
        seed=42,
        trials=10,
        replay_attempts=6,
        io_yield_seconds=0.002,
    )
    assert results.sequential_buggy_report.passed is True
    assert results.concurrent_buggy_result.passed is False
    assert results.concurrent_buggy_result.failure_report is not None
    assert results.buggy_replay_result.passed is False
    assert results.fixed_replay_result.passed is True
    assert results.fixed_replay_result.trials_run == 6
    assert results.concurrent_fixed_result.passed is True
    assert results.concurrent_fixed_result.trials_run == 10

    # Failure report serializes cleanly to JSON.
    report_dict = results.concurrent_buggy_result.to_dict()
    assert json.loads(json.dumps(report_dict))["passed"] is False

    # Documented CLI command runs cleanly from repo root.
    proc = subprocess.run(
        [sys.executable, "examples/concurrency_race_domain.py", "--seed", "42"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Concurrency example failed:\n{proc.stderr}"
    assert "1. Sequential Baseline (Buggy Unlocked Adapter)" in proc.stdout
    assert "Sequential run passed=True" in proc.stdout
    assert "2. Concurrent Race Discovery (Unlocked Adapter)" in proc.stdout
    assert "3. Repeated Concurrent Plan Replay" in proc.stdout
    assert "Replay on unlocked adapter -> passed=False" in proc.stdout
    assert "Replay on locked adapter   -> passed=True" in proc.stdout
    assert "4. Concurrent Exploration (Locked Fixed Adapter)" in proc.stdout
    assert "Locked adapter trials -> passed=True" in proc.stdout


# ---------------------------------------------------------------------------
# 4. ConcurrentEngine + BaseHttpApiAdapter over real loopback HTTP server
# ---------------------------------------------------------------------------


class _ConcurrentBalanceHttpServer:
    """Minimal loopback HTTP server with toggleable locking on POST /debit."""

    def __init__(self, *, initial_balance: int = 5, use_lock: bool = True) -> None:
        self._initial_balance = initial_balance
        self._use_lock = use_lock
        self._lock = threading.Lock()
        self._balance = initial_balance
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> None:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, sort_keys=True).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                return json.loads(raw.decode("utf-8"))

            def do_GET(self) -> None:
                if urlparse(self.path).path == "/balance":
                    self._send_json(200, {"balance": parent._balance})
                    return
                self._send_json(404, {"error": "not found"})

            def _handle_debit(self, amount: int) -> tuple[int, dict[str, Any]]:
                current = parent._balance
                if amount <= 0:
                    return 400, {"error": "amount must be positive"}
                if current < amount:
                    return 422, {"error": "insufficient funds"}
                time.sleep(0.01)
                parent._balance = current - amount
                return 200, {"balance": parent._balance}

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                if path == "/_reset":
                    with parent._lock:
                        parent._balance = parent._initial_balance
                    self._send_json(200, {"balance": parent._balance})
                    return
                if path == "/debit":
                    body = self._read_json()
                    amount = int(body.get("amount", 0))
                    if parent._use_lock:
                        with parent._lock:
                            status, payload = self._handle_debit(amount)
                    else:
                        status, payload = self._handle_debit(amount)
                    self._send_json(status, payload)
                    return
                self._send_json(404, {"error": "not found"})

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> _ConcurrentBalanceHttpServer:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


@dataclass
class _HttpBalanceState:
    balance: int = 5

    def to_dict(self) -> dict[str, Any]:
        return {"balance": self.balance}


@dataclass(frozen=True)
class _HttpDebit:
    amount: int

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "HttpDebit", "amount": self.amount}


class _HttpBalanceAdapter(BaseHttpApiAdapter[_HttpBalanceState, _HttpDebit]):
    def snapshot(self, state: _HttpBalanceState) -> _HttpBalanceState:
        return _HttpBalanceState(balance=state.balance)

    def fingerprint(self, state: _HttpBalanceState) -> StateFingerprint:
        return (state.balance,)

    def reset_remote(self) -> None:
        resp = self.client.request_json("POST", "/_reset")
        assert resp.status_code == 200

    def observe_state(self) -> int:
        resp = self.client.request_json("GET", "/balance")
        if resp.status_code != 200 or not isinstance(resp.payload.get("balance"), int):
            raise HttpRequestError(
                HttpOutcome.MALFORMED_RESPONSE,
                "Invalid /balance response",
                may_have_reached_server=True,
                status_code=resp.status_code,
            )
        return resp.payload["balance"]

    def apply_observed_state(self, state: _HttpBalanceState, observed: int) -> None:
        state.balance = observed

    def build_request(
        self,
        state: _HttpBalanceState,
        operation: _HttpDebit,
    ) -> HttpRequest:
        return HttpRequest("POST", "/debit", body={"amount": operation.amount})

    def handle_success(
        self,
        state: _HttpBalanceState,
        operation: _HttpDebit,
        response: HttpResponse,
        observed: Any,
    ) -> OperationResult:
        return OperationResult(
            executed=True,
            outcome=HttpOutcome.SUCCEEDED,
            message=f"Debited {operation.amount}.",
            details={"status_code": response.status_code},
        )


def test_concurrent_engine_integrates_with_base_http_api_adapter() -> None:
    initial_balance = 5

    def check_balance_conservation(
        state: _HttpBalanceState,
        history: Sequence[ConcurrentStepEntry[_HttpDebit]],
    ) -> InvariantViolation | None:
        total_debited = sum(
            wo.operation.amount
            for entry in history
            for wo in entry.worker_outcomes
            if wo.result is not None and wo.result.executed
        )
        expected = initial_balance - total_debited
        if state.balance < 0 or state.balance != expected:
            return InvariantViolation(
                "http_balance_conservation",
                f"HTTP balance diverged: actual={state.balance}, expected={expected}.",
                details={"actual": state.balance, "expected": expected},
            )
        return None

    plan = (
        ConcurrentBatch(
            (_HttpDebit(4), _HttpDebit(4)),
            label="simultaneous_http_debits",
        ),
    )

    def _sync(state: _HttpBalanceState, adapter: _HttpBalanceAdapter) -> None:
        adapter.apply_observed_state(state, adapter.observe_state())

    # 1. Unlocked HTTP server allows both concurrent debits of 4 against balance 5!
    with _ConcurrentBalanceHttpServer(initial_balance=initial_balance, use_lock=False) as buggy_srv:
        def _make_buggy() -> _HttpBalanceAdapter:
            adapter = _HttpBalanceAdapter(buggy_srv.base_url, timeout_seconds=1.0)
            adapter.reset_remote()
            return adapter

        buggy_res = run_concurrent_trials(
            plan,
            create_state=lambda: _HttpBalanceState(balance=initial_balance),
            create_adapter=_make_buggy,
            history_invariants=(check_balance_conservation,),
            trials=8,
            scenario_name="http_concurrent_unlocked",
            isolate_worker_state=True,
            sync_state=_sync,  # type: ignore[arg-type]
        )
        assert buggy_res.passed is False
        assert buggy_res.failure_report is not None
        assert (
            buggy_res.failure_report.violated_invariant.invariant_name
            == "http_balance_conservation"
        )

    # 2. Locked HTTP server permits at most one debit of 4 and rejects the second with HTTP 422!
    with _ConcurrentBalanceHttpServer(initial_balance=initial_balance, use_lock=True) as fixed_srv:
        def _make_fixed() -> _HttpBalanceAdapter:
            adapter = _HttpBalanceAdapter(fixed_srv.base_url, timeout_seconds=1.0)
            adapter.reset_remote()
            return adapter

        fixed_res = replay_concurrent_plan(
            plan,
            create_state=lambda: _HttpBalanceState(balance=initial_balance),
            create_adapter=_make_fixed,
            history_invariants=(check_balance_conservation,),
            attempts=6,
            scenario_name="http_concurrent_locked",
            isolate_worker_state=True,
            sync_state=_sync,  # type: ignore[arg-type]
        )
        assert fixed_res.passed is True
        assert fixed_res.trials_run == 6
