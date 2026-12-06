"""Focused tests for the Phase 6 HTTP API reference integration."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType

import invariantforge
import invariantforge.adapter as adapter_module
import invariantforge.engine as engine_module
import invariantforge.metrics as metrics_module
import invariantforge.runner as runner_module
from invariantforge.engine import InvariantEngine
from invariantforge.runner import run_stateful_test
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    idempotent_payment_scenario,
    run_scenario,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
HTTP_EXAMPLE_PATH = REPO_ROOT / "examples" / "http_api_domain.py"

_FORBIDDEN_ECOMMERCE_MODULES: frozenset[str] = frozenset(
    {
        "invariantforge.artifacts",
        "invariantforge.cli",
        "invariantforge.domains",
        "invariantforge.domains.ecommerce",
        "invariantforge.domains.ecommerce.adapter",
        "invariantforge.domains.ecommerce.state_machine",
        "invariantforge.guidance",
        "invariantforge.invariants",
        "invariantforge.models",
        "invariantforge.operations",
        "invariantforge.probes",
        "invariantforge.scenarios",
    }
)
_FORBIDDEN_HTTP_CORE_IMPORTS: frozenset[str] = frozenset(
    {
        "http",
        "http.client",
        "http.server",
        "socket",
        "urllib",
        "urllib.parse",
        "urllib.request",
    }
)


def _load_http_example_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "http_api_domain_example",
        HTTP_EXAMPLE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_local_http_server_starts_serves_and_shuts_down_cleanly() -> None:
    http_example = _load_http_example_module()
    threads_before = {t.name for t in threading.enumerate()}

    server = http_example.LocalQuotaHttpServer()
    assert server.is_running is False

    server.start()
    try:
        assert server.is_running is True
        assert server.port > 0
        base_url = server.base_url

        adapter = http_example.HttpApiAdapter(base_url=base_url)
        state = http_example.HttpApiState()
        result = adapter.execute(
            state,
            http_example.CreateResource(
                resource_id="RES-LIFE",
                quota_limit=5,
                idempotency_key="create-life-1",
            ),
        )
        assert result.executed is True
        assert result.outcome == http_example.HttpApiOutcome.SUCCEEDED
        assert server.request_count >= 2  # POST /resources + GET /resources
    finally:
        server.stop()

    assert server.is_running is False
    # Stopping twice is safe and idempotent.
    server.stop()

    # After shutdown, adapter reports TRANSPORT_ERROR without mutating state.
    stopped_adapter = http_example.HttpApiAdapter(base_url=base_url)
    frozen_state = http_example.HttpApiState()
    fp_before = stopped_adapter.fingerprint(frozen_state)
    transport_res = stopped_adapter.execute(
        frozen_state,
        http_example.GetResource(resource_id="RES-LIFE"),
    )
    assert transport_res.executed is False
    assert transport_res.outcome == http_example.HttpApiOutcome.TRANSPORT_ERROR
    assert stopped_adapter.fingerprint(frozen_state) == fp_before

    # Standalone HttpApiStateMachine (server_base_url=None) cleans up its own server.
    standalone_machine = http_example.build_http_state_machine(
        scenario_name="standalone_lifecycle",
        server_base_url=None,
    )
    standalone_res = run_stateful_test(
        standalone_machine,
        max_examples=3,
        stateful_step_count=4,
        seed=7,
    )
    assert standalone_res.passed is True

    threads_after = {t.name for t in threading.enumerate()}
    leaked_server_threads = [
        name
        for name in (threads_after - threads_before)
        if name.startswith("quota-http-")
    ]
    assert leaked_server_threads == []


def test_http_adapter_performs_real_http_calls_and_distinguishes_outcomes() -> None:
    http_example = _load_http_example_module()

    with http_example.LocalQuotaHttpServer(ignore_idempotency_key_bug=False) as server:
        adapter = http_example.HttpApiAdapter(base_url=server.base_url)
        engine = InvariantEngine(
            initial_state=http_example.HttpApiState(),
            adapter=adapter,
            invariants=http_example.HTTP_API_INVARIANTS,
            scenario_name="http_outcomes_check",
            track_transitions=True,
        )

        assert server.request_count == 0

        # 1. Invalid input -> HTTP 400 -> PRECONDITION_FAILED
        bad_create = engine.execute(
            http_example.CreateResource(
                resource_id="RES-1",
                quota_limit=0,
                idempotency_key="k-bad",
            )
        )
        assert bad_create.result.executed is False
        assert bad_create.result.outcome == http_example.HttpApiOutcome.PRECONDITION_FAILED
        assert bad_create.result.details["status_code"] == 400
        assert server.request_count >= 2

        # 2. Missing resource GET -> HTTP 404 -> API_REJECTED
        missing_get = engine.execute(http_example.GetResource(resource_id="RES-NONE"))
        assert missing_get.result.executed is False
        assert missing_get.result.outcome == http_example.HttpApiOutcome.API_REJECTED
        assert missing_get.result.details["status_code"] == 404

        # 3. Create resource -> HTTP 201 -> SUCCEEDED
        created = engine.execute(
            http_example.CreateResource(
                resource_id="RES-1",
                quota_limit=5,
                idempotency_key="k-create-1",
            )
        )
        assert created.result.executed is True
        assert created.result.outcome == http_example.HttpApiOutcome.SUCCEEDED
        assert created.result.details["status_code"] == 201

        # 4. Duplicate create with same Idempotency-Key -> HTTP 200 -> IDEMPOTENT_REPLAY
        create_replay = engine.execute(
            http_example.CreateResource(
                resource_id="RES-1",
                quota_limit=5,
                idempotency_key="k-create-1",
            )
        )
        assert create_replay.result.executed is True
        assert create_replay.result.outcome == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY

        # 5. Duplicate create with different Idempotency-Key -> HTTP 409 -> API_REJECTED
        conflict_create = engine.execute(
            http_example.CreateResource(
                resource_id="RES-1",
                quota_limit=5,
                idempotency_key="k-create-2",
            )
        )
        assert conflict_create.result.executed is False
        assert conflict_create.result.outcome == http_example.HttpApiOutcome.API_REJECTED
        assert conflict_create.result.details["status_code"] == 409

        # 6. Consume quota -> SUCCEEDED, then replay same key -> IDEMPOTENT_REPLAY
        consume = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-1",
                amount=3,
                idempotency_key="k-consume-1",
            )
        )
        assert consume.result.executed is True
        assert consume.result.outcome == http_example.HttpApiOutcome.SUCCEEDED
        assert engine.state.observed_resources["RES-1"].used == 3

        consume_replay = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-1",
                amount=3,
                idempotency_key="k-consume-1",
            )
        )
        assert consume_replay.result.executed is True
        assert consume_replay.result.outcome == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY
        assert engine.state.observed_resources["RES-1"].used == 3

        # 7. Over-quota consume -> HTTP 422 -> API_REJECTED
        over_quota = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-1",
                amount=4,
                idempotency_key="k-consume-over",
            )
        )
        assert over_quota.result.executed is False
        assert over_quota.result.outcome == http_example.HttpApiOutcome.API_REJECTED
        assert over_quota.result.details["status_code"] == 422

        # 8. GET resource -> SUCCEEDED & read-your-writes matches
        fetched = engine.execute(http_example.GetResource(resource_id="RES-1"))
        assert fetched.result.executed is True
        assert fetched.result.outcome == http_example.HttpApiOutcome.SUCCEEDED
        assert engine.state.last_get_snapshot == engine.state.observed_resources["RES-1"]

        # 9. Archive resource -> SUCCEEDED; second archive -> HTTP 409 -> API_REJECTED
        archived = engine.execute(http_example.ArchiveResource(resource_id="RES-1"))
        assert archived.result.executed is True
        assert engine.state.observed_resources["RES-1"].archived is True

        archived_again = engine.execute(http_example.ArchiveResource(resource_id="RES-1"))
        assert archived_again.result.executed is False
        assert archived_again.result.outcome == http_example.HttpApiOutcome.API_REJECTED
        assert archived_again.result.details["status_code"] == 409

        assert engine.has_failed is False
        # Every one of the 11 engine steps issued real HTTP calls (mutation/GET + observation GET).
        assert server.request_count == 22


def test_http_stateful_exploration_invariants_bug_shrinking_and_replay() -> None:
    http_example = _load_http_example_module()

    # 1. Passing exploration with generic metrics only (milestone_counts == {})
    with http_example.LocalQuotaHttpServer(ignore_idempotency_key_bug=False) as server:
        healthy_cls = http_example.build_http_state_machine(
            scenario_name="http_healthy_generic",
            server_base_url=server.base_url,
        )
        generic_res = run_stateful_test(
            healthy_cls,
            max_examples=15,
            stateful_step_count=10,
            seed=42,
        )
        assert generic_res.passed is True
        assert generic_res.failure_report is None
        assert generic_res.metrics is not None
        assert generic_res.metrics.runs > 0
        assert generic_res.metrics.unique_states >= 2
        assert generic_res.metrics.unique_transitions >= 1
        assert generic_res.metrics.milestone_counts == {}
        assert server.request_count > 0

        # With optional HTTP milestone extractor
        milestone_res = run_stateful_test(
            healthy_cls,
            max_examples=15,
            stateful_step_count=10,
            seed=42,
            milestone_extractor=http_example.HttpApiMilestoneExtractor(),
        )
        assert milestone_res.passed is True
        assert milestone_res.metrics is not None
        assert list(milestone_res.metrics.milestone_counts.keys()) == [
            "api_rejections",
            "idempotent_replays",
            "resources_archived",
        ]

    # 2. Buggy server: discovers non-idempotent retry bug, shrinks, and replays
    with http_example.LocalQuotaHttpServer(ignore_idempotency_key_bug=True) as buggy_server:
        buggy_cls = http_example.build_http_state_machine(
            scenario_name="http_buggy_idempotency",
            server_base_url=buggy_server.base_url,
        )
        buggy_res = run_stateful_test(
            buggy_cls,
            max_examples=30,
            stateful_step_count=12,
            seed=42,
        )
        assert buggy_server.request_count > 0

    assert buggy_res.passed is False
    report = buggy_res.failure_report
    assert report is not None
    assert report.violated_invariant.invariant_name == "observed_matches_expected_oracle"
    assert len(report.operation_sequence) == 3
    assert isinstance(report.operation_sequence[0], http_example.CreateResource)
    assert isinstance(report.operation_sequence[1], http_example.ConsumeQuota)
    assert isinstance(report.operation_sequence[2], http_example.ConsumeQuota)
    assert (
        report.operation_sequence[1].idempotency_key
        == report.operation_sequence[2].idempotency_key
    )

    buggy_replay = http_example.replay_http_sequence(
        report.operation_sequence,
        ignore_idempotency_key_bug=True,
    )
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "observed_matches_expected_oracle"
    )

    fixed_replay = http_example.replay_http_sequence(
        report.operation_sequence,
        ignore_idempotency_key_bug=False,
    )
    assert fixed_replay.passed is True
    assert fixed_replay.failure is None


def test_http_seeded_exploration_is_reproducible() -> None:
    http_example = _load_http_example_module()

    def _run_once() -> dict[str, object]:
        with http_example.LocalQuotaHttpServer(ignore_idempotency_key_bug=True) as server:
            machine_cls = http_example.build_http_state_machine(
                scenario_name="http_seed_repro",
                server_base_url=server.base_url,
            )
            result = run_stateful_test(
                machine_cls,
                max_examples=30,
                stateful_step_count=12,
                seed=42,
            )
        assert result.passed is False
        assert result.failure_report is not None
        return result.failure_report.to_dict()

    first = _run_once()
    second = _run_once()
    assert first == second


def test_http_example_and_generic_core_maintain_clean_import_boundaries() -> None:
    # 1. HTTP example imports only generic core modules (zero e-commerce imports).
    source = HTTP_EXAMPLE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    internal_imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("invariantforge"):
                    internal_imports.add(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.startswith("invariantforge")
        ):
            internal_imports.add(node.module)

    assert internal_imports == {
        "invariantforge.adapter",
        "invariantforge.engine",
        "invariantforge.metrics",
        "invariantforge.runner",
    }
    assert internal_imports.isdisjoint(_FORBIDDEN_ECOMMERCE_MODULES)

    # 2. Generic core modules remain completely free of HTTP imports.
    for core_mod in (
        invariantforge,
        adapter_module,
        metrics_module,
        runner_module,
        engine_module,
    ):
        mod_path = Path(core_mod.__file__)  # type: ignore[arg-type]
        mod_tree = ast.parse(mod_path.read_text(encoding="utf-8"))
        mod_imports: set[str] = set()
        for node in ast.walk(mod_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod_imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                mod_imports.add(node.module)
        assert mod_imports.isdisjoint(_FORBIDDEN_HTTP_CORE_IMPORTS), (
            f"Core module {core_mod.__name__} imported HTTP module: "
            f"{sorted(mod_imports & _FORBIDDEN_HTTP_CORE_IMPORTS)}"
        )

    # 3. Runtime subprocess check: running HTTP demo loads zero e-commerce modules.
    probe_script = f"""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("http_example_runtime", {str(HTTP_EXAMPLE_PATH)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

demo = mod.run_demo(seed=42, max_examples=12, stateful_step_count=10)
loaded = sorted(m for m in sys.modules if m.startswith("invariantforge"))
print(json.dumps({{
    "passing_passed": demo.passing_run.passed,
    "buggy_passed": demo.buggy_discovery.passed,
    "buggy_replay_passed": demo.buggy_replay.passed,
    "fixed_replay_passed": demo.fixed_replay.passed,
    "passing_http_requests": demo.passing_http_requests,
    "loaded": loaded,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["passing_passed"] is True
    assert payload["buggy_passed"] is False
    assert payload["buggy_replay_passed"] is False
    assert payload["fixed_replay_passed"] is True
    assert payload["passing_http_requests"] > 0
    assert set(payload["loaded"]) == {
        "invariantforge",
        "invariantforge.adapter",
        "invariantforge.engine",
        "invariantforge.metrics",
        "invariantforge.runner",
    }


def test_http_example_documented_command_works_from_repo_root() -> None:
    proc = subprocess.run(
        [sys.executable, "examples/http_api_domain.py", "--seed", "42"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"HTTP example script failed:\n{proc.stderr}"
    assert "1. Passing HTTP API Exploration" in proc.stdout
    assert "Passed: True" in proc.stdout
    assert "2. Bug Discovery & Shrinking (Non-Idempotent Retry Bug)" in proc.stdout
    assert "Violated Invariant: observed_matches_expected_oracle" in proc.stdout
    assert "3. Deterministic HTTP Replay Verification" in proc.stdout
    assert "Replay on buggy HTTP server -> passed=False" in proc.stdout
    assert "Replay on fixed HTTP server -> passed=True" in proc.stdout


def test_existing_ecommerce_scenarios_unaffected_by_http_integration() -> None:
    passing = run_scenario(
        idempotent_payment_scenario(),
        max_examples=15,
        stateful_step_count=15,
        seed=42,
    )
    assert passing.passed is True
    assert passing.metrics is not None
    assert "orders_confirmed" in passing.metrics.milestone_counts

    failing = run_scenario(
        buggy_timeout_payment_scenario(),
        max_examples=60,
        stateful_step_count=25,
        seed=42,
    )
    assert failing.passed is False
    assert failing.failure_report is not None
    assert (
        failing.failure_report.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )
