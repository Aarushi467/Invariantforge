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

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import precondition, rule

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
        "invariantforge.http_adapter",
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
        "invariantforge.http_adapter",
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
    assert "4. Deterministic Fault Injection & Replay" in proc.stdout
    assert "Healthy server under faults -> passed=True" in proc.stdout
    assert "Fault replay on buggy server -> passed=False" in proc.stdout
    assert "Fault replay on fixed server -> passed=True" in proc.stdout


def test_http_fault_outcomes_distinguish_timeout_disconnect_server_error_and_malformed_responses() -> None:
    http_example = _load_http_example_module()
    threads_before = {t.name for t in threading.enumerate()}

    with http_example.LocalQuotaHttpServer(
        ignore_idempotency_key_bug=False,
        fault_timeout_delay_seconds=0.12,
    ) as server:
        adapter = http_example.HttpApiAdapter(
            base_url=server.base_url,
            timeout_seconds=0.05,
        )
        engine = InvariantEngine(
            initial_state=http_example.HttpApiState(),
            adapter=adapter,
            invariants=http_example.HTTP_API_INVARIANTS,
            scenario_name="http_fault_classification",
            track_transitions=True,
        )

        # Create resource with enough quota for all fault scenarios.
        created = engine.execute(
            http_example.CreateResource(
                resource_id="RES-FAULT",
                quota_limit=20,
                idempotency_key="create-fault-1",
            )
        )
        assert created.result.executed is True
        assert created.result.outcome == http_example.HttpApiOutcome.SUCCEEDED

        # 1. Pre-commit 503 server error -> retry commits ONCE (SUCCEEDED)
        pre_503 = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-pre-503",
                inject_fault=http_example.HttpFault.SERVER_ERROR_BEFORE_COMMIT,
            )
        )
        assert pre_503.result.executed is True
        assert pre_503.result.outcome == http_example.HttpApiOutcome.SERVER_ERROR
        assert pre_503.result.details["status_code"] == 503
        assert engine.state.observed_resources["RES-FAULT"].used == 0
        retry_pre_503 = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-pre-503",
            )
        )
        assert retry_pre_503.result.outcome == http_example.HttpApiOutcome.SUCCEEDED
        assert engine.state.observed_resources["RES-FAULT"].used == 2

        # 2. Post-commit 500 server error -> retry reconciles via IDEMPOTENT_REPLAY
        post_500 = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-post-500",
                inject_fault=http_example.HttpFault.SERVER_ERROR_AFTER_COMMIT,
            )
        )
        assert post_500.result.executed is True
        assert post_500.result.outcome == http_example.HttpApiOutcome.SERVER_ERROR
        assert post_500.result.details["status_code"] == 500
        assert engine.state.observed_resources["RES-FAULT"].used == 4
        retry_post_500 = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-post-500",
            )
        )
        assert retry_post_500.result.outcome == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY
        assert engine.state.observed_resources["RES-FAULT"].used == 4

        # 3. Post-commit socket timeout -> TIMEOUT, retry reconciles via IDEMPOTENT_REPLAY
        post_timeout = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-timeout",
                inject_fault=http_example.HttpFault.TIMEOUT_AFTER_COMMIT,
            )
        )
        assert post_timeout.result.executed is True
        assert post_timeout.result.outcome == http_example.HttpApiOutcome.TIMEOUT
        assert engine.state.observed_resources["RES-FAULT"].used == 6
        retry_timeout = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-timeout",
            )
        )
        assert retry_timeout.result.outcome == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY
        assert engine.state.observed_resources["RES-FAULT"].used == 6

        # 4. Post-commit abrupt disconnect -> TRANSPORT_ERROR, retry reconciles
        post_disconnect = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-disconnect",
                inject_fault=http_example.HttpFault.DISCONNECT_AFTER_COMMIT,
            )
        )
        assert post_disconnect.result.executed is True
        assert post_disconnect.result.outcome == http_example.HttpApiOutcome.TRANSPORT_ERROR
        assert engine.state.observed_resources["RES-FAULT"].used == 8
        retry_disconnect = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-disconnect",
            )
        )
        assert retry_disconnect.result.outcome == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY
        assert engine.state.observed_resources["RES-FAULT"].used == 8

        # 5. Pre-commit & post-commit malformed bodies -> MALFORMED_RESPONSE
        pre_bad_body = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-pre-html",
                inject_fault=http_example.HttpFault.MALFORMED_BODY_BEFORE_COMMIT,
            )
        )
        assert pre_bad_body.result.outcome == http_example.HttpApiOutcome.MALFORMED_RESPONSE
        assert engine.state.observed_resources["RES-FAULT"].used == 8
        retry_pre_html = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-pre-html",
            )
        )
        assert retry_pre_html.result.outcome == http_example.HttpApiOutcome.SUCCEEDED
        assert engine.state.observed_resources["RES-FAULT"].used == 10

        post_bad_body = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-post-json",
                inject_fault=http_example.HttpFault.MALFORMED_BODY_AFTER_COMMIT,
            )
        )
        assert post_bad_body.result.outcome == http_example.HttpApiOutcome.MALFORMED_RESPONSE
        assert engine.state.observed_resources["RES-FAULT"].used == 12
        retry_post_json = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-post-json",
            )
        )
        assert retry_post_json.result.outcome == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY
        assert engine.state.observed_resources["RES-FAULT"].used == 12

        # 6. HTTP 200 missing required schema fields on GET & POST -> MALFORMED_RESPONSE (no KeyError)
        bad_get = engine.execute(
            http_example.GetResource(
                resource_id="RES-FAULT",
                inject_fault=http_example.HttpFault.MISSING_FIELDS_RESPONSE,
            )
        )
        assert bad_get.result.executed is False
        assert bad_get.result.outcome == http_example.HttpApiOutcome.MALFORMED_RESPONSE

        bad_consume = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-missing-fields",
                inject_fault=http_example.HttpFault.MISSING_FIELDS_RESPONSE,
            )
        )
        assert bad_consume.result.executed is True
        assert bad_consume.result.outcome == http_example.HttpApiOutcome.MALFORMED_RESPONSE
        retry_missing = engine.execute(
            http_example.ConsumeQuota(
                resource_id="RES-FAULT",
                amount=2,
                idempotency_key="k-missing-fields",
            )
        )
        assert retry_missing.result.outcome == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY
        assert engine.state.observed_resources["RES-FAULT"].used == 14

        assert engine.has_failed is False
        assert engine.state.pending_ambiguous_consumes == {}
        assert engine.state.observed_resources == engine.state.expected_resources

    threads_after = {t.name for t in threading.enumerate()}
    leaked_server_threads = [
        name
        for name in (threads_after - threads_before)
        if name.startswith("quota-http-")
    ]
    assert leaked_server_threads == []


@pytest.mark.parametrize(
    "fault_name",
    [
        "timeout_after_commit",
        "disconnect_after_commit",
        "server_error_after_commit",
        "malformed_body_after_commit",
        "missing_fields_response",
    ],
)
def test_http_post_commit_fault_replay_catches_buggy_server_and_passes_fixed_server(
    fault_name: str,
) -> None:
    http_example = _load_http_example_module()
    fault = http_example.HttpFault(fault_name)
    sequence = (
        http_example.CreateResource(
            resource_id="RES-A",
            quota_limit=5,
            idempotency_key="create-1",
        ),
        http_example.ConsumeQuota(
            resource_id="RES-A",
            amount=1,
            idempotency_key="consume-2",
            inject_fault=fault,
        ),
        http_example.ConsumeQuota(
            resource_id="RES-A",
            amount=1,
            idempotency_key="consume-2",
        ),
    )

    buggy_replay = http_example.replay_http_sequence(
        sequence,
        ignore_idempotency_key_bug=True,
    )
    assert buggy_replay.passed is False
    assert buggy_replay.steps_executed == 3
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "observed_matches_expected_oracle"
    )
    assert buggy_replay.final_state.observed_resources["RES-A"].used == 2
    assert buggy_replay.final_state.expected_resources["RES-A"].used == 1

    fixed_replay = http_example.replay_http_sequence(
        sequence,
        ignore_idempotency_key_bug=False,
    )
    assert fixed_replay.passed is True
    assert fixed_replay.steps_executed == 3
    assert fixed_replay.failure is None
    assert (
        fixed_replay.operation_history[2].result.outcome
        == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY
    )
    assert fixed_replay.final_state.observed_resources["RES-A"].used == 1


def test_http_ambiguous_create_fault_reconciles_across_subsequent_operations() -> None:
    http_example = _load_http_example_module()
    sequence = (
        http_example.CreateResource(
            resource_id="RES-INIT",
            quota_limit=5,
            idempotency_key="create-ambig-1",
            inject_fault=http_example.HttpFault.TIMEOUT_AFTER_COMMIT,
        ),
        http_example.GetResource(resource_id="RES-INIT"),
        http_example.ConsumeQuota(
            resource_id="RES-INIT",
            amount=2,
            idempotency_key="consume-after-ambig-create",
        ),
        http_example.CreateResource(
            resource_id="RES-INIT",
            quota_limit=5,
            idempotency_key="create-ambig-1",
        ),
    )

    report = http_example.replay_http_sequence(
        sequence,
        ignore_idempotency_key_bug=False,
    )
    assert report.passed is True
    assert report.steps_executed == 4
    assert report.operation_history[0].result.outcome == http_example.HttpApiOutcome.TIMEOUT
    assert report.operation_history[3].result.outcome == http_example.HttpApiOutcome.IDEMPOTENT_REPLAY
    assert report.final_state.pending_ambiguous_creates == {}
    assert report.final_state.observed_resources == report.final_state.expected_resources
    assert report.final_state.observed_resources["RES-INIT"].used == 2


def test_http_stateful_exploration_under_fault_injection_shrinks_and_reproduces() -> None:
    http_example = _load_http_example_module()

    # 1. Healthy server survives stateful exploration with deterministic faults enabled.
    with http_example.LocalQuotaHttpServer(
        ignore_idempotency_key_bug=False,
        fault_timeout_delay_seconds=0.12,
    ) as healthy_server:
        healthy_fault_cls = http_example.build_http_state_machine(
            scenario_name="http_healthy_with_faults",
            server_base_url=healthy_server.base_url,
            enable_fault_injection=True,
            adapter_timeout_seconds=0.05,
            fault_timeout_delay_seconds=0.12,
        )
        healthy_res = run_stateful_test(
            healthy_fault_cls,
            max_examples=15,
            stateful_step_count=12,
            seed=42,
        )
    assert healthy_res.passed is True
    assert healthy_res.metrics is not None
    fault_outcomes = {
        http_example.HttpApiOutcome.SERVER_ERROR.value,
        http_example.HttpApiOutcome.MALFORMED_RESPONSE.value,
        http_example.HttpApiOutcome.TIMEOUT.value,
        http_example.HttpApiOutcome.TRANSPORT_ERROR.value,
    }
    assert any(
        healthy_res.metrics.outcome_counts.get(outcome, 0) > 0
        for outcome in fault_outcomes
    )

    # 2. Fault-preserving shrinking & seeded reproduction on a buggy server:
    #    every initial ConsumeQuota injects a post-commit fault, then retries cleanly.
    post_commit_faults = (
        http_example.HttpFault.SERVER_ERROR_AFTER_COMMIT,
        http_example.HttpFault.MALFORMED_BODY_AFTER_COMMIT,
        http_example.HttpFault.DISCONNECT_AFTER_COMMIT,
        http_example.HttpFault.TIMEOUT_AFTER_COMMIT,
    )

    def _run_fault_buggy_once() -> tuple[dict[str, object], tuple[object, ...]]:
        with http_example.LocalQuotaHttpServer(
            ignore_idempotency_key_bug=True,
            fault_timeout_delay_seconds=0.12,
        ) as buggy_server:

            class FaultyConsumeRetryMachine(http_example.HttpApiStateMachine):
                scenario_name = "http_fault_only_shrinking"
                server_base_url = buggy_server.base_url
                adapter_timeout_seconds = 0.05
                fault_timeout_delay_seconds = 0.12

                @precondition(lambda self: bool(self.engine.state.observed_resources))
                @rule(
                    res_idx=st.integers(min_value=0, max_value=3),
                    amount=st.sampled_from([1, 2]),
                    fault_idx=st.integers(min_value=0, max_value=len(post_commit_faults) - 1),
                )
                def consume_quota(
                    self,
                    res_idx: int,
                    amount: int,
                    fault_idx: int,
                ) -> None:
                    ids = sorted(self.engine.state.observed_resources.keys())
                    resource_id = ids[res_idx % len(ids)]
                    op = http_example.ConsumeQuota(
                        resource_id=resource_id,
                        amount=amount,
                        idempotency_key=self._next_key("consume"),
                        inject_fault=post_commit_faults[fault_idx],
                    )
                    entry = self.execute(op)
                    if entry.result.executed:
                        self._consume_history.append(
                            http_example.ConsumeQuota(
                                resource_id=op.resource_id,
                                amount=op.amount,
                                idempotency_key=op.idempotency_key,
                            )
                        )

            result = run_stateful_test(
                FaultyConsumeRetryMachine,
                max_examples=25,
                stateful_step_count=10,
                seed=101,
            )

        assert result.passed is False
        assert result.failure_report is not None
        return (
            result.failure_report.to_dict(),
            result.failure_report.operation_sequence,
        )

    first_dict, first_seq = _run_fault_buggy_once()
    second_dict, second_seq = _run_fault_buggy_once()
    assert first_dict == second_dict
    assert first_seq == second_seq
    assert len(first_seq) == 3
    assert isinstance(first_seq[0], http_example.CreateResource)
    assert isinstance(first_seq[1], http_example.ConsumeQuota)
    assert first_seq[1].inject_fault in post_commit_faults
    assert isinstance(first_seq[2], http_example.ConsumeQuota)
    assert first_seq[2].inject_fault is None
    assert first_seq[1].idempotency_key == first_seq[2].idempotency_key

    # Deterministic replay reproduces the exact fault failure on buggy server and passes on fixed.
    buggy_replay = http_example.replay_http_sequence(
        first_seq,
        ignore_idempotency_key_bug=True,
    )
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "observed_matches_expected_oracle"
    )

    fixed_replay = http_example.replay_http_sequence(
        first_seq,
        ignore_idempotency_key_bug=False,
    )
    assert fixed_replay.passed is True
    assert fixed_replay.failure is None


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
