"""Tests for Phase 13 Generic Portable Counterexample Artifacts (``invariantforge.counterexample``)."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from invariantforge.counterexample import (
    COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION,
    CounterexampleArtifact,
    counterexample_artifact_from_dict,
    counterexample_artifact_from_json,
    counterexample_from_execution_result,
    counterexample_from_shrink_result,
    load_counterexample_artifact,
    replay_counterexample_artifact,
    save_counterexample_artifact,
)
from invariantforge.linearizability import LinearizabilityStatus
from invariantforge.scheduler import (
    Schedule,
    ScheduledOperation,
    ScheduleStatus,
    explore_schedules,
    run_schedule,
)
from invariantforge.shrinking import (
    FailureSignature,
    match_non_linearizable,
    shrink_failure_result,
    shrink_schedule,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
COUNTEREXAMPLE_MODULE_PATH = REPO_ROOT / "src" / "invariantforge" / "counterexample.py"
VOUCHER_EXAMPLE_PATH = REPO_ROOT / "examples" / "counterexample_artifact_domain.py"
COUNTER_EXAMPLE_PATH = REPO_ROOT / "examples" / "cooperative_counter_domain.py"


def _load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _valid_artifact_dict() -> dict[str, Any]:
    return {
        "schema_version": COUNTEREXAMPLE_ARTIFACT_SCHEMA_VERSION,
        "adapter_id": "demo.adapter.v1",
        "operation_ids": ["op_a", "op_b"],
        "schedule": {"decisions": ["op_a", "op_b", "op_a", "op_b"]},
        "original_schedule": {
            "decisions": ["op_a", "op_a", "op_b", "op_a", "op_b", "op_b"]
        },
        "shrinking_summary": {
            "original_length": 6,
            "reduced_length": 4,
            "decisions_removed": 2,
            "candidates_tested": 5,
            "is_local_minimum": True,
            "complete": True,
            "incomplete_reason": None,
        },
        "failure_status": "INVARIANT_FAILED",
        "failure_signature": {
            "status": "INVARIANT_FAILED",
            "primary_invariant": "no_lost_update",
            "linearizability_status": "NON_LINEARIZABLE",
        },
        "failure_message": "Lost update occurred.",
        "metadata": {"seed": 42, "tags": ["smoke", "ci"]},
    }


# ---------------------------------------------------------------------------
# 1. Domain agnosticism & core import isolation
# ---------------------------------------------------------------------------


def test_counterexample_module_is_domain_agnostic_stdlib_only_and_isolated() -> None:
    source = COUNTEREXAMPLE_MODULE_PATH.read_text(encoding="utf-8")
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
        "invariantforge.shrinking",
        "json",
        "math",
        "pathlib",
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
        "voucher",
        "counterstate",
        "threading",
        "pickle",
    }
    assert code_identifiers.isdisjoint(forbidden_terms)

    # Subprocess runtime isolation: running the voucher artifact example loads
    # zero e-commerce, legacy artifacts, HTTP, or threaded concurrency modules.
    probe = f"""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("voucher_probe", {str(VOUCHER_EXAMPLE_PATH)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

res = mod.run_demo()
loaded = sorted(m for m in sys.modules if m.startswith("invariantforge"))
print(json.dumps({{
    "sig_preserved": res.signature_preserved,
    "safe_passed": res.safe_exploration.passed,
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
    assert payload["sig_preserved"] is True
    assert payload["safe_passed"] is True
    assert set(payload["loaded"]) == {
        "invariantforge",
        "invariantforge.adapter",
        "invariantforge.counterexample",
        "invariantforge.engine",
        "invariantforge.linearizability",
        "invariantforge.metrics",
        "invariantforge.runner",
        "invariantforge.scheduler",
        "invariantforge.shrinking",
    }


# ---------------------------------------------------------------------------
# 2. JSON round-trip, file persistence & schema validation
# ---------------------------------------------------------------------------


def test_counterexample_artifact_json_and_file_round_trip(tmp_path: Path) -> None:
    artifact = counterexample_artifact_from_dict(_valid_artifact_dict())
    raw_json = artifact.to_json()
    from_str = counterexample_artifact_from_json(raw_json)
    assert from_str == artifact
    assert CounterexampleArtifact.from_json(raw_json) == artifact

    target = tmp_path / "nested" / "counterexample.json"
    written = save_counterexample_artifact(artifact, target)
    assert written == target
    loaded = load_counterexample_artifact(target)
    assert loaded == artifact
    assert loaded.failure_signature == FailureSignature(
        status=ScheduleStatus.INVARIANT_FAILED,
        primary_invariant="no_lost_update",
        linearizability_status=LinearizabilityStatus.NON_LINEARIZABLE,
    )

    # Generic format stores no domain state snapshot or executable Python code.
    parsed = json.loads(target.read_text(encoding="utf-8"))
    assert "final_state" not in parsed
    assert "state" not in parsed
    assert "Portable Counterexample Artifact (v1.0)" in loaded.format_summary()


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda d: d.update({"schema_version": "2.0"}), "Unsupported counterexample artifact schema_version"),
        (lambda d: d.update({"schema_version": 1.0}), "must be a str"),
        (lambda d: d.pop("adapter_id"), "missing required field"),
        (lambda d: d.update({"extra_field": 123}), "unexpected field"),
        (lambda d: d.update({"adapter_id": "   "}), "adapter_id"),
        (lambda d: d.update({"operation_ids": ["op_a", "op_a"]}), "Duplicate op_id"),
        (lambda d: d.update({"operation_ids": "op_a"}), "must be a list"),
        (lambda d: d.update({"schedule": {"decisions": ["op_a", "unknown_op"]}}), "not listed in operation_ids"),
        (lambda d: d.update({"original_schedule": {"decisions": ["ghost"]}}), "not listed in operation_ids"),
        (lambda d: d.update({"failure_status": "COMPLETED"}), "must be a failure status"),
        (lambda d: d.update({"failure_status": "INVALID_SCHEDULE"}), "must be a failure status"),
        (lambda d: d.update({"failure_status": "UNKNOWN_STATUS"}), "Unknown counterexample artifact 'failure_status'"),
        (lambda d: d.update({"failure_status": "DEADLOCKED"}), "conflicts with failure_signature.status"),
        (lambda d: d["failure_signature"].update({"status": "COMPLETED"}), "must be a failure status"),
        (lambda d: d["failure_signature"].update({"linearizability_status": "BOGUS"}), "Unknown failure_signature.linearizability_status"),
        (lambda d: d["shrinking_summary"].update({"decisions_removed": 99}), "must equal original_length - reduced_length"),
        (lambda d: d["shrinking_summary"].pop("complete"), "missing required field"),
        (lambda d: d.update({"metadata": {"bad": object()}}), "JSON-serializable primitives"),
        (lambda d: d.update({"metadata": {"fn": lambda: 1}}), "JSON-serializable primitives"),
        (lambda d: d.update({"metadata": {"nan": float("nan")}}), "finite float"),
        (lambda d: d.update({"metadata": {1: "int_key"}}), "keys must be strings"),
    ],
)
def test_counterexample_artifact_rejects_unsupported_and_malformed_data(
    mutator: Any,
    match: str,
) -> None:
    payload = _valid_artifact_dict()
    mutator(payload)
    with pytest.raises(ValueError, match=match):
        counterexample_artifact_from_dict(payload)


def test_malformed_json_and_non_failing_builder_inputs_raise_value_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Invalid JSON"):
        counterexample_artifact_from_json("{not valid json")

    bad_file = tmp_path / "broken.json"
    bad_file.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_counterexample_artifact(bad_file)

    bad_syntax = tmp_path / "syntax.json"
    bad_syntax.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_counterexample_artifact(bad_syntax)

    # Builders reject passing/invalid ScheduleExecutionResult and non-preserved ShrinkResult.
    voucher = _load_module("voucher_mod_val", VOUCHER_EXAMPLE_PATH)
    passing_ops = (ScheduledOperation("audit", voucher.CheckVoucher(), worker_id=0),)
    passing_run = run_schedule(
        passing_ops,
        ("audit", "audit"),
        initial_state=voucher.VoucherState(),
        adapter=voucher.UnsafeVoucherAdapter(),
    )
    assert passing_run.passed is True
    with pytest.raises(ValueError, match="non-failing or invalid"):
        counterexample_from_execution_result(passing_run, adapter_id="voucher.v1")

    non_failing_shrink = shrink_schedule(
        passing_ops,
        ("audit", "audit"),
        create_state=voucher.VoucherState,
        create_adapter=voucher.UnsafeVoucherAdapter,
    )
    assert non_failing_shrink.failure_preserved is False
    with pytest.raises(ValueError, match="did not preserve a failure"):
        counterexample_from_shrink_result(non_failing_shrink, adapter_id="voucher.v1")


# ---------------------------------------------------------------------------
# 3. Replay, compatibility checks & failure-signature preservation
# ---------------------------------------------------------------------------


def test_replay_valid_schedule_original_schedule_and_incompatibility_rejection(
    tmp_path: Path,
) -> None:
    voucher = _load_module("voucher_mod_replay", VOUCHER_EXAMPLE_PATH)
    workload = voucher.default_workload()
    invariants = (voucher.check_voucher_single_use,)

    results = voucher.run_demo()
    artifact = results.loaded_artifact

    # 1. Valid minimized schedule replay reproduces exact failure & signature.
    replayed_min = replay_counterexample_artifact(
        artifact,
        workload,
        create_state=voucher.VoucherState,
        create_adapter=voucher.UnsafeVoucherAdapter,
        expected_adapter_id=voucher.ADAPTER_ID,
        invariants=invariants,
        check_invariants_each_step=True,
    )
    assert replayed_min.status == ScheduleStatus.INVARIANT_FAILED
    assert artifact.matches_failure_signature(replayed_min) is True

    # 2. Replaying original_schedule also reproduces exact failure & signature.
    replayed_orig = replay_counterexample_artifact(
        artifact,
        workload,
        create_state=voucher.VoucherState,
        create_adapter=voucher.UnsafeVoucherAdapter,
        expected_adapter_id=voucher.ADAPTER_ID,
        use_original_schedule=True,
        invariants=invariants,
        check_invariants_each_step=True,
    )
    assert replayed_orig.status == ScheduleStatus.INVARIANT_FAILED
    assert artifact.matches_failure_signature(replayed_orig) is True
    assert len(replayed_orig.schedule.decisions) == 6
    assert len(replayed_min.schedule.decisions) == 4

    # 3. Mismatched expected_adapter_id rejected cleanly.
    with pytest.raises(ValueError, match="Incompatible counterexample artifact"):
        replay_counterexample_artifact(
            artifact,
            workload,
            create_state=voucher.VoucherState,
            create_adapter=voucher.UnsafeVoucherAdapter,
            expected_adapter_id="some.other.adapter.v2",
            invariants=invariants,
            check_invariants_each_step=True,
        )

    # 4. Mismatched operation_ids rejected cleanly when verify_operation_ids=True.
    wrong_ops = (
        ScheduledOperation("audit_0", voucher.CheckVoucher(), worker_id=0),
        ScheduledOperation("redeem_alice", voucher.RedeemVoucher("alice"), worker_id=1),
    )
    with pytest.raises(ValueError, match="do not match artifact operation_ids"):
        replay_counterexample_artifact(
            artifact,
            wrong_ops,
            create_state=voucher.VoucherState,
            create_adapter=voucher.UnsafeVoucherAdapter,
            invariants=invariants,
            check_invariants_each_step=True,
        )

    # With verify_operation_ids=False, strict replay_schedule still reports INVALID_SCHEDULE.
    invalid_replay = replay_counterexample_artifact(
        artifact,
        wrong_ops,
        create_state=voucher.VoucherState,
        create_adapter=voucher.UnsafeVoucherAdapter,
        verify_operation_ids=False,
        invariants=invariants,
        check_invariants_each_step=True,
    )
    assert invalid_replay.status == ScheduleStatus.INVALID_SCHEDULE
    assert artifact.matches_failure_signature(invalid_replay) is False

    # 5. Execution-result artifact without original_schedule rejects use_original_schedule=True.
    exec_artifact = counterexample_from_execution_result(
        replayed_min,
        adapter_id=voucher.ADAPTER_ID,
        operations=workload,
    )
    assert exec_artifact.original_schedule is None
    with pytest.raises(ValueError, match="does not contain an original_schedule"):
        replay_counterexample_artifact(
            exec_artifact,
            workload,
            create_state=voucher.VoucherState,
            create_adapter=voucher.UnsafeVoucherAdapter,
            use_original_schedule=True,
            invariants=invariants,
            check_invariants_each_step=True,
        )


def test_linearizability_failure_signature_preserved_across_artifact_round_trip(
    tmp_path: Path,
) -> None:
    counter = _load_module("counter_mod_lin_art", COUNTER_EXAMPLE_PATH)
    workload = counter.default_workload()
    spec = counter.SequentialCounterSpec()

    exploration = explore_schedules(
        workload,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        linearizability_spec=spec,
        result_matcher=counter.counter_result_matcher,
        max_schedules=32,
        max_steps=16,
        stop_on_first_failure=True,
    )
    assert exploration.first_failure is not None

    shrunk = shrink_failure_result(
        workload,
        exploration.first_failure,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        linearizability_spec=spec,
        result_matcher=counter.counter_result_matcher,
        failure_predicate=match_non_linearizable(),
        max_candidates=32,
    )
    artifact = counterexample_from_shrink_result(
        shrunk,
        adapter_id="cooperative_counter.unsafe.v1",
        operations=workload,
        metadata={"check": "linearizability"},
    )
    path = tmp_path / "counter_non_lin.json"
    save_counterexample_artifact(artifact, path)
    loaded = load_counterexample_artifact(path)

    assert loaded.failure_signature is not None
    assert loaded.failure_signature.linearizability_status == LinearizabilityStatus.NON_LINEARIZABLE

    replayed = replay_counterexample_artifact(
        loaded,
        workload,
        create_state=counter.CounterState,
        create_adapter=counter.UnsafeCooperativeCounterAdapter,
        expected_adapter_id="cooperative_counter.unsafe.v1",
        linearizability_spec=spec,
        result_matcher=counter.counter_result_matcher,
    )
    assert loaded.matches_failure_signature(replayed) is True


def test_voucher_counterexample_example_and_cli() -> None:
    voucher = _load_module("voucher_mod_cli", VOUCHER_EXAMPLE_PATH)
    results = voucher.run_demo()

    assert results.shrink_result.original_length == 6
    assert results.shrink_result.reduced_length == 4
    assert results.saved_artifact == results.loaded_artifact
    assert results.signature_preserved is True
    assert results.incompatible_fixed_replay.status == ScheduleStatus.INVALID_SCHEDULE
    assert results.safe_exploration.passed is True
    assert results.safe_exploration.complete is True

    proc = subprocess.run(
        [sys.executable, "examples/counterexample_artifact_domain.py"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Voucher artifact example failed:\n{proc.stderr}"
    assert "1. Discover & Shrink Cooperative Race" in proc.stdout
    assert "Original length: 6 -> Reduced length: 4" in proc.stdout
    assert "2. Portable JSON Counterexample Artifact" in proc.stdout
    assert "3. Strict Replay of Loaded Artifact (Buggy Adapter)" in proc.stdout
    assert "Replay status=INVARIANT_FAILED, signature_preserved=True" in proc.stdout
    assert "4. Compatibility Boundary & Fixed Adapter Exploration" in proc.stdout
    assert "Exhaustive exploration on fixed adapter -> passed=True" in proc.stdout
