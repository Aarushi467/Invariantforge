"""Focused tests for portable failure artifacts, operation deserialization, and replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from invariantforge.artifacts import (
    FAILURE_ARTIFACT_SCHEMA_VERSION,
    FailureArtifact,
    failure_artifact_from_dict,
    failure_artifact_from_report,
    load_failure_artifact,
    replay_failure_artifact,
    save_failure_artifact,
)
from invariantforge.operations import (
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    Operation,
    ReleaseInventory,
    ReserveInventory,
    RetryPayment,
    operation_from_dict,
)
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    idempotent_payment_scenario,
    replay_sequence_for_scenario,
    run_scenario,
)


@pytest.mark.parametrize(
    "operation",
    [
        ReserveInventory(
            order_id="ORD-1",
            sku="SKU-WIDGET",
            quantity=3,
            unit_price_cents=2500,
        ),
        ReleaseInventory(order_id="ORD-1"),
        ChargePayment(
            order_id="ORD-1",
            idempotency_key="key-ord-1",
            simulate_timeout=True,
            simulate_failure=False,
        ),
        ChargePayment(
            order_id="ORD-2",
            idempotency_key="key-ord-2",
            simulate_timeout=False,
            simulate_failure=True,
        ),
        RetryPayment(
            order_id="ORD-1",
            idempotency_key=None,
            simulate_timeout=True,
            simulate_failure=False,
        ),
        RetryPayment(
            order_id="ORD-1",
            idempotency_key="explicit-retry-key",
            simulate_timeout=False,
            simulate_failure=True,
        ),
        ConfirmOrder(order_id="ORD-1"),
        CancelOrder(order_id="ORD-1"),
    ],
)
def test_operation_round_trip_preserves_all_fields_for_all_six_types(
    operation: Operation,
) -> None:
    serialized = operation.to_dict()
    json_round_tripped = json.loads(json.dumps(serialized))
    reconstructed = operation_from_dict(json_round_tripped)
    assert reconstructed == operation
    assert type(reconstructed) is type(operation)


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ("not-a-dict", "must be a mapping"),
        ({}, "missing required field 'operation'"),
        ({"operation": 123}, "must be a str"),
        ({"operation": "UnknownOp", "order_id": "ORD-1"}, "Unknown operation type"),
        (
            {"operation": "ReserveInventory", "order_id": "ORD-1", "sku": "SKU-1", "quantity": 1},
            "missing required field",
        ),
        (
            {
                "operation": "ReserveInventory",
                "order_id": "ORD-1",
                "sku": "SKU-1",
                "quantity": True,
                "unit_price_cents": 1000,
            },
            "must be an int",
        ),
        (
            {
                "operation": "ReserveInventory",
                "order_id": "ORD-1",
                "sku": "SKU-1",
                "quantity": 1,
                "unit_price_cents": False,
            },
            "must be an int",
        ),
        (
            {
                "operation": "ChargePayment",
                "order_id": "ORD-1",
                "idempotency_key": "k1",
                "simulate_timeout": 1,
                "simulate_failure": False,
            },
            "must be a bool",
        ),
        (
            {
                "operation": "ChargePayment",
                "order_id": "ORD-1",
                "idempotency_key": None,
                "simulate_timeout": False,
                "simulate_failure": False,
            },
            "must be a str",
        ),
        (
            {
                "operation": "RetryPayment",
                "order_id": "ORD-1",
                "idempotency_key": 42,
                "simulate_timeout": False,
                "simulate_failure": False,
            },
            "must be a str or None",
        ),
        (
            {"operation": "ConfirmOrder", "order_id": "ORD-1", "extra": "nope"},
            "unexpected field",
        ),
        (
            {"operation": "CancelOrder"},
            "missing required field",
        ),
    ],
)
def test_operation_from_dict_rejects_unknown_and_malformed_payloads(
    payload: Any,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        operation_from_dict(payload)


def test_save_load_and_replay_failure_artifact_reproduces_bug(tmp_path: Path) -> None:
    buggy_scenario = buggy_timeout_payment_scenario()
    fixed_scenario = idempotent_payment_scenario()

    stateful_result = run_scenario(
        buggy_scenario,
        max_examples=60,
        stateful_step_count=25,
        derandomize=True,
    )
    assert stateful_result.passed is False
    report = stateful_result.failure_report
    assert report is not None

    # Save FailureReport directly as a portable JSON failure artifact.
    artifact_path = tmp_path / "artifacts" / "double_charge_failure.json"
    saved_path = save_failure_artifact(report, artifact_path)
    assert saved_path == artifact_path
    assert artifact_path.exists()

    # Verify the raw JSON schema structure.
    raw = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == FAILURE_ARTIFACT_SCHEMA_VERSION
    assert raw["scenario_name"] == buggy_scenario.name
    assert raw["violated_invariant"]["invariant_name"] == "no_duplicate_order_charges"
    assert isinstance(raw["violated_invariant"]["message"], str)
    assert len(raw["operations"]) == len(report.operation_sequence)
    assert "final_state" in raw

    # Load back into typed FailureArtifact with exact Operation objects.
    loaded = load_failure_artifact(artifact_path)
    assert loaded.schema_version == FAILURE_ARTIFACT_SCHEMA_VERSION
    assert loaded.scenario_name == report.scenario_name
    assert loaded.violated_invariant == report.violated_invariant.invariant_name
    assert loaded.violation_message == report.violated_invariant.message
    assert loaded.operations == report.operation_sequence

    # Replay against explicitly supplied buggy ScenarioConfig reproduces the exact failure.
    buggy_replay = replay_failure_artifact(loaded, buggy_scenario)
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == loaded.violated_invariant
    )

    # Also works directly with the existing replay_sequence_for_scenario() helper.
    direct_replay = replay_sequence_for_scenario(buggy_scenario, loaded.operations)
    assert direct_replay.passed is False
    assert direct_replay.failure is not None
    assert (
        direct_replay.failure.violated_invariant.invariant_name
        == loaded.violated_invariant
    )

    # Replaying the exact same artifact against the fixed scenario passes.
    fixed_replay = replay_failure_artifact(loaded, fixed_scenario)
    assert fixed_replay.passed is True
    assert fixed_replay.failure is None


def test_failure_artifact_validation_rejects_bad_version_and_malformed_data(
    tmp_path: Path,
) -> None:
    valid_payload = {
        "schema_version": FAILURE_ARTIFACT_SCHEMA_VERSION,
        "scenario_name": "buggy_timeout_payment",
        "violated_invariant": {
            "invariant_name": "no_duplicate_order_charges",
            "message": "Order ORD-1 was charged 2 times.",
            "details": {"order_id": "ORD-1"},
        },
        "all_violations": [],
        "operations": [
            ReserveInventory("ORD-1", "SKU-WIDGET", 1, 1000).to_dict(),
        ],
        "final_state": {},
    }
    assert failure_artifact_from_dict(valid_payload).operations == (
        ReserveInventory("ORD-1", "SKU-WIDGET", 1, 1000),
    )

    # Unsupported schema version
    bad_version = dict(valid_payload, schema_version="2.0")
    with pytest.raises(ValueError, match="Unsupported failure artifact schema_version"):
        failure_artifact_from_dict(bad_version)

    # Non-string schema version
    int_version = dict(valid_payload, schema_version=1)
    with pytest.raises(ValueError, match="'schema_version' must be a str"):
        failure_artifact_from_dict(int_version)

    # Missing required top-level fields (including all_violations and final_state)
    for required_field in (
        "schema_version",
        "scenario_name",
        "violated_invariant",
        "all_violations",
        "operations",
        "final_state",
    ):
        missing = {k: v for k, v in valid_payload.items() if k != required_field}
        with pytest.raises(ValueError, match=f"missing required field.*{required_field}"):
            failure_artifact_from_dict(missing)

    # Unexpected top-level key
    extra_top_level = dict(valid_payload, unexpected_key="extra")
    with pytest.raises(ValueError, match="unexpected field.*unexpected_key"):
        failure_artifact_from_dict(extra_top_level)

    # Missing required key inside violated_invariant
    for violated_field in ("invariant_name", "message", "details"):
        bad_violated = {
            k: v
            for k, v in valid_payload["violated_invariant"].items()
            if k != violated_field
        }
        with pytest.raises(ValueError, match=f"missing required field.*{violated_field}"):
            failure_artifact_from_dict(dict(valid_payload, violated_invariant=bad_violated))

    # Unexpected key inside violated_invariant
    extra_violated = dict(valid_payload["violated_invariant"], extra_meta=True)
    with pytest.raises(ValueError, match="unexpected field.*extra_meta"):
        failure_artifact_from_dict(dict(valid_payload, violated_invariant=extra_violated))

    # Unknown operation inside operations list
    unknown_op_payload = dict(
        valid_payload,
        operations=[{"operation": "TeleportInventory", "order_id": "ORD-1"}],
    )
    with pytest.raises(ValueError, match=r"operations\[0\].*Unknown operation type"):
        failure_artifact_from_dict(unknown_op_payload)

    # Invalid JSON file on disk
    bad_json_path = tmp_path / "corrupt.json"
    bad_json_path.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        load_failure_artifact(bad_json_path)


def test_save_failure_artifact_validates_supplied_artifact_before_writing(
    tmp_path: Path,
) -> None:
    bad_artifact = FailureArtifact(
        schema_version="2.0",
        scenario_name="buggy_timeout_payment",
        violated_invariant="no_duplicate_order_charges",
        violation_message="Order ORD-1 was charged 2 times.",
        operations=(ReserveInventory("ORD-1", "SKU-WIDGET", 1, 1000),),
    )
    target = tmp_path / "should_not_exist" / "bad_artifact.json"

    with pytest.raises(ValueError, match="Unsupported failure artifact schema_version"):
        save_failure_artifact(bad_artifact, target)

    assert not target.exists()
    assert not target.parent.exists()


def test_failure_report_to_dict_remains_backward_compatible() -> None:
    result = run_scenario(
        buggy_timeout_payment_scenario(),
        max_examples=60,
        stateful_step_count=25,
        derandomize=True,
    )
    assert result.failure_report is not None

    report_dict = result.failure_report.to_dict()
    assert set(report_dict.keys()) == {
        "scenario_name",
        "violated_invariant",
        "all_violations",
        "operation_sequence",
        "final_state",
    }
    assert "schema_version" not in report_dict

    artifact = failure_artifact_from_report(result.failure_report)
    artifact_dict = artifact.to_dict()
    assert artifact_dict["schema_version"] == FAILURE_ARTIFACT_SCHEMA_VERSION
    assert artifact_dict["final_state"] == report_dict["final_state"]
    assert artifact_dict["violated_invariant"] == report_dict["violated_invariant"]
