"""Tests for InvariantEngine, operation semantics, and Hypothesis stateful exploration."""

from __future__ import annotations

import pytest

from invariantforge.engine import (
    InvariantEngine,
    InvariantViolationError,
)
from invariantforge.models import (
    OrderPaymentState,
    OrderStatus,
    PaymentStatus,
    ReservationStatus,
    SystemState,
)
from invariantforge.operations import (
    BuggyPaymentProcessor,
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    IdempotentPaymentProcessor,
    OperationOutcome,
    ReleaseInventory,
    ReserveInventory,
    RetryPayment,
)
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    constrained_inventory_scenario,
    idempotent_payment_scenario,
    run_scenario,
)


def test_full_valid_order_lifecycle_preserves_invariants() -> None:
    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 5}),
        payment_processor=IdempotentPaymentProcessor(),
        scenario_name="valid_lifecycle",
    )

    report = engine.run_sequence(
        [
            ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=2, unit_price_cents=1500),
            ChargePayment(order_id="ORD-1", idempotency_key="key-ord-1"),
            ConfirmOrder(order_id="ORD-1"),
        ]
    )

    assert report.passed is True
    assert report.failure is None
    assert report.steps_executed == 3
    assert report.final_state.inventory["SKU-1"] == 3
    order = report.final_state.orders["ORD-1"]
    assert order.status == OrderStatus.CONFIRMED
    assert order.confirmed is True
    assert order.payment_state == OrderPaymentState.PAID
    assert order.amount_cents == 3000
    assert len(report.final_state.payments) == 1
    assert report.final_state.payments[0].status == PaymentStatus.SUCCEEDED


def test_cancel_confirmed_order_releases_inventory_and_refunds_payment() -> None:
    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 4}),
        payment_processor=IdempotentPaymentProcessor(),
    )

    report = engine.run_sequence(
        [
            ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=3),
            ChargePayment(order_id="ORD-1", idempotency_key="key-1"),
            ConfirmOrder(order_id="ORD-1"),
            CancelOrder(order_id="ORD-1"),
        ]
    )

    assert report.passed is True
    assert report.final_state.inventory["SKU-1"] == 4
    order = report.final_state.orders["ORD-1"]
    assert order.status == OrderStatus.CANCELLED
    assert order.confirmed is False
    assert order.payment_state == OrderPaymentState.REFUNDED
    assert order.reservation_id is not None
    assert (
        report.final_state.reservations[order.reservation_id].status
        == ReservationStatus.RELEASED
    )
    assert report.final_state.payments[0].status == PaymentStatus.REFUNDED


def test_preconditions_prevent_invalid_transitions_without_corrupting_state() -> None:
    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 2}),
        payment_processor=IdempotentPaymentProcessor(),
    )

    # Attempting to reserve more than available fails precondition.
    over_reserve = engine.execute(
        ReserveInventory(order_id="ORD-BIG", sku="SKU-1", quantity=5)
    )
    assert over_reserve.result.executed is False
    assert over_reserve.result.outcome == OperationOutcome.PRECONDITION_FAILED
    assert engine.state.inventory["SKU-1"] == 2
    assert "ORD-BIG" not in engine.state.orders

    # Reserve, pay, and confirm a valid order.
    engine.execute(ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=2))
    engine.execute(ChargePayment(order_id="ORD-1", idempotency_key="key-1"))
    engine.execute(ConfirmOrder(order_id="ORD-1"))

    # Attempting to release inventory on a confirmed order fails precondition.
    bad_release = engine.execute(ReleaseInventory(order_id="ORD-1"))
    assert bad_release.result.executed is False
    assert bad_release.result.outcome == OperationOutcome.PRECONDITION_FAILED
    assert engine.state.inventory["SKU-1"] == 0
    assert engine.check_invariants() == []


def test_release_inventory_prevents_subsequent_confirmation() -> None:
    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 3}),
        payment_processor=IdempotentPaymentProcessor(),
    )

    engine.execute(ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=2))
    engine.execute(ChargePayment(order_id="ORD-1", idempotency_key="key-1"))
    release = engine.execute(ReleaseInventory(order_id="ORD-1"))
    assert release.result.executed is True
    assert engine.state.inventory["SKU-1"] == 3

    confirm = engine.execute(ConfirmOrder(order_id="ORD-1"))
    assert confirm.result.executed is False
    assert confirm.result.outcome == OperationOutcome.PRECONDITION_FAILED
    assert engine.state.orders["ORD-1"].status == OrderStatus.PENDING
    assert engine.check_invariants() == []


def test_failed_payment_can_be_retried_and_confirmed() -> None:
    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 3}),
        payment_processor=IdempotentPaymentProcessor(),
    )

    report = engine.run_sequence(
        [
            ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1),
            ChargePayment(
                order_id="ORD-1",
                idempotency_key="key-fail-1",
                simulate_failure=True,
            ),
            RetryPayment(order_id="ORD-1"),
            ConfirmOrder(order_id="ORD-1"),
        ]
    )

    assert report.passed is True
    assert report.operation_history[1].result.outcome == OperationOutcome.PAYMENT_FAILED
    assert report.operation_history[2].result.outcome == OperationOutcome.SUCCEEDED
    assert report.final_state.orders["ORD-1"].status == OrderStatus.CONFIRMED
    assert [p.status for p in report.final_state.payments] == [
        PaymentStatus.FAILED,
        PaymentStatus.SUCCEEDED,
    ]


def test_engine_stops_immediately_on_violation_and_builds_structured_report() -> None:
    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 5}),
        payment_processor=BuggyPaymentProcessor(),
        scenario_name="stop_on_violation_test",
    )

    report = engine.run_sequence(
        [
            ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1),
            ChargePayment(
                order_id="ORD-1",
                idempotency_key="key-1",
                simulate_timeout=True,
            ),
            RetryPayment(order_id="ORD-1"),
            # This 4th operation must NOT execute because step 3 violated Invariant 2.
            ConfirmOrder(order_id="ORD-1"),
        ]
    )

    assert report.passed is False
    assert report.steps_executed == 3
    assert report.failure is not None
    assert report.failure.violated_invariant.invariant_name == "no_duplicate_order_charges"
    assert len(report.failure.operation_history) == 3
    assert report.final_state.orders["ORD-1"].status == OrderStatus.PENDING

    # Structured dictionary and formatted text contain all required report fields.
    failure_dict = report.failure.to_dict()
    assert failure_dict["scenario_name"] == "stop_on_violation_test"
    assert failure_dict["violated_invariant"]["invariant_name"] == "no_duplicate_order_charges"
    assert len(failure_dict["operation_sequence"]) == 3
    assert "payments" in failure_dict["final_state"]

    formatted = report.failure.format_report()
    assert "no_duplicate_order_charges" in formatted
    assert "ReserveInventory" in formatted
    assert "ChargePayment" in formatted
    assert "RetryPayment" in formatted

    # Calling execute() again after halting raises RuntimeError.
    with pytest.raises(RuntimeError, match="already halted"):
        engine.execute(CancelOrder(order_id="ORD-1"))


def test_engine_raises_invariant_violation_error_when_requested() -> None:
    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 5}),
        payment_processor=BuggyPaymentProcessor(),
    )
    engine.execute(ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1))
    engine.execute(
        ChargePayment(order_id="ORD-1", idempotency_key="key-1", simulate_timeout=True)
    )

    with pytest.raises(InvariantViolationError) as exc_info:
        engine.execute(RetryPayment(order_id="ORD-1"), raise_on_violation=True)

    assert exc_info.value.report.violated_invariant.invariant_name == (
        "no_duplicate_order_charges"
    )


def test_hypothesis_stateful_engine_passes_idempotent_scenario() -> None:
    result = run_scenario(
        idempotent_payment_scenario(),
        max_examples=80,
        stateful_step_count=30,
    )
    assert result.passed is True
    assert result.failure_report is None


def test_hypothesis_stateful_engine_passes_constrained_inventory_scenario() -> None:
    result = run_scenario(
        constrained_inventory_scenario(),
        max_examples=60,
        stateful_step_count=25,
    )
    assert result.passed is True
    assert result.failure_report is None


def test_run_scenario_with_same_seed_reproduces_identical_failing_sequence() -> None:
    first = run_scenario(
        buggy_timeout_payment_scenario(),
        max_examples=60,
        stateful_step_count=25,
        seed=42,
    )
    second = run_scenario(
        buggy_timeout_payment_scenario(),
        max_examples=60,
        stateful_step_count=25,
        seed=42,
    )

    assert first.passed is False
    assert second.passed is False
    assert first.failure_report is not None
    assert second.failure_report is not None
    assert first.seed == 42
    assert second.seed == 42
    assert first.max_examples == 60
    assert first.stateful_step_count == 25
    assert first.failure_report.operation_sequence == second.failure_report.operation_sequence
    assert first.failure_report.violated_invariant == second.failure_report.violated_invariant
    assert (
        first.failure_report.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )
    assert first.failure_report.all_violations == second.failure_report.all_violations
    assert first.failure_report.final_state == second.failure_report.final_state
    assert first.failure_report.to_dict() == second.failure_report.to_dict()


def test_run_scenario_defaults_keep_seed_none_and_validate_inputs() -> None:
    result = run_scenario(
        idempotent_payment_scenario(),
        max_examples=5,
        stateful_step_count=10,
        derandomize=True,
    )
    assert result.passed is True
    assert result.seed is None
    assert result.max_examples == 5
    assert result.stateful_step_count == 10

    with pytest.raises(ValueError, match="max_examples"):
        run_scenario(idempotent_payment_scenario(), max_examples=0)
    with pytest.raises(ValueError, match="max_examples"):
        run_scenario(idempotent_payment_scenario(), max_examples=-5)
    with pytest.raises(ValueError, match="max_examples"):
        run_scenario(idempotent_payment_scenario(), max_examples=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_examples"):
        run_scenario(idempotent_payment_scenario(), max_examples=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stateful_step_count"):
        run_scenario(idempotent_payment_scenario(), stateful_step_count=0)
    with pytest.raises(ValueError, match="stateful_step_count"):
        run_scenario(idempotent_payment_scenario(), stateful_step_count=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stateful_step_count"):
        run_scenario(idempotent_payment_scenario(), stateful_step_count=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        run_scenario(idempotent_payment_scenario(), seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        run_scenario(idempotent_payment_scenario(), seed=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="seed"):
        run_scenario(idempotent_payment_scenario(), seed="42")  # type: ignore[arg-type]
