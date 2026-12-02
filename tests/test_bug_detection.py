"""Bug-detection demonstration tests for InvariantForge.

Demonstrates:
1. Automatic discovery of the ambiguous-timeout retry double-charge bug using
   Hypothesis stateful testing against ``BuggyPaymentProcessor``.
2. Deterministic reproduction of the discovered failing trace.
3. Verification that ``IdempotentPaymentProcessor`` prevents the duplicate
   charge on both the exact failing trace and broad Hypothesis exploration.
"""

from __future__ import annotations

from invariantforge.models import OrderPaymentState, OrderStatus, PaymentStatus
from invariantforge.operations import (
    ChargePayment,
    ConfirmOrder,
    OperationOutcome,
    ReserveInventory,
    RetryPayment,
)
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    idempotent_payment_scenario,
    replay_sequence_for_scenario,
    run_scenario,
)


def test_hypothesis_discovers_buggy_timeout_double_charge_and_reproduces_it() -> None:
    buggy_scenario = buggy_timeout_payment_scenario()
    fixed_scenario = idempotent_payment_scenario()

    # Step 1: Let Hypothesis automatically explore operation sequences against
    # the buggy payment implementation and detect the duplicate charge.
    stateful_result = run_scenario(
        buggy_scenario,
        max_examples=80,
        stateful_step_count=25,
    )

    assert stateful_result.passed is False
    report = stateful_result.failure_report
    assert report is not None
    assert report.violated_invariant.invariant_name == "no_duplicate_order_charges"

    offending_order_id = report.violated_invariant.details["order_id"]
    offending_payments = report.final_state.payments_for_order(offending_order_id)
    succeeded_charges = [
        p for p in offending_payments if p.status == PaymentStatus.SUCCEEDED
    ]
    assert len(succeeded_charges) == 2

    # Confirm the failure trace includes an ambiguous timeout followed by a retry.
    outcomes = [entry.result.outcome for entry in report.operation_history]
    assert OperationOutcome.AMBIGUOUS_TIMEOUT in outcomes
    assert isinstance(report.operation_history[-1].operation, RetryPayment)

    # Step 2: Replay the exact Hypothesis-discovered sequence deterministically
    # against the buggy system to prove the trace is 100% reproducible.
    discovered_sequence = report.operation_sequence
    buggy_replay = replay_sequence_for_scenario(buggy_scenario, discovered_sequence)
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )
    assert buggy_replay.steps_executed == len(discovered_sequence)

    # Step 3: Replay the exact same discovered sequence against the idempotent
    # implementation and confirm that all invariants hold.
    fixed_replay = replay_sequence_for_scenario(fixed_scenario, discovered_sequence)
    assert fixed_replay.passed is True
    assert fixed_replay.failure is None
    fixed_payments = fixed_replay.final_state.payments_for_order(offending_order_id)
    fixed_succeeded = [
        p for p in fixed_payments if p.status == PaymentStatus.SUCCEEDED
    ]
    assert len(fixed_succeeded) == 1


def test_deterministic_timeout_retry_comparison_buggy_vs_idempotent() -> None:
    sequence = [
        ReserveInventory(order_id="ORD-1", sku="SKU-WIDGET", quantity=1, unit_price_cents=2500),
        ChargePayment(
            order_id="ORD-1",
            idempotency_key="idem-ord-1",
            simulate_timeout=True,
        ),
        RetryPayment(order_id="ORD-1"),
        ConfirmOrder(order_id="ORD-1"),
    ]

    # Buggy processor charges twice on step 3 and halts before step 4.
    buggy_report = replay_sequence_for_scenario(
        buggy_timeout_payment_scenario(),
        sequence,
    )
    assert buggy_report.passed is False
    assert buggy_report.steps_executed == 3
    assert buggy_report.failure is not None
    assert (
        buggy_report.failure.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )
    assert len(buggy_report.final_state.payments_for_order("ORD-1")) == 2

    # Idempotent processor replays the already-committed charge and confirms cleanly.
    fixed_report = replay_sequence_for_scenario(
        idempotent_payment_scenario(),
        sequence,
    )
    assert fixed_report.passed is True
    assert fixed_report.steps_executed == 4
    assert fixed_report.operation_history[1].result.outcome == (
        OperationOutcome.AMBIGUOUS_TIMEOUT
    )
    assert fixed_report.operation_history[2].result.outcome == (
        OperationOutcome.IDEMPOTENT_REPLAY
    )
    order = fixed_report.final_state.orders["ORD-1"]
    assert order.status == OrderStatus.CONFIRMED
    assert order.confirmed is True
    assert order.payment_state == OrderPaymentState.PAID
    assert len(fixed_report.final_state.payments_for_order("ORD-1")) == 1


def test_idempotent_processor_survives_repeated_timeouts_without_double_charge() -> None:
    sequence = [
        ReserveInventory(order_id="ORD-1", sku="SKU-WIDGET", quantity=2, unit_price_cents=1000),
        ChargePayment(
            order_id="ORD-1",
            idempotency_key="idem-retry-storm",
            simulate_timeout=True,
        ),
        RetryPayment(order_id="ORD-1", simulate_timeout=True),
        RetryPayment(order_id="ORD-1", simulate_timeout=True),
        RetryPayment(order_id="ORD-1", simulate_timeout=False),
        ConfirmOrder(order_id="ORD-1"),
    ]

    report = replay_sequence_for_scenario(idempotent_payment_scenario(), sequence)
    assert report.passed is True
    assert report.steps_executed == 6
    payments = report.final_state.payments_for_order("ORD-1")
    assert len(payments) == 1
    assert payments[0].status == PaymentStatus.SUCCEEDED
    assert report.final_state.orders["ORD-1"].payment_id == payments[0].payment_id
    assert report.final_state.orders["ORD-1"].status == OrderStatus.CONFIRMED


def test_idempotent_implementation_passes_extended_hypothesis_exploration() -> None:
    result = run_scenario(
        idempotent_payment_scenario(),
        max_examples=120,
        stateful_step_count=35,
    )
    assert result.passed is True
    assert result.failure_report is None
