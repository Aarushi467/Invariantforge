"""Unit tests for each standalone business invariant check."""

from __future__ import annotations

from invariantforge.invariants import (
    check_all_invariants,
    check_cancelled_orders_not_confirmed,
    check_confirmed_orders_have_valid_reservation,
    check_inventory_non_negative,
    check_no_duplicate_order_charges,
    check_payment_and_order_state_consistency,
)
from invariantforge.models import (
    Order,
    OrderPaymentState,
    OrderStatus,
    PaymentRecord,
    PaymentStatus,
    Reservation,
    ReservationStatus,
    SystemState,
)


def _build_valid_confirmed_state() -> SystemState:
    state = SystemState(inventory={"SKU-1": 3})
    state.reservations["RES-1"] = Reservation(
        reservation_id="RES-1",
        order_id="ORD-1",
        sku="SKU-1",
        quantity=2,
        status=ReservationStatus.ACTIVE,
    )
    state.orders["ORD-1"] = Order(
        order_id="ORD-1",
        sku="SKU-1",
        quantity=2,
        amount_cents=2000,
        status=OrderStatus.CONFIRMED,
        confirmed=True,
        reservation_id="RES-1",
        payment_id="PAY-1",
        payment_state=OrderPaymentState.PAID,
    )
    state.payments.append(
        PaymentRecord(
            payment_id="PAY-1",
            order_id="ORD-1",
            amount_cents=2000,
            idempotency_key="key-1",
            status=PaymentStatus.SUCCEEDED,
            attempt=1,
        )
    )
    return state


def test_all_invariants_pass_on_valid_confirmed_state() -> None:
    state = _build_valid_confirmed_state()
    assert check_all_invariants(state) == []


def test_inventory_non_negative_detects_negative_stock() -> None:
    state = SystemState(inventory={"SKU-1": -1})
    violation = check_inventory_non_negative(state)
    assert violation is not None
    assert violation.invariant_name == "inventory_non_negative"
    assert violation.details["negative_skus"] == {"SKU-1": -1}


def test_inventory_non_negative_detects_non_positive_reservation() -> None:
    state = SystemState(inventory={"SKU-1": 5})
    state.reservations["RES-1"] = Reservation(
        reservation_id="RES-1",
        order_id="ORD-1",
        sku="SKU-1",
        quantity=0,
        status=ReservationStatus.ACTIVE,
    )
    violation = check_inventory_non_negative(state)
    assert violation is not None
    assert violation.invariant_name == "inventory_non_negative"


def test_no_duplicate_order_charges_detects_double_succeeded_payment() -> None:
    state = _build_valid_confirmed_state()
    state.payments.append(
        PaymentRecord(
            payment_id="PAY-2",
            order_id="ORD-1",
            amount_cents=2000,
            idempotency_key="key-1",
            status=PaymentStatus.SUCCEEDED,
            attempt=2,
        )
    )
    violation = check_no_duplicate_order_charges(state)
    assert violation is not None
    assert violation.invariant_name == "no_duplicate_order_charges"
    assert violation.details["order_id"] == "ORD-1"
    assert violation.details["charge_count"] == 2
    assert violation.details["payment_ids"] == ["PAY-1", "PAY-2"]


def test_no_duplicate_order_charges_allows_failed_then_succeeded() -> None:
    state = _build_valid_confirmed_state()
    state.payments.insert(
        0,
        PaymentRecord(
            payment_id="PAY-0",
            order_id="ORD-1",
            amount_cents=2000,
            idempotency_key="key-0",
            status=PaymentStatus.FAILED,
            attempt=1,
        ),
    )
    assert check_no_duplicate_order_charges(state) is None


def test_confirmed_order_must_have_active_reservation() -> None:
    state = _build_valid_confirmed_state()
    state.reservations["RES-1"].status = ReservationStatus.RELEASED
    violation = check_confirmed_orders_have_valid_reservation(state)
    assert violation is not None
    assert violation.invariant_name == "confirmed_order_has_valid_reservation"
    assert violation.details["reservation_status"] == "RELEASED"


def test_confirmed_order_with_missing_reservation_fails() -> None:
    state = _build_valid_confirmed_state()
    del state.reservations["RES-1"]
    violation = check_confirmed_orders_have_valid_reservation(state)
    assert violation is not None
    assert violation.invariant_name == "confirmed_order_has_valid_reservation"


def test_cancelled_order_remaining_confirmed_fails() -> None:
    state = _build_valid_confirmed_state()
    state.orders["ORD-1"].status = OrderStatus.CANCELLED
    # Simulate a bug that forgot to clear confirmation state on cancel.
    state.orders["ORD-1"].confirmed = True
    violation = check_cancelled_orders_not_confirmed(state)
    assert violation is not None
    assert violation.invariant_name == "cancelled_order_not_confirmed"
    assert violation.details["order_id"] == "ORD-1"


def test_payment_and_order_consistency_catches_unpaid_confirmed_order() -> None:
    state = _build_valid_confirmed_state()
    state.orders["ORD-1"].payment_state = OrderPaymentState.UNPAID
    state.orders["ORD-1"].payment_id = None
    state.payments.clear()
    violation = check_payment_and_order_state_consistency(state)
    assert violation is not None
    assert violation.invariant_name == "payment_and_order_state_consistency"


def test_payment_and_order_consistency_catches_cancelled_order_with_unrefunded_charge() -> None:
    state = _build_valid_confirmed_state()
    state.orders["ORD-1"].status = OrderStatus.CANCELLED
    state.orders["ORD-1"].confirmed = False
    state.orders["ORD-1"].payment_state = OrderPaymentState.REFUNDED
    # Payment record was never actually marked REFUNDED.
    violation = check_payment_and_order_state_consistency(state)
    assert violation is not None
    assert violation.invariant_name == "payment_and_order_state_consistency"
    assert violation.details["unrefunded_payment_ids"] == ["PAY-1"]


def test_payment_and_order_consistency_catches_orphan_payment() -> None:
    state = SystemState(inventory={"SKU-1": 5})
    state.payments.append(
        PaymentRecord(
            payment_id="PAY-ORPHAN",
            order_id="ORD-MISSING",
            amount_cents=1000,
            idempotency_key="key-x",
            status=PaymentStatus.SUCCEEDED,
            attempt=1,
        )
    )
    violation = check_payment_and_order_state_consistency(state)
    assert violation is not None
    assert violation.invariant_name == "payment_and_order_state_consistency"
    assert violation.details["payment_id"] == "PAY-ORPHAN"
