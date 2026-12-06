"""Business invariant checks for InvariantForge.

Each invariant is implemented as a standalone, readable validation function that
accepts a ``SystemState`` and returns either ``None`` (invariant holds) or an
``InvariantViolation`` describing the exact violation.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from invariantforge.models import (
    OrderPaymentState,
    OrderStatus,
    PaymentRecord,
    PaymentStatus,
    ReservationStatus,
    SystemState,
)


@dataclass(frozen=True)
class InvariantViolation:
    """Structured description of a single invariant violation."""

    invariant_name: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the violation."""
        return {
            "invariant_name": self.invariant_name,
            "message": self.message,
            "details": dict(self.details),
        }


StateT = TypeVar("StateT")
InvariantCheck = Callable[[StateT], InvariantViolation | None]


def check_inventory_non_negative(state: SystemState) -> InvariantViolation | None:
    """Invariant 1: Inventory must never become negative."""
    negative_skus = {
        sku: qty for sku, qty in state.inventory.items() if qty < 0
    }
    if negative_skus:
        return InvariantViolation(
            invariant_name="inventory_non_negative",
            message=f"Inventory dropped below zero for SKU(s): {negative_skus}.",
            details={"negative_skus": negative_skus},
        )

    invalid_reservations = {
        res_id: res.quantity
        for res_id, res in state.reservations.items()
        if res.quantity <= 0
    }
    if invalid_reservations:
        return InvariantViolation(
            invariant_name="inventory_non_negative",
            message=(
                "Reservations must hold a positive quantity; found non-positive "
                f"reservations: {invalid_reservations}."
            ),
            details={"invalid_reservations": invalid_reservations},
        )

    return None


def check_no_duplicate_order_charges(state: SystemState) -> InvariantViolation | None:
    """Invariant 2: A single order must never be charged more than once."""
    settled_by_order: dict[str, list[PaymentRecord]] = defaultdict(list)
    for payment in state.payments:
        if payment.status in {PaymentStatus.SUCCEEDED, PaymentStatus.REFUNDED}:
            settled_by_order[payment.order_id].append(payment)

    for order_id, settled_payments in sorted(settled_by_order.items()):
        if len(settled_payments) > 1:
            payment_ids = [p.payment_id for p in settled_payments]
            idempotency_keys = [p.idempotency_key for p in settled_payments]
            total_charged_cents = sum(p.amount_cents for p in settled_payments)
            return InvariantViolation(
                invariant_name="no_duplicate_order_charges",
                message=(
                    f"Order {order_id} was charged {len(settled_payments)} times "
                    f"(payments: {payment_ids}, total: {total_charged_cents} cents)."
                ),
                details={
                    "order_id": order_id,
                    "charge_count": len(settled_payments),
                    "payment_ids": payment_ids,
                    "idempotency_keys": idempotency_keys,
                    "total_charged_cents": total_charged_cents,
                },
            )

    return None


def check_confirmed_orders_have_valid_reservation(
    state: SystemState,
) -> InvariantViolation | None:
    """Invariant 3: A confirmed order must have a valid inventory reservation."""
    for order_id, order in sorted(state.orders.items()):
        if order.status != OrderStatus.CONFIRMED and not order.confirmed:
            continue

        if order.reservation_id is None:
            return InvariantViolation(
                invariant_name="confirmed_order_has_valid_reservation",
                message=f"Confirmed order {order_id} has no reservation_id.",
                details={"order_id": order_id},
            )

        reservation = state.reservations.get(order.reservation_id)
        if reservation is None:
            return InvariantViolation(
                invariant_name="confirmed_order_has_valid_reservation",
                message=(
                    f"Confirmed order {order_id} references missing reservation "
                    f"{order.reservation_id}."
                ),
                details={
                    "order_id": order_id,
                    "reservation_id": order.reservation_id,
                },
            )

        if reservation.status != ReservationStatus.ACTIVE:
            return InvariantViolation(
                invariant_name="confirmed_order_has_valid_reservation",
                message=(
                    f"Confirmed order {order_id} references non-active reservation "
                    f"{reservation.reservation_id} (status: {reservation.status.value})."
                ),
                details={
                    "order_id": order_id,
                    "reservation_id": reservation.reservation_id,
                    "reservation_status": reservation.status.value,
                },
            )

        if (
            reservation.order_id != order.order_id
            or reservation.sku != order.sku
            or reservation.quantity != order.quantity
        ):
            return InvariantViolation(
                invariant_name="confirmed_order_has_valid_reservation",
                message=(
                    f"Confirmed order {order_id} does not match reservation "
                    f"{reservation.reservation_id}."
                ),
                details={
                    "order_id": order_id,
                    "order_sku": order.sku,
                    "order_quantity": order.quantity,
                    "reservation_id": reservation.reservation_id,
                    "reservation_order_id": reservation.order_id,
                    "reservation_sku": reservation.sku,
                    "reservation_quantity": reservation.quantity,
                },
            )

    return None


def check_cancelled_orders_not_confirmed(
    state: SystemState,
) -> InvariantViolation | None:
    """Invariant 4: A cancelled order must not remain confirmed."""
    for order_id, order in sorted(state.orders.items()):
        if order.status == OrderStatus.CANCELLED and order.confirmed:
            return InvariantViolation(
                invariant_name="cancelled_order_not_confirmed",
                message=(
                    f"Order {order_id} is CANCELLED but still marked confirmed=True."
                ),
                details={
                    "order_id": order_id,
                    "status": order.status.value,
                    "confirmed": order.confirmed,
                },
            )

        if order.confirmed and order.status != OrderStatus.CONFIRMED:
            return InvariantViolation(
                invariant_name="cancelled_order_not_confirmed",
                message=(
                    f"Order {order_id} is marked confirmed=True while status is "
                    f"{order.status.value}."
                ),
                details={
                    "order_id": order_id,
                    "status": order.status.value,
                    "confirmed": order.confirmed,
                },
            )

        if order.status == OrderStatus.CONFIRMED and not order.confirmed:
            return InvariantViolation(
                invariant_name="cancelled_order_not_confirmed",
                message=(
                    f"Order {order_id} has status CONFIRMED but confirmed=False."
                ),
                details={
                    "order_id": order_id,
                    "status": order.status.value,
                    "confirmed": order.confirmed,
                },
            )

    return None


def check_payment_and_order_state_consistency(
    state: SystemState,
) -> InvariantViolation | None:
    """Invariant 5: Payment and order states must remain consistent."""
    # Verify every payment record belongs to an existing order with a matching amount.
    for payment in state.payments:
        order = state.orders.get(payment.order_id)
        if order is None:
            return InvariantViolation(
                invariant_name="payment_and_order_state_consistency",
                message=(
                    f"Payment {payment.payment_id} references unknown order "
                    f"{payment.order_id}."
                ),
                details={
                    "payment_id": payment.payment_id,
                    "order_id": payment.order_id,
                },
            )
        if payment.amount_cents <= 0 or payment.amount_cents != order.amount_cents:
            return InvariantViolation(
                invariant_name="payment_and_order_state_consistency",
                message=(
                    f"Payment {payment.payment_id} amount ({payment.amount_cents}) "
                    f"does not match order {order.order_id} amount ({order.amount_cents})."
                ),
                details={
                    "payment_id": payment.payment_id,
                    "payment_amount_cents": payment.amount_cents,
                    "order_id": order.order_id,
                    "order_amount_cents": order.amount_cents,
                },
            )

    for order_id, order in sorted(state.orders.items()):
        order_payments = state.payments_for_order(order_id)
        succeeded = [p for p in order_payments if p.status == PaymentStatus.SUCCEEDED]
        refunded = [p for p in order_payments if p.status == PaymentStatus.REFUNDED]
        failed = [p for p in order_payments if p.status == PaymentStatus.FAILED]

        linked_payment: PaymentRecord | None = None
        if order.payment_id is not None:
            linked_payment = state.get_payment(order.payment_id)
            if linked_payment is None or linked_payment.order_id != order_id:
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"Order {order_id} references invalid payment_id "
                        f"{order.payment_id!r}."
                    ),
                    details={
                        "order_id": order_id,
                        "payment_id": order.payment_id,
                    },
                )

        # Consistency checks driven by OrderStatus
        if order.status == OrderStatus.CONFIRMED:
            if (
                order.payment_state != OrderPaymentState.PAID
                or linked_payment is None
                or linked_payment.status != PaymentStatus.SUCCEEDED
                or not succeeded
                or refunded
            ):
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"Confirmed order {order_id} must have PAID state and an "
                        f"active SUCCEEDED payment (payment_state={order.payment_state.value}, "
                        f"payment_id={order.payment_id})."
                    ),
                    details={
                        "order_id": order_id,
                        "order_status": order.status.value,
                        "payment_state": order.payment_state.value,
                        "payment_id": order.payment_id,
                    },
                )

        if order.status == OrderStatus.CANCELLED:
            if succeeded:
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"Cancelled order {order_id} still has unrefunded SUCCEEDED "
                        f"payment(s): {[p.payment_id for p in succeeded]}."
                    ),
                    details={
                        "order_id": order_id,
                        "unrefunded_payment_ids": [p.payment_id for p in succeeded],
                    },
                )
            if order.payment_state in {
                OrderPaymentState.PAID,
                OrderPaymentState.TIMEOUT_AMBIGUOUS,
            }:
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"Cancelled order {order_id} cannot have payment_state "
                        f"{order.payment_state.value}."
                    ),
                    details={
                        "order_id": order_id,
                        "payment_state": order.payment_state.value,
                    },
                )

        # Consistency checks driven by OrderPaymentState
        if order.payment_state == OrderPaymentState.UNPAID:
            if (
                succeeded
                or refunded
                or order.payment_id is not None
                or order.pending_idempotency_key is not None
            ):
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"UNPAID order {order_id} has inconsistent payment state "
                        f"(succeeded={len(succeeded)}, refunded={len(refunded)}, "
                        f"payment_id={order.payment_id})."
                    ),
                    details={"order_id": order_id},
                )

        elif order.payment_state == OrderPaymentState.PAID:
            if (
                linked_payment is None
                or linked_payment.status != PaymentStatus.SUCCEEDED
                or not succeeded
                or refunded
                or order.status == OrderStatus.CANCELLED
            ):
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"PAID order {order_id} does not match payment ledger "
                        f"(payment_id={order.payment_id}, status={order.status.value})."
                    ),
                    details={
                        "order_id": order_id,
                        "payment_id": order.payment_id,
                        "order_status": order.status.value,
                    },
                )

        elif order.payment_state == OrderPaymentState.TIMEOUT_AMBIGUOUS:
            if (
                order.status != OrderStatus.PENDING
                or order.pending_idempotency_key is None
                or order.payment_id is not None
            ):
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"TIMEOUT_AMBIGUOUS order {order_id} must be PENDING with "
                        f"pending_idempotency_key set and payment_id unset."
                    ),
                    details={
                        "order_id": order_id,
                        "order_status": order.status.value,
                        "pending_idempotency_key": order.pending_idempotency_key,
                        "payment_id": order.payment_id,
                    },
                )

        elif order.payment_state == OrderPaymentState.FAILED:
            if (
                succeeded
                or refunded
                or not failed
                or order.status == OrderStatus.CONFIRMED
            ):
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"FAILED payment state on order {order_id} conflicts with "
                        f"payment ledger or order status ({order.status.value})."
                    ),
                    details={
                        "order_id": order_id,
                        "order_status": order.status.value,
                        "succeeded_count": len(succeeded),
                        "failed_count": len(failed),
                    },
                )

        elif order.payment_state == OrderPaymentState.REFUNDED:
            if (
                succeeded
                or not refunded
                or order.status != OrderStatus.CANCELLED
            ):
                return InvariantViolation(
                    invariant_name="payment_and_order_state_consistency",
                    message=(
                        f"REFUNDED order {order_id} must be CANCELLED with at least "
                        f"one REFUNDED payment and no SUCCEEDED payments."
                    ),
                    details={
                        "order_id": order_id,
                        "order_status": order.status.value,
                        "succeeded_count": len(succeeded),
                        "refunded_count": len(refunded),
                    },
                )

    return None


DEFAULT_INVARIANTS: tuple[InvariantCheck[SystemState], ...] = (
    check_inventory_non_negative,
    check_no_duplicate_order_charges,
    check_confirmed_orders_have_valid_reservation,
    check_cancelled_orders_not_confirmed,
    check_payment_and_order_state_consistency,
)


def check_all_invariants(
    state: StateT,
    invariants: Sequence[InvariantCheck[StateT]] = DEFAULT_INVARIANTS,  # type: ignore[assignment]
) -> list[InvariantViolation]:
    """Run all configured invariant checks against ``state`` and return violations."""
    violations: list[InvariantViolation] = []
    for invariant_check in invariants:
        violation = invariant_check(state)
        if violation is not None:
            violations.append(violation)
    return violations
