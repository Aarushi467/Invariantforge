"""Core domain models for InvariantForge's simulated e-commerce system.

This module defines the typed state representations (inventory, reservations,
orders, payment records, and overall system state) without embedding test
harness or invariant-checking logic.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class OrderStatus(StrEnum):
    """Lifecycle status of an order."""

    PENDING = "PENDING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"


class ReservationStatus(StrEnum):
    """Lifecycle status of an inventory reservation."""

    ACTIVE = "ACTIVE"
    RELEASED = "RELEASED"


class PaymentStatus(StrEnum):
    """Status of a recorded payment attempt in the payment ledger."""

    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    REFUNDED = "REFUNDED"


class OrderPaymentState(StrEnum):
    """Payment state as observed by the order service."""

    UNPAID = "UNPAID"
    TIMEOUT_AMBIGUOUS = "TIMEOUT_AMBIGUOUS"
    FAILED = "FAILED"
    PAID = "PAID"
    REFUNDED = "REFUNDED"


@dataclass
class Reservation:
    """An inventory reservation associated with an order."""

    reservation_id: str
    order_id: str
    sku: str
    quantity: int
    status: ReservationStatus = ReservationStatus.ACTIVE

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "reservation_id": self.reservation_id,
            "order_id": self.order_id,
            "sku": self.sku,
            "quantity": self.quantity,
            "status": self.status.value,
        }


@dataclass
class PaymentRecord:
    """An individual payment attempt stored in the payment ledger."""

    payment_id: str
    order_id: str
    amount_cents: int
    idempotency_key: str
    status: PaymentStatus
    attempt: int = 1

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "payment_id": self.payment_id,
            "order_id": self.order_id,
            "amount_cents": self.amount_cents,
            "idempotency_key": self.idempotency_key,
            "status": self.status.value,
            "attempt": self.attempt,
        }


@dataclass
class Order:
    """An order in the simulated e-commerce system."""

    order_id: str
    sku: str
    quantity: int
    amount_cents: int
    status: OrderStatus = OrderStatus.PENDING
    confirmed: bool = False
    reservation_id: str | None = None
    payment_id: str | None = None
    payment_state: OrderPaymentState = OrderPaymentState.UNPAID
    pending_idempotency_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        return {
            "order_id": self.order_id,
            "sku": self.sku,
            "quantity": self.quantity,
            "amount_cents": self.amount_cents,
            "status": self.status.value,
            "confirmed": self.confirmed,
            "reservation_id": self.reservation_id,
            "payment_id": self.payment_id,
            "payment_state": self.payment_state.value,
            "pending_idempotency_key": self.pending_idempotency_key,
        }


@dataclass
class SystemState:
    """Complete mutable state of the simulated e-commerce system."""

    inventory: dict[str, int] = field(default_factory=dict)
    orders: dict[str, Order] = field(default_factory=dict)
    reservations: dict[str, Reservation] = field(default_factory=dict)
    payments: list[PaymentRecord] = field(default_factory=list)
    idempotency_keys: dict[str, str] = field(default_factory=dict)
    _reservation_seq: int = 0
    _payment_seq: int = 0

    def next_reservation_id(self) -> str:
        """Allocate the next sequential reservation identifier."""
        self._reservation_seq += 1
        return f"RES-{self._reservation_seq}"

    def next_payment_id(self) -> str:
        """Allocate the next sequential payment identifier."""
        self._payment_seq += 1
        return f"PAY-{self._payment_seq}"

    def payments_for_order(self, order_id: str) -> list[PaymentRecord]:
        """Return all payment records associated with the given order."""
        return [record for record in self.payments if record.order_id == order_id]

    def get_payment(self, payment_id: str) -> PaymentRecord | None:
        """Look up a payment record by its identifier."""
        for record in self.payments:
            if record.payment_id == payment_id:
                return record
        return None

    def snapshot(self) -> SystemState:
        """Create an isolated deep copy of the current system state."""
        return deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        """Return a structured, serializable snapshot of the system state."""
        return {
            "inventory": dict(self.inventory),
            "orders": {
                order_id: order.to_dict()
                for order_id, order in sorted(self.orders.items())
            },
            "reservations": {
                res_id: res.to_dict()
                for res_id, res in sorted(self.reservations.items())
            },
            "payments": [payment.to_dict() for payment in self.payments],
            "idempotency_keys": dict(sorted(self.idempotency_keys.items())),
        }
