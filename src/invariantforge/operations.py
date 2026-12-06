"""Operations and payment processors for the simulated e-commerce system.

Each operation is represented as an immutable command dataclass with explicit
precondition checks and state-transition effects. Payment execution is separated
behind the ``PaymentProcessor`` protocol so buggy and idempotent implementations
can be swapped cleanly under the exact same system rules.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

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


class OperationOutcome(StrEnum):
    """Structured outcome produced when an operation is attempted."""

    SUCCEEDED = "SUCCEEDED"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    PAYMENT_FAILED = "PAYMENT_FAILED"
    AMBIGUOUS_TIMEOUT = "AMBIGUOUS_TIMEOUT"
    IDEMPOTENT_REPLAY = "IDEMPOTENT_REPLAY"


@dataclass(frozen=True)
class OperationResult:
    """Result returned after attempting to execute an operation.

    ``outcome`` accepts any ``StrEnum`` (such as ``GenericOutcome`` for custom
    domain adapters or ``OperationOutcome`` for the built-in e-commerce domain)
    so outcomes remain structured, typed, and JSON-serializable via ``.value``.
    """

    executed: bool
    outcome: StrEnum
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the result."""
        return {
            "executed": self.executed,
            "outcome": self.outcome.value,
            "message": self.message,
            "details": dict(self.details),
        }


# ---------------------------------------------------------------------------
# Operation command dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReserveInventory:
    """Create a pending order and reserve inventory for the requested SKU."""

    order_id: str
    sku: str
    quantity: int
    unit_price_cents: int = 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "ReserveInventory",
            "order_id": self.order_id,
            "sku": self.sku,
            "quantity": self.quantity,
            "unit_price_cents": self.unit_price_cents,
        }


@dataclass(frozen=True)
class ReleaseInventory:
    """Release an active inventory reservation for an unconfirmed order."""

    order_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "ReleaseInventory",
            "order_id": self.order_id,
        }


@dataclass(frozen=True)
class ChargePayment:
    """Attempt the initial payment charge for an unpaid pending order."""

    order_id: str
    idempotency_key: str
    simulate_timeout: bool = False
    simulate_failure: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "ChargePayment",
            "order_id": self.order_id,
            "idempotency_key": self.idempotency_key,
            "simulate_timeout": self.simulate_timeout,
            "simulate_failure": self.simulate_failure,
        }


@dataclass(frozen=True)
class RetryPayment:
    """Retry payment for a pending order after a timeout or payment failure."""

    order_id: str
    idempotency_key: str | None = None
    simulate_timeout: bool = False
    simulate_failure: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "RetryPayment",
            "order_id": self.order_id,
            "idempotency_key": self.idempotency_key,
            "simulate_timeout": self.simulate_timeout,
            "simulate_failure": self.simulate_failure,
        }


@dataclass(frozen=True)
class ConfirmOrder:
    """Confirm a paid pending order that still holds an active reservation."""

    order_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "ConfirmOrder",
            "order_id": self.order_id,
        }


@dataclass(frozen=True)
class CancelOrder:
    """Cancel an order, releasing active stock and refunding settled charges."""

    order_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "CancelOrder",
            "order_id": self.order_id,
        }


Operation = (
    ReserveInventory
    | ReleaseInventory
    | ChargePayment
    | RetryPayment
    | ConfirmOrder
    | CancelOrder
)


def _require_str(data: Mapping[str, Any], field_name: str, op_name: str) -> str:
    if field_name not in data:
        raise ValueError(f"{op_name} is missing required field {field_name!r}.")
    value = data[field_name]
    if not isinstance(value, str):
        raise ValueError(
            f"{op_name}.{field_name} must be a str, got {type(value).__name__}."
        )
    return value


def _require_optional_str(
    data: Mapping[str, Any],
    field_name: str,
    op_name: str,
) -> str | None:
    if field_name not in data:
        raise ValueError(f"{op_name} is missing required field {field_name!r}.")
    value = data[field_name]
    if value is not None and not isinstance(value, str):
        raise ValueError(
            f"{op_name}.{field_name} must be a str or None, got {type(value).__name__}."
        )
    return value


def _require_int(data: Mapping[str, Any], field_name: str, op_name: str) -> int:
    if field_name not in data:
        raise ValueError(f"{op_name} is missing required field {field_name!r}.")
    value = data[field_name]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"{op_name}.{field_name} must be an int, got {type(value).__name__}."
        )
    return value


def _require_bool(data: Mapping[str, Any], field_name: str, op_name: str) -> bool:
    if field_name not in data:
        raise ValueError(f"{op_name} is missing required field {field_name!r}.")
    value = data[field_name]
    if not isinstance(value, bool):
        raise ValueError(
            f"{op_name}.{field_name} must be a bool, got {type(value).__name__}."
        )
    return value


def _check_exact_keys(
    data: Mapping[str, Any],
    expected_keys: frozenset[str],
    op_name: str,
) -> None:
    actual_keys = frozenset(data.keys())
    missing = sorted(expected_keys - actual_keys)
    if missing:
        raise ValueError(f"{op_name} is missing required field(s): {missing}.")
    unexpected = sorted(actual_keys - expected_keys)
    if unexpected:
        raise ValueError(f"{op_name} has unexpected field(s): {unexpected}.")


def operation_from_dict(data: Mapping[str, Any]) -> Operation:
    """Strictly deserialize a dictionary produced by ``Operation.to_dict()``.

    Supports all six modeled operations and preserves every field exactly.
    Raises ``ValueError`` for non-mapping inputs, unknown operation types,
    missing or unexpected fields, or invalid field types.
    """
    if not isinstance(data, Mapping):
        raise ValueError(
            f"Operation payload must be a mapping, got {type(data).__name__}."
        )
    if "operation" not in data:
        raise ValueError("Operation payload is missing required field 'operation'.")

    op_name = data["operation"]
    if not isinstance(op_name, str):
        raise ValueError(
            f"Field 'operation' must be a str, got {type(op_name).__name__}."
        )

    if op_name == "ReserveInventory":
        _check_exact_keys(
            data,
            frozenset({"operation", "order_id", "sku", "quantity", "unit_price_cents"}),
            op_name,
        )
        return ReserveInventory(
            order_id=_require_str(data, "order_id", op_name),
            sku=_require_str(data, "sku", op_name),
            quantity=_require_int(data, "quantity", op_name),
            unit_price_cents=_require_int(data, "unit_price_cents", op_name),
        )

    if op_name == "ReleaseInventory":
        _check_exact_keys(data, frozenset({"operation", "order_id"}), op_name)
        return ReleaseInventory(order_id=_require_str(data, "order_id", op_name))

    if op_name == "ChargePayment":
        _check_exact_keys(
            data,
            frozenset(
                {
                    "operation",
                    "order_id",
                    "idempotency_key",
                    "simulate_timeout",
                    "simulate_failure",
                }
            ),
            op_name,
        )
        return ChargePayment(
            order_id=_require_str(data, "order_id", op_name),
            idempotency_key=_require_str(data, "idempotency_key", op_name),
            simulate_timeout=_require_bool(data, "simulate_timeout", op_name),
            simulate_failure=_require_bool(data, "simulate_failure", op_name),
        )

    if op_name == "RetryPayment":
        _check_exact_keys(
            data,
            frozenset(
                {
                    "operation",
                    "order_id",
                    "idempotency_key",
                    "simulate_timeout",
                    "simulate_failure",
                }
            ),
            op_name,
        )
        return RetryPayment(
            order_id=_require_str(data, "order_id", op_name),
            idempotency_key=_require_optional_str(data, "idempotency_key", op_name),
            simulate_timeout=_require_bool(data, "simulate_timeout", op_name),
            simulate_failure=_require_bool(data, "simulate_failure", op_name),
        )

    if op_name == "ConfirmOrder":
        _check_exact_keys(data, frozenset({"operation", "order_id"}), op_name)
        return ConfirmOrder(order_id=_require_str(data, "order_id", op_name))

    if op_name == "CancelOrder":
        _check_exact_keys(data, frozenset({"operation", "order_id"}), op_name)
        return CancelOrder(order_id=_require_str(data, "order_id", op_name))

    raise ValueError(f"Unknown operation type: {op_name!r}.")


# ---------------------------------------------------------------------------
# Payment processor implementations
# ---------------------------------------------------------------------------


class PaymentProcessor(Protocol):
    """Protocol for payment charge execution strategies."""

    name: str

    def process_payment(
        self,
        state: SystemState,
        order: Order,
        idempotency_key: str,
        *,
        simulate_timeout: bool = False,
        simulate_failure: bool = False,
    ) -> OperationResult:
        """Process a payment request for ``order`` and update ``state``."""
        ...


class BuggyPaymentProcessor:
    """Deliberately buggy payment processor that ignores idempotency keys.

    When ``simulate_timeout=True``, the payment commits internally in
    ``state.payments`` as ``SUCCEEDED``, but the response is lost so the order
    remains in ``TIMEOUT_AMBIGUOUS`` without an acknowledged ``payment_id``.
    When the client retries, this processor ignores ``idempotency_key`` and
    creates a second ``SUCCEEDED`` charge for the same order.
    """

    name: str = "buggy_no_idempotency"

    def process_payment(
        self,
        state: SystemState,
        order: Order,
        idempotency_key: str,
        *,
        simulate_timeout: bool = False,
        simulate_failure: bool = False,
    ) -> OperationResult:
        attempt = len(state.payments_for_order(order.order_id)) + 1

        if simulate_failure:
            record = PaymentRecord(
                payment_id=state.next_payment_id(),
                order_id=order.order_id,
                amount_cents=order.amount_cents,
                idempotency_key=idempotency_key,
                status=PaymentStatus.FAILED,
                attempt=attempt,
            )
            state.payments.append(record)
            order.payment_state = OrderPaymentState.FAILED
            order.pending_idempotency_key = None
            return OperationResult(
                executed=True,
                outcome=OperationOutcome.PAYMENT_FAILED,
                message=f"Payment {record.payment_id} failed for order {order.order_id}.",
                details={"payment_id": record.payment_id, "attempt": attempt},
            )

        # Bug: always creates a brand-new charge without checking idempotency_key.
        record = PaymentRecord(
            payment_id=state.next_payment_id(),
            order_id=order.order_id,
            amount_cents=order.amount_cents,
            idempotency_key=idempotency_key,
            status=PaymentStatus.SUCCEEDED,
            attempt=attempt,
        )
        state.payments.append(record)

        if simulate_timeout:
            # Payment succeeded internally, but the response back to the caller was lost.
            order.payment_state = OrderPaymentState.TIMEOUT_AMBIGUOUS
            order.pending_idempotency_key = idempotency_key
            return OperationResult(
                executed=True,
                outcome=OperationOutcome.AMBIGUOUS_TIMEOUT,
                message=(
                    f"Payment request timed out for order {order.order_id}; "
                    f"response lost after internal commit ({record.payment_id})."
                ),
                details={
                    "idempotency_key": idempotency_key,
                    "internal_payment_id": record.payment_id,
                    "attempt": attempt,
                },
            )

        order.payment_id = record.payment_id
        order.payment_state = OrderPaymentState.PAID
        order.pending_idempotency_key = None
        return OperationResult(
            executed=True,
            outcome=OperationOutcome.SUCCEEDED,
            message=f"Charged order {order.order_id} with payment {record.payment_id}.",
            details={
                "payment_id": record.payment_id,
                "idempotency_key": idempotency_key,
                "attempt": attempt,
            },
        )


class IdempotentPaymentProcessor:
    """Corrected payment processor that deduplicates charges via idempotency keys.

    Every finalized payment attempt is indexed in ``state.idempotency_keys``.
    If a previous request committed internally before timing out, a retry with
    the same ``idempotency_key`` replays the stored payment record instead of
    charging the order a second time.
    """

    name: str = "idempotent"

    def process_payment(
        self,
        state: SystemState,
        order: Order,
        idempotency_key: str,
        *,
        simulate_timeout: bool = False,
        simulate_failure: bool = False,
    ) -> OperationResult:
        existing_payment_id = state.idempotency_keys.get(idempotency_key)
        if existing_payment_id is not None:
            existing_record = state.get_payment(existing_payment_id)
            if existing_record is None:
                raise RuntimeError(
                    f"Idempotency key {idempotency_key!r} points to missing "
                    f"payment record {existing_payment_id!r}."
                )
            if existing_record.order_id != order.order_id:
                return OperationResult(
                    executed=False,
                    outcome=OperationOutcome.PRECONDITION_FAILED,
                    message=(
                        f"Idempotency key {idempotency_key!r} already belongs to "
                        f"order {existing_record.order_id}, not {order.order_id}."
                    ),
                )

            if existing_record.status == PaymentStatus.SUCCEEDED:
                if simulate_timeout:
                    order.payment_state = OrderPaymentState.TIMEOUT_AMBIGUOUS
                    order.pending_idempotency_key = idempotency_key
                    return OperationResult(
                        executed=True,
                        outcome=OperationOutcome.AMBIGUOUS_TIMEOUT,
                        message=(
                            f"Idempotent retry timed out again for order {order.order_id}; "
                            f"no duplicate charge created ({existing_record.payment_id})."
                        ),
                        details={
                            "idempotency_key": idempotency_key,
                            "replayed_payment_id": existing_record.payment_id,
                        },
                    )

                order.payment_id = existing_record.payment_id
                order.payment_state = OrderPaymentState.PAID
                order.pending_idempotency_key = None
                return OperationResult(
                    executed=True,
                    outcome=OperationOutcome.IDEMPOTENT_REPLAY,
                    message=(
                        f"Replayed existing payment {existing_record.payment_id} for "
                        f"order {order.order_id} using key {idempotency_key!r}."
                    ),
                    details={
                        "payment_id": existing_record.payment_id,
                        "idempotency_key": idempotency_key,
                    },
                )

            # Existing record failed or was refunded; return without re-charging.
            return OperationResult(
                executed=True,
                outcome=OperationOutcome.IDEMPOTENT_REPLAY,
                message=(
                    f"Replayed non-succeeded payment {existing_record.payment_id} "
                    f"({existing_record.status.value}) for key {idempotency_key!r}."
                ),
                details={
                    "payment_id": existing_record.payment_id,
                    "status": existing_record.status.value,
                    "idempotency_key": idempotency_key,
                },
            )

        attempt = len(state.payments_for_order(order.order_id)) + 1

        if simulate_failure:
            record = PaymentRecord(
                payment_id=state.next_payment_id(),
                order_id=order.order_id,
                amount_cents=order.amount_cents,
                idempotency_key=idempotency_key,
                status=PaymentStatus.FAILED,
                attempt=attempt,
            )
            state.payments.append(record)
            state.idempotency_keys[idempotency_key] = record.payment_id
            order.payment_state = OrderPaymentState.FAILED
            order.pending_idempotency_key = None
            return OperationResult(
                executed=True,
                outcome=OperationOutcome.PAYMENT_FAILED,
                message=f"Payment {record.payment_id} failed for order {order.order_id}.",
                details={"payment_id": record.payment_id, "attempt": attempt},
            )

        record = PaymentRecord(
            payment_id=state.next_payment_id(),
            order_id=order.order_id,
            amount_cents=order.amount_cents,
            idempotency_key=idempotency_key,
            status=PaymentStatus.SUCCEEDED,
            attempt=attempt,
        )
        state.payments.append(record)
        state.idempotency_keys[idempotency_key] = record.payment_id

        if simulate_timeout:
            order.payment_state = OrderPaymentState.TIMEOUT_AMBIGUOUS
            order.pending_idempotency_key = idempotency_key
            return OperationResult(
                executed=True,
                outcome=OperationOutcome.AMBIGUOUS_TIMEOUT,
                message=(
                    f"Payment request timed out for order {order.order_id}; "
                    f"idempotency key {idempotency_key!r} recorded for {record.payment_id}."
                ),
                details={
                    "idempotency_key": idempotency_key,
                    "internal_payment_id": record.payment_id,
                    "attempt": attempt,
                },
            )

        order.payment_id = record.payment_id
        order.payment_state = OrderPaymentState.PAID
        order.pending_idempotency_key = None
        return OperationResult(
            executed=True,
            outcome=OperationOutcome.SUCCEEDED,
            message=f"Charged order {order.order_id} with payment {record.payment_id}.",
            details={
                "payment_id": record.payment_id,
                "idempotency_key": idempotency_key,
                "attempt": attempt,
            },
        )


# ---------------------------------------------------------------------------
# Preconditions and operation execution
# ---------------------------------------------------------------------------


def _get_active_reservation(state: SystemState, order: Order) -> Reservation | None:
    if order.reservation_id is None:
        return None
    reservation = state.reservations.get(order.reservation_id)
    if reservation is None or reservation.status != ReservationStatus.ACTIVE:
        return None
    return reservation


def check_preconditions(state: SystemState, operation: Operation) -> str | None:
    """Validate explicit preconditions for ``operation`` against ``state``.

    Returns ``None`` if all preconditions are satisfied, or a human-readable
    reason explaining why the operation cannot be applied.
    """
    if isinstance(operation, ReserveInventory):
        if not operation.order_id:
            return "order_id must be non-empty."
        if operation.order_id in state.orders:
            return f"Order {operation.order_id} already exists."
        if operation.sku not in state.inventory:
            return f"Unknown SKU {operation.sku!r}."
        if operation.quantity <= 0:
            return f"Quantity must be positive, got {operation.quantity}."
        if operation.unit_price_cents <= 0:
            return f"Unit price must be positive, got {operation.unit_price_cents}."
        available = state.inventory[operation.sku]
        if available < operation.quantity:
            return (
                f"Insufficient inventory for SKU {operation.sku!r}: "
                f"requested {operation.quantity}, available {available}."
            )
        return None

    if isinstance(operation, ReleaseInventory):
        order = state.orders.get(operation.order_id)
        if order is None:
            return f"Order {operation.order_id} does not exist."
        if order.status == OrderStatus.CONFIRMED or order.confirmed:
            return f"Cannot release inventory for confirmed order {order.order_id}."
        if _get_active_reservation(state, order) is None:
            return f"Order {order.order_id} does not have an active reservation."
        return None

    if isinstance(operation, ChargePayment):
        order = state.orders.get(operation.order_id)
        if order is None:
            return f"Order {operation.order_id} does not exist."
        if order.status != OrderStatus.PENDING:
            return (
                f"Cannot charge order {order.order_id} in status {order.status.value}."
            )
        if order.payment_state != OrderPaymentState.UNPAID:
            return (
                f"Initial charge requires UNPAID payment state, got "
                f"{order.payment_state.value}."
            )
        if _get_active_reservation(state, order) is None:
            return f"Order {order.order_id} requires an active reservation before charging."
        if not operation.idempotency_key:
            return "idempotency_key must be non-empty."
        if operation.simulate_timeout and operation.simulate_failure:
            return "Cannot simulate both timeout and failure in a single attempt."
        return None

    if isinstance(operation, RetryPayment):
        order = state.orders.get(operation.order_id)
        if order is None:
            return f"Order {operation.order_id} does not exist."
        if order.status != OrderStatus.PENDING:
            return (
                f"Cannot retry payment for order {order.order_id} in status "
                f"{order.status.value}."
            )
        if order.payment_state not in {
            OrderPaymentState.TIMEOUT_AMBIGUOUS,
            OrderPaymentState.FAILED,
        }:
            return (
                f"Retry requires TIMEOUT_AMBIGUOUS or FAILED payment state, got "
                f"{order.payment_state.value}."
            )
        if _get_active_reservation(state, order) is None:
            return f"Order {order.order_id} requires an active reservation to retry payment."
        if operation.simulate_timeout and operation.simulate_failure:
            return "Cannot simulate both timeout and failure in a single attempt."
        if (
            order.payment_state == OrderPaymentState.TIMEOUT_AMBIGUOUS
            and operation.idempotency_key is None
            and not order.pending_idempotency_key
        ):
            return f"Order {order.order_id} has no pending idempotency key to retry."
        return None

    if isinstance(operation, ConfirmOrder):
        order = state.orders.get(operation.order_id)
        if order is None:
            return f"Order {operation.order_id} does not exist."
        if order.status != OrderStatus.PENDING:
            return (
                f"Cannot confirm order {order.order_id} in status {order.status.value}."
            )
        if order.payment_state != OrderPaymentState.PAID or order.payment_id is None:
            return (
                f"Order {order.order_id} must be PAID before confirmation "
                f"(current payment state: {order.payment_state.value})."
            )
        if _get_active_reservation(state, order) is None:
            return (
                f"Order {order.order_id} cannot be confirmed without an active reservation."
            )
        return None

    if isinstance(operation, CancelOrder):
        order = state.orders.get(operation.order_id)
        if order is None:
            return f"Order {operation.order_id} does not exist."
        if order.status == OrderStatus.CANCELLED:
            return f"Order {order.order_id} is already cancelled."
        return None

    raise TypeError(f"Unsupported operation type: {type(operation).__name__}")


def execute_operation(
    state: SystemState,
    operation: Operation,
    payment_processor: PaymentProcessor,
) -> OperationResult:
    """Execute ``operation`` against ``state`` if its preconditions hold.

    If a precondition fails, ``state`` is left unmodified and an
    ``OperationResult`` with ``executed=False`` is returned.
    """
    precondition_error = check_preconditions(state, operation)
    if precondition_error is not None:
        return OperationResult(
            executed=False,
            outcome=OperationOutcome.PRECONDITION_FAILED,
            message=precondition_error,
        )

    if isinstance(operation, ReserveInventory):
        state.inventory[operation.sku] -= operation.quantity
        reservation_id = state.next_reservation_id()
        reservation = Reservation(
            reservation_id=reservation_id,
            order_id=operation.order_id,
            sku=operation.sku,
            quantity=operation.quantity,
            status=ReservationStatus.ACTIVE,
        )
        order = Order(
            order_id=operation.order_id,
            sku=operation.sku,
            quantity=operation.quantity,
            amount_cents=operation.quantity * operation.unit_price_cents,
            status=OrderStatus.PENDING,
            confirmed=False,
            reservation_id=reservation_id,
            payment_state=OrderPaymentState.UNPAID,
        )
        state.reservations[reservation_id] = reservation
        state.orders[operation.order_id] = order
        return OperationResult(
            executed=True,
            outcome=OperationOutcome.SUCCEEDED,
            message=(
                f"Reserved {operation.quantity} of {operation.sku} for order "
                f"{operation.order_id} ({reservation_id})."
            ),
            details={"reservation_id": reservation_id},
        )

    if isinstance(operation, ReleaseInventory):
        order = state.orders[operation.order_id]
        reservation = _get_active_reservation(state, order)
        assert reservation is not None
        reservation.status = ReservationStatus.RELEASED
        state.inventory[reservation.sku] += reservation.quantity
        return OperationResult(
            executed=True,
            outcome=OperationOutcome.SUCCEEDED,
            message=(
                f"Released reservation {reservation.reservation_id} "
                f"({reservation.quantity} of {reservation.sku}) for order {order.order_id}."
            ),
            details={"reservation_id": reservation.reservation_id},
        )

    if isinstance(operation, ChargePayment):
        order = state.orders[operation.order_id]
        return payment_processor.process_payment(
            state,
            order,
            operation.idempotency_key,
            simulate_timeout=operation.simulate_timeout,
            simulate_failure=operation.simulate_failure,
        )

    if isinstance(operation, RetryPayment):
        order = state.orders[operation.order_id]
        if operation.idempotency_key is not None:
            resolved_key = operation.idempotency_key
        elif order.payment_state == OrderPaymentState.TIMEOUT_AMBIGUOUS:
            assert order.pending_idempotency_key is not None
            resolved_key = order.pending_idempotency_key
        else:
            next_attempt = len(state.payments_for_order(order.order_id)) + 1
            resolved_key = f"{order.order_id}-retry-{next_attempt}"

        return payment_processor.process_payment(
            state,
            order,
            resolved_key,
            simulate_timeout=operation.simulate_timeout,
            simulate_failure=operation.simulate_failure,
        )

    if isinstance(operation, ConfirmOrder):
        order = state.orders[operation.order_id]
        order.status = OrderStatus.CONFIRMED
        order.confirmed = True
        return OperationResult(
            executed=True,
            outcome=OperationOutcome.SUCCEEDED,
            message=f"Confirmed order {order.order_id}.",
            details={"payment_id": order.payment_id, "reservation_id": order.reservation_id},
        )

    if isinstance(operation, CancelOrder):
        order = state.orders[operation.order_id]
        order.status = OrderStatus.CANCELLED
        order.confirmed = False

        released_reservation_id: str | None = None
        reservation = _get_active_reservation(state, order)
        if reservation is not None:
            reservation.status = ReservationStatus.RELEASED
            state.inventory[reservation.sku] += reservation.quantity
            released_reservation_id = reservation.reservation_id

        refunded_payment_ids: list[str] = []
        for payment in state.payments_for_order(order.order_id):
            if payment.status == PaymentStatus.SUCCEEDED:
                payment.status = PaymentStatus.REFUNDED
                refunded_payment_ids.append(payment.payment_id)

        if refunded_payment_ids:
            order.payment_state = OrderPaymentState.REFUNDED
            if order.payment_id is None:
                order.payment_id = refunded_payment_ids[-1]
        elif order.payment_state == OrderPaymentState.TIMEOUT_AMBIGUOUS:
            order.payment_state = OrderPaymentState.UNPAID

        order.pending_idempotency_key = None
        return OperationResult(
            executed=True,
            outcome=OperationOutcome.SUCCEEDED,
            message=f"Cancelled order {order.order_id}.",
            details={
                "released_reservation_id": released_reservation_id,
                "refunded_payment_ids": refunded_payment_ids,
            },
        )

    raise TypeError(f"Unsupported operation type: {type(operation).__name__}")
