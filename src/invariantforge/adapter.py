"""Generic system adapter contract and default e-commerce adapter.

Defines the minimal ``SystemAdapter`` boundary that ``InvariantEngine`` uses
to snapshot state, execute operations, fingerprint state for rejected-operation
mutation detection and transition coverage, and optionally skip unnecessary
fingerprinting when transition tracking is disabled.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from enum import StrEnum
from typing import Any, Protocol, TypeVar

from invariantforge.models import SystemState
from invariantforge.operations import (
    ChargePayment,
    IdempotentPaymentProcessor,
    Operation,
    OperationResult,
    PaymentProcessor,
    RetryPayment,
    check_preconditions,
    execute_operation,
)

StateFingerprint = Hashable


class Serializable(Protocol):
    """Protocol for state and operation objects convertible to JSON-safe dicts."""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        ...


StateT = TypeVar("StateT", bound=Serializable)
OpT = TypeVar("OpT", bound=Serializable)


class GenericOutcome(StrEnum):
    """Domain-independent operation outcomes for generic ``SystemAdapter`` implementations.

    Adapters may use these values directly or define their own domain-specific
    ``StrEnum`` outcomes (with ``"PRECONDITION_FAILED"`` recognized as a
    precondition rejection).
    """

    SUCCEEDED = "SUCCEEDED"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


class SystemAdapter(Protocol[StateT, OpT]):
    """Minimal domain boundary consumed by ``InvariantEngine``."""

    def snapshot(self, state: StateT) -> StateT:
        """Return an isolated copy of ``state`` safe from subsequent mutations."""
        ...

    def execute(self, state: StateT, operation: OpT) -> OperationResult:
        """Attempt to apply ``operation`` to ``state`` and return its result."""
        ...

    def fingerprint(self, state: StateT) -> StateFingerprint:
        """Return a deterministic, hashable value fingerprint of ``state``."""
        ...

    def may_reject(self, state: StateT, operation: OpT) -> bool:
        """Return True if ``operation`` could return ``executed=False`` for ``state``.

        When ``InvariantEngine`` has transition tracking disabled, returning
        ``False`` allows skipping pre-execution fingerprinting on operations
        guaranteed not to reject. Returning ``True`` is always safe.
        """
        ...


def _state_fingerprint(state: SystemState) -> tuple[Any, ...]:
    """Return a lightweight immutable fingerprint of e-commerce ``SystemState``.

    Captures every field of ``SystemState`` (including internal sequence
    counters) without using ``copy.deepcopy``.
    """
    return (
        tuple(sorted(state.inventory.items())),
        tuple(
            (
                order_id,
                order.order_id,
                order.sku,
                order.quantity,
                order.amount_cents,
                order.status,
                order.confirmed,
                order.reservation_id,
                order.payment_id,
                order.payment_state,
                order.pending_idempotency_key,
            )
            for order_id, order in sorted(state.orders.items())
        ),
        tuple(
            (
                res_id,
                res.reservation_id,
                res.order_id,
                res.sku,
                res.quantity,
                res.status,
            )
            for res_id, res in sorted(state.reservations.items())
        ),
        tuple(
            (
                payment.payment_id,
                payment.order_id,
                payment.amount_cents,
                payment.idempotency_key,
                payment.status,
                payment.attempt,
            )
            for payment in state.payments
        ),
        tuple(sorted(state.idempotency_keys.items())),
        state._reservation_seq,
        state._payment_seq,
    )


class EcommerceAdapter:
    """Default ``SystemAdapter`` wrapping the simulated e-commerce domain."""

    def __init__(
        self,
        payment_processor: PaymentProcessor | None = None,
        *,
        fingerprint_fn: Callable[[SystemState], StateFingerprint] | None = None,
    ) -> None:
        self.payment_processor: PaymentProcessor = (
            payment_processor
            if payment_processor is not None
            else IdempotentPaymentProcessor()
        )
        self._fingerprint_fn: Callable[[SystemState], StateFingerprint] = (
            fingerprint_fn if fingerprint_fn is not None else _state_fingerprint
        )

    def snapshot(self, state: SystemState) -> SystemState:
        """Create an isolated deep copy of ``SystemState``."""
        return state.snapshot()

    def execute(self, state: SystemState, operation: Operation) -> OperationResult:
        """Execute an e-commerce operation using the configured payment processor."""
        return execute_operation(state, operation, self.payment_processor)

    def fingerprint(self, state: SystemState) -> StateFingerprint:
        """Compute the deterministic value fingerprint of ``SystemState``."""
        return self._fingerprint_fn(state)

    def may_reject(self, state: SystemState, operation: Operation) -> bool:
        """Return True for payment operations or operations failing preconditions."""
        return isinstance(
            operation, (ChargePayment, RetryPayment)
        ) or check_preconditions(state, operation) is not None


__all__ = [
    "EcommerceAdapter",
    "GenericOutcome",
    "OperationResult",
    "Serializable",
    "StateFingerprint",
    "SystemAdapter",
    "_state_fingerprint",
]
