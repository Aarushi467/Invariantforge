"""E-commerce reference-domain ``SystemAdapter`` and ``MilestoneExtractor``.

Provides:
- ``_state_fingerprint``: lightweight immutable fingerprint of ``SystemState``.
- ``EcommerceAdapter``: reference ``SystemAdapter`` wrapping the simulated
  e-commerce domain.
- ``ECOMMERCE_MILESTONES`` & ``EcommerceMilestoneExtractor``: domain lifecycle
  milestone tracking shared by passive metrics and coverage guidance.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from invariantforge.adapter import OperationResult
from invariantforge.metrics import HistoryStep, StateFingerprint
from invariantforge.models import SystemState
from invariantforge.operations import (
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    IdempotentPaymentProcessor,
    Operation,
    OperationOutcome,
    PaymentProcessor,
    RetryPayment,
    check_preconditions,
    execute_operation,
)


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
    """Reference ``SystemAdapter`` wrapping the simulated e-commerce domain."""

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


ECOMMERCE_MILESTONES: tuple[str, ...] = (
    "ambiguous_timeouts",
    "confirmed_orders_cancelled",
    "idempotent_replays",
    "orders_confirmed",
    "refunded_cancellations",
)


class EcommerceMilestoneExtractor:
    """Extracts e-commerce order and payment lifecycle milestones from one run."""

    @property
    def milestone_names(self) -> tuple[str, ...]:
        """Return the canonical sorted e-commerce lifecycle milestone keys."""
        return ECOMMERCE_MILESTONES

    def extract_milestones(
        self,
        history: Sequence[HistoryStep],
    ) -> dict[str, int]:
        """Compute per-run e-commerce milestone counts from a single instance's history."""
        counts: dict[str, int] = {name: 0 for name in ECOMMERCE_MILESTONES}
        confirmed_order_ids: set[str] = set()

        for entry in history:
            if not entry.result.executed:
                continue

            if isinstance(entry.operation, ConfirmOrder):
                counts["orders_confirmed"] += 1
                confirmed_order_ids.add(entry.operation.order_id)
            elif isinstance(entry.operation, CancelOrder):
                if entry.operation.order_id in confirmed_order_ids:
                    counts["confirmed_orders_cancelled"] += 1
                    confirmed_order_ids.discard(entry.operation.order_id)
                if entry.result.details.get("refunded_payment_ids"):
                    counts["refunded_cancellations"] += 1

            if entry.result.outcome == OperationOutcome.AMBIGUOUS_TIMEOUT:
                counts["ambiguous_timeouts"] += 1
            elif entry.result.outcome == OperationOutcome.IDEMPOTENT_REPLAY:
                counts["idempotent_replays"] += 1

        return counts


__all__ = [
    "ECOMMERCE_MILESTONES",
    "EcommerceAdapter",
    "EcommerceMilestoneExtractor",
    "_state_fingerprint",
]
