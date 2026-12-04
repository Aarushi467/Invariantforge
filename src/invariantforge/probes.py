"""Pure, deterministic targeted negative-path probe generation.

Builds invalid operation candidates from the current ``SystemState`` and known
SKUs with zero cross-example mutable state, so Hypothesis can vary probe
selection and shrink failing sequences safely.
"""

from __future__ import annotations

from collections.abc import Sequence

from invariantforge.models import SystemState
from invariantforge.operations import (
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    Operation,
    ReleaseInventory,
    ReserveInventory,
    RetryPayment,
    check_preconditions,
)


class ProbeGenerationError(RuntimeError):
    """Raised when a generated negative probe unexpectedly passes preconditions."""


def validate_negative_probe(state: SystemState, operation: Operation) -> str:
    """Ensure ``operation`` fails preconditions against ``state`` before execution.

    Raises ``ProbeGenerationError`` if ``check_preconditions(state, operation)``
    returns ``None``, preventing the probe from executing or mutating state.
    """
    reason = check_preconditions(state, operation)
    if reason is None:
        raise ProbeGenerationError(
            "Negative probe unexpectedly satisfied preconditions and was not "
            f"executed: {operation!r}."
        )
    return reason


def build_negative_probe_candidates(
    state: SystemState,
    skus: Sequence[str],
) -> list[Operation]:
    """Return a deterministic list of currently invalid operations for ``state``.

    Prioritizes state-dependent invalid transitions against existing orders
    (such as releasing a confirmed order, confirming an unpaid order, charging
    an already-paid order, or cancelling a cancelled order), followed by
    boundary and missing-entity probes (over-reservation, zero quantity,
    unknown SKU, and nonexistent order IDs).

    Every returned operation is guaranteed to fail ``check_preconditions``.
    """
    raw_candidates: list[Operation] = []
    sorted_skus = sorted(skus)

    # 1. State-dependent invalid operations targeting existing orders.
    for order_id in sorted(state.orders.keys()):
        order = state.orders[order_id]
        raw_candidates.extend(
            [
                ReleaseInventory(order_id=order_id),
                ConfirmOrder(order_id=order_id),
                ChargePayment(
                    order_id=order_id,
                    idempotency_key=f"probe-charge-{order_id}",
                ),
                RetryPayment(order_id=order_id),
                CancelOrder(order_id=order_id),
                ReserveInventory(
                    order_id=order_id,
                    sku=order.sku,
                    quantity=1,
                    unit_price_cents=1000,
                ),
            ]
        )

    # 2. Boundary inventory probes (over-reservation, zero quantity, unknown SKU).
    for sku in sorted_skus:
        available = max(state.inventory.get(sku, 0), 0)
        raw_candidates.append(
            ReserveInventory(
                order_id=f"ORD-PROBE-OVER-{sku}",
                sku=sku,
                quantity=available + 1,
                unit_price_cents=1000,
            )
        )
    if sorted_skus:
        raw_candidates.append(
            ReserveInventory(
                order_id="ORD-PROBE-ZERO",
                sku=sorted_skus[0],
                quantity=0,
                unit_price_cents=1000,
            )
        )
    raw_candidates.append(
        ReserveInventory(
            order_id="ORD-PROBE-UNKNOWN-SKU",
            sku="SKU-UNKNOWN-PROBE",
            quantity=1,
            unit_price_cents=1000,
        )
    )

    # 3. Missing-order probes.
    missing_order_id = "ORD-PROBE-MISSING"
    if missing_order_id not in state.orders:
        raw_candidates.extend(
            [
                ReleaseInventory(order_id=missing_order_id),
                ChargePayment(
                    order_id=missing_order_id,
                    idempotency_key="probe-key-missing",
                ),
                RetryPayment(order_id=missing_order_id),
                ConfirmOrder(order_id=missing_order_id),
                CancelOrder(order_id=missing_order_id),
            ]
        )

    # Filter strictly to operations that fail preconditions, deduplicating in order.
    invalid_candidates: list[Operation] = []
    seen: set[Operation] = set()
    for candidate in raw_candidates:
        if candidate in seen:
            continue
        if check_preconditions(state, candidate) is not None:
            seen.add(candidate)
            invalid_candidates.append(candidate)

    return invalid_candidates
