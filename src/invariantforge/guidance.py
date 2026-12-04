"""Pure, deterministic within-run coverage guidance for InvariantForge.

This module ranks eligible operations and targets using **only** the current
state-machine instance's ``SystemState`` and ``OperationHistoryEntry`` history.
It keeps zero cross-example mutable state so Hypothesis shrinking and
deterministic replay remain unaffected.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from invariantforge.models import OrderPaymentState, OrderStatus, SystemState
from invariantforge.operations import (
    CancelOrder,
    ConfirmOrder,
    OperationOutcome,
)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from invariantforge.engine import OperationHistoryEntry


@dataclass(frozen=True)
class RunCoverageState:
    """Coverage summary derived purely from one state-machine instance's history."""

    executed_operation_counts: dict[str, int]
    reached_milestones: frozenset[str]


def summarize_run_coverage(
    history: Sequence[OperationHistoryEntry],
) -> RunCoverageState:
    """Compute per-run executed operation counts and reached lifecycle milestones.

    Rejected entries (``entry.result.executed is False``) are ignored so only
    real executed transitions count toward coverage.
    """
    op_counts: Counter[str] = Counter()
    confirmed_order_ids: set[str] = set()
    reached_milestones: set[str] = set()

    for entry in history:
        if not entry.result.executed:
            continue

        op_counts[type(entry.operation).__name__] += 1

        if isinstance(entry.operation, ConfirmOrder):
            reached_milestones.add("orders_confirmed")
            confirmed_order_ids.add(entry.operation.order_id)
        elif isinstance(entry.operation, CancelOrder):
            if entry.operation.order_id in confirmed_order_ids:
                reached_milestones.add("confirmed_orders_cancelled")
                confirmed_order_ids.discard(entry.operation.order_id)
            if entry.result.details.get("refunded_payment_ids"):
                reached_milestones.add("refunded_cancellations")

        if entry.result.outcome == OperationOutcome.AMBIGUOUS_TIMEOUT:
            reached_milestones.add("ambiguous_timeouts")
        elif entry.result.outcome == OperationOutcome.IDEMPOTENT_REPLAY:
            reached_milestones.add("idempotent_replays")

    return RunCoverageState(
        executed_operation_counts=dict(sorted(op_counts.items())),
        reached_milestones=frozenset(reached_milestones),
    )


def _milestone_priority_bonus(
    op_name: str,
    eligible_targets: Sequence[str],
    state: SystemState,
    reached_milestones: frozenset[str],
    *,
    allow_timeouts: bool,
) -> int:
    """Return a deterministic bonus for operations that advance unreached milestones.

    Higher values indicate higher priority when ranking eligible operations.
    """
    if not eligible_targets:
        return 0

    if op_name == "ConfirmOrder" and "orders_confirmed" not in reached_milestones:
        return 3

    if op_name == "CancelOrder":
        has_confirmed = any(
            state.orders[oid].status == OrderStatus.CONFIRMED
            for oid in eligible_targets
            if oid in state.orders
        )
        if has_confirmed and "confirmed_orders_cancelled" not in reached_milestones:
            return 3
        has_refundable = any(
            state.orders[oid].payment_state
            in {OrderPaymentState.PAID, OrderPaymentState.TIMEOUT_AMBIGUOUS}
            for oid in eligible_targets
            if oid in state.orders
        )
        if has_refundable and "refunded_cancellations" not in reached_milestones:
            return 2

    if op_name == "RetryPayment" and "idempotent_replays" not in reached_milestones:
        has_timeout_order = any(
            state.orders[oid].payment_state == OrderPaymentState.TIMEOUT_AMBIGUOUS
            for oid in eligible_targets
            if oid in state.orders
        )
        if has_timeout_order:
            return 3

    if (
        op_name == "ChargePayment"
        and allow_timeouts
        and "ambiguous_timeouts" not in reached_milestones
    ):
        return 2

    return 0


def rank_eligible_operations(
    eligible_by_op: Mapping[str, Sequence[str]],
    state: SystemState,
    history: Sequence[OperationHistoryEntry],
    *,
    allow_timeouts: bool = True,
) -> list[str]:
    """Rank currently eligible operations from most under-explored to most covered.

    Ordering key (ascending):
    1. Fewer executed calls of the operation so far in this run.
    2. Higher milestone priority bonus for unreached lifecycle milestones.
    3. Operation name (deterministic lexicographic tie-breaker).
    """
    coverage = summarize_run_coverage(history)
    eligible_ops = [
        op_name for op_name, targets in eligible_by_op.items() if targets
    ]

    def sort_key(op_name: str) -> tuple[int, int, str]:
        executed_count = coverage.executed_operation_counts.get(op_name, 0)
        bonus = _milestone_priority_bonus(
            op_name,
            eligible_by_op[op_name],
            state,
            coverage.reached_milestones,
            allow_timeouts=allow_timeouts,
        )
        return (executed_count, -bonus, op_name)

    return sorted(eligible_ops, key=sort_key)


def prioritize_targets(
    op_name: str,
    eligible_targets: Sequence[str],
    state: SystemState,
    history: Sequence[OperationHistoryEntry],
) -> list[str]:
    """Order eligible targets deterministically to favor unreached milestones.

    Preserves deterministic sorting by target identifier within each priority
    tier and returns only targets from ``eligible_targets``.
    """
    targets = sorted(eligible_targets)
    if len(targets) <= 1:
        return targets

    coverage = summarize_run_coverage(history)

    if op_name == "CancelOrder":
        need_confirmed = "confirmed_orders_cancelled" not in coverage.reached_milestones
        need_refunded = "refunded_cancellations" not in coverage.reached_milestones

        def cancel_key(order_id: str) -> tuple[int, str]:
            order = state.orders.get(order_id)
            if order is None:
                return (3, order_id)
            if need_confirmed and order.status == OrderStatus.CONFIRMED:
                return (0, order_id)
            if need_refunded and order.payment_state in {
                OrderPaymentState.PAID,
                OrderPaymentState.TIMEOUT_AMBIGUOUS,
            }:
                return (1, order_id)
            return (2, order_id)

        return sorted(targets, key=cancel_key)

    if (
        op_name == "RetryPayment"
        and "idempotent_replays" not in coverage.reached_milestones
    ):
        def retry_key(order_id: str) -> tuple[int, str]:
            order = state.orders.get(order_id)
            if (
                order is not None
                and order.payment_state == OrderPaymentState.TIMEOUT_AMBIGUOUS
            ):
                return (0, order_id)
            return (1, order_id)

        return sorted(targets, key=retry_key)

    return targets
