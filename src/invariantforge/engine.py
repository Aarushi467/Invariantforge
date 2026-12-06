"""Core stateful testing engine for InvariantForge.

Provides:
- ``InvariantEngine``: executes operations sequentially, records full history,
  checks all configured invariants after every step, halts immediately on the
  first violation, and builds a structured ``FailureReport``.
- ``EcommerceStateMachine`` & ``create_state_machine``: Hypothesis
  ``RuleBasedStateMachine`` integration that automatically generates and shrinks
  operation sequences against ``InvariantEngine``.
- ``run_stateful_test``: programmatic entry point for executing a Hypothesis
  stateful test run and capturing the minimal reproducible ``FailureReport``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, cast

from hypothesis import HealthCheck, seed as hypothesis_seed
from hypothesis import settings as hypothesis_settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from invariantforge.adapter import (
    ECOMMERCE_MILESTONES,
    EcommerceAdapter,
    EcommerceMilestoneExtractor,
    OpT,
    StateFingerprint,
    StateT,
    SystemAdapter,
    _state_fingerprint,
)
from invariantforge.guidance import (
    prioritize_targets,
    rank_eligible_operations,
)
from invariantforge.invariants import (
    DEFAULT_INVARIANTS,
    InvariantCheck,
    InvariantViolation,
    check_all_invariants,
)
from invariantforge.metrics import (
    ExplorationMetrics,
    MetricsAccumulator,
    MilestoneExtractor,
    StateTransition,
)
from invariantforge.models import (
    Order,
    OrderPaymentState,
    OrderStatus,
    ReservationStatus,
    SystemState,
)
from invariantforge.operations import (
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    IdempotentPaymentProcessor,
    Operation,
    OperationResult,
    PaymentProcessor,
    ReleaseInventory,
    ReserveInventory,
    RetryPayment,
)
from invariantforge.probes import (
    ProbeGenerationError,
    build_negative_probe_candidates,
    validate_negative_probe,
)


@dataclass(frozen=True)
class OperationHistoryEntry(Generic[OpT]):
    """Single recorded step in an engine execution trace."""

    step: int
    operation: OpT
    result: OperationResult

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this history step."""
        return {
            "step": self.step,
            "operation": self.operation.to_dict(),
            "result": self.result.to_dict(),
        }


@dataclass(frozen=True)
class FailureReport(Generic[StateT, OpT]):
    """Structured failure report produced when an invariant is violated."""

    scenario_name: str
    violated_invariant: InvariantViolation
    all_violations: tuple[InvariantViolation, ...]
    operation_history: tuple[OperationHistoryEntry[OpT], ...]
    final_state: StateT

    @property
    def operation_sequence(self) -> tuple[OpT, ...]:
        """Return the exact sequence of operations leading to the violation."""
        return tuple(entry.operation for entry in self.operation_history)

    def to_dict(self) -> dict[str, Any]:
        """Return a structured, JSON-serializable failure report."""
        return {
            "scenario_name": self.scenario_name,
            "violated_invariant": self.violated_invariant.to_dict(),
            "all_violations": [v.to_dict() for v in self.all_violations],
            "operation_sequence": [
                entry.to_dict() for entry in self.operation_history
            ],
            "final_state": self.final_state.to_dict(),
        }

    def format_report(self) -> str:
        """Format the failure report as a readable diagnostic trace."""
        lines = [
            f"=== InvariantForge Failure Report ({self.scenario_name}) ===",
            f"Violated Invariant: {self.violated_invariant.invariant_name}",
            f"Message: {self.violated_invariant.message}",
        ]
        if self.violated_invariant.details:
            lines.append(
                f"Details: {json.dumps(self.violated_invariant.details, sort_keys=True)}"
            )
        lines.append("")
        lines.append(f"Operation Sequence ({len(self.operation_history)} step(s)):")
        for entry in self.operation_history:
            lines.append(
                f"  {entry.step}. {entry.operation} -> "
                f"{entry.result.outcome.value} (executed={entry.result.executed}): "
                f"{entry.result.message}"
            )
        lines.append("")
        lines.append("Final State:")
        lines.append(json.dumps(self.final_state.to_dict(), indent=2, sort_keys=True))
        return "\n".join(lines)


@dataclass(frozen=True)
class ExecutionReport(Generic[StateT, OpT]):
    """Outcome of running a fixed sequence of operations through ``InvariantEngine``."""

    passed: bool
    steps_executed: int
    operation_history: tuple[OperationHistoryEntry[OpT], ...]
    final_state: StateT
    failure: FailureReport[StateT, OpT] | None = None


_TRACKED_MILESTONES: tuple[str, ...] = ECOMMERCE_MILESTONES
_DEFAULT_ECOMMERCE_MILESTONE_EXTRACTOR = EcommerceMilestoneExtractor()
_UNSET: Any = object()


class _MetricsAccumulator(MetricsAccumulator):
    """Backward-compatible accumulator defaulting to e-commerce milestones.

    Generic callers should instantiate ``MetricsAccumulator`` from
    ``invariantforge.metrics`` directly (with ``milestone_extractor=None`` by
    default or a domain-specific ``MilestoneExtractor``).
    """

    def __init__(
        self,
        *,
        milestone_extractor: MilestoneExtractor | None = _UNSET,
    ) -> None:
        resolved = (
            _DEFAULT_ECOMMERCE_MILESTONE_EXTRACTOR
            if milestone_extractor is _UNSET
            else milestone_extractor
        )
        super().__init__(milestone_extractor=resolved)


@dataclass(frozen=True)
class StatefulTestResult:
    """Outcome of a Hypothesis stateful exploration run.

    When present, ``metrics`` aggregates activity and milestone counts across
    all state-machine instances observed during the Hypothesis run (including
    exploration, shrinking, and counterexample replay instances).
    """

    scenario_name: str
    passed: bool
    failure_report: FailureReport | None = None
    metrics: ExplorationMetrics | None = None
    seed: int | None = None
    max_examples: int | None = None
    stateful_step_count: int | None = None


class InvariantViolationError(AssertionError):
    """Exception raised when an invariant check fails during execution."""

    def __init__(self, report: FailureReport) -> None:
        self.report = report
        super().__init__(report.format_report())


class InvariantEngine(Generic[StateT, OpT]):
    """Executes operations, records history, and checks invariants after every step.

    Delegates domain-specific snapshotting, operation execution, fingerprinting,
    and rejection hints through a ``SystemAdapter``. When ``adapter`` is omitted,
    defaults to ``EcommerceAdapter`` for backward compatibility with existing
    e-commerce callers.
    """

    def __init__(
        self,
        initial_state: StateT,
        payment_processor: PaymentProcessor | None = None,
        *,
        invariants: Sequence[InvariantCheck[StateT]] | None = None,
        scenario_name: str = "default",
        track_transitions: bool = False,
        adapter: SystemAdapter[StateT, OpT] | None = None,
    ) -> None:
        if adapter is not None:
            if payment_processor is not None:
                raise ValueError(
                    "Cannot specify payment_processor when a custom adapter is provided."
                )
            self.adapter: SystemAdapter[StateT, OpT] = adapter
            self.payment_processor: PaymentProcessor | None = (
                adapter.payment_processor
                if isinstance(adapter, EcommerceAdapter)
                else None
            )
            self.invariants: tuple[InvariantCheck[StateT], ...] = (
                tuple(invariants) if invariants is not None else ()
            )
        else:
            resolved_processor = (
                payment_processor
                if payment_processor is not None
                else IdempotentPaymentProcessor()
            )
            self.payment_processor = resolved_processor
            self.adapter = cast(
                SystemAdapter[StateT, OpT],
                EcommerceAdapter(
                    payment_processor=resolved_processor,
                    fingerprint_fn=_state_fingerprint,
                ),
            )
            self.invariants = (
                tuple(invariants)
                if invariants is not None
                else cast(tuple[InvariantCheck[StateT], ...], DEFAULT_INVARIANTS)
            )

        self.state: StateT = self.adapter.snapshot(initial_state)
        self.scenario_name: str = scenario_name
        self.track_transitions: bool = track_transitions
        self.history: list[OperationHistoryEntry[OpT]] = []
        self.observed_states: set[StateFingerprint] = (
            {self.adapter.fingerprint(self.state)} if track_transitions else set()
        )
        self.observed_transitions: list[StateTransition] = []
        self.failure_report: FailureReport[StateT, OpT] | None = None

    @property
    def has_failed(self) -> bool:
        """Return True if an invariant violation has stopped this engine."""
        return self.failure_report is not None

    def check_invariants(self) -> list[InvariantViolation]:
        """Run all configured invariant checks against the current state."""
        return check_all_invariants(self.state, self.invariants)

    def execute(
        self,
        operation: OpT,
        *,
        raise_on_violation: bool = False,
    ) -> OperationHistoryEntry[OpT]:
        """Execute a single operation, record history, and validate invariants.

        Enforces that **every** rejected operation (``result.executed is False``)
        leaves ``self.state`` completely unchanged. Uses the adapter's
        lightweight immutable fingerprint instead of ``copy.deepcopy`` and skips
        fingerprinting when transition tracking is disabled and
        ``adapter.may_reject(...)`` is ``False``.

        Raises ``RuntimeError`` if called after the engine has already stopped
        due to an earlier invariant violation.
        """
        if self.failure_report is not None:
            raise RuntimeError(
                "Engine already halted after invariant violation "
                f"{self.failure_report.violated_invariant.invariant_name!r}."
            )

        may_reject = self.adapter.may_reject(self.state, operation)
        fingerprint_before = (
            self.adapter.fingerprint(self.state)
            if (self.track_transitions or may_reject)
            else None
        )

        result = self.adapter.execute(self.state, operation)
        entry = OperationHistoryEntry(
            step=len(self.history) + 1,
            operation=operation,
            result=result,
        )
        self.history.append(entry)

        fingerprint_after = (
            self.adapter.fingerprint(self.state)
            if (
                self.track_transitions
                or (not result.executed and fingerprint_before is not None)
            )
            else None
        )

        if (
            self.track_transitions
            and result.executed
            and fingerprint_before is not None
            and fingerprint_after is not None
            and fingerprint_after != fingerprint_before
        ):
            self.observed_states.add(fingerprint_before)
            self.observed_states.add(fingerprint_after)
            self.observed_transitions.append(
                StateTransition(
                    operation_name=type(operation).__name__,
                    before_state=fingerprint_before,
                    after_state=fingerprint_after,
                )
            )

        violations = self.check_invariants()
        if (
            not result.executed
            and fingerprint_before is not None
            and fingerprint_after is not None
            and fingerprint_after != fingerprint_before
        ):
            violations.insert(
                0,
                InvariantViolation(
                    invariant_name="rejected_operation_no_state_mutation",
                    message=(
                        f"Rejected operation {type(operation).__name__} "
                        f"({result.outcome.value}) mutated system state."
                    ),
                    details={
                        "operation": operation.to_dict(),
                        "outcome": result.outcome.value,
                    },
                ),
            )

        if violations:
            report = FailureReport(
                scenario_name=self.scenario_name,
                violated_invariant=violations[0],
                all_violations=tuple(violations),
                operation_history=tuple(self.history),
                final_state=self.adapter.snapshot(self.state),
            )
            self.failure_report = report
            if raise_on_violation:
                raise InvariantViolationError(report)

        return entry

    def run_sequence(
        self,
        operations: Iterable[OpT],
        *,
        raise_on_violation: bool = False,
    ) -> ExecutionReport[StateT, OpT]:
        """Execute operations sequentially, stopping immediately on first violation."""
        for operation in operations:
            self.execute(operation, raise_on_violation=raise_on_violation)
            if self.failure_report is not None:
                break

        return ExecutionReport(
            passed=self.failure_report is None,
            steps_executed=len(self.history),
            operation_history=tuple(self.history),
            final_state=self.adapter.snapshot(self.state),
            failure=self.failure_report,
        )


class _BaseEcommerceStateMachine(RuleBasedStateMachine):
    """Shared state-machine base holding eligibility logic and invariant checks.

    Defines no ``@rule`` methods itself so ``EcommerceStateMachine`` (6 rules)
    and ``CoverageGuidedStateMachine`` (1 guided dispatcher rule) share the
    exact same eligibility rules without activating conflicting rulesets.
    """

    initial_inventory: dict[str, int] = {"SKU-WIDGET": 5, "SKU-GADGET": 5}
    payment_processor_factory: Callable[[], PaymentProcessor] = (
        IdempotentPaymentProcessor
    )
    invariant_checks: tuple[InvariantCheck, ...] = DEFAULT_INVARIANTS
    scenario_name: str = "ecommerce_state_machine"
    allow_timeouts: bool = True
    allow_failures: bool = True
    max_orders: int = 8
    milestone_extractor: MilestoneExtractor | None = _DEFAULT_ECOMMERCE_MILESTONE_EXTRACTOR
    _metrics_accumulator: MetricsAccumulator | None = None

    def __init__(self) -> None:
        super().__init__()
        self._order_counter = 0
        self._key_counter = 0
        self._skus = tuple(sorted(self.initial_inventory.keys()))
        if not self._skus:
            raise ValueError("initial_inventory must contain at least one SKU.")
        self.engine = InvariantEngine(
            initial_state=SystemState(inventory=dict(self.initial_inventory)),
            payment_processor=self.payment_processor_factory(),
            invariants=self.invariant_checks,
            scenario_name=self.scenario_name,
            track_transitions=True,
        )

    def teardown(self) -> None:
        try:
            if self._metrics_accumulator is not None:
                self._metrics_accumulator.record_transitions(
                    self.engine.observed_states,
                    self.engine.observed_transitions,
                )
        finally:
            super().teardown()

    def _has_active_reservation(self, order: Order) -> bool:
        if order.reservation_id is None:
            return False
        reservation = self.engine.state.reservations.get(order.reservation_id)
        return (
            reservation is not None
            and reservation.status == ReservationStatus.ACTIVE
        )

    def _active_order_count(self) -> int:
        return sum(
            1
            for order in self.engine.state.orders.values()
            if order.status != OrderStatus.CANCELLED
        )

    def _eligible_skus_for_reserve(self) -> list[str]:
        return [
            sku
            for sku in self._skus
            if self.engine.state.inventory.get(sku, 0) > 0
        ]

    def _eligible_orders_for_release(self) -> list[str]:
        return sorted(
            order_id
            for order_id, order in self.engine.state.orders.items()
            if order.status != OrderStatus.CONFIRMED
            and not order.confirmed
            and self._has_active_reservation(order)
        )

    def _eligible_orders_for_charge(self) -> list[str]:
        return sorted(
            order_id
            for order_id, order in self.engine.state.orders.items()
            if order.status == OrderStatus.PENDING
            and order.payment_state == OrderPaymentState.UNPAID
            and self._has_active_reservation(order)
        )

    def _eligible_orders_for_retry(self) -> list[str]:
        return sorted(
            order_id
            for order_id, order in self.engine.state.orders.items()
            if order.status == OrderStatus.PENDING
            and self._has_active_reservation(order)
            and (
                (
                    order.payment_state == OrderPaymentState.TIMEOUT_AMBIGUOUS
                    and bool(order.pending_idempotency_key)
                )
                or order.payment_state == OrderPaymentState.FAILED
            )
        )

    def _eligible_orders_for_confirm(self) -> list[str]:
        return sorted(
            order_id
            for order_id, order in self.engine.state.orders.items()
            if order.status == OrderStatus.PENDING
            and order.payment_state == OrderPaymentState.PAID
            and order.payment_id is not None
            and self._has_active_reservation(order)
        )

    def _eligible_orders_for_cancel(self) -> list[str]:
        return sorted(
            order_id
            for order_id, order in self.engine.state.orders.items()
            if order.status != OrderStatus.CANCELLED
        )

    def _eligible_targets_by_operation(self) -> dict[str, list[str]]:
        """Return currently eligible targets per operation using the shared rules."""
        return {
            "ReserveInventory": (
                self._eligible_skus_for_reserve()
                if self._active_order_count() < self.max_orders
                else []
            ),
            "ReleaseInventory": self._eligible_orders_for_release(),
            "ChargePayment": self._eligible_orders_for_charge(),
            "RetryPayment": self._eligible_orders_for_retry(),
            "ConfirmOrder": self._eligible_orders_for_confirm(),
            "CancelOrder": self._eligible_orders_for_cancel(),
        }

    @staticmethod
    def _choose_reserve_quantity(available: int, quantity_choice: int) -> int:
        """Map an integer draw onto valid boundary and interior quantities.

        - ``0`` -> minimum quantity (``1``)
        - ``1`` -> exact stock depletion (``available``)
        - ``>= 2`` -> interior/valid quantity in ``1..available``
        """
        if available <= 0:
            return 1
        if quantity_choice == 0:
            return 1
        if quantity_choice == 1:
            return available
        return 1 + ((quantity_choice - 2) % available)

    def _execute_reserve_for_sku(
        self,
        sku: str,
        quantity: int,
        unit_price_cents: int,
    ) -> None:
        candidate_order_id = f"ORD-{self._order_counter + 1}"
        entry = self.engine.execute(
            ReserveInventory(
                order_id=candidate_order_id,
                sku=sku,
                quantity=quantity,
                unit_price_cents=unit_price_cents,
            ),
            raise_on_violation=True,
        )
        if entry.result.executed:
            self._order_counter += 1

    def _execute_charge_for_order(
        self,
        order_id: str,
        *,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        effective_timeout = simulate_timeout and self.allow_timeouts
        effective_failure = (
            simulate_failure and self.allow_failures and not effective_timeout
        )
        self._key_counter += 1
        idempotency_key = f"key-{order_id}-{self._key_counter}"
        self.engine.execute(
            ChargePayment(
                order_id=order_id,
                idempotency_key=idempotency_key,
                simulate_timeout=effective_timeout,
                simulate_failure=effective_failure,
            ),
            raise_on_violation=True,
        )

    def _execute_retry_for_order(
        self,
        order_id: str,
        *,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        effective_timeout = simulate_timeout and self.allow_timeouts
        effective_failure = (
            simulate_failure and self.allow_failures and not effective_timeout
        )
        self.engine.execute(
            RetryPayment(
                order_id=order_id,
                simulate_timeout=effective_timeout,
                simulate_failure=effective_failure,
            ),
            raise_on_violation=True,
        )

    def _dispatch_operation(
        self,
        *,
        op_name: str,
        target: str,
        quantity_choice: int,
        unit_price_cents: int,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        if op_name == "ReserveInventory":
            available = self.engine.state.inventory[target]
            quantity = self._choose_reserve_quantity(available, quantity_choice)
            self._execute_reserve_for_sku(target, quantity, unit_price_cents)
            return
        if op_name == "ReleaseInventory":
            self.engine.execute(
                ReleaseInventory(order_id=target),
                raise_on_violation=True,
            )
            return
        if op_name == "ChargePayment":
            self._execute_charge_for_order(
                target,
                simulate_timeout=simulate_timeout,
                simulate_failure=simulate_failure,
            )
            return
        if op_name == "RetryPayment":
            self._execute_retry_for_order(
                target,
                simulate_timeout=simulate_timeout,
                simulate_failure=simulate_failure,
            )
            return
        if op_name == "ConfirmOrder":
            self.engine.execute(
                ConfirmOrder(order_id=target),
                raise_on_violation=True,
            )
            return
        if op_name == "CancelOrder":
            self.engine.execute(
                CancelOrder(order_id=target),
                raise_on_violation=True,
            )
            return
        raise ValueError(f"Unknown guided operation name: {op_name!r}")

    def _negative_probe_candidates(self) -> list[Operation]:
        return build_negative_probe_candidates(self.engine.state, self._skus)

    def _execute_negative_probe(self, probe_idx: int) -> OperationHistoryEntry:
        candidates = self._negative_probe_candidates()
        if not candidates:
            raise ProbeGenerationError(
                "No negative probe candidates available for the current state."
            )
        probe_op = candidates[probe_idx % len(candidates)]
        validate_negative_probe(self.engine.state, probe_op)
        entry = self.engine.execute(
            probe_op,
            raise_on_violation=True,
        )
        if entry.result.executed:
            raise ProbeGenerationError(
                f"Negative probe unexpectedly executed: {probe_op!r}."
            )
        return entry

    @invariant()
    def check_all_invariants_hold(self) -> None:
        """Verify invariants remain valid across every state-machine transition."""
        if self.engine.failure_report is not None:
            raise InvariantViolationError(self.engine.failure_report)
        violations = self.engine.check_invariants()
        if violations:
            report = FailureReport(
                scenario_name=self.scenario_name,
                violated_invariant=violations[0],
                all_violations=tuple(violations),
                operation_history=tuple(self.engine.history),
                final_state=self.engine.state.snapshot(),
            )
            self.engine.failure_report = report
            raise InvariantViolationError(report)


class EcommerceStateMachine(_BaseEcommerceStateMachine):
    """Hypothesis stateful test machine driving ``InvariantEngine``.

    Subclasses (or ``create_state_machine``) configure the initial inventory,
    payment processor factory, invariant suite, and fault-injection toggles.
    """

    @precondition(
        lambda self: self._active_order_count() < self.max_orders
        and bool(self._eligible_skus_for_reserve())
    )
    @rule(
        sku_idx=st.integers(min_value=0, max_value=15),
        quantity_choice=st.integers(min_value=0, max_value=15),
        unit_price_cents=st.sampled_from([500, 1000, 2500]),
    )
    def reserve_inventory(
        self,
        sku_idx: int,
        quantity_choice: int,
        unit_price_cents: int,
    ) -> None:
        eligible_skus = self._eligible_skus_for_reserve()
        if eligible_skus:
            sku = eligible_skus[sku_idx % len(eligible_skus)]
            available = self.engine.state.inventory[sku]
            quantity = self._choose_reserve_quantity(available, quantity_choice)
        else:
            sku = self._skus[sku_idx % len(self._skus)]
            quantity = 1

        self._execute_reserve_for_sku(sku, quantity, unit_price_cents)

    @precondition(lambda self: bool(self._eligible_orders_for_release()))
    @rule(order_idx=st.integers(min_value=0, max_value=15))
    def release_inventory(self, order_idx: int) -> None:
        eligible = self._eligible_orders_for_release()
        order_id = eligible[order_idx % len(eligible)]
        self.engine.execute(
            ReleaseInventory(order_id=order_id),
            raise_on_violation=True,
        )

    @precondition(lambda self: bool(self._eligible_orders_for_charge()))
    @rule(
        order_idx=st.integers(min_value=0, max_value=15),
        simulate_timeout=st.booleans(),
        simulate_failure=st.booleans(),
    )
    def charge_payment(
        self,
        order_idx: int,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        eligible = self._eligible_orders_for_charge()
        order_id = eligible[order_idx % len(eligible)]
        self._execute_charge_for_order(
            order_id,
            simulate_timeout=simulate_timeout,
            simulate_failure=simulate_failure,
        )

    @precondition(lambda self: bool(self._eligible_orders_for_retry()))
    @rule(
        order_idx=st.integers(min_value=0, max_value=15),
        simulate_timeout=st.booleans(),
        simulate_failure=st.booleans(),
    )
    def retry_payment(
        self,
        order_idx: int,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        eligible = self._eligible_orders_for_retry()
        order_id = eligible[order_idx % len(eligible)]
        self._execute_retry_for_order(
            order_id,
            simulate_timeout=simulate_timeout,
            simulate_failure=simulate_failure,
        )

    @precondition(lambda self: bool(self._eligible_orders_for_confirm()))
    @rule(order_idx=st.integers(min_value=0, max_value=15))
    def confirm_order(self, order_idx: int) -> None:
        eligible = self._eligible_orders_for_confirm()
        order_id = eligible[order_idx % len(eligible)]
        self.engine.execute(
            ConfirmOrder(order_id=order_id),
            raise_on_violation=True,
        )

    @precondition(lambda self: bool(self._eligible_orders_for_cancel()))
    @rule(order_idx=st.integers(min_value=0, max_value=15))
    def cancel_order(self, order_idx: int) -> None:
        eligible = self._eligible_orders_for_cancel()
        order_id = eligible[order_idx % len(eligible)]
        self.engine.execute(
            CancelOrder(order_id=order_id),
            raise_on_violation=True,
        )


class CoverageGuidedStateMachine(_BaseEcommerceStateMachine):
    """Opt-in state machine using deterministic within-run coverage guidance.

    Reuses the exact eligibility helpers from ``_BaseEcommerceStateMachine``
    and dispatches through a single guided ``@rule`` (without activating the
    six unguided rules alongside it). Most steps follow coverage ranking while
    an exploratory branch preserves reachability across all eligible operations.
    """

    @precondition(
        lambda self: any(self._eligible_targets_by_operation().values())
    )
    @rule(
        mode_draw=st.integers(min_value=0, max_value=3),
        op_idx=st.integers(min_value=0, max_value=15),
        target_idx=st.integers(min_value=0, max_value=15),
        quantity_choice=st.integers(min_value=0, max_value=15),
        unit_price_cents=st.sampled_from([500, 1000, 2500]),
        simulate_timeout=st.booleans(),
        simulate_failure=st.booleans(),
    )
    def execute_guided_step(
        self,
        mode_draw: int,
        op_idx: int,
        target_idx: int,
        quantity_choice: int,
        unit_price_cents: int,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        eligible_by_op = self._eligible_targets_by_operation()
        eligible_ops = sorted(
            op_name for op_name, targets in eligible_by_op.items() if targets
        )
        if not eligible_ops:
            return

        if mode_draw < 3:
            ranked_ops = rank_eligible_operations(
                eligible_by_op,
                self.engine.state,
                self.engine.history,
                allow_timeouts=self.allow_timeouts,
            )
            op_name = ranked_ops[0]
            prioritized = prioritize_targets(
                op_name,
                eligible_by_op[op_name],
                self.engine.state,
                self.engine.history,
            )
            target = prioritized[0]
        else:
            op_name = eligible_ops[op_idx % len(eligible_ops)]
            targets = eligible_by_op[op_name]
            target = targets[target_idx % len(targets)]

        self._dispatch_operation(
            op_name=op_name,
            target=target,
            quantity_choice=quantity_choice,
            unit_price_cents=unit_price_cents,
            simulate_timeout=simulate_timeout,
            simulate_failure=simulate_failure,
        )


class ProbingEcommerceStateMachine(EcommerceStateMachine):
    """Unguided state machine extended with targeted negative-path probing."""

    @precondition(lambda self: bool(self._negative_probe_candidates()))
    @rule(probe_idx=st.integers(min_value=0, max_value=63))
    def probe_invalid_operation(self, probe_idx: int) -> None:
        self._execute_negative_probe(probe_idx)


class ProbingCoverageGuidedStateMachine(_BaseEcommerceStateMachine):
    """Coverage-guided state machine with an integrated negative-path probe branch.

    Keeps a single ``@rule`` dispatcher with three branches:
    - ``mode_draw in {0, 1, 2}``: deterministic within-run coverage guidance
    - ``mode_draw == 3``: exploratory uniform selection across eligible ops
    - ``mode_draw == 4``: targeted negative-path probe
    """

    @precondition(
        lambda self: any(self._eligible_targets_by_operation().values())
        or bool(self._negative_probe_candidates())
    )
    @rule(
        mode_draw=st.integers(min_value=0, max_value=4),
        op_idx=st.integers(min_value=0, max_value=15),
        target_idx=st.integers(min_value=0, max_value=15),
        probe_idx=st.integers(min_value=0, max_value=63),
        quantity_choice=st.integers(min_value=0, max_value=15),
        unit_price_cents=st.sampled_from([500, 1000, 2500]),
        simulate_timeout=st.booleans(),
        simulate_failure=st.booleans(),
    )
    def execute_guided_step(
        self,
        mode_draw: int,
        op_idx: int,
        target_idx: int,
        probe_idx: int,
        quantity_choice: int,
        unit_price_cents: int,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        if mode_draw == 4:
            self._execute_negative_probe(probe_idx)
            return

        eligible_by_op = self._eligible_targets_by_operation()
        eligible_ops = sorted(
            op_name for op_name, targets in eligible_by_op.items() if targets
        )
        if not eligible_ops:
            self._execute_negative_probe(probe_idx)
            return

        if mode_draw < 3:
            ranked_ops = rank_eligible_operations(
                eligible_by_op,
                self.engine.state,
                self.engine.history,
                allow_timeouts=self.allow_timeouts,
            )
            op_name = ranked_ops[0]
            prioritized = prioritize_targets(
                op_name,
                eligible_by_op[op_name],
                self.engine.state,
                self.engine.history,
            )
            target = prioritized[0]
        else:
            op_name = eligible_ops[op_idx % len(eligible_ops)]
            targets = eligible_by_op[op_name]
            target = targets[target_idx % len(targets)]

        self._dispatch_operation(
            op_name=op_name,
            target=target,
            quantity_choice=quantity_choice,
            unit_price_cents=unit_price_cents,
            simulate_timeout=simulate_timeout,
            simulate_failure=simulate_failure,
        )


def create_state_machine(
    *,
    scenario_name: str,
    initial_inventory: dict[str, int],
    payment_processor_factory: Callable[[], PaymentProcessor],
    invariants: Sequence[InvariantCheck] = DEFAULT_INVARIANTS,
    allow_timeouts: bool = True,
    allow_failures: bool = True,
    max_orders: int = 8,
    coverage_guided: bool = False,
    enable_negative_probes: bool = False,
) -> type[_BaseEcommerceStateMachine]:
    """Create a configured state-machine subclass for a scenario."""
    inventory_copy = dict(initial_inventory)
    invariants_tuple = tuple(invariants)
    base_cls: type[_BaseEcommerceStateMachine]
    if coverage_guided and enable_negative_probes:
        base_cls = ProbingCoverageGuidedStateMachine
        prefix = "ProbingGuidedStateMachine"
    elif coverage_guided:
        base_cls = CoverageGuidedStateMachine
        prefix = "GuidedStateMachine"
    elif enable_negative_probes:
        base_cls = ProbingEcommerceStateMachine
        prefix = "ProbingStateMachine"
    else:
        base_cls = EcommerceStateMachine
        prefix = "StateMachine"

    class ConfiguredEcommerceStateMachine(base_cls):  # type: ignore[valid-type, misc]
        pass

    ConfiguredEcommerceStateMachine.__name__ = f"{prefix}_{scenario_name}"
    ConfiguredEcommerceStateMachine.scenario_name = scenario_name
    ConfiguredEcommerceStateMachine.initial_inventory = inventory_copy
    ConfiguredEcommerceStateMachine.payment_processor_factory = staticmethod(
        payment_processor_factory
    )
    ConfiguredEcommerceStateMachine.invariant_checks = invariants_tuple
    ConfiguredEcommerceStateMachine.allow_timeouts = allow_timeouts
    ConfiguredEcommerceStateMachine.allow_failures = allow_failures
    ConfiguredEcommerceStateMachine.max_orders = max_orders
    return ConfiguredEcommerceStateMachine


def _extract_invariant_error(exc: BaseException) -> InvariantViolationError | None:
    """Recursively locate an ``InvariantViolationError`` (including in ExceptionGroups)."""
    if isinstance(exc, InvariantViolationError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub_exc in exc.exceptions:
            found = _extract_invariant_error(sub_exc)
            if found is not None:
                return found
    return None


def run_stateful_test(
    state_machine_cls: type[_BaseEcommerceStateMachine],
    *,
    max_examples: int = 60,
    stateful_step_count: int = 25,
    derandomize: bool = False,
    seed: int | None = None,
    raise_on_violation: bool = False,
    coverage_guided: bool = False,
    enable_negative_probes: bool = False,
    milestone_extractor: MilestoneExtractor | None = _UNSET,
) -> StatefulTestResult:
    """Execute a Hypothesis stateful test run and return a structured result.

    When Hypothesis detects an ``InvariantViolationError``, it shrinks the
    failing sequence to a minimal counterexample before re-raising. This helper
    captures that shrunk ``FailureReport`` unless ``raise_on_violation=True``.

    When ``seed`` is provided (an integer), it seeds Hypothesis's PRNG for this
    run via ``@hypothesis.seed(seed)`` on an ephemeral state-machine subclass,
    overriding ``derandomize`` for that invocation without mutating global
    Hypothesis state.
    """
    if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples < 1:
        raise ValueError(f"max_examples must be an integer >= 1, got {max_examples!r}.")
    if (
        isinstance(stateful_step_count, bool)
        or not isinstance(stateful_step_count, int)
        or stateful_step_count < 1
    ):
        raise ValueError(
            f"stateful_step_count must be an integer >= 1, got {stateful_step_count!r}."
        )
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}.")

    is_guided_cls = issubclass(
        state_machine_cls,
        (CoverageGuidedStateMachine, ProbingCoverageGuidedStateMachine),
    )
    is_probing_cls = issubclass(
        state_machine_cls,
        (ProbingEcommerceStateMachine, ProbingCoverageGuidedStateMachine),
    )
    want_guided = coverage_guided or is_guided_cls
    want_probing = enable_negative_probes or is_probing_cls

    effective_cls = state_machine_cls
    if want_guided != is_guided_cls or want_probing != is_probing_cls:
        effective_cls = create_state_machine(
            scenario_name=state_machine_cls.scenario_name,
            initial_inventory=state_machine_cls.initial_inventory,
            payment_processor_factory=state_machine_cls.payment_processor_factory,
            invariants=state_machine_cls.invariant_checks,
            allow_timeouts=state_machine_cls.allow_timeouts,
            allow_failures=state_machine_cls.allow_failures,
            max_orders=state_machine_cls.max_orders,
            coverage_guided=want_guided,
            enable_negative_probes=want_probing,
        )

    test_settings = hypothesis_settings(
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
        derandomize=derandomize,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    resolved_milestone_extractor: MilestoneExtractor | None = (
        getattr(effective_cls, "milestone_extractor", None)
        if milestone_extractor is _UNSET
        else milestone_extractor
    )
    accumulator = MetricsAccumulator(milestone_extractor=resolved_milestone_extractor)

    class MetricsCollectingStateMachine(effective_cls):  # type: ignore[valid-type, misc]
        def teardown(self) -> None:
            try:
                accumulator.record_history(self.engine.history)
            finally:
                super().teardown()

    MetricsCollectingStateMachine.__name__ = effective_cls.__name__
    MetricsCollectingStateMachine._metrics_accumulator = accumulator
    machine_to_run: type[_BaseEcommerceStateMachine] = MetricsCollectingStateMachine
    if seed is not None:
        machine_to_run = hypothesis_seed(seed)(MetricsCollectingStateMachine)

    try:
        run_state_machine_as_test(
            machine_to_run,
            settings=test_settings,
        )
    except BaseException as exc:
        violation_error = _extract_invariant_error(exc)
        if violation_error is None:
            raise
        if raise_on_violation:
            raise violation_error from exc
        return StatefulTestResult(
            scenario_name=effective_cls.scenario_name,
            passed=False,
            failure_report=violation_error.report,
            metrics=accumulator.build(),
            seed=seed,
            max_examples=max_examples,
            stateful_step_count=stateful_step_count,
        )

    return StatefulTestResult(
        scenario_name=effective_cls.scenario_name,
        passed=True,
        failure_report=None,
        metrics=accumulator.build(),
        seed=seed,
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
    )
