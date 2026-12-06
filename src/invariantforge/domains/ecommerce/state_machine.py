"""E-commerce reference-domain Hypothesis state machines and builders.

Builds on the domain-agnostic ``InvariantStateMachine`` and ``InvariantEngine``
to provide state-aware operation generation, deterministic within-run coverage
guidance, and targeted negative-path probing for the simulated e-commerce
order/inventory/payment domain.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, precondition, rule

from invariantforge.adapter import InvariantCheck
from invariantforge.domains.ecommerce.adapter import (
    ECOMMERCE_MILESTONES,
    EcommerceAdapter,
    EcommerceMilestoneExtractor,
)
from invariantforge.engine import InvariantEngine, OperationHistoryEntry
from invariantforge.guidance import (
    prioritize_targets,
    rank_eligible_operations,
)
from invariantforge.invariants import DEFAULT_INVARIANTS
from invariantforge.metrics import MetricsAccumulator, MilestoneExtractor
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
from invariantforge.runner import InvariantStateMachine, _UNSET

_TRACKED_MILESTONES: tuple[str, ...] = ECOMMERCE_MILESTONES
_DEFAULT_ECOMMERCE_MILESTONE_EXTRACTOR = EcommerceMilestoneExtractor()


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


class _BaseEcommerceStateMachine(InvariantStateMachine):
    """Shared e-commerce state-machine base holding eligibility logic and helpers.

    Inherits generic engine lifecycle, transition-coverage teardown, and
    ``@invariant()`` validation from ``InvariantStateMachine``. Defines no
    ``@rule`` methods itself so ``EcommerceStateMachine`` (6 rules) and
    ``CoverageGuidedStateMachine`` (1 guided dispatcher rule) share the exact
    same eligibility rules without activating conflicting rulesets.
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
    engine: InvariantEngine[SystemState, Operation]

    def __init__(self) -> None:
        self._order_counter = 0
        self._key_counter = 0
        self._skus = tuple(sorted(self.initial_inventory.keys()))
        if not self._skus:
            raise ValueError("initial_inventory must contain at least one SKU.")
        super().__init__()

    def create_engine(self) -> InvariantEngine[SystemState, Operation]:
        return InvariantEngine(
            initial_state=SystemState(inventory=dict(self.initial_inventory)),
            adapter=EcommerceAdapter(
                payment_processor=self.payment_processor_factory(),
            ),
            invariants=self.invariant_checks,
            scenario_name=self.scenario_name,
            track_transitions=True,
        )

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


def resolve_ecommerce_state_machine(
    state_machine_cls: type[RuleBasedStateMachine],
    *,
    coverage_guided: bool = False,
    enable_negative_probes: bool = False,
) -> type[RuleBasedStateMachine]:
    """Upgrade an e-commerce state machine when guided/probing flags are requested.

    Raises ``ValueError`` if e-commerce upgrade flags are requested for a
    non-e-commerce ``RuleBasedStateMachine`` subclass.
    """
    if not issubclass(state_machine_cls, _BaseEcommerceStateMachine):
        if coverage_guided or enable_negative_probes:
            raise ValueError(
                "coverage_guided and enable_negative_probes machine upgrades are only "
                "supported for built-in e-commerce state machines; custom domains "
                "should implement guidance or probing inside their own "
                "InvariantStateMachine subclass."
            )
        return state_machine_cls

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

    if want_guided != is_guided_cls or want_probing != is_probing_cls:
        return create_state_machine(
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
    return state_machine_cls


__all__ = [
    "CoverageGuidedStateMachine",
    "EcommerceStateMachine",
    "ProbingCoverageGuidedStateMachine",
    "ProbingEcommerceStateMachine",
    "_BaseEcommerceStateMachine",
    "_MetricsAccumulator",
    "_TRACKED_MILESTONES",
    "create_state_machine",
    "resolve_ecommerce_state_machine",
]
