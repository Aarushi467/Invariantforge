"""Focused tests for Milestone 2A state-aware sequence generation."""

from __future__ import annotations

from hypothesis import HealthCheck, settings as hypothesis_settings
from hypothesis.stateful import run_state_machine_as_test

from invariantforge.engine import EcommerceStateMachine, create_state_machine
from invariantforge.models import OrderPaymentState, OrderStatus
from invariantforge.operations import (
    IdempotentPaymentProcessor,
    OperationOutcome,
    ReserveInventory,
    RetryPayment,
)
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    idempotent_payment_scenario,
    replay_sequence_for_scenario,
    run_scenario,
)


def test_eligible_target_helpers_return_sorted_eligible_orders_only() -> None:
    machine_cls = create_state_machine(
        scenario_name="eligible_helpers_test",
        initial_inventory={"SKU-A": 10},
        payment_processor_factory=IdempotentPaymentProcessor,
        max_orders=6,
    )
    machine = machine_cls()

    # Reserve 5 orders: ORD-1 through ORD-5.
    for _ in range(5):
        machine.reserve_inventory(
            sku_idx=0,
            quantity_choice=0,
            unit_price_cents=1000,
        )

    # ORD-1: confirmed (eligible only for cancel)
    machine.charge_payment(order_idx=0, simulate_timeout=False, simulate_failure=False)
    machine.confirm_order(order_idx=0)

    # ORD-2: cancelled (ineligible for every order operation)
    # Eligible cancel list is ["ORD-1", "ORD-2", "ORD-3", "ORD-4", "ORD-5"], idx 1 -> ORD-2
    machine.cancel_order(order_idx=1)

    # ORD-3: timeout ambiguous (eligible for retry, release, cancel)
    # Eligible charge list is ["ORD-3", "ORD-4", "ORD-5"], idx 0 -> ORD-3
    machine.charge_payment(order_idx=0, simulate_timeout=True, simulate_failure=False)

    # ORD-4: paid pending (eligible for confirm, release, cancel)
    # Eligible charge list is ["ORD-4", "ORD-5"], idx 0 -> ORD-4
    machine.charge_payment(order_idx=0, simulate_timeout=False, simulate_failure=False)

    # ORD-5: unpaid pending with active reservation (eligible for charge, release, cancel)
    assert machine._eligible_orders_for_charge() == ["ORD-5"]
    assert machine._eligible_orders_for_retry() == ["ORD-3"]
    assert machine._eligible_orders_for_confirm() == ["ORD-4"]
    assert machine._eligible_orders_for_release() == ["ORD-3", "ORD-4", "ORD-5"]
    assert machine._eligible_orders_for_cancel() == ["ORD-1", "ORD-3", "ORD-4", "ORD-5"]

    # Releasing ORD-3's inventory removes it from retry and release eligibility.
    machine.release_inventory(order_idx=0)
    assert machine._eligible_orders_for_retry() == []
    assert machine._eligible_orders_for_release() == ["ORD-4", "ORD-5"]


def test_hypothesis_generated_sequences_do_not_select_ineligible_orders() -> None:
    observed_steps = 0
    precondition_failures = 0

    base_cls = create_state_machine(
        scenario_name="no_ineligible_targets",
        initial_inventory={"SKU-WIDGET": 5, "SKU-GADGET": 5},
        payment_processor_factory=IdempotentPaymentProcessor,
        allow_timeouts=True,
        allow_failures=True,
        max_orders=6,
    )

    class ObservingStateMachine(base_cls):
        def teardown(self) -> None:
            nonlocal observed_steps, precondition_failures
            for entry in self.engine.history:
                observed_steps += 1
                if entry.result.outcome == OperationOutcome.PRECONDITION_FAILED:
                    precondition_failures += 1
            super().teardown()

    run_state_machine_as_test(
        ObservingStateMachine,
        settings=hypothesis_settings(
            max_examples=40,
            stateful_step_count=25,
            derandomize=True,
            database=None,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        ),
    )

    assert observed_steps > 0
    assert precondition_failures == 0


def test_failed_reservations_do_not_consume_order_limit() -> None:
    machine_cls = create_state_machine(
        scenario_name="failed_reservation_accounting",
        initial_inventory={"SKU-LIMITED": 2},
        payment_processor_factory=IdempotentPaymentProcessor,
        max_orders=2,
    )
    machine = machine_cls()

    # Artificially empty inventory and directly invoke reserve_inventory three times.
    machine.engine.state.inventory["SKU-LIMITED"] = 0
    for _ in range(3):
        machine.reserve_inventory(
            sku_idx=0,
            quantity_choice=0,
            unit_price_cents=1000,
        )

    assert machine._order_counter == 0
    assert machine.engine.state.orders == {}
    assert all(
        entry.result.outcome == OperationOutcome.PRECONDITION_FAILED
        for entry in machine.engine.history
    )

    # Restore stock and confirm both max_orders slots are still available.
    machine.engine.state.inventory["SKU-LIMITED"] = 2
    machine.reserve_inventory(
        sku_idx=0,
        quantity_choice=0,
        unit_price_cents=1000,
    )
    machine.reserve_inventory(
        sku_idx=0,
        quantity_choice=0,
        unit_price_cents=1000,
    )

    assert machine._order_counter == 2
    assert sorted(machine.engine.state.orders.keys()) == ["ORD-1", "ORD-2"]
    assert machine.engine.state.inventory["SKU-LIMITED"] == 0


def test_reservation_quantity_boundaries_and_exact_depletion_under_hypothesis() -> None:
    assert EcommerceStateMachine._choose_reserve_quantity(5, 0) == 1
    assert EcommerceStateMachine._choose_reserve_quantity(5, 1) == 5
    for choice in range(2, 12):
        qty = EcommerceStateMachine._choose_reserve_quantity(5, choice)
        assert 1 <= qty <= 5

    saw_single_step_full_depletion = False
    saw_min_quantity = False

    base_cls = create_state_machine(
        scenario_name="exact_depletion_probe",
        initial_inventory={"SKU-BULK": 5},
        payment_processor_factory=IdempotentPaymentProcessor,
        allow_timeouts=True,
        allow_failures=True,
        max_orders=4,
    )

    class DepletionObservingMachine(base_cls):
        def teardown(self) -> None:
            nonlocal saw_single_step_full_depletion, saw_min_quantity
            for entry in self.engine.history:
                if (
                    isinstance(entry.operation, ReserveInventory)
                    and entry.result.executed
                ):
                    if entry.operation.quantity == 5:
                        saw_single_step_full_depletion = True
                    if entry.operation.quantity == 1:
                        saw_min_quantity = True
            super().teardown()

    run_state_machine_as_test(
        DepletionObservingMachine,
        settings=hypothesis_settings(
            max_examples=40,
            stateful_step_count=15,
            derandomize=True,
            database=None,
            deadline=None,
            suppress_health_check=[HealthCheck.too_slow],
        ),
    )

    assert saw_single_step_full_depletion is True
    assert saw_min_quantity is True


def test_bug_detection_shrinking_and_deterministic_replay_still_work() -> None:
    buggy_scenario = buggy_timeout_payment_scenario()
    fixed_scenario = idempotent_payment_scenario()

    result = run_scenario(
        buggy_scenario,
        max_examples=60,
        stateful_step_count=25,
        derandomize=True,
    )

    assert result.passed is False
    report = result.failure_report
    assert report is not None
    assert report.violated_invariant.invariant_name == "no_duplicate_order_charges"
    assert len(report.operation_sequence) < 25
    assert all(entry.result.executed for entry in report.operation_history)
    assert isinstance(report.operation_sequence[0], ReserveInventory)
    assert isinstance(report.operation_sequence[-1], RetryPayment)
    assert any(
        entry.result.outcome == OperationOutcome.AMBIGUOUS_TIMEOUT
        for entry in report.operation_history
    )

    # Deterministic replay reproduces the failure on the buggy processor and passes on the fixed one.
    buggy_replay = replay_sequence_for_scenario(buggy_scenario, report.operation_sequence)
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )

    fixed_replay = replay_sequence_for_scenario(fixed_scenario, report.operation_sequence)
    assert fixed_replay.passed is True
    order_id = report.violated_invariant.details["order_id"]
    assert fixed_replay.final_state.orders[order_id].status == OrderStatus.PENDING
    assert fixed_replay.final_state.orders[order_id].payment_state == OrderPaymentState.PAID
