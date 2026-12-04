"""Focused tests for Milestone 3 deterministic within-run coverage guidance."""

from __future__ import annotations

from invariantforge.engine import (
    CoverageGuidedStateMachine,
    EcommerceStateMachine,
    OperationHistoryEntry,
    create_state_machine,
    run_stateful_test,
)
from invariantforge.guidance import (
    prioritize_targets,
    rank_eligible_operations,
    summarize_run_coverage,
)
from invariantforge.models import (
    Order,
    OrderPaymentState,
    OrderStatus,
    Reservation,
    ReservationStatus,
    SystemState,
)
from invariantforge.operations import (
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    IdempotentPaymentProcessor,
    OperationOutcome,
    OperationResult,
    ReserveInventory,
    RetryPayment,
)
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    build_state_machine_for_scenario,
    idempotent_payment_scenario,
    replay_sequence_for_scenario,
    run_scenario,
)


def _entry(
    step: int,
    operation: object,
    *,
    executed: bool = True,
    outcome: OperationOutcome = OperationOutcome.SUCCEEDED,
    details: dict[str, object] | None = None,
) -> OperationHistoryEntry:
    return OperationHistoryEntry(
        step=step,
        operation=operation,  # type: ignore[arg-type]
        result=OperationResult(
            executed=executed,
            outcome=outcome,
            message="ok",
            details=dict(details or {}),
        ),
    )


def test_summarize_run_coverage_ignores_rejected_entries_and_tracks_milestones() -> None:
    history = [
        _entry(1, ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1)),
        _entry(
            2,
            ConfirmOrder(order_id="ORD-1"),
            executed=False,
            outcome=OperationOutcome.PRECONDITION_FAILED,
        ),
        _entry(
            3,
            ChargePayment(order_id="ORD-1", idempotency_key="k1", simulate_timeout=True),
            outcome=OperationOutcome.AMBIGUOUS_TIMEOUT,
        ),
        _entry(
            4,
            RetryPayment(order_id="ORD-1"),
            outcome=OperationOutcome.IDEMPOTENT_REPLAY,
        ),
        _entry(5, ConfirmOrder(order_id="ORD-1")),
        _entry(
            6,
            CancelOrder(order_id="ORD-1"),
            details={"refunded_payment_ids": ["PAY-1"]},
        ),
    ]

    summary = summarize_run_coverage(history)
    assert summary.executed_operation_counts == {
        "CancelOrder": 1,
        "ChargePayment": 1,
        "ConfirmOrder": 1,
        "ReserveInventory": 1,
        "RetryPayment": 1,
    }
    assert summary.reached_milestones == frozenset(
        {
            "ambiguous_timeouts",
            "confirmed_orders_cancelled",
            "idempotent_replays",
            "orders_confirmed",
            "refunded_cancellations",
        }
    )


def test_rank_eligible_operations_prefers_unexecuted_and_unreached_milestones() -> None:
    state = SystemState(inventory={"SKU-1": 3})
    state.reservations["RES-1"] = Reservation("RES-1", "ORD-1", "SKU-1", 1, ReservationStatus.ACTIVE)
    state.orders["ORD-1"] = Order(
        order_id="ORD-1",
        sku="SKU-1",
        quantity=1,
        amount_cents=1000,
        status=OrderStatus.PENDING,
        payment_state=OrderPaymentState.PAID,
        payment_id="PAY-1",
        reservation_id="RES-1",
    )

    history = [
        _entry(1, ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1)),
        _entry(2, ChargePayment(order_id="ORD-1", idempotency_key="k1")),
    ]
    eligible = {
        "ReserveInventory": ["SKU-1"],
        "ReleaseInventory": ["ORD-1"],
        "ChargePayment": [],
        "RetryPayment": [],
        "ConfirmOrder": ["ORD-1"],
        "CancelOrder": ["ORD-1"],
    }

    ranked = rank_eligible_operations(eligible, state, history, allow_timeouts=True)
    # ConfirmOrder (count 0, milestone bonus 3) ranks ahead of CancelOrder (count 0, bonus 2),
    # ReleaseInventory (count 0, bonus 0), and already-executed ReserveInventory (count 1).
    assert ranked == [
        "ConfirmOrder",
        "CancelOrder",
        "ReleaseInventory",
        "ReserveInventory",
    ]

    # Once ConfirmOrder and CancelOrder have both executed and their milestones are reached,
    # unexecuted ReleaseInventory (count 0) moves to the front.
    history_after = [
        *history,
        _entry(3, ConfirmOrder(order_id="ORD-1")),
        _entry(4, CancelOrder(order_id="ORD-1"), details={"refunded_payment_ids": ["PAY-1"]}),
    ]
    ranked_after = rank_eligible_operations(eligible, state, history_after, allow_timeouts=True)
    assert ranked_after[0] == "ReleaseInventory"


def test_prioritize_targets_favors_confirmed_and_timeout_orders_for_unreached_milestones() -> None:
    state = SystemState(inventory={"SKU-1": 3})
    state.orders["ORD-1"] = Order(
        order_id="ORD-1",
        sku="SKU-1",
        quantity=1,
        amount_cents=1000,
        status=OrderStatus.PENDING,
        payment_state=OrderPaymentState.UNPAID,
    )
    state.orders["ORD-2"] = Order(
        order_id="ORD-2",
        sku="SKU-1",
        quantity=1,
        amount_cents=1000,
        status=OrderStatus.PENDING,
        payment_state=OrderPaymentState.PAID,
        payment_id="PAY-2",
    )
    state.orders["ORD-3"] = Order(
        order_id="ORD-3",
        sku="SKU-1",
        quantity=1,
        amount_cents=1000,
        status=OrderStatus.CONFIRMED,
        confirmed=True,
        payment_state=OrderPaymentState.PAID,
        payment_id="PAY-3",
    )

    # For CancelOrder with unreached confirmed_orders_cancelled & refunded_cancellations:
    # CONFIRMED ORD-3 first, then PAID ORD-2, then UNPAID ORD-1.
    assert prioritize_targets(
        "CancelOrder",
        ["ORD-1", "ORD-2", "ORD-3"],
        state,
        history=[],
    ) == ["ORD-3", "ORD-2", "ORD-1"]

    # For RetryPayment with unreached idempotent_replays: TIMEOUT_AMBIGUOUS ahead of FAILED.
    state.orders["ORD-1"].payment_state = OrderPaymentState.FAILED
    state.orders["ORD-2"].payment_state = OrderPaymentState.TIMEOUT_AMBIGUOUS
    assert prioritize_targets(
        "RetryPayment",
        ["ORD-1", "ORD-2"],
        state,
        history=[],
    ) == ["ORD-2", "ORD-1"]

    # Once milestones are already reached, target ordering falls back to sorted IDs.
    completed_history = [
        _entry(1, RetryPayment(order_id="ORD-9"), outcome=OperationOutcome.IDEMPOTENT_REPLAY),
        _entry(2, ConfirmOrder(order_id="ORD-9")),
        _entry(3, CancelOrder(order_id="ORD-9"), details={"refunded_payment_ids": ["PAY-9"]}),
    ]
    assert prioritize_targets(
        "CancelOrder",
        ["ORD-3", "ORD-1", "ORD-2"],
        state,
        history=completed_history,
    ) == ["ORD-1", "ORD-2", "ORD-3"]
    assert prioritize_targets(
        "RetryPayment",
        ["ORD-2", "ORD-1"],
        state,
        history=completed_history,
    ) == ["ORD-1", "ORD-2"]


def test_guided_state_machine_has_single_dispatch_rule_and_is_opt_in() -> None:
    scenario = idempotent_payment_scenario()
    default_cls = build_state_machine_for_scenario(scenario)
    guided_cls = build_state_machine_for_scenario(scenario, coverage_guided=True)

    assert issubclass(default_cls, EcommerceStateMachine)
    assert not issubclass(default_cls, CoverageGuidedStateMachine)
    assert issubclass(guided_cls, CoverageGuidedStateMachine)
    assert not issubclass(guided_cls, EcommerceStateMachine)

    default_rule_names = {r.function.__name__ for r in default_cls().rules}
    guided_rule_names = {r.function.__name__ for r in guided_cls().rules}
    assert default_rule_names == {
        "reserve_inventory",
        "release_inventory",
        "charge_payment",
        "retry_payment",
        "confirm_order",
        "cancel_order",
    }
    assert guided_rule_names == {"execute_guided_step"}


def test_guided_and_exploratory_branches_both_execute_valid_operations() -> None:
    guided_cls = create_state_machine(
        scenario_name="branch_check",
        initial_inventory={"SKU-A": 4},
        payment_processor_factory=IdempotentPaymentProcessor,
        allow_timeouts=True,
        allow_failures=False,
        max_orders=4,
        coverage_guided=True,
    )
    machine = guided_cls()

    # Step 1 (guided): only ReserveInventory is eligible.
    machine.execute_guided_step(
        mode_draw=0,
        op_idx=0,
        target_idx=0,
        quantity_choice=0,
        unit_price_cents=1000,
        simulate_timeout=False,
        simulate_failure=False,
    )
    assert isinstance(machine.engine.history[-1].operation, ReserveInventory)

    # Step 2 (guided): ChargePayment is ranked #1 (count 0 + timeout milestone bonus).
    machine.execute_guided_step(
        mode_draw=0,
        op_idx=0,
        target_idx=0,
        quantity_choice=0,
        unit_price_cents=1000,
        simulate_timeout=True,
        simulate_failure=False,
    )
    assert isinstance(machine.engine.history[-1].operation, ChargePayment)
    assert machine.engine.history[-1].result.outcome == OperationOutcome.AMBIGUOUS_TIMEOUT

    # Step 3 (exploratory, mode_draw == 3): can select an eligible operation other than RetryPayment.
    eligible_ops = sorted(
        op for op, targets in machine._eligible_targets_by_operation().items() if targets
    )
    reserve_index = eligible_ops.index("ReserveInventory")
    machine.execute_guided_step(
        mode_draw=3,
        op_idx=reserve_index,
        target_idx=0,
        quantity_choice=0,
        unit_price_cents=500,
        simulate_timeout=False,
        simulate_failure=False,
    )
    assert isinstance(machine.engine.history[-1].operation, ReserveInventory)
    assert all(entry.result.executed for entry in machine.engine.history)


def test_coverage_guided_stateful_run_preserves_invariants_and_reaches_broad_coverage() -> None:
    result = run_scenario(
        idempotent_payment_scenario(),
        max_examples=30,
        stateful_step_count=20,
        derandomize=True,
        coverage_guided=True,
    )

    assert result.passed is True
    assert result.failure_report is None
    assert result.metrics is not None
    assert result.metrics.runs > 0
    assert result.metrics.total_steps > 0
    assert result.metrics.precondition_failed_steps == 0
    assert result.metrics.execution_rate == 1.0

    # Guided exploration reaches all 6 operations and all 5 lifecycle milestones.
    assert set(result.metrics.operation_counts.keys()) == {
        "CancelOrder",
        "ChargePayment",
        "ConfirmOrder",
        "ReleaseInventory",
        "ReserveInventory",
        "RetryPayment",
    }
    assert all(count > 0 for count in result.metrics.milestone_counts.values())


def test_run_stateful_test_accepts_coverage_guided_flag_for_existing_machine_class() -> None:
    base_cls = create_state_machine(
        scenario_name="direct_guided_flag",
        initial_inventory={"SKU-1": 4},
        payment_processor_factory=IdempotentPaymentProcessor,
        max_orders=4,
    )
    result = run_stateful_test(
        base_cls,
        max_examples=15,
        stateful_step_count=15,
        derandomize=True,
        coverage_guided=True,
    )

    assert result.passed is True
    assert result.metrics is not None
    assert result.metrics.precondition_failed_steps == 0
    assert result.metrics.executed_steps > 0


def test_coverage_guided_detects_buggy_double_charge_shrinks_and_replays() -> None:
    buggy_scenario = buggy_timeout_payment_scenario()
    fixed_scenario = idempotent_payment_scenario()

    result = run_scenario(
        buggy_scenario,
        max_examples=60,
        stateful_step_count=25,
        derandomize=True,
        coverage_guided=True,
    )

    assert result.passed is False
    report = result.failure_report
    assert report is not None
    assert result.metrics is not None
    assert result.metrics.runs >= 1
    assert report.violated_invariant.invariant_name == "no_duplicate_order_charges"
    assert len(report.operation_sequence) == 3
    assert isinstance(report.operation_sequence[0], ReserveInventory)
    assert isinstance(report.operation_sequence[1], ChargePayment)
    assert isinstance(report.operation_sequence[2], RetryPayment)
    assert all(entry.result.executed for entry in report.operation_history)

    buggy_replay = replay_sequence_for_scenario(buggy_scenario, report.operation_sequence)
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )

    fixed_replay = replay_sequence_for_scenario(fixed_scenario, report.operation_sequence)
    assert fixed_replay.passed is True
