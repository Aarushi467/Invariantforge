"""Focused tests for Milestone 2B passive exploration metrics."""

from __future__ import annotations

import json
from collections import Counter

from invariantforge.engine import (
    ExplorationMetrics,
    OperationHistoryEntry,
    StatefulTestResult,
    _MetricsAccumulator,
    create_state_machine,
    run_stateful_test,
)
from invariantforge.operations import (
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    IdempotentPaymentProcessor,
    OperationOutcome,
    OperationResult,
    ReleaseInventory,
    ReserveInventory,
    RetryPayment,
)
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    idempotent_payment_scenario,
    replay_sequence_for_scenario,
    run_scenario,
)


def test_passing_stateful_run_returns_populated_metrics() -> None:
    result = run_scenario(
        idempotent_payment_scenario(),
        max_examples=25,
        stateful_step_count=15,
        derandomize=True,
    )

    assert result.passed is True
    assert result.failure_report is None
    assert result.metrics is not None
    assert result.metrics.runs > 0
    assert result.metrics.total_steps > 0
    assert result.metrics.executed_steps == result.metrics.total_steps
    assert result.metrics.precondition_failed_steps == 0
    assert result.metrics.other_rejected_steps == 0
    assert result.metrics.execution_rate == 1.0
    assert sum(result.metrics.operation_counts.values()) == result.metrics.total_steps
    assert sum(result.metrics.outcome_counts.values()) == result.metrics.total_steps
    assert "ReserveInventory" in result.metrics.operation_counts


def test_metrics_counts_match_recorded_history_and_teardown_runs_once_per_instance() -> None:
    expected_runs = 0
    expected_total_steps = 0
    expected_executed_steps = 0
    expected_precondition_failed = 0
    expected_ops: Counter[str] = Counter()
    expected_outcomes: Counter[str] = Counter()

    base_cls = create_state_machine(
        scenario_name="exact_history_match",
        initial_inventory={"SKU-WIDGET": 4, "SKU-GADGET": 4},
        payment_processor_factory=IdempotentPaymentProcessor,
        allow_timeouts=True,
        allow_failures=True,
        max_orders=5,
    )

    class HistoryVerifyingMachine(base_cls):
        def teardown(self) -> None:
            nonlocal expected_runs, expected_total_steps
            nonlocal expected_executed_steps, expected_precondition_failed
            expected_runs += 1
            for entry in self.engine.history:
                expected_total_steps += 1
                expected_ops[type(entry.operation).__name__] += 1
                expected_outcomes[entry.result.outcome.value] += 1
                if entry.result.executed:
                    expected_executed_steps += 1
                if entry.result.outcome == OperationOutcome.PRECONDITION_FAILED:
                    expected_precondition_failed += 1
            super().teardown()

    result = run_stateful_test(
        HistoryVerifyingMachine,
        max_examples=20,
        stateful_step_count=15,
        derandomize=True,
    )

    assert result.passed is True
    assert result.metrics is not None
    assert result.metrics.runs == expected_runs
    assert result.metrics.total_steps == expected_total_steps
    assert result.metrics.executed_steps == expected_executed_steps
    assert result.metrics.precondition_failed_steps == expected_precondition_failed
    assert result.metrics.other_rejected_steps == 0
    assert result.metrics.operation_counts == dict(sorted(expected_ops.items()))
    assert result.metrics.outcome_counts == dict(sorted(expected_outcomes.items()))


def test_rejected_operations_are_counted_separately_from_executed_operations() -> None:
    # 1. Verify accumulator accounting across executed, PRECONDITION_FAILED,
    #    and non-PRECONDITION_FAILED rejected outcomes.
    accumulator = _MetricsAccumulator()
    accumulator.record_history(
        [
            OperationHistoryEntry(
                step=1,
                operation=ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Reserved.",
                ),
            ),
            OperationHistoryEntry(
                step=2,
                operation=ReleaseInventory(order_id="ORD-MISSING"),
                result=OperationResult(
                    executed=False,
                    outcome=OperationOutcome.PRECONDITION_FAILED,
                    message="Missing order.",
                ),
            ),
            OperationHistoryEntry(
                step=3,
                operation=ChargePayment(
                    order_id="ORD-1",
                    idempotency_key="key-1",
                    simulate_failure=True,
                ),
                result=OperationResult(
                    executed=False,
                    outcome=OperationOutcome.PAYMENT_FAILED,
                    message="Rejected before execution.",
                ),
            ),
            OperationHistoryEntry(
                step=4,
                operation=CancelOrder(order_id="ORD-1"),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Cancelled.",
                ),
            ),
        ]
    )

    metrics = accumulator.build()
    assert metrics.runs == 1
    assert metrics.total_steps == 4
    assert metrics.executed_steps == 2
    assert metrics.precondition_failed_steps == 1
    assert metrics.other_rejected_steps == 1
    assert metrics.execution_rate == 0.5
    assert metrics.operation_counts == {
        "CancelOrder": 1,
        "ChargePayment": 1,
        "ReleaseInventory": 1,
        "ReserveInventory": 1,
    }
    assert metrics.outcome_counts == {
        "PAYMENT_FAILED": 1,
        "PRECONDITION_FAILED": 1,
        "SUCCEEDED": 2,
    }

    # 2. Verify real PRECONDITION_FAILED operations during run_stateful_test()
    #    are tracked separately from executed operations.
    base_cls = create_state_machine(
        scenario_name="rejected_steps_stateful",
        initial_inventory={"SKU-1": 3},
        payment_processor_factory=IdempotentPaymentProcessor,
        max_orders=4,
    )

    class RejectingProbeMachine(base_cls):
        def __init__(self) -> None:
            super().__init__()
            # Record a real domain precondition failure without adding/modifying rules.
            self.engine.execute(
                ReleaseInventory(order_id="ORD-DOES-NOT-EXIST"),
                raise_on_violation=True,
            )

    stateful_result = run_stateful_test(
        RejectingProbeMachine,
        max_examples=10,
        stateful_step_count=8,
        derandomize=True,
    )

    assert stateful_result.passed is True
    assert stateful_result.metrics is not None
    assert stateful_result.metrics.precondition_failed_steps > 0
    assert stateful_result.metrics.executed_steps > 0
    assert stateful_result.metrics.other_rejected_steps == 0
    assert (
        stateful_result.metrics.executed_steps
        + stateful_result.metrics.precondition_failed_steps
        == stateful_result.metrics.total_steps
    )
    assert 0.0 < stateful_result.metrics.execution_rate < 1.0


def test_failing_stateful_run_returns_metrics_alongside_failure_report_and_replay_works() -> None:
    buggy_scenario = buggy_timeout_payment_scenario()
    fixed_scenario = idempotent_payment_scenario()

    result = run_scenario(
        buggy_scenario,
        max_examples=60,
        stateful_step_count=25,
        derandomize=True,
    )

    assert result.passed is False
    assert result.failure_report is not None
    assert result.metrics is not None
    assert result.metrics.runs >= 1
    assert result.metrics.total_steps >= len(result.failure_report.operation_history)
    assert result.metrics.executed_steps > 0
    assert result.metrics.outcome_counts.get(OperationOutcome.AMBIGUOUS_TIMEOUT.value, 0) > 0
    assert "RetryPayment" in result.metrics.operation_counts

    # Deterministic replay behavior remains completely unchanged.
    buggy_replay = replay_sequence_for_scenario(
        buggy_scenario,
        result.failure_report.operation_sequence,
    )
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )

    fixed_replay = replay_sequence_for_scenario(
        fixed_scenario,
        result.failure_report.operation_sequence,
    )
    assert fixed_replay.passed is True


def test_execution_rate_is_zero_when_total_steps_is_zero() -> None:
    empty_metrics = ExplorationMetrics()
    assert empty_metrics.total_steps == 0
    assert empty_metrics.execution_rate == 0.0

    zero_step_run = ExplorationMetrics(runs=3, total_steps=0, executed_steps=0)
    assert zero_step_run.execution_rate == 0.0

    # Backward compatibility: StatefulTestResult.metrics defaults to None.
    legacy_result = StatefulTestResult(scenario_name="legacy", passed=True)
    assert legacy_result.metrics is None


def test_metrics_to_dict_returns_ordinary_json_serializable_values() -> None:
    metrics = ExplorationMetrics(
        runs=2,
        total_steps=4,
        executed_steps=3,
        precondition_failed_steps=1,
        other_rejected_steps=0,
        operation_counts={"ReserveInventory": 2, "ChargePayment": 2},
        outcome_counts={"SUCCEEDED": 3, "PRECONDITION_FAILED": 1},
        milestone_counts={
            "orders_confirmed": 1,
            "ambiguous_timeouts": 1,
        },
    )

    as_dict = metrics.to_dict()
    assert type(as_dict) is dict
    assert type(as_dict["operation_counts"]) is dict
    assert type(as_dict["outcome_counts"]) is dict
    assert type(as_dict["milestone_counts"]) is dict
    assert list(as_dict["milestone_counts"].keys()) == [
        "ambiguous_timeouts",
        "orders_confirmed",
    ]
    assert as_dict == {
        "runs": 2,
        "total_steps": 4,
        "executed_steps": 3,
        "precondition_failed_steps": 1,
        "other_rejected_steps": 0,
        "execution_rate": 0.75,
        "operation_counts": {
            "ChargePayment": 2,
            "ReserveInventory": 2,
        },
        "outcome_counts": {
            "PRECONDITION_FAILED": 1,
            "SUCCEEDED": 3,
        },
        "milestone_counts": {
            "ambiguous_timeouts": 1,
            "orders_confirmed": 1,
        },
    }

    # Verify JSON round-trip succeeds with ordinary stdlib types.
    encoded = json.dumps(as_dict)
    assert json.loads(encoded) == as_dict


def test_milestone_counts_track_confirmed_cancelled_refunded_timeout_and_replay() -> None:
    accumulator = _MetricsAccumulator()

    # Run 1:
    # - ORD-1: reserve -> timeout -> idempotent replay -> confirm -> cancel (confirmed + refunded)
    # - ORD-2: reserve -> charge -> cancel without confirming (refunded only, NOT confirmed_orders_cancelled)
    # - ORD-3: reserve -> failed confirm (rejected) -> cancel unpaid (neither confirmed nor refunded)
    # - ORD-4: reserve -> confirm (stays confirmed; must not leak into Run 2)
    accumulator.record_history(
        [
            OperationHistoryEntry(
                step=1,
                operation=ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Reserved ORD-1.",
                ),
            ),
            OperationHistoryEntry(
                step=2,
                operation=ChargePayment(
                    order_id="ORD-1",
                    idempotency_key="key-1",
                    simulate_timeout=True,
                ),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.AMBIGUOUS_TIMEOUT,
                    message="Timed out.",
                ),
            ),
            OperationHistoryEntry(
                step=3,
                operation=RetryPayment(order_id="ORD-1"),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.IDEMPOTENT_REPLAY,
                    message="Replayed PAY-1.",
                ),
            ),
            OperationHistoryEntry(
                step=4,
                operation=ConfirmOrder(order_id="ORD-1"),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Confirmed ORD-1.",
                ),
            ),
            OperationHistoryEntry(
                step=5,
                operation=CancelOrder(order_id="ORD-1"),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Cancelled ORD-1.",
                    details={"refunded_payment_ids": ["PAY-1"]},
                ),
            ),
            OperationHistoryEntry(
                step=6,
                operation=CancelOrder(order_id="ORD-1"),
                result=OperationResult(
                    executed=False,
                    outcome=OperationOutcome.PRECONDITION_FAILED,
                    message="Already cancelled.",
                ),
            ),
            OperationHistoryEntry(
                step=7,
                operation=CancelOrder(order_id="ORD-2"),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Cancelled paid pending ORD-2.",
                    details={"refunded_payment_ids": ["PAY-2"]},
                ),
            ),
            OperationHistoryEntry(
                step=8,
                operation=ConfirmOrder(order_id="ORD-3"),
                result=OperationResult(
                    executed=False,
                    outcome=OperationOutcome.PRECONDITION_FAILED,
                    message="Unpaid order cannot confirm.",
                ),
            ),
            OperationHistoryEntry(
                step=9,
                operation=CancelOrder(order_id="ORD-3"),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Cancelled unpaid ORD-3.",
                    details={"refunded_payment_ids": []},
                ),
            ),
            OperationHistoryEntry(
                step=10,
                operation=ConfirmOrder(order_id="ORD-4"),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Confirmed ORD-4.",
                ),
            ),
        ]
    )

    # Run 2: cancels ORD-4 without confirming it in Run 2.
    # Confirmed order tracking must be scoped per run, so this must NOT count
    # as confirmed_orders_cancelled.
    accumulator.record_history(
        [
            OperationHistoryEntry(
                step=1,
                operation=CancelOrder(order_id="ORD-4"),
                result=OperationResult(
                    executed=True,
                    outcome=OperationOutcome.SUCCEEDED,
                    message="Cancelled unconfirmed ORD-4 in run 2.",
                    details={"refunded_payment_ids": []},
                ),
            ),
        ]
    )

    metrics = accumulator.build()
    assert metrics.runs == 2
    assert metrics.total_steps == 11
    assert metrics.executed_steps == 9
    assert metrics.precondition_failed_steps == 2
    assert metrics.milestone_counts == {
        "ambiguous_timeouts": 1,
        "confirmed_orders_cancelled": 1,
        "idempotent_replays": 1,
        "orders_confirmed": 2,
        "refunded_cancellations": 2,
    }


def test_format_summary_for_empty_and_populated_metrics() -> None:
    empty_summary = ExplorationMetrics().format_summary()
    assert empty_summary == "\n".join(
        [
            "Exploration Metrics Summary",
            "  Runs observed: 0",
            "  Steps: 0 total (0 executed, 0 precondition failed, 0 other rejected)",
            "  Execution rate: 0.0%",
            "  Operations:",
            "    (none)",
            "  Outcomes:",
            "    (none)",
            "  Milestones:",
            "    (none)",
        ]
    )

    populated = ExplorationMetrics(
        runs=3,
        total_steps=4,
        executed_steps=3,
        precondition_failed_steps=1,
        other_rejected_steps=0,
        operation_counts={"ReserveInventory": 2, "ConfirmOrder": 2},
        outcome_counts={"SUCCEEDED": 3, "PRECONDITION_FAILED": 1},
        milestone_counts={
            "orders_confirmed": 1,
            "ambiguous_timeouts": 0,
        },
    )
    assert populated.format_summary() == "\n".join(
        [
            "Exploration Metrics Summary",
            "  Runs observed: 3",
            "  Steps: 4 total (3 executed, 1 precondition failed, 0 other rejected)",
            "  Execution rate: 75.0%",
            "  Operations:",
            "    ConfirmOrder: 2",
            "    ReserveInventory: 2",
            "  Outcomes:",
            "    PRECONDITION_FAILED: 1",
            "    SUCCEEDED: 3",
            "  Milestones:",
            "    ambiguous_timeouts: 0",
            "    orders_confirmed: 1",
        ]
    )


def test_stateful_run_populates_milestone_counts_schema_and_summary() -> None:
    result = run_scenario(
        idempotent_payment_scenario(),
        max_examples=20,
        stateful_step_count=15,
        derandomize=True,
    )

    assert result.passed is True
    assert result.metrics is not None
    expected_keys = [
        "ambiguous_timeouts",
        "confirmed_orders_cancelled",
        "idempotent_replays",
        "orders_confirmed",
        "refunded_cancellations",
    ]
    assert list(result.metrics.milestone_counts.keys()) == expected_keys
    assert all(
        isinstance(value, int) and value >= 0
        for value in result.metrics.milestone_counts.values()
    )

    serialized = result.metrics.to_dict()
    assert list(serialized["milestone_counts"].keys()) == expected_keys
    assert json.loads(json.dumps(serialized)) == serialized

    summary = result.metrics.format_summary()
    assert "Exploration Metrics Summary" in summary
    assert "Milestones:" in summary
    for key in expected_keys:
        assert f"    {key}: " in summary
