"""Focused tests for Milestone 2B passive exploration metrics."""

from __future__ import annotations

import json
from collections import Counter

import pytest

import invariantforge.engine as engine_module
from invariantforge.adapter import ECOMMERCE_MILESTONES, EcommerceMilestoneExtractor
from invariantforge.engine import (
    ExplorationMetrics,
    InvariantEngine,
    OperationHistoryEntry,
    StateTransition,
    StatefulTestResult,
    _MetricsAccumulator,
    _state_fingerprint,
    create_state_machine,
    run_stateful_test,
)
from invariantforge.guidance import summarize_run_coverage
from invariantforge.metrics import MetricsAccumulator
from invariantforge.models import Order, SystemState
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
    create_engine_for_scenario,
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
        unique_states=4,
        unique_transitions=3,
        state_changing_steps=3,
        unique_transitions_by_operation={"ReserveInventory": 2, "ChargePayment": 1},
    )

    as_dict = metrics.to_dict()
    assert type(as_dict) is dict
    assert type(as_dict["operation_counts"]) is dict
    assert type(as_dict["outcome_counts"]) is dict
    assert type(as_dict["milestone_counts"]) is dict
    assert type(as_dict["unique_transitions_by_operation"]) is dict
    assert list(as_dict["milestone_counts"].keys()) == [
        "ambiguous_timeouts",
        "orders_confirmed",
    ]
    assert list(as_dict["unique_transitions_by_operation"].keys()) == [
        "ChargePayment",
        "ReserveInventory",
    ]
    assert as_dict == {
        "runs": 2,
        "total_steps": 4,
        "executed_steps": 3,
        "precondition_failed_steps": 1,
        "other_rejected_steps": 0,
        "execution_rate": 0.75,
        "unique_states": 4,
        "unique_transitions": 3,
        "state_changing_steps": 3,
        "unique_transitions_by_operation": {
            "ChargePayment": 1,
            "ReserveInventory": 2,
        },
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
            "  State coverage: 0 unique states, 0 unique transitions, 0 state-changing steps",
            "  Unique transitions by operation:",
            "    (none)",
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
        unique_states=5,
        unique_transitions=3,
        state_changing_steps=3,
        unique_transitions_by_operation={"ReserveInventory": 2, "ConfirmOrder": 1},
    )
    assert populated.format_summary() == "\n".join(
        [
            "Exploration Metrics Summary",
            "  Runs observed: 3",
            "  Steps: 4 total (3 executed, 1 precondition failed, 0 other rejected)",
            "  Execution rate: 75.0%",
            "  State coverage: 5 unique states, 3 unique transitions, 3 state-changing steps",
            "  Unique transitions by operation:",
            "    ConfirmOrder: 1",
            "    ReserveInventory: 2",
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
    assert result.metrics.unique_states >= 1
    assert result.metrics.unique_transitions >= 1
    assert result.metrics.state_changing_steps > 0
    assert (
        result.metrics.unique_transitions
        <= result.metrics.state_changing_steps
        <= result.metrics.executed_steps
    )
    assert (
        sum(result.metrics.unique_transitions_by_operation.values())
        == result.metrics.unique_transitions
    )
    assert list(result.metrics.unique_transitions_by_operation.keys()) == sorted(
        result.metrics.unique_transitions_by_operation.keys()
    )

    serialized = result.metrics.to_dict()
    assert list(serialized["milestone_counts"].keys()) == expected_keys
    assert serialized["unique_states"] == result.metrics.unique_states
    assert serialized["unique_transitions"] == result.metrics.unique_transitions
    assert serialized["state_changing_steps"] == result.metrics.state_changing_steps
    assert (
        serialized["unique_transitions_by_operation"]
        == result.metrics.unique_transitions_by_operation
    )
    assert json.loads(json.dumps(serialized)) == serialized

    summary = result.metrics.format_summary()
    assert "Exploration Metrics Summary" in summary
    assert "State coverage:" in summary
    assert "Unique transitions by operation:" in summary
    assert "Milestones:" in summary
    for key in expected_keys:
        assert f"    {key}: " in summary


def test_transition_tracking_is_disabled_by_default_without_fingerprint_overhead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fingerprint_calls = 0
    real_fingerprint = engine_module._state_fingerprint

    def _counting_fingerprint(state: SystemState) -> tuple[object, ...]:
        nonlocal fingerprint_calls
        fingerprint_calls += 1
        return real_fingerprint(state)

    monkeypatch.setattr(engine_module, "_state_fingerprint", _counting_fingerprint)

    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 5}),
        payment_processor=IdempotentPaymentProcessor(),
    )
    assert engine.track_transitions is False
    assert engine.observed_states == set()
    assert engine.observed_transitions == []
    assert fingerprint_calls == 0

    entry = engine.execute(
        ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1, unit_price_cents=1000)
    )
    assert entry.result.executed is True
    assert engine.observed_states == set()
    assert engine.observed_transitions == []
    # Valid non-payment operation with tracking disabled incurs zero fingerprint calls.
    assert fingerprint_calls == 0

    scenario_engine = create_engine_for_scenario(idempotent_payment_scenario())
    assert scenario_engine.track_transitions is False
    assert scenario_engine.observed_states == set()
    assert scenario_engine.observed_transitions == []


def test_transition_tracking_records_initial_state_even_with_zero_operations() -> None:
    initial_state = SystemState(inventory={"SKU-1": 3})
    expected_initial_fp = _state_fingerprint(initial_state)

    engine = InvariantEngine(
        initial_state=initial_state,
        payment_processor=IdempotentPaymentProcessor(),
        track_transitions=True,
    )
    assert engine.track_transitions is True
    assert engine.observed_states == {expected_initial_fp}
    assert engine.observed_transitions == []

    accumulator = _MetricsAccumulator()
    accumulator.record_history(
        engine.history,
        observed_states=engine.observed_states,
        observed_transitions=engine.observed_transitions,
    )
    metrics = accumulator.build()
    assert metrics.runs == 1
    assert metrics.total_steps == 0
    assert metrics.unique_states == 1
    assert metrics.unique_transitions == 0
    assert metrics.state_changing_steps == 0


def test_repeated_identical_transitions_count_once_as_unique_transition() -> None:
    accumulator = _MetricsAccumulator()

    for _ in range(2):
        engine = InvariantEngine(
            initial_state=SystemState(inventory={"SKU-1": 5}),
            payment_processor=IdempotentPaymentProcessor(),
            track_transitions=True,
        )
        engine.execute(
            ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1, unit_price_cents=1000)
        )
        engine.execute(
            ChargePayment(order_id="ORD-1", idempotency_key="key-1")
        )
        accumulator.record_history(
            engine.history,
            observed_states=engine.observed_states,
            observed_transitions=engine.observed_transitions,
        )

    metrics = accumulator.build()
    assert metrics.runs == 2
    assert metrics.total_steps == 4
    assert metrics.executed_steps == 4
    assert metrics.unique_states == 3
    assert metrics.unique_transitions == 2
    assert metrics.state_changing_steps == 4
    assert metrics.operation_counts == {
        "ChargePayment": 2,
        "ReserveInventory": 2,
    }


def test_different_operation_types_are_distinct_transitions() -> None:
    # 1. Even if two transitions share identical before/after fingerprints,
    #    distinct operation class names produce distinct StateTransition entries.
    fp_a = _state_fingerprint(SystemState(inventory={"SKU-1": 2}))
    fp_b = _state_fingerprint(SystemState(inventory={"SKU-1": 1}))
    t1 = StateTransition("ReserveInventory", fp_a, fp_b)
    t2 = StateTransition("CancelOrder", fp_a, fp_b)
    assert t1 != t2

    acc = _MetricsAccumulator()
    acc.record_history(
        [],
        observed_states={fp_a, fp_b},
        observed_transitions=[t1, t2],
    )
    acc_metrics = acc.build()
    assert acc_metrics.unique_states == 2
    assert acc_metrics.unique_transitions == 2
    assert acc_metrics.state_changing_steps == 2

    # 2. Two real engine branches starting from the same reserved state using
    #    ReleaseInventory vs CancelOrder record distinct transitions.
    engine_release = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 3}),
        payment_processor=IdempotentPaymentProcessor(),
        track_transitions=True,
    )
    engine_release.execute(
        ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1, unit_price_cents=1000)
    )
    engine_release.execute(ReleaseInventory(order_id="ORD-1"))

    engine_cancel = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 3}),
        payment_processor=IdempotentPaymentProcessor(),
        track_transitions=True,
    )
    engine_cancel.execute(
        ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1, unit_price_cents=1000)
    )
    engine_cancel.execute(CancelOrder(order_id="ORD-1"))

    assert engine_release.observed_transitions[1].operation_name == "ReleaseInventory"
    assert engine_cancel.observed_transitions[1].operation_name == "CancelOrder"
    assert (
        engine_release.observed_transitions[1].before_state
        == engine_cancel.observed_transitions[1].before_state
    )
    assert engine_release.observed_transitions[1] != engine_cancel.observed_transitions[1]

    branch_acc = _MetricsAccumulator()
    for engine in (engine_release, engine_cancel):
        branch_acc.record_history(
            engine.history,
            observed_states=engine.observed_states,
            observed_transitions=engine.observed_transitions,
        )
    branch_metrics = branch_acc.build()
    # Initial state + shared reserved state + released state + cancelled state = 4 states.
    assert branch_metrics.unique_states == 4
    # Shared ReserveInventory + ReleaseInventory + CancelOrder = 3 unique transitions.
    assert branch_metrics.unique_transitions == 3
    assert branch_metrics.state_changing_steps == 4


def test_rejected_and_no_mutation_operations_do_not_count_as_transitions() -> None:
    class RejectingAndNoOpProcessor:
        name: str = "reject_or_noop"

        def process_payment(
            self,
            state: SystemState,
            order: Order,
            idempotency_key: str,
            *,
            simulate_timeout: bool = False,
            simulate_failure: bool = False,
        ) -> OperationResult:
            if simulate_failure:
                # Processor-level rejection leaving state untouched.
                return OperationResult(
                    executed=False,
                    outcome=OperationOutcome.PAYMENT_FAILED,
                    message="Clean rejection without mutation.",
                )
            # Executed no-op leaving state untouched.
            return OperationResult(
                executed=True,
                outcome=OperationOutcome.SUCCEEDED,
                message="No-op execution without state change.",
            )

    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 3}),
        payment_processor=RejectingAndNoOpProcessor(),
        track_transitions=True,
    )
    initial_fp = _state_fingerprint(engine.state)

    # 1. Precondition-rejected operation leaves state unchanged.
    rejected_precond = engine.execute(ReleaseInventory(order_id="ORD-MISSING"))
    assert rejected_precond.result.executed is False
    assert rejected_precond.result.outcome == OperationOutcome.PRECONDITION_FAILED
    assert engine.observed_states == {initial_fp}
    assert engine.observed_transitions == []

    # 2. Valid state-changing reservation counts as 1 transition.
    reserved = engine.execute(
        ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1, unit_price_cents=1000)
    )
    assert reserved.result.executed is True
    assert len(engine.observed_states) == 2
    assert len(engine.observed_transitions) == 1

    # 3. Processor-level rejection (executed=False, no mutation) does not count.
    rejected_proc = engine.execute(
        ChargePayment(order_id="ORD-1", idempotency_key="k1", simulate_failure=True)
    )
    assert rejected_proc.result.executed is False
    assert len(engine.observed_states) == 2
    assert len(engine.observed_transitions) == 1

    # 4. Executed no-op (executed=True, no state change) does not count.
    noop_exec = engine.execute(
        ChargePayment(order_id="ORD-1", idempotency_key="k2", simulate_failure=False)
    )
    assert noop_exec.result.executed is True
    assert len(engine.observed_states) == 2
    assert len(engine.observed_transitions) == 1

    acc = _MetricsAccumulator()
    acc.record_history(
        engine.history,
        observed_states=engine.observed_states,
        observed_transitions=engine.observed_transitions,
    )
    metrics = acc.build()
    assert metrics.total_steps == 4
    assert metrics.executed_steps == 2
    assert metrics.precondition_failed_steps == 1
    assert metrics.other_rejected_steps == 1
    assert metrics.unique_states == 2
    assert metrics.unique_transitions == 1
    assert metrics.state_changing_steps == 1

    # 5. Real Hypothesis run with negative probes records rejections without
    #    counting them as state-changing transitions.
    probed_result = run_scenario(
        idempotent_payment_scenario(),
        max_examples=15,
        stateful_step_count=12,
        derandomize=True,
        enable_negative_probes=True,
    )
    assert probed_result.passed is True
    assert probed_result.metrics is not None
    assert probed_result.metrics.precondition_failed_steps > 0
    assert probed_result.metrics.unique_states >= 1
    assert probed_result.metrics.unique_transitions >= 1
    assert (
        probed_result.metrics.unique_transitions
        <= probed_result.metrics.state_changing_steps
        <= probed_result.metrics.executed_steps
        < probed_result.metrics.total_steps
    )


def test_unique_transitions_by_operation_empty_coverage_produces_empty_mapping() -> None:
    empty_metrics = ExplorationMetrics()
    assert empty_metrics.unique_transitions_by_operation == {}
    assert empty_metrics.to_dict()["unique_transitions_by_operation"] == {}

    empty_acc_metrics = _MetricsAccumulator().build()
    assert empty_acc_metrics.unique_transitions_by_operation == {}

    # Engine with initial state observed but zero state-changing transitions.
    engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 3}),
        payment_processor=IdempotentPaymentProcessor(),
        track_transitions=True,
    )
    acc = _MetricsAccumulator()
    acc.record_history(
        engine.history,
        observed_states=engine.observed_states,
        observed_transitions=engine.observed_transitions,
    )
    zero_transition_metrics = acc.build()
    assert zero_transition_metrics.unique_states == 1
    assert zero_transition_metrics.unique_transitions == 0
    assert zero_transition_metrics.unique_transitions_by_operation == {}
    assert "  Unique transitions by operation:\n    (none)" in (
        zero_transition_metrics.format_summary()
    )


def test_unique_transitions_by_operation_groups_deduplicates_and_separates_distinct_transitions() -> None:
    acc = _MetricsAccumulator()

    # Runs 1 & 2 execute the exact same 3-step sequence: each transition must be
    # deduplicated across runs even though operation_counts records 2 executions each.
    for _ in range(2):
        engine = InvariantEngine(
            initial_state=SystemState(inventory={"SKU-1": 5}),
            payment_processor=IdempotentPaymentProcessor(),
            track_transitions=True,
        )
        engine.execute(
            ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1, unit_price_cents=1000)
        )
        engine.execute(ChargePayment(order_id="ORD-1", idempotency_key="key-1"))
        engine.execute(ConfirmOrder(order_id="ORD-1"))
        acc.record_history(
            engine.history,
            observed_states=engine.observed_states,
            observed_transitions=engine.observed_transitions,
        )

    # Run 3 performs a DIFFERENT ReserveInventory transition (quantity=2 -> distinct
    # after-state) followed by CancelOrder, plus a rejected ConfirmOrder that must
    # not be counted.
    engine_three = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 5}),
        payment_processor=IdempotentPaymentProcessor(),
        track_transitions=True,
    )
    engine_three.execute(
        ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=2, unit_price_cents=1000)
    )
    engine_three.execute(CancelOrder(order_id="ORD-1"))
    engine_three.execute(ConfirmOrder(order_id="ORD-1"))  # Rejected precondition
    acc.record_history(
        engine_three.history,
        observed_states=engine_three.observed_states,
        observed_transitions=engine_three.observed_transitions,
    )

    metrics = acc.build()
    assert metrics.runs == 3
    assert metrics.total_steps == 9
    assert metrics.executed_steps == 8
    assert metrics.precondition_failed_steps == 1
    assert metrics.state_changing_steps == 8
    assert metrics.unique_transitions == 5
    assert metrics.operation_counts == {
        "CancelOrder": 1,
        "ChargePayment": 2,
        "ConfirmOrder": 3,
        "ReserveInventory": 3,
    }
    assert metrics.unique_transitions_by_operation == {
        "CancelOrder": 1,
        "ChargePayment": 1,
        "ConfirmOrder": 1,
        "ReserveInventory": 2,
    }
    assert list(metrics.unique_transitions_by_operation.keys()) == [
        "CancelOrder",
        "ChargePayment",
        "ConfirmOrder",
        "ReserveInventory",
    ]
    assert (
        sum(metrics.unique_transitions_by_operation.values())
        == metrics.unique_transitions
    )

    # Deterministic JSON and text summary output.
    serialized = metrics.to_dict()
    assert list(serialized["unique_transitions_by_operation"].keys()) == [
        "CancelOrder",
        "ChargePayment",
        "ConfirmOrder",
        "ReserveInventory",
    ]
    assert serialized["unique_transitions_by_operation"] == {
        "CancelOrder": 1,
        "ChargePayment": 1,
        "ConfirmOrder": 1,
        "ReserveInventory": 2,
    }
    assert json.loads(json.dumps(serialized)) == serialized

    summary = metrics.format_summary()
    expected_block = "\n".join(
        [
            "  Unique transitions by operation:",
            "    CancelOrder: 1",
            "    ChargePayment: 1",
            "    ConfirmOrder: 1",
            "    ReserveInventory: 2",
        ]
    )
    assert expected_block in summary


def test_ecommerce_milestone_extractor_unifies_metrics_and_guidance_and_supports_override() -> None:
    extractor = EcommerceMilestoneExtractor()
    assert extractor.milestone_names == ECOMMERCE_MILESTONES

    history = [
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
                message="Replayed.",
            ),
        ),
        OperationHistoryEntry(
            step=4,
            operation=ConfirmOrder(order_id="ORD-1"),
            result=OperationResult(
                executed=True,
                outcome=OperationOutcome.SUCCEEDED,
                message="Confirmed.",
            ),
        ),
        OperationHistoryEntry(
            step=5,
            operation=CancelOrder(order_id="ORD-1"),
            result=OperationResult(
                executed=True,
                outcome=OperationOutcome.SUCCEEDED,
                message="Cancelled.",
                details={"refunded_payment_ids": ["PAY-1"]},
            ),
        ),
    ]

    extracted = extractor.extract_milestones(history)
    guidance_summary = summarize_run_coverage(history)
    assert guidance_summary.reached_milestones == frozenset(
        name for name, count in extracted.items() if count > 0
    )

    acc = MetricsAccumulator(milestone_extractor=extractor)
    acc.record_history(history)
    assert acc.build().milestone_counts == extracted

    # Overriding milestone_extractor=None on run_stateful_test disables domain
    # milestones while preserving all generic step and transition metrics.
    base_cls = create_state_machine(
        scenario_name="no_milestones_override",
        initial_inventory={"SKU-1": 4},
        payment_processor_factory=IdempotentPaymentProcessor,
        max_orders=4,
    )
    generic_only = run_stateful_test(
        base_cls,
        max_examples=10,
        stateful_step_count=10,
        derandomize=True,
        milestone_extractor=None,
    )
    assert generic_only.passed is True
    assert generic_only.metrics is not None
    assert generic_only.metrics.milestone_counts == {}
    assert generic_only.metrics.executed_steps > 0
    assert generic_only.metrics.unique_states >= 1
    assert generic_only.metrics.unique_transitions >= 1
