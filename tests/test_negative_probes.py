"""Focused tests for targeted negative-path probes."""

from __future__ import annotations

from dataclasses import fields

import pytest

from invariantforge.engine import (
    CoverageGuidedStateMachine,
    EcommerceStateMachine,
    InvariantEngine,
    InvariantViolationError,
    ProbingCoverageGuidedStateMachine,
    ProbingEcommerceStateMachine,
    _state_fingerprint,
    create_state_machine,
    run_stateful_test,
)
from invariantforge.guidance import summarize_run_coverage
from invariantforge.models import (
    Order,
    OrderPaymentState,
    OrderStatus,
    PaymentRecord,
    PaymentStatus,
    Reservation,
    ReservationStatus,
    SystemState,
)
from invariantforge.operations import (
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    IdempotentPaymentProcessor,
    Operation,
    OperationOutcome,
    OperationResult,
    ReleaseInventory,
    ReserveInventory,
    check_preconditions,
)
from invariantforge.probes import (
    ProbeGenerationError,
    build_negative_probe_candidates,
    validate_negative_probe,
)
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    build_state_machine_for_scenario,
    idempotent_payment_scenario,
    replay_sequence_for_scenario,
    run_scenario,
)


def test_build_negative_probe_candidates_is_deterministic_and_covers_state_and_boundary_cases() -> None:
    state = SystemState(inventory={"SKU-A": 2, "SKU-B": 0})
    state.reservations["RES-1"] = Reservation("RES-1", "ORD-1", "SKU-A", 1, ReservationStatus.ACTIVE)
    state.orders["ORD-1"] = Order(
        order_id="ORD-1",
        sku="SKU-A",
        quantity=1,
        amount_cents=1000,
        status=OrderStatus.CONFIRMED,
        confirmed=True,
        reservation_id="RES-1",
        payment_id="PAY-1",
        payment_state=OrderPaymentState.PAID,
    )
    state.reservations["RES-2"] = Reservation("RES-2", "ORD-2", "SKU-A", 1, ReservationStatus.ACTIVE)
    state.orders["ORD-2"] = Order(
        order_id="ORD-2",
        sku="SKU-A",
        quantity=1,
        amount_cents=1000,
        status=OrderStatus.PENDING,
        confirmed=False,
        reservation_id="RES-2",
        payment_state=OrderPaymentState.UNPAID,
    )
    state.reservations["RES-3"] = Reservation("RES-3", "ORD-3", "SKU-A", 1, ReservationStatus.RELEASED)
    state.orders["ORD-3"] = Order(
        order_id="ORD-3",
        sku="SKU-A",
        quantity=1,
        amount_cents=1000,
        status=OrderStatus.CANCELLED,
        confirmed=False,
        reservation_id="RES-3",
        payment_state=OrderPaymentState.UNPAID,
    )

    first = build_negative_probe_candidates(state, ["SKU-B", "SKU-A"])
    second = build_negative_probe_candidates(state, ["SKU-A", "SKU-B"])
    assert first == second
    assert len(first) > 0

    # Every candidate must fail preconditions.
    for candidate in first:
        assert check_preconditions(state, candidate) is not None

    # State-dependent and boundary invalid probes are all represented.
    assert ReleaseInventory(order_id="ORD-1") in first
    assert ConfirmOrder(order_id="ORD-2") in first
    assert CancelOrder(order_id="ORD-3") in first
    assert ReserveInventory(order_id="ORD-1", sku="SKU-A", quantity=1, unit_price_cents=1000) in first
    assert ReserveInventory(order_id="ORD-PROBE-OVER-SKU-A", sku="SKU-A", quantity=3, unit_price_cents=1000) in first
    assert ReserveInventory(order_id="ORD-PROBE-OVER-SKU-B", sku="SKU-B", quantity=1, unit_price_cents=1000) in first
    assert ReserveInventory(order_id="ORD-PROBE-ZERO", sku="SKU-A", quantity=0, unit_price_cents=1000) in first


def test_negative_probe_passing_preconditions_raises_probe_generation_error_without_mutation() -> None:
    valid_op = ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1)
    state = SystemState(inventory={"SKU-1": 3})

    with pytest.raises(ProbeGenerationError, match="unexpectedly satisfied preconditions"):
        validate_negative_probe(state, valid_op)

    base_cls = create_state_machine(
        scenario_name="broken_probe_test",
        initial_inventory={"SKU-1": 3},
        payment_processor_factory=IdempotentPaymentProcessor,
        enable_negative_probes=True,
    )

    class BrokenProbeMachine(base_cls):  # type: ignore[valid-type, misc]
        def _negative_probe_candidates(self) -> list[Operation]:
            # Deliberately return a VALID operation as a probe.
            return [ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1)]

    machine = BrokenProbeMachine()
    state_before = machine.engine.state.snapshot()

    with pytest.raises(ProbeGenerationError, match="unexpectedly satisfied preconditions"):
        machine._execute_negative_probe(0)

    # Probe was never executed, state was never mutated, and nothing was appended to history.
    assert machine.engine.state == state_before
    assert machine.engine.history == []


def test_engine_detects_processor_level_rejected_mutation_without_deepcopying_normal_ops() -> None:
    class CountingSystemState(SystemState):
        snapshot_calls: int = 0

        def snapshot(self) -> SystemState:
            type(self).snapshot_calls += 1
            return super().snapshot()

    CountingSystemState.snapshot_calls = 0
    initial = CountingSystemState(inventory={"SKU-1": 5})
    engine = InvariantEngine(
        initial_state=initial,
        payment_processor=IdempotentPaymentProcessor(),
        scenario_name="snapshot_overhead_check",
    )
    assert CountingSystemState.snapshot_calls == 1

    # Replace engine.state with CountingSystemState to count snapshots inside execute().
    engine.state = CountingSystemState(inventory={"SKU-1": 5})
    CountingSystemState.snapshot_calls = 0

    # Normal valid operations (including payments) and clean rejections never deepcopy state.
    assert engine.execute(ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1)).result.executed is True
    assert engine.execute(ChargePayment(order_id="ORD-1", idempotency_key="key-1")).result.executed is True
    assert engine.execute(ConfirmOrder(order_id="ORD-1")).result.executed is True
    assert engine.execute(ReleaseInventory(order_id="ORD-1")).result.executed is False
    assert engine.execute(ReleaseInventory(order_id="ORD-MISSING")).result.executed is False
    assert CountingSystemState.snapshot_calls == 0

    # Processor-level rejection that mutates state AFTER passing check_preconditions()
    # must be detected automatically by plain execute() and run_sequence() (no special flag).
    class MutatingRejectPaymentProcessor:
        name: str = "mutating_reject"

        def process_payment(
            self,
            state: SystemState,
            order: Order,
            idempotency_key: str,
            *,
            simulate_timeout: bool = False,
            simulate_failure: bool = False,
        ) -> OperationResult:
            # Bug: mutates both an order field and internal payment sequence counter on rejection.
            state.next_payment_id()
            order.pending_idempotency_key = "leaked-key"
            return OperationResult(
                executed=False,
                outcome=OperationOutcome.PRECONDITION_FAILED,
                message="Rejected after leaking state mutation.",
            )

    buggy_engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 5}),
        payment_processor=MutatingRejectPaymentProcessor(),
        scenario_name="mutating_reject_execute_test",
    )
    buggy_engine.execute(ReserveInventory(order_id="ORD-1", sku="SKU-1", quantity=1))

    with pytest.raises(InvariantViolationError) as exc_info:
        buggy_engine.execute(
            ChargePayment(order_id="ORD-1", idempotency_key="key-1"),
            raise_on_violation=True,
        )

    report = exc_info.value.report
    assert report.violated_invariant.invariant_name == "rejected_operation_no_state_mutation"
    assert buggy_engine.has_failed is True

    # Deterministic replay via run_sequence() catches the exact same processor-level mutation.
    replay_engine = InvariantEngine(
        initial_state=SystemState(inventory={"SKU-1": 5}),
        payment_processor=MutatingRejectPaymentProcessor(),
        scenario_name="mutating_reject_replay_test",
    )
    replay_report = replay_engine.run_sequence(report.operation_sequence)
    assert replay_report.passed is False
    assert replay_report.failure is not None
    assert (
        replay_report.failure.violated_invariant.invariant_name
        == "rejected_operation_no_state_mutation"
    )


def test_probe_selection_wraps_cleanly_when_candidates_shorter_than_index_range() -> None:
    probing_cls = create_state_machine(
        scenario_name="short_candidates_wrap",
        initial_inventory={"SKU-ONLY": 2},
        payment_processor_factory=IdempotentPaymentProcessor,
        enable_negative_probes=True,
    )
    machine = probing_cls()
    candidates = machine._negative_probe_candidates()
    assert 0 < len(candidates) < 64

    state_before = machine.engine.state.snapshot()
    for probe_idx in (0, len(candidates) - 1, len(candidates), 31, 63):
        entry = machine._execute_negative_probe(probe_idx)
        assert entry.result.executed is False
        assert entry.result.outcome == OperationOutcome.PRECONDITION_FAILED
        assert entry.operation == candidates[probe_idx % len(candidates)]
        assert machine.engine.state == state_before

    # None of the rejected probes count as executed coverage or milestones.
    coverage = summarize_run_coverage(machine.engine.history)
    assert coverage.executed_operation_counts == {}
    assert coverage.reached_milestones == frozenset()


def test_unguided_stateful_run_with_negative_probes_records_rejections_and_preserves_invariants() -> None:
    scenario = idempotent_payment_scenario()
    probing_cls = build_state_machine_for_scenario(scenario, enable_negative_probes=True)
    assert issubclass(probing_cls, ProbingEcommerceStateMachine)
    assert "probe_invalid_operation" in {r.function.__name__ for r in probing_cls().rules}

    result = run_scenario(
        scenario,
        max_examples=30,
        stateful_step_count=20,
        derandomize=True,
        enable_negative_probes=True,
    )

    assert result.passed is True
    assert result.failure_report is None
    assert result.metrics is not None
    assert result.metrics.precondition_failed_steps > 0
    assert result.metrics.executed_steps > 0
    assert result.metrics.other_rejected_steps == 0
    assert (
        result.metrics.executed_steps + result.metrics.precondition_failed_steps
        == result.metrics.total_steps
    )
    assert 0.0 < result.metrics.execution_rate < 1.0


def test_coverage_guided_stateful_run_with_negative_probes_preserves_single_rule_and_coverage() -> None:
    scenario = idempotent_payment_scenario()
    guided_probing_cls = build_state_machine_for_scenario(
        scenario,
        coverage_guided=True,
        enable_negative_probes=True,
    )
    assert issubclass(guided_probing_cls, ProbingCoverageGuidedStateMachine)
    assert {r.function.__name__ for r in guided_probing_cls().rules} == {
        "execute_guided_step"
    }

    # Direct check: executing a negative probe does not affect run coverage summary.
    machine = guided_probing_cls()
    probe_entry = machine._execute_negative_probe(0)
    assert probe_entry.result.executed is False
    assert probe_entry.result.outcome == OperationOutcome.PRECONDITION_FAILED
    coverage = summarize_run_coverage(machine.engine.history)
    assert coverage.executed_operation_counts == {}
    assert coverage.reached_milestones == frozenset()

    result = run_scenario(
        scenario,
        max_examples=30,
        stateful_step_count=20,
        derandomize=True,
        coverage_guided=True,
        enable_negative_probes=True,
    )

    assert result.passed is True
    assert result.failure_report is None
    assert result.metrics is not None
    assert result.metrics.precondition_failed_steps > 0
    assert result.metrics.executed_steps > 0
    assert 0.0 < result.metrics.execution_rate < 1.0
    assert sum(result.metrics.milestone_counts.values()) > 0


@pytest.mark.parametrize("coverage_guided", [False, True])
def test_bug_detection_shrinking_and_replay_work_with_negative_probes(
    coverage_guided: bool,
) -> None:
    buggy_scenario = buggy_timeout_payment_scenario()
    fixed_scenario = idempotent_payment_scenario()

    result = run_scenario(
        buggy_scenario,
        max_examples=60,
        stateful_step_count=25,
        derandomize=True,
        coverage_guided=coverage_guided,
        enable_negative_probes=True,
    )

    assert result.passed is False
    report = result.failure_report
    assert report is not None
    assert result.metrics is not None
    assert result.metrics.runs >= 1
    assert report.violated_invariant.invariant_name == "no_duplicate_order_charges"

    buggy_replay = replay_sequence_for_scenario(buggy_scenario, report.operation_sequence)
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )

    fixed_replay = replay_sequence_for_scenario(fixed_scenario, report.operation_sequence)
    assert fixed_replay.passed is True


def test_negative_probes_disabled_by_default_and_run_stateful_test_upgrade_flag() -> None:
    scenario = idempotent_payment_scenario()
    default_unguided = build_state_machine_for_scenario(scenario)
    default_guided = build_state_machine_for_scenario(scenario, coverage_guided=True)

    assert issubclass(default_unguided, EcommerceStateMachine)
    assert not issubclass(default_unguided, ProbingEcommerceStateMachine)
    assert len(default_unguided().rules) == 6

    assert issubclass(default_guided, CoverageGuidedStateMachine)
    assert not issubclass(default_guided, ProbingCoverageGuidedStateMachine)
    assert {r.function.__name__ for r in default_guided().rules} == {
        "execute_guided_step"
    }

    # Passing enable_negative_probes=True directly to run_stateful_test upgrades the machine.
    upgraded_result = run_stateful_test(
        default_unguided,
        max_examples=20,
        stateful_step_count=15,
        derandomize=True,
        enable_negative_probes=True,
    )
    assert upgraded_result.passed is True
    assert upgraded_result.metrics is not None
    assert upgraded_result.metrics.precondition_failed_steps > 0


def _build_populated_state_for_fingerprint() -> SystemState:
    state = SystemState(
        inventory={"SKU-1": 3},
        idempotency_keys={"key-1": "PAY-1"},
        _reservation_seq=1,
        _payment_seq=1,
    )
    state.reservations["RES-1"] = Reservation(
        reservation_id="RES-1",
        order_id="ORD-1",
        sku="SKU-1",
        quantity=2,
        status=ReservationStatus.ACTIVE,
    )
    state.orders["ORD-1"] = Order(
        order_id="ORD-1",
        sku="SKU-1",
        quantity=2,
        amount_cents=2000,
        status=OrderStatus.PENDING,
        confirmed=False,
        reservation_id="RES-1",
        payment_id="PAY-1",
        payment_state=OrderPaymentState.PAID,
        pending_idempotency_key=None,
    )
    state.payments.append(
        PaymentRecord(
            payment_id="PAY-1",
            order_id="ORD-1",
            amount_cents=2000,
            idempotency_key="key-1",
            status=PaymentStatus.SUCCEEDED,
            attempt=1,
        )
    )
    return state


def test_state_fingerprint_detects_order_id_and_reservation_id_mutations_under_unchanged_dict_keys() -> None:
    base_state = _build_populated_state_for_fingerprint()
    base_fp = _state_fingerprint(base_state)

    # Mutate order.order_id while keeping dict key "ORD-1" unchanged.
    mutated_order_state = base_state.snapshot()
    mutated_order_state.orders["ORD-1"].order_id = "ORD-CORRUPT"
    assert list(mutated_order_state.orders.keys()) == ["ORD-1"]
    assert _state_fingerprint(mutated_order_state) != base_fp

    # Mutate res.reservation_id while keeping dict key "RES-1" unchanged.
    mutated_res_state = base_state.snapshot()
    mutated_res_state.reservations["RES-1"].reservation_id = "RES-CORRUPT"
    assert list(mutated_res_state.reservations.keys()) == ["RES-1"]
    assert _state_fingerprint(mutated_res_state) != base_fp


def test_state_fingerprint_covers_every_dataclass_field_in_models() -> None:
    base_state = _build_populated_state_for_fingerprint()
    base_fp = _state_fingerprint(base_state)

    # Mutations covering every field of SystemState.
    system_state_mutations = {
        "inventory": lambda s: s.inventory.__setitem__("SKU-1", 99),
        "orders": lambda s: s.orders.__setitem__(
            "ORD-EXTRA",
            Order(order_id="ORD-EXTRA", sku="SKU-1", quantity=1, amount_cents=500),
        ),
        "reservations": lambda s: s.reservations.__setitem__(
            "RES-EXTRA",
            Reservation("RES-EXTRA", "ORD-EXTRA", "SKU-1", 1, ReservationStatus.ACTIVE),
        ),
        "payments": lambda s: s.payments.append(
            PaymentRecord("PAY-2", "ORD-1", 2000, "key-2", PaymentStatus.FAILED, 2)
        ),
        "idempotency_keys": lambda s: s.idempotency_keys.__setitem__("key-2", "PAY-2"),
        "_reservation_seq": lambda s: setattr(s, "_reservation_seq", 2),
        "_payment_seq": lambda s: setattr(s, "_payment_seq", 2),
    }

    # Mutations covering every field of Order.
    order_mutations = {
        "order_id": lambda s: setattr(s.orders["ORD-1"], "order_id", "ORD-MOD"),
        "sku": lambda s: setattr(s.orders["ORD-1"], "sku", "SKU-OTHER"),
        "quantity": lambda s: setattr(s.orders["ORD-1"], "quantity", 9),
        "amount_cents": lambda s: setattr(s.orders["ORD-1"], "amount_cents", 9999),
        "status": lambda s: setattr(s.orders["ORD-1"], "status", OrderStatus.CONFIRMED),
        "confirmed": lambda s: setattr(s.orders["ORD-1"], "confirmed", True),
        "reservation_id": lambda s: setattr(s.orders["ORD-1"], "reservation_id", "RES-OTHER"),
        "payment_id": lambda s: setattr(s.orders["ORD-1"], "payment_id", "PAY-OTHER"),
        "payment_state": lambda s: setattr(
            s.orders["ORD-1"], "payment_state", OrderPaymentState.FAILED
        ),
        "pending_idempotency_key": lambda s: setattr(
            s.orders["ORD-1"], "pending_idempotency_key", "key-pending"
        ),
    }

    # Mutations covering every field of Reservation.
    reservation_mutations = {
        "reservation_id": lambda s: setattr(
            s.reservations["RES-1"], "reservation_id", "RES-MOD"
        ),
        "order_id": lambda s: setattr(s.reservations["RES-1"], "order_id", "ORD-OTHER"),
        "sku": lambda s: setattr(s.reservations["RES-1"], "sku", "SKU-OTHER"),
        "quantity": lambda s: setattr(s.reservations["RES-1"], "quantity", 7),
        "status": lambda s: setattr(
            s.reservations["RES-1"], "status", ReservationStatus.RELEASED
        ),
    }

    # Mutations covering every field of PaymentRecord.
    payment_mutations = {
        "payment_id": lambda s: setattr(s.payments[0], "payment_id", "PAY-MOD"),
        "order_id": lambda s: setattr(s.payments[0], "order_id", "ORD-OTHER"),
        "amount_cents": lambda s: setattr(s.payments[0], "amount_cents", 1234),
        "idempotency_key": lambda s: setattr(s.payments[0], "idempotency_key", "key-other"),
        "status": lambda s: setattr(s.payments[0], "status", PaymentStatus.REFUNDED),
        "attempt": lambda s: setattr(s.payments[0], "attempt", 99),
    }

    # Fails immediately if any field is added to a model dataclass without updating the fingerprint & tests.
    assert {f.name for f in fields(SystemState)} == set(system_state_mutations.keys())
    assert {f.name for f in fields(Order)} == set(order_mutations.keys())
    assert {f.name for f in fields(Reservation)} == set(reservation_mutations.keys())
    assert {f.name for f in fields(PaymentRecord)} == set(payment_mutations.keys())

    # Verify mutating each individual field produces a distinct fingerprint.
    for group_name, mutations in (
        ("SystemState", system_state_mutations),
        ("Order", order_mutations),
        ("Reservation", reservation_mutations),
        ("PaymentRecord", payment_mutations),
    ):
        for field_name, mutate in mutations.items():
            candidate = base_state.snapshot()
            mutate(candidate)
            assert _state_fingerprint(candidate) != base_fp, (
                f"_state_fingerprint() missed mutation to {group_name}.{field_name}"
            )
