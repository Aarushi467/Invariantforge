"""Tests proving the stateful Hypothesis runner works on a non-e-commerce domain.

This module defines a self-contained warehouse-bin domain with zero imports of
e-commerce models, operations, payment processors, invariants, or scenarios.
"""

from __future__ import annotations

import ast
import inspect
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, precondition, rule

import invariantforge.engine as engine_module
import invariantforge.runner as runner_module
from invariantforge.adapter import (
    GenericOutcome,
    OperationResult,
    StateFingerprint,
    SystemAdapter,
)
from invariantforge.engine import InvariantEngine
from invariantforge.invariants import InvariantViolation
from invariantforge.metrics import HistoryStep, MilestoneExtractor
from invariantforge.runner import (
    InvariantStateMachine,
    InvariantViolationError,
    StatefulTestResult,
    run_stateful_test,
)


class WarehouseOutcome(StrEnum):
    """Domain-specific outcomes for the independent warehouse-bin model."""

    SUCCEEDED = "SUCCEEDED"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    CAPACITY_EXCEEDED = "CAPACITY_EXCEEDED"
    BIN_LOCKED = "BIN_LOCKED"


@dataclass
class WarehouseState:
    """Mutable state for a warehouse with bounded-capacity storage bins.

    Intentionally does NOT implement a ``snapshot()`` method so tests verify
    that ``InvariantStateMachine`` and ``InvariantEngine.assert_invariants()``
    snapshot exclusively through ``SystemAdapter.snapshot()``.
    """

    capacity: dict[str, int]
    used: dict[str, int] = field(default_factory=dict)
    locked: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        for bin_id in self.capacity:
            self.used.setdefault(bin_id, 0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "capacity": dict(sorted(self.capacity.items())),
            "used": dict(sorted(self.used.items())),
            "locked": sorted(self.locked),
        }


@dataclass(frozen=True)
class StoreItems:
    bin_id: str
    quantity: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "StoreItems",
            "bin_id": self.bin_id,
            "quantity": self.quantity,
        }


@dataclass(frozen=True)
class RemoveItems:
    bin_id: str
    quantity: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "RemoveItems",
            "bin_id": self.bin_id,
            "quantity": self.quantity,
        }


@dataclass(frozen=True)
class LockBin:
    bin_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "LockBin", "bin_id": self.bin_id}


@dataclass(frozen=True)
class UnlockBin:
    bin_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "UnlockBin", "bin_id": self.bin_id}


WarehouseOperation = StoreItems | RemoveItems | LockBin | UnlockBin


class WarehouseAdapter:
    """Custom ``SystemAdapter`` for the warehouse-bin domain."""

    def __init__(
        self,
        *,
        allow_overfill_bug: bool = False,
        mutate_on_lock_reject_bug: bool = False,
    ) -> None:
        self.allow_overfill_bug = allow_overfill_bug
        self.mutate_on_lock_reject_bug = mutate_on_lock_reject_bug

    def snapshot(self, state: WarehouseState) -> WarehouseState:
        return WarehouseState(
            capacity=dict(state.capacity),
            used=dict(state.used),
            locked=set(state.locked),
        )

    def fingerprint(self, state: WarehouseState) -> StateFingerprint:
        return (
            tuple(sorted(state.capacity.items())),
            tuple(sorted(state.used.items())),
            tuple(sorted(state.locked)),
        )

    def may_reject(
        self,
        state: WarehouseState,
        operation: WarehouseOperation,
    ) -> bool:
        return True

    def execute(
        self,
        state: WarehouseState,
        operation: WarehouseOperation,
    ) -> OperationResult:
        if operation.bin_id not in state.capacity:
            return OperationResult(
                executed=False,
                outcome=GenericOutcome.PRECONDITION_FAILED,
                message=f"Unknown bin {operation.bin_id!r}.",
            )

        if isinstance(operation, LockBin):
            if operation.bin_id in state.locked:
                return OperationResult(
                    executed=False,
                    outcome=GenericOutcome.PRECONDITION_FAILED,
                    message=f"Bin {operation.bin_id!r} is already locked.",
                )
            state.locked.add(operation.bin_id)
            return OperationResult(
                executed=True,
                outcome=WarehouseOutcome.SUCCEEDED,
                message=f"Locked bin {operation.bin_id}.",
            )

        if isinstance(operation, UnlockBin):
            if operation.bin_id not in state.locked:
                return OperationResult(
                    executed=False,
                    outcome=GenericOutcome.PRECONDITION_FAILED,
                    message=f"Bin {operation.bin_id!r} is not locked.",
                )
            state.locked.remove(operation.bin_id)
            return OperationResult(
                executed=True,
                outcome=WarehouseOutcome.SUCCEEDED,
                message=f"Unlocked bin {operation.bin_id}.",
            )

        if operation.bin_id in state.locked:
            if self.mutate_on_lock_reject_bug and isinstance(operation, StoreItems):
                # Deliberate bug: mutates capacity while returning executed=False.
                state.capacity[operation.bin_id] += 1
            return OperationResult(
                executed=False,
                outcome=WarehouseOutcome.BIN_LOCKED,
                message=f"Bin {operation.bin_id!r} is locked.",
            )

        if operation.quantity <= 0:
            return OperationResult(
                executed=False,
                outcome=GenericOutcome.PRECONDITION_FAILED,
                message="Quantity must be positive.",
            )

        current_used = state.used[operation.bin_id]
        max_capacity = state.capacity[operation.bin_id]

        if isinstance(operation, StoreItems):
            would_exceed = current_used + operation.quantity > max_capacity
            # Deliberate multi-step bug: skips capacity check when adding to a
            # non-empty bin with quantity >= 2.
            skip_check = (
                self.allow_overfill_bug
                and current_used > 0
                and operation.quantity >= 2
            )
            if would_exceed and not skip_check:
                return OperationResult(
                    executed=False,
                    outcome=WarehouseOutcome.CAPACITY_EXCEEDED,
                    message="Insufficient bin capacity.",
                )
            state.used[operation.bin_id] = current_used + operation.quantity
            return OperationResult(
                executed=True,
                outcome=WarehouseOutcome.SUCCEEDED,
                message=f"Stored {operation.quantity} in {operation.bin_id}.",
                details={"full": state.used[operation.bin_id] == max_capacity},
            )

        if isinstance(operation, RemoveItems):
            if operation.quantity > current_used:
                return OperationResult(
                    executed=False,
                    outcome=GenericOutcome.PRECONDITION_FAILED,
                    message="Not enough stored items to remove.",
                )
            state.used[operation.bin_id] = current_used - operation.quantity
            return OperationResult(
                executed=True,
                outcome=WarehouseOutcome.SUCCEEDED,
                message=f"Removed {operation.quantity} from {operation.bin_id}.",
            )

        raise TypeError(f"Unsupported warehouse operation: {type(operation).__name__}")


def check_bin_usage_within_bounds(
    state: WarehouseState,
) -> InvariantViolation | None:
    for bin_id, cap in sorted(state.capacity.items()):
        used = state.used.get(bin_id, 0)
        if used < 0 or used > cap:
            return InvariantViolation(
                invariant_name="bin_usage_within_bounds",
                message=(
                    f"Bin {bin_id} usage {used} is outside valid range 0..{cap}."
                ),
                details={"bin_id": bin_id, "used": used, "capacity": cap},
            )
    return None


class WarehouseMilestoneExtractor:
    """Custom domain milestone extractor for warehouse-bin exploration."""

    @property
    def milestone_names(self) -> tuple[str, ...]:
        return ("bins_filled_to_capacity", "bins_locked", "capacity_rejections")

    def extract_milestones(
        self,
        history: Sequence[HistoryStep],
    ) -> dict[str, int]:
        counts = {name: 0 for name in self.milestone_names}
        for entry in history:
            if (
                entry.result.executed
                and isinstance(entry.operation, StoreItems)
                and entry.result.details.get("full") is True
            ):
                counts["bins_filled_to_capacity"] += 1
            elif entry.result.executed and isinstance(entry.operation, LockBin):
                counts["bins_locked"] += 1
            elif (
                not entry.result.executed
                and entry.result.outcome == WarehouseOutcome.CAPACITY_EXCEEDED
            ):
                counts["capacity_rejections"] += 1
        return counts


class WarehouseStateMachine(InvariantStateMachine):
    """Reusable Hypothesis state machine for the independent warehouse domain."""

    scenario_name: str = "warehouse_valid"
    initial_capacities: dict[str, int] = {"BIN-A": 4, "BIN-B": 3}
    allow_overfill_bug: bool = False
    mutate_on_lock_reject_bug: bool = False
    engine: InvariantEngine[WarehouseState, WarehouseOperation]

    def create_engine(self) -> InvariantEngine[WarehouseState, WarehouseOperation]:
        adapter: SystemAdapter[WarehouseState, WarehouseOperation] = WarehouseAdapter(
            allow_overfill_bug=self.allow_overfill_bug,
            mutate_on_lock_reject_bug=self.mutate_on_lock_reject_bug,
        )
        return InvariantEngine(
            initial_state=WarehouseState(capacity=dict(self.initial_capacities)),
            adapter=adapter,
            invariants=(check_bin_usage_within_bounds,),
            scenario_name=self.scenario_name,
            track_transitions=True,
        )

    @rule(
        bin_id=st.sampled_from(["BIN-A", "BIN-B"]),
        quantity=st.integers(min_value=1, max_value=5),
    )
    def store_items(self, bin_id: str, quantity: int) -> None:
        self.execute(StoreItems(bin_id=bin_id, quantity=quantity))

    @precondition(
        lambda self: any(
            used > 0 and bin_id not in self.engine.state.locked
            for bin_id, used in self.engine.state.used.items()
        )
    )
    @rule(
        bin_idx=st.integers(min_value=0, max_value=7),
        quantity=st.integers(min_value=1, max_value=4),
    )
    def remove_items(self, bin_idx: int, quantity: int) -> None:
        eligible = sorted(
            bin_id
            for bin_id, used in self.engine.state.used.items()
            if used > 0 and bin_id not in self.engine.state.locked
        )
        bin_id = eligible[bin_idx % len(eligible)]
        self.execute(RemoveItems(bin_id=bin_id, quantity=quantity))

    @precondition(
        lambda self: len(self.engine.state.locked) < len(self.engine.state.capacity)
    )
    @rule(bin_idx=st.integers(min_value=0, max_value=7))
    def lock_bin(self, bin_idx: int) -> None:
        unlocked = sorted(
            bin_id
            for bin_id in self.engine.state.capacity
            if bin_id not in self.engine.state.locked
        )
        bin_id = unlocked[bin_idx % len(unlocked)]
        self.execute(LockBin(bin_id=bin_id))

    @precondition(lambda self: bool(self.engine.state.locked))
    @rule(bin_idx=st.integers(min_value=0, max_value=7))
    def unlock_bin(self, bin_idx: int) -> None:
        locked = sorted(self.engine.state.locked)
        bin_id = locked[bin_idx % len(locked)]
        self.execute(UnlockBin(bin_id=bin_id))


class OverfillBugWarehouseMachine(WarehouseStateMachine):
    scenario_name = "warehouse_overfill_bug"
    allow_overfill_bug = True


class MutatingRejectWarehouseMachine(WarehouseStateMachine):
    scenario_name = "warehouse_mutating_reject_bug"
    mutate_on_lock_reject_bug = True


def test_runner_module_has_no_ecommerce_dependencies() -> None:
    source = inspect.getsource(runner_module)
    tree = ast.parse(source)

    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imported_modules.add(node.module)

    internal_imports = {
        mod for mod in imported_modules if mod.startswith("invariantforge")
    }
    # runner.py may depend only on the domain-agnostic metrics module internally.
    assert internal_imports == {"invariantforge.metrics"}, (
        f"Unexpected internal imports in runner.py: {sorted(internal_imports)}"
    )

    for forbidden_symbol in (
        "Ecommerce",
        "SystemState",
        "PaymentProcessor",
        "ReserveInventory",
        "ChargePayment",
        "ConfirmOrder",
        "CancelOrder",
        "initial_inventory",
        "coverage_guided",
        "enable_negative_probes",
    ):
        assert forbidden_symbol not in source


def test_generic_runner_executes_passing_custom_domain_and_collects_metrics() -> None:
    result = run_stateful_test(
        WarehouseStateMachine,
        max_examples=25,
        stateful_step_count=15,
        seed=42,
    )

    assert isinstance(result, StatefulTestResult)
    assert result.passed is True
    assert result.scenario_name == "warehouse_valid"
    assert result.failure_report is None
    assert result.seed == 42
    assert result.max_examples == 25
    assert result.stateful_step_count == 15

    assert result.metrics is not None
    assert result.metrics.runs > 0
    assert result.metrics.total_steps > 0
    assert result.metrics.executed_steps > 0
    assert result.metrics.unique_states >= 2
    assert result.metrics.unique_transitions >= 1
    assert result.metrics.state_changing_steps > 0
    assert (
        sum(result.metrics.unique_transitions_by_operation.values())
        == result.metrics.unique_transitions
    )
    assert "StoreItems" in result.metrics.operation_counts
    # No e-commerce milestones leak into a custom domain run.
    assert result.metrics.milestone_counts == {}

    serialized = result.metrics.to_dict()
    assert json.loads(json.dumps(serialized)) == serialized


def test_generic_runner_discovers_bug_shrinks_and_replays_deterministically() -> None:
    result = run_stateful_test(
        OverfillBugWarehouseMachine,
        max_examples=50,
        stateful_step_count=15,
        seed=101,
    )

    assert result.passed is False
    assert result.scenario_name == "warehouse_overfill_bug"
    assert result.metrics is not None
    assert result.metrics.runs >= 1

    report = result.failure_report
    assert report is not None
    assert report.scenario_name == "warehouse_overfill_bug"
    assert report.violated_invariant.invariant_name == "bin_usage_within_bounds"
    # Multi-step overfill bug shrinks to two StoreItems steps on the same bin.
    assert len(report.operation_sequence) == 2
    assert all(isinstance(op, StoreItems) for op in report.operation_sequence)
    assert report.operation_sequence[0].bin_id == report.operation_sequence[1].bin_id

    serialized = report.to_dict()
    assert json.loads(json.dumps(serialized)) == serialized
    formatted = report.format_report()
    assert "warehouse_overfill_bug" in formatted
    assert "bin_usage_within_bounds" in formatted

    # Deterministic replay reproduces the exact failure on the buggy adapter...
    buggy_replay = InvariantEngine(
        initial_state=WarehouseState(capacity={"BIN-A": 4, "BIN-B": 3}),
        adapter=WarehouseAdapter(allow_overfill_bug=True),
        invariants=(check_bin_usage_within_bounds,),
        scenario_name="warehouse_overfill_bug",
    ).run_sequence(report.operation_sequence)
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "bin_usage_within_bounds"
    )

    # ...and passes cleanly on the fixed adapter.
    fixed_replay = InvariantEngine(
        initial_state=WarehouseState(capacity={"BIN-A": 4, "BIN-B": 3}),
        adapter=WarehouseAdapter(allow_overfill_bug=False),
        invariants=(check_bin_usage_within_bounds,),
        scenario_name="warehouse_valid",
    ).run_sequence(report.operation_sequence)
    assert fixed_replay.passed is True
    assert fixed_replay.failure is None

    # raise_on_violation=True propagates InvariantViolationError with the report.
    with pytest.raises(InvariantViolationError) as exc_info:
        run_stateful_test(
            OverfillBugWarehouseMachine,
            max_examples=50,
            stateful_step_count=15,
            seed=101,
            raise_on_violation=True,
        )
    assert (
        exc_info.value.report.violated_invariant.invariant_name
        == "bin_usage_within_bounds"
    )


def test_generic_runner_reproduces_identical_failure_with_same_seed() -> None:
    first = run_stateful_test(
        OverfillBugWarehouseMachine,
        max_examples=40,
        stateful_step_count=15,
        seed=2026,
    )
    second = run_stateful_test(
        OverfillBugWarehouseMachine,
        max_examples=40,
        stateful_step_count=15,
        seed=2026,
    )

    assert first.passed is False
    assert second.passed is False
    assert first.failure_report is not None
    assert second.failure_report is not None
    assert first.failure_report.to_dict() == second.failure_report.to_dict()
    assert first.failure_report.operation_sequence == second.failure_report.operation_sequence


def test_generic_runner_detects_rejected_mutation_and_initial_violation_without_state_snapshot_method() -> None:
    assert not hasattr(WarehouseState, "snapshot")

    # 1. Rejected operation leaking state mutation is caught & shrunk.
    reject_result = run_stateful_test(
        MutatingRejectWarehouseMachine,
        max_examples=60,
        stateful_step_count=15,
        seed=77,
    )
    assert reject_result.passed is False
    assert reject_result.failure_report is not None
    assert (
        reject_result.failure_report.violated_invariant.invariant_name
        == "rejected_operation_no_state_mutation"
    )
    assert len(reject_result.failure_report.operation_sequence) == 2
    assert isinstance(reject_result.failure_report.operation_sequence[0], LockBin)
    assert isinstance(reject_result.failure_report.operation_sequence[1], StoreItems)

    # 2. Invalid initial state is caught immediately by @invariant() check_all_invariants_hold()
    #    via InvariantEngine.assert_invariants() using adapter.snapshot().
    class InvalidInitialWarehouseMachine(WarehouseStateMachine):
        scenario_name = "warehouse_invalid_initial"

        def create_engine(self) -> InvariantEngine[WarehouseState, WarehouseOperation]:
            return InvariantEngine(
                initial_state=WarehouseState(
                    capacity={"BIN-A": 4},
                    used={"BIN-A": 99},
                ),
                adapter=WarehouseAdapter(),
                invariants=(check_bin_usage_within_bounds,),
                scenario_name=self.scenario_name,
                track_transitions=True,
            )

    init_result = run_stateful_test(
        InvalidInitialWarehouseMachine,
        max_examples=10,
        stateful_step_count=5,
        seed=1,
    )
    assert init_result.passed is False
    assert init_result.failure_report is not None
    assert init_result.failure_report.operation_sequence == ()
    assert (
        init_result.failure_report.violated_invariant.invariant_name
        == "bin_usage_within_bounds"
    )
    assert init_result.failure_report.final_state.used["BIN-A"] == 99


def test_generic_runner_supports_domain_milestone_extractor_class_attr_and_override() -> None:
    extractor: MilestoneExtractor = WarehouseMilestoneExtractor()

    class MilestoneWarehouseMachine(WarehouseStateMachine):
        scenario_name = "warehouse_with_milestones"
        milestone_extractor = extractor

    with_class_extractor = run_stateful_test(
        MilestoneWarehouseMachine,
        max_examples=30,
        stateful_step_count=15,
        seed=42,
    )
    assert with_class_extractor.passed is True
    assert with_class_extractor.metrics is not None
    assert list(with_class_extractor.metrics.milestone_counts.keys()) == [
        "bins_filled_to_capacity",
        "bins_locked",
        "capacity_rejections",
    ]
    assert sum(with_class_extractor.metrics.milestone_counts.values()) > 0

    # Explicit milestone_extractor=None disables class-level milestones.
    disabled = run_stateful_test(
        MilestoneWarehouseMachine,
        max_examples=15,
        stateful_step_count=10,
        seed=42,
        milestone_extractor=None,
    )
    assert disabled.passed is True
    assert disabled.metrics is not None
    assert disabled.metrics.milestone_counts == {}

    # Passing milestone_extractor directly works on a machine with None default.
    override = run_stateful_test(
        WarehouseStateMachine,
        max_examples=30,
        stateful_step_count=15,
        seed=42,
        milestone_extractor=extractor,
    )
    assert override.passed is True
    assert override.metrics is not None
    assert list(override.metrics.milestone_counts.keys()) == [
        "bins_filled_to_capacity",
        "bins_locked",
        "capacity_rejections",
    ]
    assert sum(override.metrics.milestone_counts.values()) > 0


def test_engine_run_stateful_test_delegates_custom_machine_and_validates_arguments() -> None:
    # Public types re-exported by engine.py preserve exact class identity with runner.py.
    assert engine_module.InvariantViolationError is runner_module.InvariantViolationError
    assert engine_module.StatefulTestResult is runner_module.StatefulTestResult
    assert engine_module.InvariantStateMachine is runner_module.InvariantStateMachine

    class MissingEngineMachine(InvariantStateMachine):
        @rule()
        def noop(self) -> None:
            pass

    with pytest.raises(NotImplementedError, match="must implement create_engine"):
        MissingEngineMachine()

    # Calling engine.run_stateful_test (also re-exported at top-level) works on custom domains.
    result = engine_module.run_stateful_test(
        WarehouseStateMachine,
        max_examples=15,
        stateful_step_count=10,
        seed=7,
    )
    assert result.passed is True
    assert result.scenario_name == "warehouse_valid"
    assert result.metrics is not None
    assert result.metrics.milestone_counts == {}
    assert result.metrics.unique_transitions >= 1

    # E-commerce-specific machine upgrade flags fail cleanly for custom domains.
    with pytest.raises(ValueError, match="built-in e-commerce state machines"):
        engine_module.run_stateful_test(
            WarehouseStateMachine,
            max_examples=5,
            stateful_step_count=5,
            coverage_guided=True,
        )
    with pytest.raises(ValueError, match="built-in e-commerce state machines"):
        engine_module.run_stateful_test(
            WarehouseStateMachine,
            max_examples=5,
            stateful_step_count=5,
            enable_negative_probes=True,
        )

    # Non-RuleBasedStateMachine inputs are rejected clearly.
    class NotAStateMachine:
        pass

    with pytest.raises(TypeError, match="RuleBasedStateMachine subclass"):
        run_stateful_test(NotAStateMachine)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="RuleBasedStateMachine subclass"):
        engine_module.run_stateful_test(NotAStateMachine)  # type: ignore[arg-type]

    # Numeric/boolean argument validation holds in runner.run_stateful_test.
    with pytest.raises(ValueError, match="max_examples"):
        run_stateful_test(WarehouseStateMachine, max_examples=True)
    with pytest.raises(ValueError, match="stateful_step_count"):
        run_stateful_test(WarehouseStateMachine, stateful_step_count=False)
    with pytest.raises(ValueError, match="seed"):
        run_stateful_test(WarehouseStateMachine, seed=True)


def test_generic_runner_supports_plain_rule_based_state_machine_without_base_class() -> None:
    class PlainWarehouseMachine(RuleBasedStateMachine):
        def __init__(self) -> None:
            super().__init__()
            self.engine = InvariantEngine(
                initial_state=WarehouseState(capacity={"BIN-A": 3}),
                adapter=WarehouseAdapter(),
                invariants=(check_bin_usage_within_bounds,),
                scenario_name="plain_warehouse",
                track_transitions=True,
            )

        @rule(quantity=st.integers(min_value=1, max_value=3))
        def store(self, quantity: int) -> None:
            self.engine.execute(
                StoreItems(bin_id="BIN-A", quantity=quantity),
                raise_on_violation=True,
            )

    result = run_stateful_test(
        PlainWarehouseMachine,
        max_examples=15,
        stateful_step_count=10,
        seed=13,
    )

    assert result.passed is True
    # Defaults scenario_name to the class name when not declared on the class.
    assert result.scenario_name == "PlainWarehouseMachine"
    assert result.metrics is not None
    assert result.metrics.runs > 0
    assert result.metrics.total_steps > 0
    assert result.metrics.unique_states >= 2
    assert result.metrics.unique_transitions >= 1
    assert result.metrics.unique_transitions_by_operation == {
        "StoreItems": result.metrics.unique_transitions
    }
    assert result.metrics.milestone_counts == {}
