"""Tests proving ``InvariantEngine`` works with a non-e-commerce ``SystemAdapter``.

This module defines a small, self-contained wallet domain with zero imports of
e-commerce models, operations, payment processors, or scenarios.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import pytest

from invariantforge.adapter import (
    GenericOutcome,
    OperationResult,
    StateFingerprint,
    SystemAdapter,
)
from invariantforge.engine import (
    InvariantEngine,
    InvariantViolationError,
    StateTransition,
    _MetricsAccumulator,
)
from invariantforge.invariants import InvariantViolation


class WalletOutcome(StrEnum):
    """Domain-specific outcomes for the toy wallet adapter."""

    SUCCEEDED = "SUCCEEDED"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    INSUFFICIENT_FUNDS = "INSUFFICIENT_FUNDS"


@dataclass
class WalletState:
    """Mutable state for a single toy wallet."""

    balance_cents: int
    transaction_count: int = 0
    frozen: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "balance_cents": self.balance_cents,
            "transaction_count": self.transaction_count,
            "frozen": self.frozen,
        }


@dataclass(frozen=True)
class Deposit:
    amount_cents: int

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Deposit", "amount_cents": self.amount_cents}


@dataclass(frozen=True)
class Withdraw:
    amount_cents: int

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Withdraw", "amount_cents": self.amount_cents}


@dataclass(frozen=True)
class FreezeWallet:
    def to_dict(self) -> dict[str, Any]:
        return {"operation": "FreezeWallet"}


WalletOperation = Deposit | Withdraw | FreezeWallet


class WalletAdapter:
    """Minimal ``SystemAdapter`` for the toy wallet domain."""

    def __init__(
        self,
        *,
        allow_overdraft_bug: bool = False,
        mutate_on_reject_bug: bool = False,
    ) -> None:
        self.allow_overdraft_bug = allow_overdraft_bug
        self.mutate_on_reject_bug = mutate_on_reject_bug

    def snapshot(self, state: WalletState) -> WalletState:
        return WalletState(
            balance_cents=state.balance_cents,
            transaction_count=state.transaction_count,
            frozen=state.frozen,
        )

    def fingerprint(self, state: WalletState) -> StateFingerprint:
        return (state.balance_cents, state.transaction_count, state.frozen)

    def may_reject(self, state: WalletState, operation: WalletOperation) -> bool:
        return True

    def execute(
        self,
        state: WalletState,
        operation: WalletOperation,
    ) -> OperationResult:
        if isinstance(operation, FreezeWallet):
            if state.frozen:
                return OperationResult(
                    executed=False,
                    outcome=GenericOutcome.PRECONDITION_FAILED,
                    message="Wallet is already frozen.",
                )
            state.frozen = True
            return OperationResult(
                executed=True,
                outcome=GenericOutcome.SUCCEEDED,
                message="Wallet frozen.",
            )

        if state.frozen:
            return OperationResult(
                executed=False,
                outcome=GenericOutcome.REJECTED,
                message="Wallet is frozen.",
            )

        if operation.amount_cents <= 0:
            return OperationResult(
                executed=False,
                outcome=GenericOutcome.PRECONDITION_FAILED,
                message="Amount must be positive.",
            )

        if isinstance(operation, Deposit):
            state.balance_cents += operation.amount_cents
            state.transaction_count += 1
            return OperationResult(
                executed=True,
                outcome=WalletOutcome.SUCCEEDED,
                message=f"Deposited {operation.amount_cents} cents.",
            )

        if isinstance(operation, Withdraw):
            if not self.allow_overdraft_bug and operation.amount_cents > state.balance_cents:
                if self.mutate_on_reject_bug:
                    # Deliberate bug: mutates state despite returning executed=False.
                    state.transaction_count += 1
                return OperationResult(
                    executed=False,
                    outcome=WalletOutcome.INSUFFICIENT_FUNDS,
                    message="Insufficient funds.",
                )
            state.balance_cents -= operation.amount_cents
            state.transaction_count += 1
            return OperationResult(
                executed=True,
                outcome=WalletOutcome.SUCCEEDED,
                message=f"Withdrew {operation.amount_cents} cents.",
            )

        raise TypeError(f"Unsupported wallet operation: {type(operation).__name__}")


def check_wallet_balance_non_negative(
    state: WalletState,
) -> InvariantViolation | None:
    if state.balance_cents < 0:
        return InvariantViolation(
            invariant_name="wallet_balance_non_negative",
            message=f"Wallet balance dropped below zero: {state.balance_cents} cents.",
            details={"balance_cents": state.balance_cents},
        )
    return None


def test_generic_engine_executes_non_ecommerce_operations_successfully() -> None:
    adapter: SystemAdapter[WalletState, WalletOperation] = WalletAdapter()
    initial = WalletState(balance_cents=100)
    engine = InvariantEngine(
        initial_state=initial,
        adapter=adapter,
        invariants=(check_wallet_balance_non_negative,),
        scenario_name="wallet_happy_path",
    )

    assert engine.payment_processor is None
    assert engine.has_failed is False

    first = engine.execute(Deposit(50))
    second = engine.execute(Withdraw(40))
    third = engine.execute(FreezeWallet())

    assert first.result.executed is True
    assert second.result.executed is True
    assert third.result.executed is True
    assert engine.state == WalletState(balance_cents=110, transaction_count=2, frozen=True)
    # Initial state object passed by caller must not be mutated.
    assert initial == WalletState(balance_cents=100, transaction_count=0, frozen=False)
    assert len(engine.history) == 3
    assert first.to_dict()["operation"] == {"operation": "Deposit", "amount_cents": 50}
    assert first.to_dict()["result"]["outcome"] == "SUCCEEDED"

    # Passing payment_processor alongside a custom adapter is rejected explicitly.
    with pytest.raises(ValueError, match="Cannot specify payment_processor"):
        InvariantEngine(
            initial_state=WalletState(balance_cents=0),
            payment_processor=object(),  # type: ignore[arg-type]
            adapter=adapter,
        )


def test_generic_engine_detects_invariant_violation_halts_and_builds_report() -> None:
    engine = InvariantEngine(
        initial_state=WalletState(balance_cents=50),
        adapter=WalletAdapter(allow_overdraft_bug=True),
        invariants=(check_wallet_balance_non_negative,),
        scenario_name="wallet_overdraft_bug",
    )

    engine.execute(Deposit(25))
    assert engine.has_failed is False

    engine.execute(Withdraw(100))
    assert engine.has_failed is True
    assert engine.failure_report is not None

    report = engine.failure_report
    assert report.scenario_name == "wallet_overdraft_bug"
    assert report.violated_invariant.invariant_name == "wallet_balance_non_negative"
    assert report.violated_invariant.details == {"balance_cents": -25}
    assert report.operation_sequence == (Deposit(25), Withdraw(100))
    assert report.final_state == WalletState(balance_cents=-25, transaction_count=2)

    serialized = report.to_dict()
    assert json.loads(json.dumps(serialized)) == serialized
    assert serialized["final_state"]["balance_cents"] == -25

    formatted = report.format_report()
    assert "wallet_overdraft_bug" in formatted
    assert "wallet_balance_non_negative" in formatted

    # Engine halts and refuses further operations after failure.
    with pytest.raises(RuntimeError, match="already halted"):
        engine.execute(Deposit(10))

    # raise_on_violation=True raises InvariantViolationError carrying the report.
    raising_engine = InvariantEngine(
        initial_state=WalletState(balance_cents=10),
        adapter=WalletAdapter(allow_overdraft_bug=True),
        invariants=(check_wallet_balance_non_negative,),
        scenario_name="wallet_overdraft_raise",
    )
    with pytest.raises(InvariantViolationError) as exc_info:
        raising_engine.execute(Withdraw(20), raise_on_violation=True)
    assert exc_info.value.report.violated_invariant.invariant_name == (
        "wallet_balance_non_negative"
    )


def test_generic_engine_deterministic_sequence_replay() -> None:
    sequence: tuple[WalletOperation, ...] = (
        Deposit(50),
        Withdraw(100),
        Deposit(25),
    )

    buggy_engine = InvariantEngine(
        initial_state=WalletState(balance_cents=20),
        adapter=WalletAdapter(allow_overdraft_bug=True),
        invariants=(check_wallet_balance_non_negative,),
        scenario_name="wallet_buggy_replay",
    )
    buggy_report = buggy_engine.run_sequence(sequence)

    assert buggy_report.passed is False
    assert buggy_report.steps_executed == 2
    assert buggy_report.failure is not None
    assert buggy_report.failure.violated_invariant.invariant_name == (
        "wallet_balance_non_negative"
    )
    assert buggy_report.final_state == WalletState(balance_cents=-30, transaction_count=2)

    fixed_engine = InvariantEngine(
        initial_state=WalletState(balance_cents=20),
        adapter=WalletAdapter(allow_overdraft_bug=False),
        invariants=(check_wallet_balance_non_negative,),
        scenario_name="wallet_fixed_replay",
    )
    fixed_report = fixed_engine.run_sequence(sequence)

    assert fixed_report.passed is True
    assert fixed_report.steps_executed == 3
    assert fixed_report.failure is None
    assert fixed_report.operation_history[1].result.executed is False
    assert fixed_report.operation_history[1].result.outcome == (
        WalletOutcome.INSUFFICIENT_FUNDS
    )
    assert fixed_report.final_state == WalletState(balance_cents=95, transaction_count=2)


def test_generic_engine_rejected_operation_leaves_state_unchanged() -> None:
    engine = InvariantEngine(
        initial_state=WalletState(balance_cents=50),
        adapter=WalletAdapter(),
        invariants=(check_wallet_balance_non_negative,),
        scenario_name="wallet_clean_rejections",
        track_transitions=True,
    )

    bad_deposit = engine.execute(Deposit(0))
    overdraft = engine.execute(Withdraw(999))
    assert bad_deposit.result.executed is False
    assert bad_deposit.result.outcome == GenericOutcome.PRECONDITION_FAILED
    assert overdraft.result.executed is False
    assert overdraft.result.outcome == WalletOutcome.INSUFFICIENT_FUNDS

    engine.execute(FreezeWallet())
    blocked_deposit = engine.execute(Deposit(10))
    assert blocked_deposit.result.executed is False
    assert blocked_deposit.result.outcome == GenericOutcome.REJECTED

    assert engine.has_failed is False
    assert engine.state == WalletState(balance_cents=50, transaction_count=0, frozen=True)
    # Only FreezeWallet mutated state; all 3 rejected operations are excluded.
    assert len(engine.observed_transitions) == 1
    assert engine.observed_transitions[0].operation_name == "FreezeWallet"


def test_generic_engine_detects_rejected_operation_that_mutates_state() -> None:
    engine = InvariantEngine(
        initial_state=WalletState(balance_cents=25),
        adapter=WalletAdapter(mutate_on_reject_bug=True),
        invariants=(check_wallet_balance_non_negative,),
        scenario_name="wallet_mutating_reject",
        track_transitions=True,
    )

    entry = engine.execute(Withdraw(100))
    assert entry.result.executed is False
    assert entry.result.outcome == WalletOutcome.INSUFFICIENT_FUNDS
    assert engine.has_failed is True
    assert engine.failure_report is not None
    assert engine.failure_report.violated_invariant.invariant_name == (
        "rejected_operation_no_state_mutation"
    )
    assert engine.failure_report.violated_invariant.details == {
        "operation": {"operation": "Withdraw", "amount_cents": 100},
        "outcome": "INSUFFICIENT_FUNDS",
    }
    # Rejected operation must never be recorded as a valid state transition.
    assert engine.observed_transitions == []


def test_generic_engine_tracks_state_transition_coverage_and_aggregates_metrics() -> None:
    # Tracking is disabled by default even for custom adapters.
    untracked = InvariantEngine(
        initial_state=WalletState(balance_cents=0),
        adapter=WalletAdapter(),
        invariants=(check_wallet_balance_non_negative,),
    )
    assert untracked.track_transitions is False
    untracked.execute(Deposit(10))
    assert untracked.observed_states == set()
    assert untracked.observed_transitions == []

    # With tracking enabled, aggregate across repeated and branching wallet runs.
    acc = _MetricsAccumulator()
    for _ in range(2):
        engine = InvariantEngine(
            initial_state=WalletState(balance_cents=0),
            adapter=WalletAdapter(),
            invariants=(check_wallet_balance_non_negative,),
            track_transitions=True,
        )
        engine.execute(Deposit(50))
        engine.execute(Withdraw(20))
        engine.execute(Deposit(-5))  # PRECONDITION_FAILED
        engine.execute(Withdraw(999))  # INSUFFICIENT_FUNDS (other rejected)
        acc.record_history(
            engine.history,
            observed_states=engine.observed_states,
            observed_transitions=engine.observed_transitions,
        )

    branch_engine = InvariantEngine(
        initial_state=WalletState(balance_cents=0),
        adapter=WalletAdapter(),
        invariants=(check_wallet_balance_non_negative,),
        track_transitions=True,
    )
    branch_engine.execute(Deposit(100))
    branch_engine.execute(FreezeWallet())
    acc.record_history(
        branch_engine.history,
        observed_states=branch_engine.observed_states,
        observed_transitions=branch_engine.observed_transitions,
    )

    metrics = acc.build()
    assert metrics.runs == 3
    assert metrics.total_steps == 10
    assert metrics.executed_steps == 6
    assert metrics.precondition_failed_steps == 2
    assert metrics.other_rejected_steps == 2
    assert metrics.state_changing_steps == 6
    # States: (0,0,F), (50,1,F), (30,2,F), (100,1,F), (100,1,T) = 5 unique states.
    assert metrics.unique_states == 5
    # Unique transitions: Deposit(50), Withdraw(20), Deposit(100), FreezeWallet = 4.
    assert metrics.unique_transitions == 4
    assert metrics.unique_transitions_by_operation == {
        "Deposit": 2,
        "FreezeWallet": 1,
        "Withdraw": 1,
    }
    assert isinstance(branch_engine.observed_transitions[0], StateTransition)
