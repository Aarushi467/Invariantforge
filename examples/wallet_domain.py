"""Self-contained custom-domain example: Digital Wallet with daily spend limits.

Demonstrates integrating a non-e-commerce system with InvariantForge using only
the domain-agnostic core APIs (zero imports of e-commerce models, operations,
payment processors, invariants, or scenarios):

1. Domain state (``WalletState``) and operations (``Deposit``, ``Withdraw``,
   ``FreezeWallet``, ``UnfreezeWallet``, ``ResetDailySpend``)
2. ``SystemAdapter`` implementation (``WalletAdapter``) handling snapshots,
   fingerprints, preconditions, and operation execution
3. Standalone domain invariants (``check_balance_non_negative``,
   ``check_daily_spend_within_limit``)
4. Custom ``InvariantStateMachine`` (``WalletStateMachine``) with Hypothesis
   ``@rule`` / ``@precondition`` definitions
5. Generic exploration metrics (no domain milestones required) and an optional
   domain-specific ``MilestoneExtractor`` (``WalletMilestoneExtractor``)
6. Discovering, shrinking, and deterministically replaying a multi-step
   cumulative daily-limit bug

Run directly from the repository root:

    .venv/bin/python examples/wallet_domain.py
    .venv/bin/python examples/wallet_domain.py --seed 42
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from hypothesis import strategies as st
from hypothesis.stateful import precondition, rule

from invariantforge.adapter import (
    GenericOutcome,
    InvariantCheck,
    InvariantViolation,
    OperationResult,
    StateFingerprint,
    SystemAdapter,
)
from invariantforge.engine import ExecutionReport, InvariantEngine
from invariantforge.metrics import HistoryStep, MilestoneExtractor
from invariantforge.runner import (
    InvariantStateMachine,
    StatefulTestResult,
    run_stateful_test,
)


# ---------------------------------------------------------------------------
# 1. Domain State & Operations
# ---------------------------------------------------------------------------


class WalletOutcome(StrEnum):
    """Structured outcomes produced by wallet operations."""

    SUCCEEDED = "SUCCEEDED"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    INSUFFICIENT_FUNDS = "INSUFFICIENT_FUNDS"
    DAILY_LIMIT_EXCEEDED = "DAILY_LIMIT_EXCEEDED"
    WALLET_FROZEN = "WALLET_FROZEN"


@dataclass
class WalletState:
    """Mutable state for a single digital wallet with a daily spend cap."""

    balance_cents: int = 0
    daily_spent_cents: int = 0
    daily_limit_cents: int = 10_000
    frozen: bool = False
    transaction_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "balance_cents": self.balance_cents,
            "daily_spent_cents": self.daily_spent_cents,
            "daily_limit_cents": self.daily_limit_cents,
            "frozen": self.frozen,
            "transaction_count": self.transaction_count,
        }


@dataclass(frozen=True)
class Deposit:
    """Add funds to an active wallet."""

    amount_cents: int

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Deposit", "amount_cents": self.amount_cents}


@dataclass(frozen=True)
class Withdraw:
    """Withdraw funds subject to available balance and daily spend limit."""

    amount_cents: int

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Withdraw", "amount_cents": self.amount_cents}


@dataclass(frozen=True)
class FreezeWallet:
    """Freeze the wallet, blocking deposits and withdrawals."""

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "FreezeWallet"}


@dataclass(frozen=True)
class UnfreezeWallet:
    """Unfreeze a previously frozen wallet."""

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "UnfreezeWallet"}


@dataclass(frozen=True)
class ResetDailySpend:
    """Roll over to a new day, clearing accumulated daily spend."""

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "ResetDailySpend"}


WalletOperation = Deposit | Withdraw | FreezeWallet | UnfreezeWallet | ResetDailySpend


# ---------------------------------------------------------------------------
# 2. SystemAdapter Implementation
# ---------------------------------------------------------------------------


class WalletAdapter:
    """``SystemAdapter`` connecting ``WalletState`` and ``WalletOperation`` to the engine.

    Set ``allow_daily_limit_bug=True`` to simulate a realistic multi-step bug:
    ``Withdraw`` checks only the single withdrawal amount against
    ``daily_limit_cents`` instead of cumulative ``daily_spent_cents + amount``.
    Single withdrawals never breach the invariant; two withdrawals in the same
    day are required to trigger the violation.
    """

    def __init__(self, *, allow_daily_limit_bug: bool = False) -> None:
        self.allow_daily_limit_bug = allow_daily_limit_bug

    def snapshot(self, state: WalletState) -> WalletState:
        """Return an isolated copy of ``WalletState``."""
        return WalletState(
            balance_cents=state.balance_cents,
            daily_spent_cents=state.daily_spent_cents,
            daily_limit_cents=state.daily_limit_cents,
            frozen=state.frozen,
            transaction_count=state.transaction_count,
        )

    def fingerprint(self, state: WalletState) -> StateFingerprint:
        """Return a deterministic, hashable value fingerprint of ``WalletState``."""
        return (
            state.balance_cents,
            state.daily_spent_cents,
            state.daily_limit_cents,
            state.frozen,
            state.transaction_count,
        )

    def may_reject(
        self,
        state: WalletState,
        operation: WalletOperation,
    ) -> bool:
        """Always safe to return ``True`` so rejected-op immutability is checked."""
        return True

    def execute(
        self,
        state: WalletState,
        operation: WalletOperation,
    ) -> OperationResult:
        """Apply one wallet operation with explicit preconditions."""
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
                outcome=WalletOutcome.SUCCEEDED,
                message="Wallet frozen.",
            )

        if isinstance(operation, UnfreezeWallet):
            if not state.frozen:
                return OperationResult(
                    executed=False,
                    outcome=GenericOutcome.PRECONDITION_FAILED,
                    message="Wallet is not frozen.",
                )
            state.frozen = False
            return OperationResult(
                executed=True,
                outcome=WalletOutcome.SUCCEEDED,
                message="Wallet unfrozen.",
            )

        if isinstance(operation, ResetDailySpend):
            if state.daily_spent_cents == 0:
                return OperationResult(
                    executed=False,
                    outcome=GenericOutcome.PRECONDITION_FAILED,
                    message="Daily spend is already zero.",
                )
            state.daily_spent_cents = 0
            return OperationResult(
                executed=True,
                outcome=WalletOutcome.SUCCEEDED,
                message="Daily spend counter reset.",
            )

        if state.frozen:
            return OperationResult(
                executed=False,
                outcome=WalletOutcome.WALLET_FROZEN,
                message="Cannot transfer funds while wallet is frozen.",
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
            if operation.amount_cents > state.balance_cents:
                return OperationResult(
                    executed=False,
                    outcome=WalletOutcome.INSUFFICIENT_FUNDS,
                    message="Insufficient balance.",
                )

            if self.allow_daily_limit_bug:
                # Deliberate bug: checks single withdrawal instead of cumulative spend.
                exceeds_limit = operation.amount_cents > state.daily_limit_cents
            else:
                exceeds_limit = (
                    state.daily_spent_cents + operation.amount_cents
                    > state.daily_limit_cents
                )

            if exceeds_limit:
                return OperationResult(
                    executed=False,
                    outcome=WalletOutcome.DAILY_LIMIT_EXCEEDED,
                    message="Withdrawal would exceed daily spend limit.",
                )

            state.balance_cents -= operation.amount_cents
            state.daily_spent_cents += operation.amount_cents
            state.transaction_count += 1
            return OperationResult(
                executed=True,
                outcome=WalletOutcome.SUCCEEDED,
                message=f"Withdrew {operation.amount_cents} cents.",
            )

        raise TypeError(f"Unsupported wallet operation: {type(operation).__name__}")


# ---------------------------------------------------------------------------
# 3. Domain Invariants
# ---------------------------------------------------------------------------


def check_balance_non_negative(state: WalletState) -> InvariantViolation | None:
    """Wallet balance must never become negative."""
    if state.balance_cents < 0:
        return InvariantViolation(
            invariant_name="balance_non_negative",
            message=f"Wallet balance dropped below zero: {state.balance_cents} cents.",
            details={"balance_cents": state.balance_cents},
        )
    return None


def check_daily_spend_within_limit(state: WalletState) -> InvariantViolation | None:
    """Cumulative daily spend must stay within ``0..daily_limit_cents``."""
    if state.daily_spent_cents < 0 or state.daily_spent_cents > state.daily_limit_cents:
        return InvariantViolation(
            invariant_name="daily_spend_within_limit",
            message=(
                f"Daily spend {state.daily_spent_cents} cents exceeded limit "
                f"{state.daily_limit_cents} cents."
            ),
            details={
                "daily_spent_cents": state.daily_spent_cents,
                "daily_limit_cents": state.daily_limit_cents,
            },
        )
    return None


WALLET_INVARIANTS: tuple[InvariantCheck[WalletState], ...] = (
    check_balance_non_negative,
    check_daily_spend_within_limit,
)


# ---------------------------------------------------------------------------
# 4. Optional Domain-Specific Milestone Extractor
# ---------------------------------------------------------------------------


class WalletMilestoneExtractor:
    """Optional ``MilestoneExtractor`` tracking wallet lifecycle milestones."""

    @property
    def milestone_names(self) -> tuple[str, ...]:
        return ("daily_limit_rejections", "daily_resets", "wallet_frozen")

    def extract_milestones(
        self,
        history: Sequence[HistoryStep],
    ) -> dict[str, int]:
        counts = {name: 0 for name in self.milestone_names}
        for entry in history:
            if entry.result.executed and isinstance(entry.operation, FreezeWallet):
                counts["wallet_frozen"] += 1
            elif entry.result.executed and isinstance(entry.operation, ResetDailySpend):
                counts["daily_resets"] += 1
            elif (
                not entry.result.executed
                and entry.result.outcome == WalletOutcome.DAILY_LIMIT_EXCEEDED
            ):
                counts["daily_limit_rejections"] += 1
        return counts


# ---------------------------------------------------------------------------
# 5. Custom InvariantStateMachine
# ---------------------------------------------------------------------------


class WalletStateMachine(InvariantStateMachine):
    """Hypothesis stateful machine driving ``WalletAdapter`` through ``InvariantEngine``."""

    scenario_name: str = "wallet_daily_limit"
    initial_balance_cents: int = 5_000
    daily_limit_cents: int = 10_000
    allow_daily_limit_bug: bool = False
    engine: InvariantEngine[WalletState, WalletOperation]

    def create_engine(self) -> InvariantEngine[WalletState, WalletOperation]:
        adapter: SystemAdapter[WalletState, WalletOperation] = WalletAdapter(
            allow_daily_limit_bug=self.allow_daily_limit_bug,
        )
        return InvariantEngine(
            initial_state=WalletState(
                balance_cents=self.initial_balance_cents,
                daily_limit_cents=self.daily_limit_cents,
            ),
            adapter=adapter,
            invariants=WALLET_INVARIANTS,
            scenario_name=self.scenario_name,
            track_transitions=True,
        )

    @rule(amount_cents=st.sampled_from([2_000, 4_000, 6_000, 8_000]))
    def deposit(self, amount_cents: int) -> None:
        self.execute(Deposit(amount_cents=amount_cents))

    @rule(amount_cents=st.sampled_from([2_000, 4_000, 6_000, 8_000]))
    def withdraw(self, amount_cents: int) -> None:
        self.execute(Withdraw(amount_cents=amount_cents))

    @precondition(lambda self: not self.engine.state.frozen)
    @rule()
    def freeze(self) -> None:
        self.execute(FreezeWallet())

    @precondition(lambda self: self.engine.state.frozen)
    @rule()
    def unfreeze(self) -> None:
        self.execute(UnfreezeWallet())

    @precondition(lambda self: self.engine.state.daily_spent_cents > 0)
    @rule()
    def reset_daily_spend(self) -> None:
        self.execute(ResetDailySpend())


class BuggyWalletStateMachine(WalletStateMachine):
    """Variant enabling the cumulative daily-spend limit bug."""

    scenario_name = "wallet_daily_limit_bug"
    allow_daily_limit_bug = True


# ---------------------------------------------------------------------------
# 6. End-to-End Exploration, Bug Discovery, and Deterministic Replay Demo
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WalletDemoResults:
    """Structured results returned by ``run_demo()`` for inspection and testing."""

    passing_generic: StatefulTestResult
    passing_with_milestones: StatefulTestResult
    buggy_discovery: StatefulTestResult
    buggy_replay: ExecutionReport[WalletState, WalletOperation]
    fixed_replay: ExecutionReport[WalletState, WalletOperation]


def replay_wallet_sequence(
    operations: Sequence[WalletOperation],
    *,
    allow_daily_limit_bug: bool,
    initial_balance_cents: int = WalletStateMachine.initial_balance_cents,
    daily_limit_cents: int = WalletStateMachine.daily_limit_cents,
    scenario_name: str = "wallet_replay",
) -> ExecutionReport[WalletState, WalletOperation]:
    """Deterministically replay a captured operation sequence against ``WalletAdapter``."""
    engine = InvariantEngine(
        initial_state=WalletState(
            balance_cents=initial_balance_cents,
            daily_limit_cents=daily_limit_cents,
        ),
        adapter=WalletAdapter(allow_daily_limit_bug=allow_daily_limit_bug),
        invariants=WALLET_INVARIANTS,
        scenario_name=scenario_name,
    )
    return engine.run_sequence(operations)


def run_demo(
    *,
    seed: int = 42,
    max_examples: int = 30,
    stateful_step_count: int = 15,
) -> WalletDemoResults:
    """Run all four custom-domain integration steps and return structured results."""
    passing_generic = run_stateful_test(
        WalletStateMachine,
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
        seed=seed,
    )

    extractor: MilestoneExtractor = WalletMilestoneExtractor()
    passing_with_milestones = run_stateful_test(
        WalletStateMachine,
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
        seed=seed,
        milestone_extractor=extractor,
    )

    buggy_discovery = run_stateful_test(
        BuggyWalletStateMachine,
        max_examples=max(max_examples, 40),
        stateful_step_count=stateful_step_count,
        seed=seed,
    )
    if buggy_discovery.failure_report is None:
        raise RuntimeError(
            "Expected BuggyWalletStateMachine to discover daily_spend_within_limit."
        )

    sequence = buggy_discovery.failure_report.operation_sequence
    buggy_replay = replay_wallet_sequence(
        sequence,
        allow_daily_limit_bug=True,
        scenario_name="wallet_daily_limit_bug_replay",
    )
    fixed_replay = replay_wallet_sequence(
        sequence,
        allow_daily_limit_bug=False,
        scenario_name="wallet_daily_limit_fixed_replay",
    )

    return WalletDemoResults(
        passing_generic=passing_generic,
        passing_with_milestones=passing_with_milestones,
        buggy_discovery=buggy_discovery,
        buggy_replay=buggy_replay,
        fixed_replay=fixed_replay,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the InvariantForge custom-domain Digital Wallet example.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Integer seed for reproducible Hypothesis exploration (default: 42).",
    )
    args = parser.parse_args(argv)

    results = run_demo(seed=args.seed)

    print("=== 1. Passing Exploration (Generic Metrics Only) ===")
    print(f"Scenario: {results.passing_generic.scenario_name} (seed={args.seed})")
    print(f"Passed: {results.passing_generic.passed}")
    if results.passing_generic.metrics is not None:
        print(results.passing_generic.metrics.format_summary())

    print("\n=== 2. Passing Exploration (With Custom WalletMilestoneExtractor) ===")
    print(f"Scenario: {results.passing_with_milestones.scenario_name} (seed={args.seed})")
    print(f"Passed: {results.passing_with_milestones.passed}")
    if results.passing_with_milestones.metrics is not None:
        print("Milestones:", results.passing_with_milestones.metrics.milestone_counts)

    print("\n=== 3. Bug Discovery & Shrinking (BuggyWalletStateMachine) ===")
    print(f"Scenario: {results.buggy_discovery.scenario_name} (seed={args.seed})")
    print(f"Passed: {results.buggy_discovery.passed}")
    if results.buggy_discovery.failure_report is not None:
        print(results.buggy_discovery.failure_report.format_report())

    print("\n=== 4. Deterministic Replay Verification ===")
    buggy_inv = (
        results.buggy_replay.failure.violated_invariant.invariant_name
        if results.buggy_replay.failure is not None
        else None
    )
    print(
        f"Replay on buggy adapter -> passed={results.buggy_replay.passed} "
        f"(steps={results.buggy_replay.steps_executed}, violation={buggy_inv})"
    )
    print(
        f"Replay on fixed adapter -> passed={results.fixed_replay.passed} "
        f"(steps={results.fixed_replay.steps_executed}, violation=None)"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
