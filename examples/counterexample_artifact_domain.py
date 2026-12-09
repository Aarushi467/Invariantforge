"""Independent portable counterexample artifact example: Single-Use Voucher Redemption.

Demonstrates the full Phase 13 portable artifact workflow using only generic
core + opt-in cooperative scheduler/shrinker/artifact APIs (zero e-commerce,
HTTP, or OS thread imports):

1. Explore & shrink: discovers a double-redemption race on a 3-operation
   cooperative workload (``audit_0``, ``redeem_alice``, ``redeem_bob``) and
   shrinks the failing schedule from 6 decisions down to 4 decisions.
2. Capture & save JSON artifact: packages the minimized schedule, original
   schedule, shrinking summary, failure signature, ``adapter_id``, and
   JSON-safe metadata via ``counterexample_from_shrink_result`` and
   ``save_counterexample_artifact`` (storing zero domain state or Python code).
3. Load & strictly replay against the compatible buggy adapter: reloads the
   JSON artifact via ``load_counterexample_artifact`` and confirms exact
   reproduction and failure-signature match via ``replay_counterexample_artifact``.
4. Verify fix & compatibility boundary: demonstrates that replaying the old
   schedule against a cooperatively locked adapter with different yield/blocking
   behavior reports ``INVALID_SCHEDULE`` cleanly (never silently mutating the
   schedule), while ``explore_schedules`` exhaustively verifies the fixed
   adapter passes all reachable interleavings.

Run directly from the repository root:

    .venv/bin/python examples/counterexample_artifact_domain.py
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from invariantforge.adapter import (
    InvariantViolation,
    OperationResult,
    StateFingerprint,
)
from invariantforge.counterexample import (
    CounterexampleArtifact,
    counterexample_from_shrink_result,
    load_counterexample_artifact,
    replay_counterexample_artifact,
    save_counterexample_artifact,
)
from invariantforge.scheduler import (
    CooperativeProgram,
    ExplorationResult,
    ScheduledOperation,
    ScheduleExecutionResult,
    YieldPoint,
    explore_schedules,
    run_cooperative_to_completion,
)
from invariantforge.shrinking import (
    ShrinkResult,
    match_invariant,
    shrink_failure_result,
)

ADAPTER_ID = "voucher_redemption.cooperative.v1"


# ---------------------------------------------------------------------------
# 1. Domain State, Operations & Invariant
# ---------------------------------------------------------------------------


class VoucherOutcome(StrEnum):
    """Structured outcomes for single-use voucher operations."""

    SUCCEEDED = "SUCCEEDED"
    ALREADY_REDEEMED = "ALREADY_REDEEMED"


@dataclass
class VoucherState:
    """Mutable state for a single-use promotional voucher."""

    remaining_uses: int = 1
    redeemed_by: list[str] = field(default_factory=list)
    locked_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "remaining_uses": self.remaining_uses,
            "redeemed_by": list(self.redeemed_by),
            "locked_by": self.locked_by,
        }


@dataclass(frozen=True)
class CheckVoucher:
    """Read-only inspection of remaining voucher uses."""

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "CheckVoucher"}


@dataclass(frozen=True)
class RedeemVoucher:
    """Attempt to redeem the single-use voucher for ``user_id``."""

    user_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "RedeemVoucher", "user_id": self.user_id}


VoucherOperation = CheckVoucher | RedeemVoucher


def check_voucher_single_use(state: VoucherState) -> InvariantViolation | None:
    """A single-use voucher must never be redeemed more than once or go negative."""
    if state.remaining_uses < 0 or len(state.redeemed_by) > 1:
        return InvariantViolation(
            invariant_name="voucher_single_use",
            message=(
                f"Single-use voucher double-redeemed: remaining_uses={state.remaining_uses}, "
                f"redeemed_by={state.redeemed_by}."
            ),
            details=state.to_dict(),
        )
    return None


# ---------------------------------------------------------------------------
# 2. Cooperative Adapters (Unsafe Check-Then-Act vs. Safe Cooperative Lock)
# ---------------------------------------------------------------------------


class UnsafeVoucherAdapter:
    """Unsafe cooperative voucher adapter with a yield between check and redeem."""

    def snapshot(self, state: VoucherState) -> VoucherState:
        return VoucherState(
            remaining_uses=state.remaining_uses,
            redeemed_by=list(state.redeemed_by),
            locked_by=state.locked_by,
        )

    def fingerprint(self, state: VoucherState) -> StateFingerprint:
        return (state.remaining_uses, tuple(state.redeemed_by), state.locked_by)

    def may_reject(self, state: VoucherState, operation: VoucherOperation) -> bool:
        return isinstance(operation, RedeemVoucher)

    def execute(
        self,
        state: VoucherState,
        operation: VoucherOperation,
    ) -> OperationResult:
        return run_cooperative_to_completion(self.execute_cooperative(state, operation))

    def execute_cooperative(
        self,
        state: VoucherState,
        operation: VoucherOperation,
    ) -> CooperativeProgram:
        if isinstance(operation, CheckVoucher):
            available = state.remaining_uses
            yield YieldPoint("after_audit_read")
            return OperationResult(
                executed=True,
                outcome=VoucherOutcome.SUCCEEDED,
                message=f"Voucher remaining_uses={available}.",
                details={"remaining_uses": available},
            )
        if isinstance(operation, RedeemVoucher):
            if state.remaining_uses <= 0:
                return OperationResult(
                    executed=False,
                    outcome=VoucherOutcome.ALREADY_REDEEMED,
                    message=f"{operation.user_id} rejected: voucher already redeemed.",
                )
            yield YieldPoint("after_availability_check")
            state.remaining_uses -= 1
            state.redeemed_by.append(operation.user_id)
            return OperationResult(
                executed=True,
                outcome=VoucherOutcome.SUCCEEDED,
                message=f"{operation.user_id} redeemed voucher.",
            )
        raise TypeError(f"Unsupported operation: {type(operation).__name__}")


class SafeVoucherAdapter(UnsafeVoucherAdapter):
    """Fixed cooperative voucher adapter serializing redemption with a cooperative lock."""

    def execute_cooperative(
        self,
        state: VoucherState,
        operation: VoucherOperation,
    ) -> CooperativeProgram:
        if isinstance(operation, CheckVoucher):
            available = state.remaining_uses
            yield YieldPoint("after_audit_read")
            return OperationResult(
                executed=True,
                outcome=VoucherOutcome.SUCCEEDED,
                message=f"Voucher remaining_uses={available}.",
                details={"remaining_uses": available},
            )
        if isinstance(operation, RedeemVoucher):
            while state.locked_by is not None:
                yield YieldPoint(
                    "wait_lock",
                    blocked_reason=f"waiting for lock held by {state.locked_by}",
                    can_resume=lambda: state.locked_by is None,
                )
            state.locked_by = operation.user_id
            try:
                if state.remaining_uses <= 0:
                    return OperationResult(
                        executed=False,
                        outcome=VoucherOutcome.ALREADY_REDEEMED,
                        message=f"{operation.user_id} rejected: voucher already redeemed.",
                    )
                yield YieldPoint("after_locked_check")
                state.remaining_uses -= 1
                state.redeemed_by.append(operation.user_id)
            finally:
                state.locked_by = None
            return OperationResult(
                executed=True,
                outcome=VoucherOutcome.SUCCEEDED,
                message=f"{operation.user_id} atomically redeemed voucher.",
            )
        raise TypeError(f"Unsupported operation: {type(operation).__name__}")


# ---------------------------------------------------------------------------
# 3. End-to-End Capture, Save, Load & Replay Demo
# ---------------------------------------------------------------------------


def default_workload() -> tuple[ScheduledOperation[VoucherOperation], ...]:
    """Leading read-only audit plus two competing single-use redemptions."""
    return (
        ScheduledOperation("audit_0", CheckVoucher(), worker_id=0),
        ScheduledOperation("redeem_alice", RedeemVoucher("alice"), worker_id=1),
        ScheduledOperation("redeem_bob", RedeemVoucher("bob"), worker_id=2),
    )


@dataclass(frozen=True)
class ArtifactDemoResults:
    """Structured results returned by ``run_demo()`` for inspection and testing."""

    exploration: ExplorationResult[VoucherState, VoucherOperation]
    shrink_result: ShrinkResult[VoucherState, VoucherOperation]
    saved_artifact: CounterexampleArtifact
    loaded_artifact: CounterexampleArtifact
    artifact_json: str
    buggy_replay: ScheduleExecutionResult[VoucherState, VoucherOperation]
    signature_preserved: bool
    incompatible_fixed_replay: ScheduleExecutionResult[VoucherState, VoucherOperation]
    safe_exploration: ExplorationResult[VoucherState, VoucherOperation]


def run_demo() -> ArtifactDemoResults:
    """Run capture, shrinking, JSON save/load, replay, and fixed-adapter verification."""
    workload = default_workload()
    invariants = (check_voucher_single_use,)

    # Stage 1: Discover failing schedule and shrink to a 1-minimal counterexample.
    exploration = explore_schedules(
        workload,
        create_state=VoucherState,
        create_adapter=UnsafeVoucherAdapter,
        invariants=invariants,
        check_invariants_each_step=True,
        max_schedules=64,
        max_steps=16,
        stop_on_first_failure=True,
    )
    if exploration.first_failure is None:
        raise RuntimeError("Expected unsafe voucher adapter to expose double redemption.")

    shrink_result = shrink_failure_result(
        workload,
        exploration.first_failure,
        create_state=VoucherState,
        create_adapter=UnsafeVoucherAdapter,
        invariants=invariants,
        check_invariants_each_step=True,
        failure_predicate=match_invariant("voucher_single_use"),
        max_candidates=64,
    )

    # Stage 2: Capture portable JSON artifact (no domain state or Python code) & round-trip to disk.
    saved_artifact = counterexample_from_shrink_result(
        shrink_result,
        adapter_id=ADAPTER_ID,
        operations=workload,
        metadata={
            "domain": "voucher_redemption",
            "workload": "audit_plus_two_redemptions",
        },
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        artifact_path = Path(tmpdir) / "voucher_double_redeem.json"
        save_counterexample_artifact(saved_artifact, artifact_path)
        artifact_json = artifact_path.read_text(encoding="utf-8")
        loaded_artifact = load_counterexample_artifact(artifact_path)

    # Stage 3: Strictly replay loaded artifact against the compatible buggy adapter.
    buggy_replay = replay_counterexample_artifact(
        loaded_artifact,
        workload,
        create_state=VoucherState,
        create_adapter=UnsafeVoucherAdapter,
        expected_adapter_id=ADAPTER_ID,
        invariants=invariants,
        check_invariants_each_step=True,
    )
    signature_preserved = loaded_artifact.matches_failure_signature(buggy_replay)

    # Stage 4: Honest compatibility check on fixed adapter (different lock/yield behavior)
    # plus exhaustive verification of the fixed adapter.
    incompatible_fixed_replay = replay_counterexample_artifact(
        loaded_artifact,
        workload,
        create_state=VoucherState,
        create_adapter=SafeVoucherAdapter,
        expected_adapter_id=ADAPTER_ID,
        invariants=invariants,
        check_invariants_each_step=True,
    )
    safe_exploration = explore_schedules(
        workload,
        create_state=VoucherState,
        create_adapter=SafeVoucherAdapter,
        invariants=invariants,
        check_invariants_each_step=True,
        max_schedules=64,
        max_steps=16,
        stop_on_first_failure=False,
    )

    return ArtifactDemoResults(
        exploration=exploration,
        shrink_result=shrink_result,
        saved_artifact=saved_artifact,
        loaded_artifact=loaded_artifact,
        artifact_json=artifact_json,
        buggy_replay=buggy_replay,
        signature_preserved=signature_preserved,
        incompatible_fixed_replay=incompatible_fixed_replay,
        safe_exploration=safe_exploration,
    )


def main(argv: Sequence[str] | None = None) -> int:
    _ = argv
    results = run_demo()

    print("=== 1. Discover & Shrink Cooperative Race ===")
    print(results.shrink_result.format_summary())

    print("\n=== 2. Portable JSON Counterexample Artifact ===")
    print(results.loaded_artifact.format_summary())

    print("\n=== 3. Strict Replay of Loaded Artifact (Buggy Adapter) ===")
    print(
        f"Replay status={results.buggy_replay.status.value}, "
        f"signature_preserved={results.signature_preserved}"
    )

    print("\n=== 4. Compatibility Boundary & Fixed Adapter Exploration ===")
    print(
        f"Old schedule on locked adapter -> status={results.incompatible_fixed_replay.status.value} "
        f"(decision_index={results.incompatible_fixed_replay.invalid_decision_index})"
    )
    print(
        f"Exhaustive exploration on fixed adapter -> passed={results.safe_exploration.passed} "
        f"(schedules_explored={results.safe_exploration.schedules_explored}, "
        f"complete={results.safe_exploration.complete})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
