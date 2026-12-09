"""Generic cooperative schedule shrinking for InvariantForge.

Reduces a failing cooperative ``Schedule`` (discovered by
``invariantforge.scheduler``) to a smaller valid schedule that reproduces the
same failure, reusing Phase 11's strict ``replay_schedule()`` and fresh state
and adapter construction on every candidate:

- ``FailureSignature`` & ``failure_signature``: structured failure identity
  capturing ``ScheduleStatus``, primary violated invariant name, and
  linearizability status.
- Composable predicates: ``match_failure_signature``, ``match_invariant``,
  ``match_non_linearizable``, and ``match_status`` (plus support for any custom
  ``FailurePredicate``).
- ``shrink_schedule`` & ``shrink_failure_result``: delta-debugging chunk
  removal over ``Schedule.decisions`` with a finite ``max_candidates`` budget,
  strict rejection of ``INVALID_SCHEDULE`` candidates, and honest reporting of
  local minimality vs. budget exhaustion.

This module is opt-in, uses only Python's standard library plus
``invariantforge.adapter``, ``invariantforge.linearizability``, and
``invariantforge.scheduler``, and contains zero domain-specific assumptions.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic

from invariantforge.adapter import (
    InvariantCheck,
    OpT,
    StateT,
    SystemAdapter,
)
from invariantforge.linearizability import (
    LinearizabilityStatus,
    ResultMatcher,
)
from invariantforge.scheduler import (
    CooperativeAdapter,
    Schedule,
    ScheduledOperation,
    ScheduleExecutionResult,
    ScheduleStatus,
    replay_schedule,
)


@dataclass(frozen=True)
class FailureSignature:
    """Structured failure identity used to prevent shrinking into unrelated failures."""

    status: ScheduleStatus
    primary_invariant: str | None = None
    linearizability_status: LinearizabilityStatus | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this failure signature."""
        return {
            "status": self.status.value,
            "primary_invariant": self.primary_invariant,
            "linearizability_status": (
                self.linearizability_status.value
                if self.linearizability_status is not None
                else None
            ),
        }


def failure_signature(
    result: ScheduleExecutionResult[Any, Any],
) -> FailureSignature | None:
    """Extract a ``FailureSignature`` from a failing ``ScheduleExecutionResult``.

    Returns ``None`` for passing (``COMPLETED``) or invalid
    (``INVALID_SCHEDULE``) executions so neither can be treated as a valid
    target failure.
    """
    if result.status in (ScheduleStatus.COMPLETED, ScheduleStatus.INVALID_SCHEDULE):
        return None
    primary_invariant = (
        result.violations[0].invariant_name if result.violations else None
    )
    lin_status = (
        result.linearizability_result.status
        if result.linearizability_result is not None
        else None
    )
    return FailureSignature(
        status=result.status,
        primary_invariant=primary_invariant,
        linearizability_status=lin_status,
    )


FailurePredicate = Callable[[ScheduleExecutionResult[StateT, OpT]], bool]


def match_failure_signature(target: FailureSignature) -> FailurePredicate[Any, Any]:
    """Return a predicate matching executions with the exact ``FailureSignature``."""

    def _matches(result: ScheduleExecutionResult[Any, Any]) -> bool:
        return failure_signature(result) == target

    return _matches


def match_invariant(invariant_name: str) -> FailurePredicate[Any, Any]:
    """Return a predicate matching ``INVARIANT_FAILED`` runs containing ``invariant_name``."""
    if not isinstance(invariant_name, str) or not invariant_name.strip():
        raise ValueError(
            f"invariant_name must be a non-empty string, got {invariant_name!r}."
        )

    def _matches(result: ScheduleExecutionResult[Any, Any]) -> bool:
        return result.status == ScheduleStatus.INVARIANT_FAILED and any(
            v.invariant_name == invariant_name for v in result.violations
        )

    return _matches


def match_non_linearizable() -> FailurePredicate[Any, Any]:
    """Return a predicate matching runs proven ``NON_LINEARIZABLE``."""

    def _matches(result: ScheduleExecutionResult[Any, Any]) -> bool:
        return (
            result.status == ScheduleStatus.INVARIANT_FAILED
            and result.linearizability_result is not None
            and result.linearizability_result.status
            == LinearizabilityStatus.NON_LINEARIZABLE
        )

    return _matches


def match_status(status: ScheduleStatus) -> FailurePredicate[Any, Any]:
    """Return a predicate matching a specific terminal failure ``ScheduleStatus``."""
    if status in (ScheduleStatus.COMPLETED, ScheduleStatus.INVALID_SCHEDULE):
        raise ValueError(
            f"match_status requires a failure status, got {status.value!r}."
        )

    def _matches(result: ScheduleExecutionResult[Any, Any]) -> bool:
        return result.status == status

    return _matches


@dataclass(frozen=True)
class ShrinkResult(Generic[StateT, OpT]):
    """Structured result returned by ``shrink_schedule()``."""

    original_schedule: Schedule
    reduced_schedule: Schedule
    original_length: int
    reduced_length: int
    candidates_tested: int
    failure_preserved: bool
    is_local_minimum: bool
    complete: bool
    incomplete_reason: str | None
    target_signature: FailureSignature | None
    original_result: ScheduleExecutionResult[StateT, OpT]
    reduced_result: ScheduleExecutionResult[StateT, OpT]

    @property
    def decisions_removed(self) -> int:
        """Number of scheduling decisions eliminated from the original schedule."""
        return self.original_length - self.reduced_length

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of this shrink run."""
        return {
            "original_schedule": self.original_schedule.to_dict(),
            "reduced_schedule": self.reduced_schedule.to_dict(),
            "original_length": self.original_length,
            "reduced_length": self.reduced_length,
            "decisions_removed": self.decisions_removed,
            "candidates_tested": self.candidates_tested,
            "failure_preserved": self.failure_preserved,
            "is_local_minimum": self.is_local_minimum,
            "complete": self.complete,
            "incomplete_reason": self.incomplete_reason,
            "target_signature": (
                self.target_signature.to_dict()
                if self.target_signature is not None
                else None
            ),
            "reduced_result": self.reduced_result.to_dict(),
        }

    def format_summary(self) -> str:
        """Render a concise human-readable shrinking summary."""
        lines = [
            "=== Cooperative Schedule Shrinking Summary ===",
            f"Original length: {self.original_length} -> Reduced length: {self.reduced_length} "
            f"(removed {self.decisions_removed} decision(s))",
            f"Candidates tested: {self.candidates_tested}",
            f"Failure preserved: {self.failure_preserved}",
            f"Local minimum (1-minimal): {self.is_local_minimum}, Complete: {self.complete}",
        ]
        if self.incomplete_reason is not None:
            lines.append(f"Note: {self.incomplete_reason}")
        lines.append(f"Original schedule: {list(self.original_schedule.decisions)}")
        lines.append(f"Reduced schedule:  {list(self.reduced_schedule.decisions)}")
        return "\n".join(lines)


def _validate_max_candidates(max_candidates: Any) -> int:
    if isinstance(max_candidates, bool) or not isinstance(max_candidates, int) or max_candidates < 1:
        raise ValueError(
            f"max_candidates must be an integer >= 1, got {max_candidates!r}."
        )
    return max_candidates


def shrink_schedule(
    operations: Sequence[ScheduledOperation[OpT] | OpT],
    schedule: Schedule | Sequence[str],
    *,
    create_state: Callable[[], StateT],
    create_adapter: Callable[[], CooperativeAdapter[StateT, OpT]],
    invariants: Sequence[InvariantCheck[StateT]] = (),
    check_invariants_each_step: bool = False,
    linearizability_spec: SystemAdapter[StateT, OpT] | None = None,
    result_matcher: ResultMatcher | None = None,
    max_linearizability_states: int = 10_000,
    max_steps: int | None = None,
    failure_predicate: FailurePredicate[StateT, OpT] | None = None,
    max_candidates: int = 128,
) -> ShrinkResult[StateT, OpT]:
    """Minimize a failing cooperative ``Schedule`` via delta-debugging chunk removal.

    Algorithm & Guarantees:
    - First replays ``schedule`` strictly from a fresh state and adapter to
      confirm it reproduces the target failure. If it does not (e.g., it passes
      or is ``INVALID_SCHEDULE``), returns immediately with
      ``failure_preserved=False`` and the original schedule unchanged.
    - Iteratively tries removing contiguous decision chunks starting at
      ``chunk_size = len(current) // 2`` down to ``chunk_size = 1``.
    - Every candidate schedule is executed from a fresh ``create_state()`` and
      fresh ``create_adapter()`` via Phase 11's strict ``replay_schedule()``.
    - Candidates returning ``ScheduleStatus.INVALID_SCHEDULE`` are **always**
      rejected (never repaired or substituted), even if a custom
      ``failure_predicate`` is provided.
    - When ``failure_predicate`` is omitted, matches the exact
      ``FailureSignature`` of the original failure so shrinking cannot drift
      into an unrelated failure mode.
    - Reports ``is_local_minimum=True`` and ``complete=True`` only when a full
      ``chunk_size == 1`` pass finds no further valid reduction without hitting
      ``max_candidates``. Does not claim global minimality over arbitrary
      non-contiguous decision subsets.
    """
    _validate_max_candidates(max_candidates)
    original_schedule = (
        schedule
        if isinstance(schedule, Schedule)
        else Schedule(decisions=tuple(schedule))
    )

    def _run_candidate(candidate_decisions: tuple[str, ...]) -> ScheduleExecutionResult[StateT, OpT]:
        return replay_schedule(
            operations,
            Schedule(decisions=candidate_decisions),
            create_state=create_state,
            create_adapter=create_adapter,
            invariants=invariants,
            check_invariants_each_step=check_invariants_each_step,
            linearizability_spec=linearizability_spec,
            result_matcher=result_matcher,
            max_linearizability_states=max_linearizability_states,
            max_steps=max_steps,
        )

    original_result = _run_candidate(original_schedule.decisions)
    orig_sig = failure_signature(original_result)

    if failure_predicate is None:
        if orig_sig is None:
            return ShrinkResult(
                original_schedule=original_schedule,
                reduced_schedule=original_schedule,
                original_length=len(original_schedule.decisions),
                reduced_length=len(original_schedule.decisions),
                candidates_tested=0,
                failure_preserved=False,
                is_local_minimum=False,
                complete=True,
                incomplete_reason=(
                    "Original schedule did not reproduce a valid failure "
                    f"(status={original_result.status.value})."
                ),
                target_signature=None,
                original_result=original_result,
                reduced_result=original_result,
            )
        predicate: FailurePredicate[StateT, OpT] = match_failure_signature(orig_sig)
    else:
        if (
            original_result.status == ScheduleStatus.INVALID_SCHEDULE
            or not failure_predicate(original_result)
        ):
            return ShrinkResult(
                original_schedule=original_schedule,
                reduced_schedule=original_schedule,
                original_length=len(original_schedule.decisions),
                reduced_length=len(original_schedule.decisions),
                candidates_tested=0,
                failure_preserved=False,
                is_local_minimum=False,
                complete=True,
                incomplete_reason=(
                    "Original schedule did not satisfy failure_predicate "
                    f"(status={original_result.status.value})."
                ),
                target_signature=orig_sig,
                original_result=original_result,
                reduced_result=original_result,
            )
        predicate = failure_predicate

    current_decisions = original_schedule.decisions
    current_result = original_result
    seen_candidates: set[tuple[str, ...]] = {current_decisions}
    candidates_tested = 0
    budget_exhausted = False

    if len(current_decisions) == 0:
        return ShrinkResult(
            original_schedule=original_schedule,
            reduced_schedule=original_schedule,
            original_length=0,
            reduced_length=0,
            candidates_tested=0,
            failure_preserved=True,
            is_local_minimum=True,
            complete=True,
            incomplete_reason=None,
            target_signature=orig_sig,
            original_result=original_result,
            reduced_result=original_result,
        )

    chunk_size = max(1, len(current_decisions) // 2)
    while len(current_decisions) > 0 and chunk_size >= 1:
        reduced_in_pass = False
        n = len(current_decisions)
        # Step by 1 for small chunks (<= 2) to catch unaligned 2-step ops; step by
        # chunk_size for larger chunks to keep coarse delta-debugging linear.
        stride = 1 if chunk_size <= 2 else chunk_size
        starts = list(range(0, n - chunk_size + 1, stride))
        # Ensure the trailing suffix chunk is also tried when n is not a multiple of chunk_size.
        last_aligned = n - chunk_size
        if last_aligned >= 0 and (not starts or starts[-1] != last_aligned):
            starts.append(last_aligned)

        for start in starts:
            candidate = (
                current_decisions[:start] + current_decisions[start + chunk_size :]
            )
            if candidate in seen_candidates:
                continue
            if candidates_tested >= max_candidates:
                budget_exhausted = True
                break

            seen_candidates.add(candidate)
            candidates_tested += 1
            cand_result = _run_candidate(candidate)

            # Strictly reject INVALID_SCHEDULE candidates regardless of predicate.
            if cand_result.status == ScheduleStatus.INVALID_SCHEDULE:
                continue
            if predicate(cand_result):
                current_decisions = candidate
                current_result = cand_result
                reduced_in_pass = True
                if len(current_decisions) > 0:
                    chunk_size = min(chunk_size, max(1, len(current_decisions) // 2))
                break

        if budget_exhausted:
            break
        if not reduced_in_pass:
            if chunk_size == 1:
                break
            chunk_size = max(1, chunk_size // 2)

    is_complete = not budget_exhausted
    incomplete_reason = (
        f"Reached max_candidates={max_candidates} before completing shrinking."
        if budget_exhausted
        else None
    )

    return ShrinkResult(
        original_schedule=original_schedule,
        reduced_schedule=Schedule(decisions=current_decisions),
        original_length=len(original_schedule.decisions),
        reduced_length=len(current_decisions),
        candidates_tested=candidates_tested,
        failure_preserved=True,
        is_local_minimum=is_complete,
        complete=is_complete,
        incomplete_reason=incomplete_reason,
        target_signature=orig_sig,
        original_result=original_result,
        reduced_result=current_result,
    )


def shrink_failure_result(
    operations: Sequence[ScheduledOperation[OpT] | OpT],
    failure_result: ScheduleExecutionResult[StateT, OpT],
    *,
    create_state: Callable[[], StateT],
    create_adapter: Callable[[], CooperativeAdapter[StateT, OpT]],
    invariants: Sequence[InvariantCheck[StateT]] = (),
    check_invariants_each_step: bool = False,
    linearizability_spec: SystemAdapter[StateT, OpT] | None = None,
    result_matcher: ResultMatcher | None = None,
    max_linearizability_states: int = 10_000,
    max_steps: int | None = None,
    failure_predicate: FailurePredicate[StateT, OpT] | None = None,
    max_candidates: int = 128,
) -> ShrinkResult[StateT, OpT]:
    """Convenience entry point accepting a ``ScheduleExecutionResult`` (e.g. ``exploration.first_failure``)."""
    return shrink_schedule(
        operations,
        failure_result.schedule,
        create_state=create_state,
        create_adapter=create_adapter,
        invariants=invariants,
        check_invariants_each_step=check_invariants_each_step,
        linearizability_spec=linearizability_spec,
        result_matcher=result_matcher,
        max_linearizability_states=max_linearizability_states,
        max_steps=max_steps,
        failure_predicate=failure_predicate,
        max_candidates=max_candidates,
    )


__all__ = [
    "FailurePredicate",
    "FailureSignature",
    "ShrinkResult",
    "failure_signature",
    "match_failure_signature",
    "match_invariant",
    "match_non_linearizable",
    "match_status",
    "shrink_failure_result",
    "shrink_schedule",
]
