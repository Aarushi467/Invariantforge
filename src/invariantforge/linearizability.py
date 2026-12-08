"""Generic history-based linearizability checker for InvariantForge.

Validates whether an observed concurrent operation history is equivalent to a
valid sequential execution of a reference ``SystemAdapter`` while respecting
real-time precedence (Herlihy & Wing / Wing & Gong linearizability):

- ``LinearizabilityEvent``: one recorded operation with real-time invocation
  and optional response boundaries (``invoke_tick``, ``response_tick``).
- ``LinearizabilityStatus``: ``LINEARIZABLE``, ``NON_LINEARIZABLE``, or
  ``INCONCLUSIVE`` (returned if the finite ``max_search_states`` budget is
  exhausted before proving either verdict).
- ``LinearizabilityResult``: verdict, deterministic witness ``linearization_order``
  (when ``LINEARIZABLE``), explored search-state count, and JSON serialization.
- ``check_linearizability``: deterministic DFS backtracking search with
  ``(remaining_mask, state_fingerprint)`` memoization and explicit handling of
  incomplete / timed-out operations.
- ``events_from_concurrent_history`` & ``make_linearizability_invariant``:
  bridges from Phase 9 ``ConcurrentStepEntry`` histories into linearizability
  checking without modifying ``SystemAdapter`` or ``OperationResult``.

This module uses only Python's standard library plus ``invariantforge.adapter``
and is opt-in so the sequential generic core remains completely unaffected.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Generic

from invariantforge.adapter import (
    InvariantViolation,
    OpT,
    OperationResult,
    StateFingerprint,
    StateT,
    SystemAdapter,
)

if TYPE_CHECKING:
    from invariantforge.concurrency import (
        ConcurrentStepEntry,
        HistoryInvariantCheck,
    )


class LinearizabilityStatus(StrEnum):
    """Outcome of a linearizability check over a concurrent operation history."""

    LINEARIZABLE = "LINEARIZABLE"
    NON_LINEARIZABLE = "NON_LINEARIZABLE"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class LinearizabilityEvent(Generic[OpT]):
    """One recorded operation interval for linearizability verification.

    Real-time precedence: event ``A`` strictly precedes event ``B`` iff
    ``A.response_tick is not None and A.response_tick < B.invoke_tick``.

    Incomplete / indeterminate operations:
    - Pending / timed-out (``response_tick is None``, ``result is None``):
      never completed; may either have taken effect at any point after
      ``invoke_tick`` or not taken effect at all.
    - Indeterminate completion (``response_tick is not None``, ``result is None``):
      returned an error/exception without a confirmed ``OperationResult``;
      may either have taken effect before ``response_tick`` or not taken effect.
    """

    event_id: int
    worker_id: int
    operation: OpT
    result: OperationResult | None
    invoke_tick: int
    response_tick: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.event_id, bool) or not isinstance(self.event_id, int):
            raise ValueError(f"event_id must be an int, got {self.event_id!r}.")
        if isinstance(self.worker_id, bool) or not isinstance(self.worker_id, int):
            raise ValueError(f"worker_id must be an int, got {self.worker_id!r}.")
        if isinstance(self.invoke_tick, bool) or not isinstance(self.invoke_tick, int):
            raise ValueError(
                f"invoke_tick must be an int, got {self.invoke_tick!r}."
            )
        if self.response_tick is not None:
            if isinstance(self.response_tick, bool) or not isinstance(
                self.response_tick, int
            ):
                raise ValueError(
                    f"response_tick must be an int or None, got {self.response_tick!r}."
                )
            if self.response_tick < self.invoke_tick:
                raise ValueError(
                    f"response_tick ({self.response_tick}) cannot be less than "
                    f"invoke_tick ({self.invoke_tick}) for event {self.event_id}."
                )
        elif self.result is not None:
            raise ValueError(
                f"Event {self.event_id} has a non-None result but response_tick=None; "
                "completed events must record response_tick."
            )

    @property
    def is_completed(self) -> bool:
        """Return True if this event has both a response tick and an observed result."""
        return self.response_tick is not None and self.result is not None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this event."""
        return {
            "event_id": self.event_id,
            "worker_id": self.worker_id,
            "operation": self.operation.to_dict(),
            "result": self.result.to_dict() if self.result is not None else None,
            "invoke_tick": self.invoke_tick,
            "response_tick": self.response_tick,
        }


ResultMatcher = Callable[[OperationResult, OperationResult], bool]


def default_result_matcher(
    observed: OperationResult,
    expected: OperationResult,
) -> bool:
    """Default semantic matcher comparing ``executed`` flag and ``outcome`` enum."""
    return (
        observed.executed == expected.executed
        and observed.outcome == expected.outcome
    )


@dataclass(frozen=True)
class LinearizabilityResult(Generic[OpT]):
    """Structured result of ``check_linearizability()``."""

    status: LinearizabilityStatus
    linearization_order: tuple[int, ...] | None
    explored_states: int
    message: str
    event_count: int = 0
    max_search_states: int = 0

    @property
    def linearizable(self) -> bool:
        """Return True iff the history was proven ``LINEARIZABLE``."""
        return self.status == LinearizabilityStatus.LINEARIZABLE

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this result."""
        return {
            "status": self.status.value,
            "linearizable": self.linearizable,
            "linearization_order": (
                list(self.linearization_order)
                if self.linearization_order is not None
                else None
            ),
            "explored_states": self.explored_states,
            "event_count": self.event_count,
            "max_search_states": self.max_search_states,
            "message": self.message,
        }


def check_linearizability(
    events: Sequence[LinearizabilityEvent[OpT]],
    *,
    initial_state: StateT,
    spec_adapter: SystemAdapter[StateT, OpT],
    result_matcher: ResultMatcher | None = None,
    max_search_states: int = 10_000,
) -> LinearizabilityResult[OpT]:
    """Check whether ``events`` is linearizable against ``spec_adapter``.

    Algorithm:
    - Computes the real-time precedence DAG: event ``A`` must appear before
      event ``B`` whenever ``A.response_tick is not None and A.response_tick < B.invoke_tick``.
    - Runs deterministic DFS backtracking over ready (minimal) events in stable
      ``event_id`` order, cloning ``spec_adapter.snapshot(state)`` before each
      candidate transition so failed branches never leak state mutations.
    - Memoizes dead-end states by ``(remaining_mask, spec_adapter.fingerprint(state))``.
    - Handles incomplete/indeterminate events (``result is None``) per Herlihy
      & Wing semantics: each may either have had no effect (omitted from the
      witness) or taken effect (applied to the spec state without return-value
      matching).
    - Enforces a finite ``max_search_states`` budget, returning ``INCONCLUSIVE``
      if exhausted rather than falsely reporting ``NON_LINEARIZABLE``.
    """
    if (
        isinstance(max_search_states, bool)
        or not isinstance(max_search_states, int)
        or max_search_states < 1
    ):
        raise ValueError(
            f"max_search_states must be an integer >= 1, got {max_search_states!r}."
        )

    ordered_events = tuple(sorted(events, key=lambda e: e.event_id))
    seen_ids: set[int] = set()
    for ev in ordered_events:
        if ev.event_id in seen_ids:
            raise ValueError(f"Duplicate event_id detected: {ev.event_id}.")
        seen_ids.add(ev.event_id)

    n = len(ordered_events)
    if n == 0:
        return LinearizabilityResult(
            status=LinearizabilityStatus.LINEARIZABLE,
            linearization_order=(),
            explored_states=1,
            message="Empty history is trivially linearizable.",
            event_count=0,
            max_search_states=max_search_states,
        )

    matcher = result_matcher if result_matcher is not None else default_result_matcher

    # Precompute bitmask of strict real-time predecessors for each event index.
    pred_masks: list[int] = [0] * n
    for j in range(n):
        j_invoke = ordered_events[j].invoke_tick
        mask = 0
        for i in range(n):
            if i == j:
                continue
            i_resp = ordered_events[i].response_tick
            if i_resp is not None and i_resp < j_invoke:
                mask |= 1 << i
        pred_masks[j] = mask

    root_state = spec_adapter.snapshot(initial_state)
    full_mask = (1 << n) - 1
    visited_dead_ends: set[tuple[int, StateFingerprint]] = set()
    explored_states = 0
    budget_exceeded = False
    witness: list[int] = []

    def _search(remaining_mask: int, state: StateT) -> bool:
        nonlocal explored_states, budget_exceeded

        if remaining_mask == 0:
            return True

        fp = spec_adapter.fingerprint(state)
        memo_key = (remaining_mask, fp)
        if memo_key in visited_dead_ends:
            return False

        if explored_states >= max_search_states:
            budget_exceeded = True
            return False
        explored_states += 1

        # Partition minimal (ready) events into completed first, then incomplete,
        # preserving deterministic event_id order within each group.
        ready_completed: list[int] = []
        ready_incomplete: list[int] = []
        for idx in range(n):
            bit = 1 << idx
            if not (remaining_mask & bit):
                continue
            if (pred_masks[idx] & remaining_mask) != 0:
                continue
            if ordered_events[idx].is_completed:
                ready_completed.append(idx)
            else:
                ready_incomplete.append(idx)

        # 1. Try linearizing each ready completed event.
        for idx in ready_completed:
            ev = ordered_events[idx]
            assert ev.result is not None
            next_state = spec_adapter.snapshot(state)
            expected_result = spec_adapter.execute(next_state, ev.operation)
            if not matcher(ev.result, expected_result):
                continue
            witness.append(ev.event_id)
            if _search(remaining_mask ^ (1 << idx), next_state):
                return True
            witness.pop()
            if budget_exceeded:
                return False

        # 2. Try resolving each ready incomplete/indeterminate event:
        #    (a) did not take effect (dropped from witness), or
        #    (b) took effect (applied to spec state, included in witness).
        for idx in ready_incomplete:
            ev = ordered_events[idx]
            next_mask = remaining_mask ^ (1 << idx)

            # (a) Event had no effect.
            if _search(next_mask, state):
                return True
            if budget_exceeded:
                return False

            # (b) Event took effect in the sequential specification.
            next_state = spec_adapter.snapshot(state)
            spec_adapter.execute(next_state, ev.operation)
            witness.append(ev.event_id)
            if _search(next_mask, next_state):
                return True
            witness.pop()
            if budget_exceeded:
                return False

        visited_dead_ends.add(memo_key)
        return False

    found = _search(full_mask, root_state)
    if found:
        return LinearizabilityResult(
            status=LinearizabilityStatus.LINEARIZABLE,
            linearization_order=tuple(witness),
            explored_states=explored_states,
            message=(
                f"History of {n} event(s) is linearizable "
                f"(explored {explored_states} state(s))."
            ),
            event_count=n,
            max_search_states=max_search_states,
        )

    if budget_exceeded:
        return LinearizabilityResult(
            status=LinearizabilityStatus.INCONCLUSIVE,
            linearization_order=None,
            explored_states=explored_states,
            message=(
                f"Linearizability search exhausted max_search_states={max_search_states} "
                f"over {n} event(s); verdict is INCONCLUSIVE."
            ),
            event_count=n,
            max_search_states=max_search_states,
        )

    return LinearizabilityResult(
        status=LinearizabilityStatus.NON_LINEARIZABLE,
        linearization_order=None,
        explored_states=explored_states,
        message=(
            f"No valid sequential linearization respecting real-time precedence "
            f"exists for {n} event(s) (exhaustively explored {explored_states} state(s))."
        ),
        event_count=n,
        max_search_states=max_search_states,
    )


def events_from_concurrent_history(
    history: Sequence[ConcurrentStepEntry[OpT]],
) -> tuple[LinearizabilityEvent[OpT], ...]:
    """Extract ``LinearizabilityEvent`` intervals from Phase 9 ``ConcurrentStepEntry`` history.

    Uses ``WorkerOutcome.invoke_seq`` and ``response_seq`` (recorded from
    ``ConcurrentEngine``'s single monotonic clock) whenever all invoked worker
    outcomes carry valid sequence numbers. Otherwise falls back cleanly to
    sound step-level intervals ``(step * 2, step * 2 + 1)`` where all workers
    in the same ``ConcurrentBatch`` overlap and step ``s`` strictly precedes
    step ``s + 1``.

    Workers that failed before invoking ``adapter.execute()`` (such as
    ``BrokenBarrierError`` at the start barrier with ``invoke_seq=None`` and
    ``result=None``) are excluded because they never reached the system.
    """
    invoked_records: list[tuple[int, Any]] = []
    for step_idx, entry in enumerate(history, start=1):
        for wo in entry.worker_outcomes:
            # Skip workers that never invoked adapter.execute() (e.g. broken start barrier).
            if (
                wo.result is None
                and not wo.timed_out
                and wo.invoke_seq is None
                and wo.error is not None
                and wo.error.startswith("BrokenBarrierError:")
            ):
                continue
            invoked_records.append((step_idx, wo))

    use_fine_clock = bool(invoked_records) and all(
        wo.invoke_seq is not None
        and (wo.timed_out or wo.response_seq is not None)
        for _, wo in invoked_records
    )

    events: list[LinearizabilityEvent[OpT]] = []
    for event_id, (step_idx, wo) in enumerate(invoked_records, start=1):
        if use_fine_clock:
            assert wo.invoke_seq is not None
            invoke_tick = wo.invoke_seq
            response_tick = None if wo.timed_out else wo.response_seq
        else:
            invoke_tick = step_idx * 2
            response_tick = None if wo.timed_out else (step_idx * 2 + 1)

        events.append(
            LinearizabilityEvent(
                event_id=event_id,
                worker_id=wo.worker_id,
                operation=wo.operation,
                result=None if response_tick is None else wo.result,
                invoke_tick=invoke_tick,
                response_tick=response_tick,
            )
        )
    return tuple(events)


def make_linearizability_invariant(
    *,
    create_spec_state: Callable[[], StateT],
    create_spec_adapter: Callable[[], SystemAdapter[StateT, OpT]],
    result_matcher: ResultMatcher | None = None,
    max_search_states: int = 10_000,
    fail_on_inconclusive: bool = False,
    on_result: Callable[[LinearizabilityResult[OpT]], None] | None = None,
) -> HistoryInvariantCheck[Any, OpT]:
    """Build a ``HistoryInvariantCheck`` validating linearizability after each step.

    Returns ``InvariantViolation("linearizability", ...)`` only when the search
    proves ``NON_LINEARIZABLE``. When the search hits ``max_search_states``
    (``INCONCLUSIVE``), returns ``None`` by default (or
    ``InvariantViolation("linearizability_inconclusive", ...)`` when
    ``fail_on_inconclusive=True``).
    """

    def _check_linearizability_invariant(
        _state: Any,
        history: Sequence[ConcurrentStepEntry[OpT]],
    ) -> InvariantViolation | None:
        events = events_from_concurrent_history(history)
        result = check_linearizability(
            events,
            initial_state=create_spec_state(),
            spec_adapter=create_spec_adapter(),
            result_matcher=result_matcher,
            max_search_states=max_search_states,
        )
        if on_result is not None:
            on_result(result)

        if result.status == LinearizabilityStatus.NON_LINEARIZABLE:
            return InvariantViolation(
                invariant_name="linearizability",
                message=result.message,
                details=result.to_dict(),
            )
        if (
            result.status == LinearizabilityStatus.INCONCLUSIVE
            and fail_on_inconclusive
        ):
            return InvariantViolation(
                invariant_name="linearizability_inconclusive",
                message=result.message,
                details=result.to_dict(),
            )
        return None

    return _check_linearizability_invariant


__all__ = [
    "LinearizabilityEvent",
    "LinearizabilityResult",
    "LinearizabilityStatus",
    "ResultMatcher",
    "check_linearizability",
    "default_result_matcher",
    "events_from_concurrent_history",
    "make_linearizability_invariant",
]
