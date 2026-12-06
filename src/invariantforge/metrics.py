"""Domain-agnostic exploration metrics, transition coverage, and milestone hooks.

This module intentionally has zero imports from any domain module (such as
e-commerce models, operations, or scenarios). Domains that wish to track
domain-specific lifecycle milestones supply a ``MilestoneExtractor`` to
``MetricsAccumulator``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

StateFingerprint = Hashable

PRECONDITION_FAILED_OUTCOME: str = "PRECONDITION_FAILED"


class StepResultProtocol(Protocol):
    """Minimal result shape read by generic metrics and milestone extractors."""

    @property
    def executed(self) -> bool: ...

    @property
    def outcome(self) -> StrEnum: ...

    @property
    def details(self) -> Mapping[str, Any]: ...


class HistoryStep(Protocol):
    """Minimal recorded step shape read by generic metrics and milestone extractors."""

    @property
    def step(self) -> int: ...

    @property
    def operation(self) -> Any: ...

    @property
    def result(self) -> StepResultProtocol: ...


@dataclass(frozen=True)
class StateTransition:
    """Recorded state-changing transition observed by ``InvariantEngine``."""

    operation_name: str
    before_state: StateFingerprint
    after_state: StateFingerprint


class MilestoneExtractor(Protocol):
    """Domain extension point for extracting per-run lifecycle milestone counts.

    Implementations declare ``milestone_names`` (initialized to ``0`` even when
    unreached) and implement ``extract_milestones(history)`` for a single
    state-machine instance's history. Scoping extraction to one instance's
    history prevents per-run domain state from leaking across runs.
    """

    @property
    def milestone_names(self) -> tuple[str, ...]:
        """Canonical milestone keys to pre-initialize to ``0``."""
        ...

    def extract_milestones(
        self,
        history: Sequence[HistoryStep],
    ) -> Mapping[str, int]:
        """Extract domain milestone counts from a single run's recorded ``history``."""
        ...


@dataclass(frozen=True)
class ExplorationMetrics:
    """Passive operation, milestone, and state-transition metrics across a run.

    All activity, milestone, and state-transition counts aggregate across
    **every** state-machine instance whose ``teardown()`` was observed during
    the Hypothesis run, including exploration examples, shrinking attempts, and
    counterexample replay instances. ``runs`` counts observed state-machine
    instances and does **not** represent unique test cases or successful
    examples.
    """

    runs: int = 0
    total_steps: int = 0
    executed_steps: int = 0
    precondition_failed_steps: int = 0
    other_rejected_steps: int = 0
    operation_counts: dict[str, int] = field(default_factory=dict)
    outcome_counts: dict[str, int] = field(default_factory=dict)
    milestone_counts: dict[str, int] = field(default_factory=dict)
    unique_states: int = 0
    unique_transitions: int = 0
    state_changing_steps: int = 0
    unique_transitions_by_operation: dict[str, int] = field(default_factory=dict)

    @property
    def execution_rate(self) -> float:
        """Fraction of attempted steps that executed, or ``0.0`` if none ran."""
        if self.total_steps == 0:
            return 0.0
        return self.executed_steps / self.total_steps

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the metrics."""
        return {
            "runs": self.runs,
            "total_steps": self.total_steps,
            "executed_steps": self.executed_steps,
            "precondition_failed_steps": self.precondition_failed_steps,
            "other_rejected_steps": self.other_rejected_steps,
            "execution_rate": self.execution_rate,
            "unique_states": self.unique_states,
            "unique_transitions": self.unique_transitions,
            "state_changing_steps": self.state_changing_steps,
            "unique_transitions_by_operation": dict(
                sorted(self.unique_transitions_by_operation.items())
            ),
            "operation_counts": dict(sorted(self.operation_counts.items())),
            "outcome_counts": dict(sorted(self.outcome_counts.items())),
            "milestone_counts": dict(sorted(self.milestone_counts.items())),
        }

    def format_summary(self) -> str:
        """Return a concise, deterministic human-readable metrics summary."""
        lines = [
            "Exploration Metrics Summary",
            f"  Runs observed: {self.runs}",
            (
                f"  Steps: {self.total_steps} total "
                f"({self.executed_steps} executed, "
                f"{self.precondition_failed_steps} precondition failed, "
                f"{self.other_rejected_steps} other rejected)"
            ),
            f"  Execution rate: {self.execution_rate:.1%}",
            (
                f"  State coverage: {self.unique_states} unique states, "
                f"{self.unique_transitions} unique transitions, "
                f"{self.state_changing_steps} state-changing steps"
            ),
            "  Unique transitions by operation:",
        ]
        if self.unique_transitions_by_operation:
            for name, count in sorted(self.unique_transitions_by_operation.items()):
                lines.append(f"    {name}: {count}")
        else:
            lines.append("    (none)")

        lines.append("  Operations:")
        if self.operation_counts:
            for name, count in sorted(self.operation_counts.items()):
                lines.append(f"    {name}: {count}")
        else:
            lines.append("    (none)")

        lines.append("  Outcomes:")
        if self.outcome_counts:
            for name, count in sorted(self.outcome_counts.items()):
                lines.append(f"    {name}: {count}")
        else:
            lines.append("    (none)")

        lines.append("  Milestones:")
        if self.milestone_counts:
            for name, count in sorted(self.milestone_counts.items()):
                lines.append(f"    {name}: {count}")
        else:
            lines.append("    (none)")

        return "\n".join(lines)


class MetricsAccumulator:
    """Domain-agnostic passive accumulator for exploration and transition metrics."""

    def __init__(
        self,
        *,
        milestone_extractor: MilestoneExtractor | None = None,
    ) -> None:
        self._runs: int = 0
        self._total_steps: int = 0
        self._executed_steps: int = 0
        self._precondition_failed_steps: int = 0
        self._other_rejected_steps: int = 0
        self._operation_counts: Counter[str] = Counter()
        self._outcome_counts: Counter[str] = Counter()
        self._milestone_extractor: MilestoneExtractor | None = milestone_extractor
        self._milestone_counts: dict[str, int] = (
            {name: 0 for name in milestone_extractor.milestone_names}
            if milestone_extractor is not None
            else {}
        )
        self._unique_states: set[StateFingerprint] = set()
        self._unique_transitions: set[StateTransition] = set()
        self._state_changing_steps: int = 0

    def record_transitions(
        self,
        observed_states: Iterable[StateFingerprint],
        observed_transitions: Sequence[StateTransition],
    ) -> None:
        """Aggregate observed state fingerprints and transitions from one instance."""
        self._unique_states.update(observed_states)
        self._unique_transitions.update(observed_transitions)
        self._state_changing_steps += len(observed_transitions)

    def record_history(
        self,
        history: Sequence[HistoryStep],
        *,
        observed_states: Iterable[StateFingerprint] = (),
        observed_transitions: Sequence[StateTransition] = (),
    ) -> None:
        """Record all entries, domain milestones, and transition coverage from one run."""
        self._runs += 1

        for entry in history:
            self._total_steps += 1
            self._operation_counts[type(entry.operation).__name__] += 1
            self._outcome_counts[entry.result.outcome.value] += 1

            if entry.result.executed:
                self._executed_steps += 1
            if entry.result.outcome.value == PRECONDITION_FAILED_OUTCOME:
                self._precondition_failed_steps += 1
            elif not entry.result.executed:
                self._other_rejected_steps += 1

        if self._milestone_extractor is not None:
            for name, count in self._milestone_extractor.extract_milestones(
                history
            ).items():
                self._milestone_counts[name] = self._milestone_counts.get(name, 0) + count

        if observed_states or observed_transitions:
            self.record_transitions(observed_states, observed_transitions)

    def build(self) -> ExplorationMetrics:
        """Return an immutable ``ExplorationMetrics`` snapshot."""
        transitions_by_operation: Counter[str] = Counter(
            transition.operation_name for transition in self._unique_transitions
        )
        return ExplorationMetrics(
            runs=self._runs,
            total_steps=self._total_steps,
            executed_steps=self._executed_steps,
            precondition_failed_steps=self._precondition_failed_steps,
            other_rejected_steps=self._other_rejected_steps,
            operation_counts=dict(sorted(self._operation_counts.items())),
            outcome_counts=dict(sorted(self._outcome_counts.items())),
            milestone_counts=dict(sorted(self._milestone_counts.items())),
            unique_states=len(self._unique_states),
            unique_transitions=len(self._unique_transitions),
            state_changing_steps=self._state_changing_steps,
            unique_transitions_by_operation=dict(
                sorted(transitions_by_operation.items())
            ),
        )


__all__ = [
    "ExplorationMetrics",
    "HistoryStep",
    "MetricsAccumulator",
    "MilestoneExtractor",
    "PRECONDITION_FAILED_OUTCOME",
    "StateFingerprint",
    "StateTransition",
    "StepResultProtocol",
]
