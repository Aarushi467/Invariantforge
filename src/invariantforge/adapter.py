"""Generic system adapter and invariant contracts for InvariantForge.

Defines the domain-agnostic boundary consumed by ``InvariantEngine``:
- ``Serializable`` / ``StateT`` / ``OpT``
- ``GenericOutcome`` & ``OperationResult``
- ``InvariantViolation``, ``InvariantCheck``, & ``evaluate_invariants``
- ``SystemAdapter`` protocol

This module has zero top-level imports from any domain module. Legacy
e-commerce exports (``EcommerceAdapter``, ``EcommerceMilestoneExtractor``,
``ECOMMERCE_MILESTONES``, ``_state_fingerprint``) live in
``invariantforge.domains.ecommerce.adapter`` and remain lazily accessible
here for backward compatibility.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol, TypeVar

from invariantforge.metrics import StateFingerprint


class Serializable(Protocol):
    """Protocol for state and operation objects convertible to JSON-safe dicts."""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        ...


StateT = TypeVar("StateT", bound=Serializable)
OpT = TypeVar("OpT", bound=Serializable)
CheckStateT = TypeVar("CheckStateT")


class GenericOutcome(StrEnum):
    """Domain-independent operation outcomes for generic ``SystemAdapter`` implementations.

    Adapters may use these values directly or define their own domain-specific
    ``StrEnum`` outcomes (with ``"PRECONDITION_FAILED"`` recognized as a
    precondition rejection).
    """

    SUCCEEDED = "SUCCEEDED"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class OperationResult:
    """Result returned after attempting to execute an operation.

    ``outcome`` accepts any ``StrEnum`` (such as ``GenericOutcome`` for custom
    domain adapters or domain-specific outcome enums) so outcomes remain
    structured, typed, and JSON-serializable via ``.value``.
    """

    executed: bool
    outcome: StrEnum
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the result."""
        return {
            "executed": self.executed,
            "outcome": self.outcome.value,
            "message": self.message,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class InvariantViolation:
    """Structured description of a single invariant violation."""

    invariant_name: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of the violation."""
        return {
            "invariant_name": self.invariant_name,
            "message": self.message,
            "details": dict(self.details),
        }


InvariantCheck = Callable[[CheckStateT], InvariantViolation | None]


def evaluate_invariants(
    state: CheckStateT,
    invariants: Sequence[InvariantCheck[CheckStateT]],
) -> list[InvariantViolation]:
    """Run all configured invariant checks against ``state`` and return violations."""
    violations: list[InvariantViolation] = []
    for invariant_check in invariants:
        violation = invariant_check(state)
        if violation is not None:
            violations.append(violation)
    return violations


class SystemAdapter(Protocol[StateT, OpT]):
    """Minimal domain boundary consumed by ``InvariantEngine``."""

    def snapshot(self, state: StateT) -> StateT:
        """Return an isolated copy of ``state`` safe from subsequent mutations."""
        ...

    def execute(self, state: StateT, operation: OpT) -> OperationResult:
        """Attempt to apply ``operation`` to ``state`` and return its result."""
        ...

    def fingerprint(self, state: StateT) -> StateFingerprint:
        """Return a deterministic, hashable value fingerprint of ``state``."""
        ...

    def may_reject(self, state: StateT, operation: OpT) -> bool:
        """Return True if ``operation`` could return ``executed=False`` for ``state``.

        When ``InvariantEngine`` has transition tracking disabled, returning
        ``False`` allows skipping pre-execution fingerprinting on operations
        guaranteed not to reject. Returning ``True`` is always safe.
        """
        ...


_LEGACY_ECOMMERCE_EXPORTS: frozenset[str] = frozenset(
    {
        "ECOMMERCE_MILESTONES",
        "EcommerceAdapter",
        "EcommerceMilestoneExtractor",
        "_state_fingerprint",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LEGACY_ECOMMERCE_EXPORTS:
        from invariantforge.domains.ecommerce import adapter as ecommerce_adapter

        return getattr(ecommerce_adapter, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _LEGACY_ECOMMERCE_EXPORTS)


__all__ = [
    "GenericOutcome",
    "InvariantCheck",
    "InvariantViolation",
    "OperationResult",
    "Serializable",
    "StateFingerprint",
    "SystemAdapter",
    "evaluate_invariants",
]
