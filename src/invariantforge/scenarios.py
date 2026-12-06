"""Predefined test scenarios for InvariantForge.

Scenarios package an initial inventory layout, a payment processor strategy,
fault-injection settings, and invariant checks so both unit tests and stateful
Hypothesis runs can execute them consistently.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from invariantforge.domains.ecommerce.state_machine import (
    CoverageGuidedStateMachine,
    EcommerceStateMachine,
    ProbingCoverageGuidedStateMachine,
    ProbingEcommerceStateMachine,
    create_state_machine,
)
from invariantforge.engine import (
    ExecutionReport,
    InvariantEngine,
    StatefulTestResult,
    run_stateful_test,
)
from invariantforge.invariants import DEFAULT_INVARIANTS, InvariantCheck
from invariantforge.models import SystemState
from invariantforge.operations import (
    BuggyPaymentProcessor,
    IdempotentPaymentProcessor,
    Operation,
    PaymentProcessor,
)


@dataclass(frozen=True)
class ScenarioConfig:
    """Configuration defining a runnable InvariantForge test scenario."""

    name: str
    description: str
    initial_inventory: dict[str, int]
    payment_processor_factory: Callable[[], PaymentProcessor]
    invariants: tuple[InvariantCheck, ...] = DEFAULT_INVARIANTS
    allow_timeouts: bool = True
    allow_failures: bool = True
    max_orders: int = 8


def buggy_timeout_payment_scenario() -> ScenarioConfig:
    """Scenario using ``BuggyPaymentProcessor`` with ambiguous timeouts enabled.

    Designed to demonstrate InvariantForge automatically discovering the
    ambiguous-timeout retry double-charge bug.
    """
    return ScenarioConfig(
        name="buggy_timeout_payment",
        description=(
            "Simulates an ambiguous payment timeout where a charge commits "
            "internally, the response is lost, and a client retry triggers a "
            "duplicate charge because idempotency keys are ignored."
        ),
        initial_inventory={"SKU-WIDGET": 5, "SKU-GADGET": 5},
        payment_processor_factory=BuggyPaymentProcessor,
        allow_timeouts=True,
        allow_failures=False,
        max_orders=6,
    )


def idempotent_payment_scenario() -> ScenarioConfig:
    """Scenario using ``IdempotentPaymentProcessor`` under timeouts and failures.

    Demonstrates that deduplicating retries via idempotency keys preserves all
    business invariants even when payment responses time out repeatedly.
    """
    return ScenarioConfig(
        name="idempotent_payment",
        description=(
            "Uses idempotency keys to deduplicate payment retries after "
            "ambiguous timeouts while also exploring payment failures, "
            "order confirmations, inventory releases, and cancellations."
        ),
        initial_inventory={"SKU-WIDGET": 5, "SKU-GADGET": 5},
        payment_processor_factory=IdempotentPaymentProcessor,
        allow_timeouts=True,
        allow_failures=True,
        max_orders=8,
    )


def constrained_inventory_scenario() -> ScenarioConfig:
    """Scenario with scarce inventory to stress reservation/release invariants."""
    return ScenarioConfig(
        name="constrained_inventory",
        description=(
            "Tests scarce inventory (1-2 units per SKU) across reservations, "
            "releases, confirmations, and cancellations."
        ),
        initial_inventory={"SKU-LIMITED": 2, "SKU-RARE": 1},
        payment_processor_factory=IdempotentPaymentProcessor,
        allow_timeouts=True,
        allow_failures=True,
        max_orders=8,
    )


def create_engine_for_scenario(scenario: ScenarioConfig) -> InvariantEngine:
    """Instantiate a fresh ``InvariantEngine`` configured for ``scenario``."""
    return InvariantEngine(
        initial_state=SystemState(inventory=dict(scenario.initial_inventory)),
        payment_processor=scenario.payment_processor_factory(),
        invariants=scenario.invariants,
        scenario_name=scenario.name,
    )


def build_state_machine_for_scenario(
    scenario: ScenarioConfig,
    *,
    coverage_guided: bool = False,
    enable_negative_probes: bool = False,
) -> type[
    EcommerceStateMachine
    | CoverageGuidedStateMachine
    | ProbingEcommerceStateMachine
    | ProbingCoverageGuidedStateMachine
]:
    """Create a Hypothesis ``RuleBasedStateMachine`` subclass for ``scenario``."""
    return create_state_machine(  # type: ignore[return-value]
        scenario_name=scenario.name,
        initial_inventory=scenario.initial_inventory,
        payment_processor_factory=scenario.payment_processor_factory,
        invariants=scenario.invariants,
        allow_timeouts=scenario.allow_timeouts,
        allow_failures=scenario.allow_failures,
        max_orders=scenario.max_orders,
        coverage_guided=coverage_guided,
        enable_negative_probes=enable_negative_probes,
    )


def run_scenario(
    scenario: ScenarioConfig,
    *,
    max_examples: int = 60,
    stateful_step_count: int = 25,
    derandomize: bool = False,
    seed: int | None = None,
    raise_on_violation: bool = False,
    coverage_guided: bool = False,
    enable_negative_probes: bool = False,
) -> StatefulTestResult:
    """Run Hypothesis stateful exploration for ``scenario``."""
    state_machine_cls = build_state_machine_for_scenario(
        scenario,
        coverage_guided=coverage_guided,
        enable_negative_probes=enable_negative_probes,
    )
    return run_stateful_test(
        state_machine_cls,
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
        derandomize=derandomize,
        seed=seed,
        raise_on_violation=raise_on_violation,
        coverage_guided=coverage_guided,
        enable_negative_probes=enable_negative_probes,
    )


def replay_sequence_for_scenario(
    scenario: ScenarioConfig,
    operations: tuple[Operation, ...] | list[Operation],
    *,
    raise_on_violation: bool = False,
) -> ExecutionReport:
    """Deterministically replay a captured operation sequence against ``scenario``."""
    engine = create_engine_for_scenario(scenario)
    return engine.run_sequence(operations, raise_on_violation=raise_on_violation)
