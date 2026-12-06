"""Built-in e-commerce reference domain for InvariantForge.

Provides a cohesive entry point for the simulated order/inventory/payment
reference domain (adapter, lifecycle milestones, Hypothesis state machines,
models, operations, invariants, coverage guidance, negative probes, and
predefined scenarios).

Exports are resolved lazily via PEP 562 ``__getattr__`` so importing
submodules such as ``invariantforge.domains.ecommerce.adapter`` or
``invariantforge.domains.ecommerce.state_machine`` from ``guidance.py`` or
``scenarios.py`` never triggers circular imports regardless of import order.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # Adapter & milestones
    "ECOMMERCE_MILESTONES": (
        "invariantforge.domains.ecommerce.adapter",
        "ECOMMERCE_MILESTONES",
    ),
    "EcommerceAdapter": (
        "invariantforge.domains.ecommerce.adapter",
        "EcommerceAdapter",
    ),
    "EcommerceMilestoneExtractor": (
        "invariantforge.domains.ecommerce.adapter",
        "EcommerceMilestoneExtractor",
    ),
    "_state_fingerprint": (
        "invariantforge.domains.ecommerce.adapter",
        "_state_fingerprint",
    ),
    # State machines
    "CoverageGuidedStateMachine": (
        "invariantforge.domains.ecommerce.state_machine",
        "CoverageGuidedStateMachine",
    ),
    "EcommerceStateMachine": (
        "invariantforge.domains.ecommerce.state_machine",
        "EcommerceStateMachine",
    ),
    "ProbingCoverageGuidedStateMachine": (
        "invariantforge.domains.ecommerce.state_machine",
        "ProbingCoverageGuidedStateMachine",
    ),
    "ProbingEcommerceStateMachine": (
        "invariantforge.domains.ecommerce.state_machine",
        "ProbingEcommerceStateMachine",
    ),
    "_BaseEcommerceStateMachine": (
        "invariantforge.domains.ecommerce.state_machine",
        "_BaseEcommerceStateMachine",
    ),
    "_MetricsAccumulator": (
        "invariantforge.domains.ecommerce.state_machine",
        "_MetricsAccumulator",
    ),
    "create_state_machine": (
        "invariantforge.domains.ecommerce.state_machine",
        "create_state_machine",
    ),
    "resolve_ecommerce_state_machine": (
        "invariantforge.domains.ecommerce.state_machine",
        "resolve_ecommerce_state_machine",
    ),
    # Guidance
    "RunCoverageState": ("invariantforge.guidance", "RunCoverageState"),
    "prioritize_targets": ("invariantforge.guidance", "prioritize_targets"),
    "rank_eligible_operations": (
        "invariantforge.guidance",
        "rank_eligible_operations",
    ),
    "summarize_run_coverage": (
        "invariantforge.guidance",
        "summarize_run_coverage",
    ),
    # Invariants
    "DEFAULT_INVARIANTS": ("invariantforge.invariants", "DEFAULT_INVARIANTS"),
    "check_all_invariants": (
        "invariantforge.invariants",
        "check_all_invariants",
    ),
    "check_cancelled_orders_not_confirmed": (
        "invariantforge.invariants",
        "check_cancelled_orders_not_confirmed",
    ),
    "check_confirmed_orders_have_valid_reservation": (
        "invariantforge.invariants",
        "check_confirmed_orders_have_valid_reservation",
    ),
    "check_inventory_non_negative": (
        "invariantforge.invariants",
        "check_inventory_non_negative",
    ),
    "check_no_duplicate_order_charges": (
        "invariantforge.invariants",
        "check_no_duplicate_order_charges",
    ),
    "check_payment_and_order_state_consistency": (
        "invariantforge.invariants",
        "check_payment_and_order_state_consistency",
    ),
    # Models
    "Order": ("invariantforge.models", "Order"),
    "OrderPaymentState": ("invariantforge.models", "OrderPaymentState"),
    "OrderStatus": ("invariantforge.models", "OrderStatus"),
    "PaymentRecord": ("invariantforge.models", "PaymentRecord"),
    "PaymentStatus": ("invariantforge.models", "PaymentStatus"),
    "Reservation": ("invariantforge.models", "Reservation"),
    "ReservationStatus": ("invariantforge.models", "ReservationStatus"),
    "SystemState": ("invariantforge.models", "SystemState"),
    # Operations
    "BuggyPaymentProcessor": (
        "invariantforge.operations",
        "BuggyPaymentProcessor",
    ),
    "CancelOrder": ("invariantforge.operations", "CancelOrder"),
    "ChargePayment": ("invariantforge.operations", "ChargePayment"),
    "ConfirmOrder": ("invariantforge.operations", "ConfirmOrder"),
    "IdempotentPaymentProcessor": (
        "invariantforge.operations",
        "IdempotentPaymentProcessor",
    ),
    "Operation": ("invariantforge.operations", "Operation"),
    "OperationOutcome": ("invariantforge.operations", "OperationOutcome"),
    "PaymentProcessor": ("invariantforge.operations", "PaymentProcessor"),
    "ReleaseInventory": ("invariantforge.operations", "ReleaseInventory"),
    "ReserveInventory": ("invariantforge.operations", "ReserveInventory"),
    "RetryPayment": ("invariantforge.operations", "RetryPayment"),
    "check_preconditions": ("invariantforge.operations", "check_preconditions"),
    "execute_operation": ("invariantforge.operations", "execute_operation"),
    "operation_from_dict": ("invariantforge.operations", "operation_from_dict"),
    # Probes
    "ProbeGenerationError": ("invariantforge.probes", "ProbeGenerationError"),
    "build_negative_probe_candidates": (
        "invariantforge.probes",
        "build_negative_probe_candidates",
    ),
    "validate_negative_probe": (
        "invariantforge.probes",
        "validate_negative_probe",
    ),
    # Scenarios
    "ScenarioConfig": ("invariantforge.scenarios", "ScenarioConfig"),
    "buggy_timeout_payment_scenario": (
        "invariantforge.scenarios",
        "buggy_timeout_payment_scenario",
    ),
    "build_state_machine_for_scenario": (
        "invariantforge.scenarios",
        "build_state_machine_for_scenario",
    ),
    "constrained_inventory_scenario": (
        "invariantforge.scenarios",
        "constrained_inventory_scenario",
    ),
    "create_engine_for_scenario": (
        "invariantforge.scenarios",
        "create_engine_for_scenario",
    ),
    "idempotent_payment_scenario": (
        "invariantforge.scenarios",
        "idempotent_payment_scenario",
    ),
    "replay_sequence_for_scenario": (
        "invariantforge.scenarios",
        "replay_sequence_for_scenario",
    ),
    "run_scenario": ("invariantforge.scenarios", "run_scenario"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        return getattr(import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))


__all__ = sorted(_EXPORTS)
