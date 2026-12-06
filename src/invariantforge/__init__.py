"""InvariantForge: reusable stateful correctness testing engine.

Eagerly exports the domain-agnostic core (``adapter``, ``metrics``, ``runner``,
``engine``) without loading any domain-specific modules at import time.
Reference e-commerce domain symbols and failure-artifact helpers remain
available at top level via lazy compatibility exports (PEP 562).
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from invariantforge.adapter import (
    GenericOutcome,
    InvariantCheck,
    InvariantViolation,
    OperationResult,
    Serializable,
    StateFingerprint,
    SystemAdapter,
    evaluate_invariants,
)
from invariantforge.engine import (
    ExecutionReport,
    FailureReport,
    InvariantEngine,
    OperationHistoryEntry,
    run_stateful_test,
)
from invariantforge.metrics import (
    ExplorationMetrics,
    HistoryStep,
    MetricsAccumulator,
    MilestoneExtractor,
    PRECONDITION_FAILED_OUTCOME,
    StateTransition,
    StepResultProtocol,
)
from invariantforge.runner import (
    InvariantStateMachine,
    InvariantViolationError,
    StatefulEngineProtocol,
    StatefulTestResult,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Reference e-commerce adapter & milestones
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
    # Reference e-commerce state machines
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
    "create_state_machine": (
        "invariantforge.domains.ecommerce.state_machine",
        "create_state_machine",
    ),
    # Artifacts
    "FAILURE_ARTIFACT_SCHEMA_VERSION": (
        "invariantforge.artifacts",
        "FAILURE_ARTIFACT_SCHEMA_VERSION",
    ),
    "FailureArtifact": ("invariantforge.artifacts", "FailureArtifact"),
    "failure_artifact_from_dict": (
        "invariantforge.artifacts",
        "failure_artifact_from_dict",
    ),
    "failure_artifact_from_report": (
        "invariantforge.artifacts",
        "failure_artifact_from_report",
    ),
    "load_failure_artifact": (
        "invariantforge.artifacts",
        "load_failure_artifact",
    ),
    "replay_failure_artifact": (
        "invariantforge.artifacts",
        "replay_failure_artifact",
    ),
    "save_failure_artifact": (
        "invariantforge.artifacts",
        "save_failure_artifact",
    ),
    # Reference e-commerce guidance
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
    # Reference e-commerce invariants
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
    # Reference e-commerce models
    "Order": ("invariantforge.models", "Order"),
    "OrderPaymentState": ("invariantforge.models", "OrderPaymentState"),
    "OrderStatus": ("invariantforge.models", "OrderStatus"),
    "PaymentRecord": ("invariantforge.models", "PaymentRecord"),
    "PaymentStatus": ("invariantforge.models", "PaymentStatus"),
    "Reservation": ("invariantforge.models", "Reservation"),
    "ReservationStatus": ("invariantforge.models", "ReservationStatus"),
    "SystemState": ("invariantforge.models", "SystemState"),
    # Reference e-commerce operations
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
    # Reference e-commerce probes
    "ProbeGenerationError": ("invariantforge.probes", "ProbeGenerationError"),
    "build_negative_probe_candidates": (
        "invariantforge.probes",
        "build_negative_probe_candidates",
    ),
    "validate_negative_probe": (
        "invariantforge.probes",
        "validate_negative_probe",
    ),
    # Reference e-commerce scenarios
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
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        return getattr(import_module(module_name), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "BuggyPaymentProcessor",
    "CancelOrder",
    "ChargePayment",
    "ConfirmOrder",
    "CoverageGuidedStateMachine",
    "DEFAULT_INVARIANTS",
    "ECOMMERCE_MILESTONES",
    "EcommerceAdapter",
    "EcommerceMilestoneExtractor",
    "EcommerceStateMachine",
    "ExecutionReport",
    "ExplorationMetrics",
    "FAILURE_ARTIFACT_SCHEMA_VERSION",
    "FailureArtifact",
    "FailureReport",
    "GenericOutcome",
    "HistoryStep",
    "IdempotentPaymentProcessor",
    "InvariantCheck",
    "InvariantEngine",
    "InvariantStateMachine",
    "InvariantViolation",
    "InvariantViolationError",
    "MetricsAccumulator",
    "MilestoneExtractor",
    "Operation",
    "OperationHistoryEntry",
    "OperationOutcome",
    "OperationResult",
    "Order",
    "OrderPaymentState",
    "OrderStatus",
    "PRECONDITION_FAILED_OUTCOME",
    "PaymentProcessor",
    "PaymentRecord",
    "PaymentStatus",
    "ProbeGenerationError",
    "ProbingCoverageGuidedStateMachine",
    "ProbingEcommerceStateMachine",
    "ReleaseInventory",
    "Reservation",
    "ReservationStatus",
    "ReserveInventory",
    "RetryPayment",
    "RunCoverageState",
    "ScenarioConfig",
    "Serializable",
    "StateFingerprint",
    "StateTransition",
    "StatefulEngineProtocol",
    "StatefulTestResult",
    "StepResultProtocol",
    "SystemAdapter",
    "SystemState",
    "buggy_timeout_payment_scenario",
    "build_negative_probe_candidates",
    "build_state_machine_for_scenario",
    "check_all_invariants",
    "check_cancelled_orders_not_confirmed",
    "check_confirmed_orders_have_valid_reservation",
    "check_inventory_non_negative",
    "check_no_duplicate_order_charges",
    "check_payment_and_order_state_consistency",
    "check_preconditions",
    "constrained_inventory_scenario",
    "create_engine_for_scenario",
    "create_state_machine",
    "evaluate_invariants",
    "execute_operation",
    "failure_artifact_from_dict",
    "failure_artifact_from_report",
    "idempotent_payment_scenario",
    "load_failure_artifact",
    "operation_from_dict",
    "prioritize_targets",
    "rank_eligible_operations",
    "replay_failure_artifact",
    "replay_sequence_for_scenario",
    "run_scenario",
    "run_stateful_test",
    "save_failure_artifact",
    "summarize_run_coverage",
    "validate_negative_probe",
]
