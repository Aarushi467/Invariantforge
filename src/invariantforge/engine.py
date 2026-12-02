"""Core stateful testing engine for InvariantForge.

Provides:
- ``InvariantEngine``: executes operations sequentially, records full history,
  checks all configured invariants after every step, halts immediately on the
  first violation, and builds a structured ``FailureReport``.
- ``EcommerceStateMachine`` & ``create_state_machine``: Hypothesis
  ``RuleBasedStateMachine`` integration that automatically generates and shrinks
  operation sequences against ``InvariantEngine``.
- ``run_stateful_test``: programmatic entry point for executing a Hypothesis
  stateful test run and capturing the minimal reproducible ``FailureReport``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from hypothesis import HealthCheck, settings as hypothesis_settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    Bundle,
    RuleBasedStateMachine,
    invariant,
    multiple,
    precondition,
    rule,
    run_state_machine_as_test,
)

from invariantforge.invariants import (
    DEFAULT_INVARIANTS,
    InvariantCheck,
    InvariantViolation,
    check_all_invariants,
)
from invariantforge.models import OrderPaymentState, OrderStatus, SystemState
from invariantforge.operations import (
    CancelOrder,
    ChargePayment,
    ConfirmOrder,
    IdempotentPaymentProcessor,
    Operation,
    OperationResult,
    PaymentProcessor,
    ReleaseInventory,
    ReserveInventory,
    RetryPayment,
    execute_operation,
)


@dataclass(frozen=True)
class OperationHistoryEntry:
    """Single recorded step in an engine execution trace."""

    step: int
    operation: Operation
    result: OperationResult

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this history step."""
        return {
            "step": self.step,
            "operation": self.operation.to_dict(),
            "result": self.result.to_dict(),
        }


@dataclass(frozen=True)
class FailureReport:
    """Structured failure report produced when an invariant is violated."""

    scenario_name: str
    violated_invariant: InvariantViolation
    all_violations: tuple[InvariantViolation, ...]
    operation_history: tuple[OperationHistoryEntry, ...]
    final_state: SystemState

    @property
    def operation_sequence(self) -> tuple[Operation, ...]:
        """Return the exact sequence of operations leading to the violation."""
        return tuple(entry.operation for entry in self.operation_history)

    def to_dict(self) -> dict[str, Any]:
        """Return a structured, JSON-serializable failure report."""
        return {
            "scenario_name": self.scenario_name,
            "violated_invariant": self.violated_invariant.to_dict(),
            "all_violations": [v.to_dict() for v in self.all_violations],
            "operation_sequence": [
                entry.to_dict() for entry in self.operation_history
            ],
            "final_state": self.final_state.to_dict(),
        }

    def format_report(self) -> str:
        """Format the failure report as a readable diagnostic trace."""
        lines = [
            f"=== InvariantForge Failure Report ({self.scenario_name}) ===",
            f"Violated Invariant: {self.violated_invariant.invariant_name}",
            f"Message: {self.violated_invariant.message}",
        ]
        if self.violated_invariant.details:
            lines.append(
                f"Details: {json.dumps(self.violated_invariant.details, sort_keys=True)}"
            )
        lines.append("")
        lines.append(f"Operation Sequence ({len(self.operation_history)} step(s)):")
        for entry in self.operation_history:
            lines.append(
                f"  {entry.step}. {entry.operation} -> "
                f"{entry.result.outcome.value} (executed={entry.result.executed}): "
                f"{entry.result.message}"
            )
        lines.append("")
        lines.append("Final State:")
        lines.append(json.dumps(self.final_state.to_dict(), indent=2, sort_keys=True))
        return "\n".join(lines)


@dataclass(frozen=True)
class ExecutionReport:
    """Outcome of running a fixed sequence of operations through ``InvariantEngine``."""

    passed: bool
    steps_executed: int
    operation_history: tuple[OperationHistoryEntry, ...]
    final_state: SystemState
    failure: FailureReport | None = None


@dataclass(frozen=True)
class StatefulTestResult:
    """Outcome of a Hypothesis stateful exploration run."""

    scenario_name: str
    passed: bool
    failure_report: FailureReport | None = None


class InvariantViolationError(AssertionError):
    """Exception raised when an invariant check fails during execution."""

    def __init__(self, report: FailureReport) -> None:
        self.report = report
        super().__init__(report.format_report())


class InvariantEngine:
    """Executes operations, records history, and checks invariants after every step."""

    def __init__(
        self,
        initial_state: SystemState,
        payment_processor: PaymentProcessor | None = None,
        *,
        invariants: Sequence[InvariantCheck] = DEFAULT_INVARIANTS,
        scenario_name: str = "default",
    ) -> None:
        self.state: SystemState = initial_state.snapshot()
        self.payment_processor: PaymentProcessor = (
            payment_processor
            if payment_processor is not None
            else IdempotentPaymentProcessor()
        )
        self.invariants: tuple[InvariantCheck, ...] = tuple(invariants)
        self.scenario_name: str = scenario_name
        self.history: list[OperationHistoryEntry] = []
        self.failure_report: FailureReport | None = None

    @property
    def has_failed(self) -> bool:
        """Return True if an invariant violation has stopped this engine."""
        return self.failure_report is not None

    def check_invariants(self) -> list[InvariantViolation]:
        """Run all configured invariant checks against the current state."""
        return check_all_invariants(self.state, self.invariants)

    def execute(
        self,
        operation: Operation,
        *,
        raise_on_violation: bool = False,
    ) -> OperationHistoryEntry:
        """Execute a single operation, record history, and validate invariants.

        Raises ``RuntimeError`` if called after the engine has already stopped
        due to an earlier invariant violation.
        """
        if self.failure_report is not None:
            raise RuntimeError(
                "Engine already halted after invariant violation "
                f"{self.failure_report.violated_invariant.invariant_name!r}."
            )

        result = execute_operation(self.state, operation, self.payment_processor)
        entry = OperationHistoryEntry(
            step=len(self.history) + 1,
            operation=operation,
            result=result,
        )
        self.history.append(entry)

        violations = self.check_invariants()
        if violations:
            report = FailureReport(
                scenario_name=self.scenario_name,
                violated_invariant=violations[0],
                all_violations=tuple(violations),
                operation_history=tuple(self.history),
                final_state=self.state.snapshot(),
            )
            self.failure_report = report
            if raise_on_violation:
                raise InvariantViolationError(report)

        return entry

    def run_sequence(
        self,
        operations: Iterable[Operation],
        *,
        raise_on_violation: bool = False,
    ) -> ExecutionReport:
        """Execute operations sequentially, stopping immediately on first violation."""
        for operation in operations:
            self.execute(operation, raise_on_violation=raise_on_violation)
            if self.failure_report is not None:
                break

        return ExecutionReport(
            passed=self.failure_report is None,
            steps_executed=len(self.history),
            operation_history=tuple(self.history),
            final_state=self.state.snapshot(),
            failure=self.failure_report,
        )


class EcommerceStateMachine(RuleBasedStateMachine):
    """Hypothesis stateful test machine driving ``InvariantEngine``.

    Subclasses (or ``create_state_machine``) configure the initial inventory,
    payment processor factory, invariant suite, and fault-injection toggles.
    """

    initial_inventory: dict[str, int] = {"SKU-WIDGET": 5, "SKU-GADGET": 5}
    payment_processor_factory: Callable[[], PaymentProcessor] = (
        IdempotentPaymentProcessor
    )
    invariant_checks: tuple[InvariantCheck, ...] = DEFAULT_INVARIANTS
    scenario_name: str = "ecommerce_state_machine"
    allow_timeouts: bool = True
    allow_failures: bool = True
    max_orders: int = 8

    orders = Bundle("orders")

    def __init__(self) -> None:
        super().__init__()
        self._order_counter = 0
        self._key_counter = 0
        self._skus = tuple(sorted(self.initial_inventory.keys()))
        if not self._skus:
            raise ValueError("initial_inventory must contain at least one SKU.")
        self.engine = InvariantEngine(
            initial_state=SystemState(inventory=dict(self.initial_inventory)),
            payment_processor=self.payment_processor_factory(),
            invariants=self.invariant_checks,
            scenario_name=self.scenario_name,
        )

    @precondition(lambda self: self._order_counter < self.max_orders)
    @rule(
        target=orders,
        sku_idx=st.integers(min_value=0, max_value=15),
        quantity=st.integers(min_value=1, max_value=3),
        unit_price_cents=st.sampled_from([500, 1000, 2500]),
    )
    def reserve_inventory(
        self,
        sku_idx: int,
        quantity: int,
        unit_price_cents: int,
    ) -> Any:
        sku = self._skus[sku_idx % len(self._skus)]
        self._order_counter += 1
        order_id = f"ORD-{self._order_counter}"
        entry = self.engine.execute(
            ReserveInventory(
                order_id=order_id,
                sku=sku,
                quantity=quantity,
                unit_price_cents=unit_price_cents,
            ),
            raise_on_violation=True,
        )
        if entry.result.executed:
            return multiple(order_id)
        return multiple()

    @rule(order_id=orders)
    def release_inventory(self, order_id: str) -> None:
        self.engine.execute(
            ReleaseInventory(order_id=order_id),
            raise_on_violation=True,
        )

    @rule(
        order_id=orders,
        simulate_timeout=st.booleans(),
        simulate_failure=st.booleans(),
    )
    def charge_payment(
        self,
        order_id: str,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        effective_timeout = simulate_timeout and self.allow_timeouts
        effective_failure = (
            simulate_failure and self.allow_failures and not effective_timeout
        )
        self._key_counter += 1
        idempotency_key = f"key-{order_id}-{self._key_counter}"
        self.engine.execute(
            ChargePayment(
                order_id=order_id,
                idempotency_key=idempotency_key,
                simulate_timeout=effective_timeout,
                simulate_failure=effective_failure,
            ),
            raise_on_violation=True,
        )

    @precondition(
        lambda self: any(
            order.status == OrderStatus.PENDING
            and order.payment_state
            in {OrderPaymentState.TIMEOUT_AMBIGUOUS, OrderPaymentState.FAILED}
            for order in self.engine.state.orders.values()
        )
    )
    @rule(
        order_id=orders,
        simulate_timeout=st.booleans(),
        simulate_failure=st.booleans(),
    )
    def retry_payment(
        self,
        order_id: str,
        simulate_timeout: bool,
        simulate_failure: bool,
    ) -> None:
        effective_timeout = simulate_timeout and self.allow_timeouts
        effective_failure = (
            simulate_failure and self.allow_failures and not effective_timeout
        )
        self.engine.execute(
            RetryPayment(
                order_id=order_id,
                simulate_timeout=effective_timeout,
                simulate_failure=effective_failure,
            ),
            raise_on_violation=True,
        )

    @precondition(
        lambda self: any(
            order.status == OrderStatus.PENDING
            and order.payment_state == OrderPaymentState.PAID
            for order in self.engine.state.orders.values()
        )
    )
    @rule(order_id=orders)
    def confirm_order(self, order_id: str) -> None:
        self.engine.execute(
            ConfirmOrder(order_id=order_id),
            raise_on_violation=True,
        )

    @rule(order_id=orders)
    def cancel_order(self, order_id: str) -> None:
        self.engine.execute(
            CancelOrder(order_id=order_id),
            raise_on_violation=True,
        )

    @invariant()
    def check_all_invariants_hold(self) -> None:
        """Verify invariants remain valid across every state-machine transition."""
        if self.engine.failure_report is not None:
            raise InvariantViolationError(self.engine.failure_report)
        violations = self.engine.check_invariants()
        if violations:
            report = FailureReport(
                scenario_name=self.scenario_name,
                violated_invariant=violations[0],
                all_violations=tuple(violations),
                operation_history=tuple(self.engine.history),
                final_state=self.engine.state.snapshot(),
            )
            self.engine.failure_report = report
            raise InvariantViolationError(report)


def create_state_machine(
    *,
    scenario_name: str,
    initial_inventory: dict[str, int],
    payment_processor_factory: Callable[[], PaymentProcessor],
    invariants: Sequence[InvariantCheck] = DEFAULT_INVARIANTS,
    allow_timeouts: bool = True,
    allow_failures: bool = True,
    max_orders: int = 8,
) -> type[EcommerceStateMachine]:
    """Create a configured ``EcommerceStateMachine`` subclass for a scenario."""
    inventory_copy = dict(initial_inventory)
    invariants_tuple = tuple(invariants)

    class ConfiguredEcommerceStateMachine(EcommerceStateMachine):
        pass

    ConfiguredEcommerceStateMachine.__name__ = f"StateMachine_{scenario_name}"
    ConfiguredEcommerceStateMachine.scenario_name = scenario_name
    ConfiguredEcommerceStateMachine.initial_inventory = inventory_copy
    ConfiguredEcommerceStateMachine.payment_processor_factory = staticmethod(
        payment_processor_factory
    )
    ConfiguredEcommerceStateMachine.invariant_checks = invariants_tuple
    ConfiguredEcommerceStateMachine.allow_timeouts = allow_timeouts
    ConfiguredEcommerceStateMachine.allow_failures = allow_failures
    ConfiguredEcommerceStateMachine.max_orders = max_orders
    return ConfiguredEcommerceStateMachine


def _extract_invariant_error(exc: BaseException) -> InvariantViolationError | None:
    """Recursively locate an ``InvariantViolationError`` (including in ExceptionGroups)."""
    if isinstance(exc, InvariantViolationError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        for sub_exc in exc.exceptions:
            found = _extract_invariant_error(sub_exc)
            if found is not None:
                return found
    return None


def run_stateful_test(
    state_machine_cls: type[EcommerceStateMachine],
    *,
    max_examples: int = 60,
    stateful_step_count: int = 25,
    derandomize: bool = False,
    raise_on_violation: bool = False,
) -> StatefulTestResult:
    """Execute a Hypothesis stateful test run and return a structured result.

    When Hypothesis detects an ``InvariantViolationError``, it shrinks the
    failing sequence to a minimal counterexample before re-raising. This helper
    captures that shrunk ``FailureReport`` unless ``raise_on_violation=True``.
    """
    test_settings = hypothesis_settings(
        max_examples=max_examples,
        stateful_step_count=stateful_step_count,
        derandomize=derandomize,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    try:
        run_state_machine_as_test(state_machine_cls, settings=test_settings)
    except BaseException as exc:
        violation_error = _extract_invariant_error(exc)
        if violation_error is None:
            raise
        if raise_on_violation:
            raise violation_error from exc
        return StatefulTestResult(
            scenario_name=state_machine_cls.scenario_name,
            passed=False,
            failure_report=violation_error.report,
        )

    return StatefulTestResult(
        scenario_name=state_machine_cls.scenario_name,
        passed=True,
        failure_report=None,
    )
