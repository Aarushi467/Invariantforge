"""Tests verifying generic-core isolation and e-commerce compatibility shims."""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys

import pytest

import invariantforge
import invariantforge.adapter as adapter_module
import invariantforge.domains.ecommerce as ecommerce_domain
import invariantforge.domains.ecommerce.adapter as ecommerce_adapter_module
import invariantforge.domains.ecommerce.state_machine as ecommerce_sm_module
import invariantforge.engine as engine_module
import invariantforge.invariants as invariants_module
import invariantforge.metrics as metrics_module
import invariantforge.operations as operations_module
import invariantforge.runner as runner_module

_FORBIDDEN_CORE_IMPORTS: frozenset[str] = frozenset(
    {
        "invariantforge.artifacts",
        "invariantforge.cli",
        "invariantforge.domains",
        "invariantforge.domains.ecommerce",
        "invariantforge.domains.ecommerce.adapter",
        "invariantforge.domains.ecommerce.state_machine",
        "invariantforge.guidance",
        "invariantforge.invariants",
        "invariantforge.models",
        "invariantforge.operations",
        "invariantforge.probes",
        "invariantforge.scenarios",
    }
)


def _top_level_internal_imports(module: object) -> set[str]:
    source = inspect.getsource(module)  # type: ignore[arg-type]
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("invariantforge"):
                    imported.add(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.startswith("invariantforge")
        ):
            imported.add(node.module)
    return imported


def test_generic_core_modules_have_no_top_level_ecommerce_imports() -> None:
    expected_allowed = {
        "metrics": set(),
        "adapter": {"invariantforge.metrics"},
        "runner": {"invariantforge.metrics"},
        "engine": {
            "invariantforge.adapter",
            "invariantforge.metrics",
            "invariantforge.runner",
        },
        "__init__": {
            "invariantforge.adapter",
            "invariantforge.engine",
            "invariantforge.metrics",
            "invariantforge.runner",
        },
    }
    modules = {
        "metrics": metrics_module,
        "adapter": adapter_module,
        "runner": runner_module,
        "engine": engine_module,
        "__init__": invariantforge,
    }

    for label, mod in modules.items():
        actual = _top_level_internal_imports(mod)
        assert actual <= expected_allowed[label], (
            f"{label} imported unexpected internal modules: {sorted(actual)}"
        )
        assert actual.isdisjoint(_FORBIDDEN_CORE_IMPORTS), (
            f"{label} imported forbidden domain modules: "
            f"{sorted(actual & _FORBIDDEN_CORE_IMPORTS)}"
        )


def test_runtime_generic_core_execution_loads_zero_ecommerce_modules() -> None:
    script = """
import json
import sys
from dataclasses import dataclass
from typing import Any

from hypothesis import strategies as st
from hypothesis.stateful import rule

import invariantforge
from invariantforge.adapter import (
    GenericOutcome,
    InvariantViolation,
    OperationResult,
    StateFingerprint,
)
from invariantforge.engine import InvariantEngine, run_stateful_test as engine_run
from invariantforge.metrics import MetricsAccumulator
from invariantforge.runner import InvariantStateMachine, run_stateful_test as runner_run

@dataclass
class CounterState:
    value: int = 0
    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value}

@dataclass(frozen=True)
class Increment:
    delta: int
    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Increment", "delta": self.delta}

class CounterAdapter:
    def snapshot(self, state: CounterState) -> CounterState:
        return CounterState(value=state.value)
    def fingerprint(self, state: CounterState) -> StateFingerprint:
        return (state.value,)
    def may_reject(self, state: CounterState, operation: Increment) -> bool:
        return True
    def execute(self, state: CounterState, operation: Increment) -> OperationResult:
        if operation.delta <= 0:
            return OperationResult(
                executed=False,
                outcome=GenericOutcome.PRECONDITION_FAILED,
                message="Delta must be positive.",
            )
        state.value += operation.delta
        return OperationResult(
            executed=True,
            outcome=GenericOutcome.SUCCEEDED,
            message="Incremented.",
        )

def check_non_negative(state: CounterState) -> InvariantViolation | None:
    if state.value < 0:
        return InvariantViolation("non_negative", "Counter dropped below zero.")
    return None

class CounterMachine(InvariantStateMachine):
    scenario_name = "counter_isolation_check"
    def create_engine(self) -> InvariantEngine[CounterState, Increment]:
        return InvariantEngine(
            initial_state=CounterState(),
            adapter=CounterAdapter(),
            invariants=(check_non_negative,),
            scenario_name=self.scenario_name,
            track_transitions=True,
        )
    @rule(delta=st.integers(min_value=1, max_value=5))
    def inc(self, delta: int) -> None:
        self.execute(Increment(delta))

r1 = runner_run(CounterMachine, max_examples=10, stateful_step_count=8, seed=11)
r2 = engine_run(CounterMachine, max_examples=10, stateful_step_count=8, seed=11)
acc = MetricsAccumulator()
acc.record_history([])

loaded = sorted(m for m in sys.modules if m.startswith("invariantforge"))
print(json.dumps({
    "r1_passed": r1.passed,
    "r2_passed": r2.passed,
    "r1_milestones": r1.metrics.milestone_counts if r1.metrics else None,
    "r2_unique_transitions": r2.metrics.unique_transitions if r2.metrics else 0,
    "loaded": loaded,
}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["r1_passed"] is True
    assert payload["r2_passed"] is True
    assert payload["r1_milestones"] == {}
    assert payload["r2_unique_transitions"] >= 1
    assert set(payload["loaded"]) == {
        "invariantforge",
        "invariantforge.adapter",
        "invariantforge.engine",
        "invariantforge.metrics",
        "invariantforge.runner",
    }


def test_ecommerce_reference_domain_package_exports_and_runs_end_to_end() -> None:
    assert ecommerce_domain.EcommerceAdapter is ecommerce_adapter_module.EcommerceAdapter
    assert (
        ecommerce_domain.EcommerceMilestoneExtractor
        is ecommerce_adapter_module.EcommerceMilestoneExtractor
    )
    assert (
        ecommerce_domain.ECOMMERCE_MILESTONES
        is ecommerce_adapter_module.ECOMMERCE_MILESTONES
    )
    assert (
        ecommerce_domain.EcommerceStateMachine
        is ecommerce_sm_module.EcommerceStateMachine
    )
    assert (
        ecommerce_domain.CoverageGuidedStateMachine
        is ecommerce_sm_module.CoverageGuidedStateMachine
    )
    assert (
        ecommerce_domain.ProbingEcommerceStateMachine
        is ecommerce_sm_module.ProbingEcommerceStateMachine
    )
    assert (
        ecommerce_domain.ProbingCoverageGuidedStateMachine
        is ecommerce_sm_module.ProbingCoverageGuidedStateMachine
    )
    assert (
        ecommerce_domain.create_state_machine
        is ecommerce_sm_module.create_state_machine
    )

    result = ecommerce_domain.run_scenario(
        ecommerce_domain.idempotent_payment_scenario(),
        max_examples=10,
        stateful_step_count=10,
        seed=42,
    )
    assert result.passed is True
    assert result.metrics is not None
    assert set(result.metrics.milestone_counts.keys()) == set(
        ecommerce_domain.ECOMMERCE_MILESTONES
    )


def test_legacy_compatibility_imports_preserve_exact_symbol_identity() -> None:
    # Generic core primitives re-exported by domain modules keep exact identity.
    assert operations_module.OperationResult is adapter_module.OperationResult
    assert invariants_module.InvariantViolation is adapter_module.InvariantViolation
    assert invariants_module.InvariantCheck is adapter_module.InvariantCheck

    # Legacy adapter.py e-commerce exports resolve lazily to domains.ecommerce.adapter.
    for name in (
        "ECOMMERCE_MILESTONES",
        "EcommerceAdapter",
        "EcommerceMilestoneExtractor",
        "_state_fingerprint",
    ):
        assert getattr(adapter_module, name) is getattr(ecommerce_adapter_module, name)
        assert name in dir(adapter_module)

    # Legacy engine.py e-commerce exports resolve lazily to domains.ecommerce.
    for name in (
        "ECOMMERCE_MILESTONES",
        "EcommerceAdapter",
        "EcommerceMilestoneExtractor",
        "_state_fingerprint",
    ):
        assert getattr(engine_module, name) is getattr(ecommerce_adapter_module, name)
        assert name in dir(engine_module)

    for name in (
        "CoverageGuidedStateMachine",
        "EcommerceStateMachine",
        "ProbingCoverageGuidedStateMachine",
        "ProbingEcommerceStateMachine",
        "_BaseEcommerceStateMachine",
        "_MetricsAccumulator",
        "_TRACKED_MILESTONES",
        "create_state_machine",
    ):
        assert getattr(engine_module, name) is getattr(ecommerce_sm_module, name)
        assert name in dir(engine_module)

    # Every symbol in top-level invariantforge.__all__ resolves cleanly and appears in dir().
    top_dir = set(dir(invariantforge))
    for name in invariantforge.__all__:
        assert name in top_dir
        assert getattr(invariantforge, name) is not None

    # Unknown attributes raise standard AttributeError across all shimmed modules.
    for mod in (invariantforge, adapter_module, engine_module, ecommerce_domain):
        with pytest.raises(AttributeError):
            getattr(mod, "NonExistentSymbolXYZ")


@pytest.mark.parametrize(
    "module_name",
    [
        "invariantforge.guidance",
        "invariantforge.scenarios",
        "invariantforge.artifacts",
        "invariantforge.cli",
        "invariantforge.domains.ecommerce",
        "invariantforge.domains.ecommerce.adapter",
        "invariantforge.domains.ecommerce.state_machine",
    ],
)
def test_domain_and_cli_modules_import_cleanly_in_isolation(
    module_name: str,
) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", f"import {module_name}"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        f"Importing {module_name} failed:\n{proc.stderr}"
    )
