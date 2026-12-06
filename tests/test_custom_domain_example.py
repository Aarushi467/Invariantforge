"""Tests validating the custom-domain developer experience and Wallet example."""

from __future__ import annotations

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from invariantforge.runner import run_stateful_test
from invariantforge.scenarios import (
    buggy_timeout_payment_scenario,
    idempotent_payment_scenario,
    run_scenario,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WALLET_EXAMPLE_PATH = REPO_ROOT / "examples" / "wallet_domain.py"

_FORBIDDEN_ECOMMERCE_MODULES: frozenset[str] = frozenset(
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


def _load_wallet_example_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "wallet_domain_example",
        WALLET_EXAMPLE_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_wallet_example_script_runs_via_documented_command() -> None:
    proc = subprocess.run(
        [sys.executable, str(WALLET_EXAMPLE_PATH), "--seed", "42"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, f"Example script failed:\n{proc.stderr}"
    assert "1. Passing Exploration (Generic Metrics Only)" in proc.stdout
    assert "2. Passing Exploration (With Custom WalletMilestoneExtractor)" in proc.stdout
    assert "3. Bug Discovery & Shrinking (BuggyWalletStateMachine)" in proc.stdout
    assert "4. Deterministic Replay Verification" in proc.stdout
    assert "Violated Invariant: daily_spend_within_limit" in proc.stdout
    assert "Replay on buggy adapter -> passed=False" in proc.stdout
    assert "Replay on fixed adapter -> passed=True" in proc.stdout


def test_wallet_example_imports_zero_ecommerce_modules_statically_and_at_runtime() -> None:
    source = WALLET_EXAMPLE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("invariantforge"):
                    imported_modules.add(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.startswith("invariantforge")
        ):
            imported_modules.add(node.module)

    assert imported_modules == {
        "invariantforge.adapter",
        "invariantforge.engine",
        "invariantforge.metrics",
        "invariantforge.runner",
    }
    assert imported_modules.isdisjoint(_FORBIDDEN_ECOMMERCE_MODULES)

    # Execute the example in a fresh Python process and verify zero e-commerce
    # modules are loaded into sys.modules at runtime.
    probe_script = f"""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("wallet_example_runtime", {str(WALLET_EXAMPLE_PATH)!r})
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

demo = mod.run_demo(seed=42, max_examples=20, stateful_step_count=12)
loaded = sorted(m for m in sys.modules if m.startswith("invariantforge"))
print(json.dumps({{
    "passing_generic": demo.passing_generic.passed,
    "passing_with_milestones": demo.passing_with_milestones.passed,
    "buggy_discovery_passed": demo.buggy_discovery.passed,
    "buggy_replay_passed": demo.buggy_replay.passed,
    "fixed_replay_passed": demo.fixed_replay.passed,
    "loaded": loaded,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_script],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc.stdout)

    assert payload["passing_generic"] is True
    assert payload["passing_with_milestones"] is True
    assert payload["buggy_discovery_passed"] is False
    assert payload["buggy_replay_passed"] is False
    assert payload["fixed_replay_passed"] is True
    assert set(payload["loaded"]) == {
        "invariantforge",
        "invariantforge.adapter",
        "invariantforge.engine",
        "invariantforge.metrics",
        "invariantforge.runner",
    }


def test_wallet_example_generic_metrics_and_optional_custom_milestones() -> None:
    wallet_example = _load_wallet_example_module()

    generic_result = run_stateful_test(
        wallet_example.WalletStateMachine,
        max_examples=25,
        stateful_step_count=15,
        seed=42,
    )
    assert generic_result.passed is True
    assert generic_result.failure_report is None
    assert generic_result.metrics is not None
    assert generic_result.metrics.runs > 0
    assert generic_result.metrics.total_steps > 0
    assert generic_result.metrics.executed_steps > 0
    assert generic_result.metrics.unique_states >= 2
    assert generic_result.metrics.unique_transitions >= 1
    assert (
        sum(generic_result.metrics.unique_transitions_by_operation.values())
        == generic_result.metrics.unique_transitions
    )
    # Without a MilestoneExtractor, milestone_counts is empty (no e-commerce keys).
    assert generic_result.metrics.milestone_counts == {}

    milestone_result = run_stateful_test(
        wallet_example.WalletStateMachine,
        max_examples=25,
        stateful_step_count=15,
        seed=42,
        milestone_extractor=wallet_example.WalletMilestoneExtractor(),
    )
    assert milestone_result.passed is True
    assert milestone_result.metrics is not None
    assert list(milestone_result.metrics.milestone_counts.keys()) == [
        "daily_limit_rejections",
        "daily_resets",
        "wallet_frozen",
    ]
    assert sum(milestone_result.metrics.milestone_counts.values()) > 0


def test_wallet_example_seeded_failure_is_reproducible_and_replayable() -> None:
    wallet_example = _load_wallet_example_module()

    first = run_stateful_test(
        wallet_example.BuggyWalletStateMachine,
        max_examples=40,
        stateful_step_count=15,
        seed=42,
    )
    second = run_stateful_test(
        wallet_example.BuggyWalletStateMachine,
        max_examples=40,
        stateful_step_count=15,
        seed=42,
    )

    assert first.passed is False
    assert second.passed is False
    assert first.failure_report is not None
    assert second.failure_report is not None
    assert first.failure_report.to_dict() == second.failure_report.to_dict()
    assert first.failure_report.operation_sequence == second.failure_report.operation_sequence
    assert (
        first.failure_report.violated_invariant.invariant_name
        == "daily_spend_within_limit"
    )
    # Cumulative daily-limit bug requires multiple steps (never a single step).
    assert len(first.failure_report.operation_sequence) >= 2

    buggy_replay = wallet_example.replay_wallet_sequence(
        first.failure_report.operation_sequence,
        allow_daily_limit_bug=True,
    )
    assert buggy_replay.passed is False
    assert buggy_replay.failure is not None
    assert (
        buggy_replay.failure.violated_invariant.invariant_name
        == "daily_spend_within_limit"
    )

    fixed_replay = wallet_example.replay_wallet_sequence(
        first.failure_report.operation_sequence,
        allow_daily_limit_bug=False,
    )
    assert fixed_replay.passed is True
    assert fixed_replay.failure is None


def test_existing_ecommerce_scenarios_remain_functional() -> None:
    passing = run_scenario(
        idempotent_payment_scenario(),
        max_examples=15,
        stateful_step_count=15,
        seed=42,
    )
    assert passing.passed is True
    assert passing.metrics is not None
    assert "orders_confirmed" in passing.metrics.milestone_counts

    failing = run_scenario(
        buggy_timeout_payment_scenario(),
        max_examples=60,
        stateful_step_count=25,
        seed=42,
    )
    assert failing.passed is False
    assert failing.failure_report is not None
    assert (
        failing.failure_report.violated_invariant.invariant_name
        == "no_duplicate_order_charges"
    )
