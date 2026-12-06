# Custom-Domain Quickstart

InvariantForge's generic core (`adapter`, `metrics`, `runner`, and `engine`) has
zero dependency on the built-in e-commerce reference domain. You can test your
own stateful system by implementing a small adapter, writing plain invariant
functions, and defining a Hypothesis `InvariantStateMachine`.

To run the complete, self-contained Digital Wallet example right away:

```bash
.venv/bin/python examples/wallet_domain.py
```

Or pass a specific seed:

```bash
.venv/bin/python examples/wallet_domain.py --seed 42
```

See [examples/wallet_domain.py](../examples/wallet_domain.py) for the full
runnable source.

## Required vs. Optional Components

| Component | Required? | Purpose |
| --- | --- | --- |
| **Domain state** (`to_dict()`) | Required | Your mutable state object; JSON-serializable for failure reports. |
| **Domain operations** (`to_dict()`) | Required | Frozen command objects representing actions against your system. |
| **`SystemAdapter`** | Required | Connects state and operations to `InvariantEngine` (`snapshot`, `execute`, `fingerprint`, `may_reject`). |
| **Domain invariants** | Required | Plain `(state) -> InvariantViolation \| None` functions checked after every step. |
| **`InvariantStateMachine`** | Required for Hypothesis exploration | Subclass defining `create_engine()` and Hypothesis `@rule` / `@precondition` methods. |
| **Custom outcome `StrEnum`** | Optional | Use `GenericOutcome` directly, or define your own `StrEnum` (with `"PRECONDITION_FAILED"` recognized for precondition rejections). |
| **`MilestoneExtractor`** | Optional | Track domain-specific lifecycle milestones in `ExplorationMetrics.milestone_counts`. Omit it for `{}`. |
| **Transition tracking** (`track_transitions=True`) | Optional | Enables `unique_states`, `unique_transitions`, `unique_transitions_by_operation`, and `state_changing_steps` metrics. |

## Core Roles

### 1. `SystemAdapter` (`invariantforge.adapter`)

`SystemAdapter` is the sole boundary between `InvariantEngine` and your domain:

- **`snapshot(state) -> StateT`**: Returns an isolated copy used at engine
  initialization and when capturing `FailureReport.final_state`. Your state
  class does not need its own `.snapshot()` method.
- **`execute(state, operation) -> OperationResult`**: Evaluates preconditions,
  applies state transitions, and returns `OperationResult(executed=..., outcome=..., message=..., details=...)`.
- **`fingerprint(state) -> Hashable`**: Returns a deterministic, hashable
  value summary of all meaningful state fields. The engine uses it to detect
  rejected operations that illegally mutate state
  (`rejected_operation_no_state_mutation`) and to measure state-transition
  coverage without `copy.deepcopy`.
- **`may_reject(state, operation) -> bool`**: Optimization hint when
  `track_transitions=False`. Returning `True` is always safe.

### 2. Domain Invariants

Domain invariants live in your own domain module as plain functions matching
`InvariantCheck[StateT]`:

```python
from invariantforge.adapter import InvariantViolation


def check_balance_non_negative(state: WalletState) -> InvariantViolation | None:
    if state.balance_cents < 0:
        return InvariantViolation(
            invariant_name="balance_non_negative",
            message=f"Balance dropped below zero: {state.balance_cents}.",
            details={"balance_cents": state.balance_cents},
        )
    return None
```

Invariants are pure observers: they inspect state and return either `None` or
an `InvariantViolation`.

### 3. Stateful Runner (`invariantforge.runner`)

Subclass `InvariantStateMachine`, implement `create_engine()` to return a fresh
`InvariantEngine`, and add Hypothesis `@rule` (and optional `@precondition`)
methods that call `self.execute(operation)`:

- `self.execute(operation)` runs `self.engine.execute(operation, raise_on_violation=True)`.
- `InvariantStateMachine` automatically runs an `@invariant()` check via
  `self.engine.assert_invariants()` after every transition and records state
  transitions during `teardown()`.
- `run_stateful_test(YourMachine, max_examples=..., stateful_step_count=..., seed=...)`
  drives Hypothesis, shrinks any `InvariantViolationError` to a minimal
  counterexample, collects passive `ExplorationMetrics`, and returns a
  `StatefulTestResult`.

## Minimal Working Example

```python
from dataclasses import dataclass
from typing import Any

from hypothesis import strategies as st
from hypothesis.stateful import rule

from invariantforge.adapter import (
    GenericOutcome,
    InvariantViolation,
    OperationResult,
    StateFingerprint,
)
from invariantforge.engine import InvariantEngine
from invariantforge.runner import InvariantStateMachine, run_stateful_test


@dataclass
class CounterState:
    value: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value}


@dataclass(frozen=True)
class Add:
    delta: int

    def to_dict(self) -> dict[str, Any]:
        return {"operation": "Add", "delta": self.delta}


class CounterAdapter:
    def snapshot(self, state: CounterState) -> CounterState:
        return CounterState(value=state.value)

    def fingerprint(self, state: CounterState) -> StateFingerprint:
        return (state.value,)

    def may_reject(self, state: CounterState, operation: Add) -> bool:
        return True

    def execute(self, state: CounterState, operation: Add) -> OperationResult:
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
            message=f"Added {operation.delta}.",
        )


def check_non_negative(state: CounterState) -> InvariantViolation | None:
    if state.value < 0:
        return InvariantViolation("non_negative", f"Negative counter: {state.value}")
    return None


class CounterStateMachine(InvariantStateMachine):
    scenario_name = "counter_example"

    def create_engine(self) -> InvariantEngine[CounterState, Add]:
        return InvariantEngine(
            initial_state=CounterState(),
            adapter=CounterAdapter(),
            invariants=(check_non_negative,),
            scenario_name=self.scenario_name,
            track_transitions=True,
        )

    @rule(delta=st.integers(min_value=-2, max_value=5))
    def add(self, delta: int) -> None:
        self.execute(Add(delta=delta))


result = run_stateful_test(
    CounterStateMachine,
    max_examples=30,
    stateful_step_count=15,
    seed=42,
)
assert result.passed
assert result.metrics is not None
print(result.metrics.format_summary())
```

## Collecting Metrics & Optional Milestones

`run_stateful_test()` populates `result.metrics` (`ExplorationMetrics`) on both
passing and failing runs:

- **Generic metrics (always included)**: `runs`, `total_steps`, `executed_steps`,
  `precondition_failed_steps`, `other_rejected_steps`, `execution_rate`,
  `operation_counts`, `outcome_counts`, `unique_states`, `unique_transitions`,
  `unique_transitions_by_operation`, and `state_changing_steps`.
- **Domain milestones (optional)**: Without a `MilestoneExtractor`,
  `result.metrics.milestone_counts` is `{}`. To track domain milestones,
  implement `MilestoneExtractor` (`milestone_names` and `extract_milestones(history)`)
  and either set `milestone_extractor = MyExtractor()` on your
  `InvariantStateMachine` subclass or pass `milestone_extractor=MyExtractor()`
  to `run_stateful_test()`.

```python
summary_text = result.metrics.format_summary()
metrics_json_dict = result.metrics.to_dict()
```

## Reproducing and Replaying a Discovered Failure

1. **Reproduce the exact Hypothesis run** by rerunning `run_stateful_test()`
   with the same `seed`, `max_examples`, and `stateful_step_count`.
2. **Inspect the shrunk failure** via `result.failure_report`:
   ```python
   assert not result.passed and result.failure_report is not None
   print(result.failure_report.format_report())
   failing_ops = result.failure_report.operation_sequence
   ```
3. **Replay deterministically** against a buggy or fixed adapter using
   `InvariantEngine.run_sequence()` (no Hypothesis randomness involved):
   ```python
   replay_report = InvariantEngine(
       initial_state=WalletState(balance_cents=5_000, daily_limit_cents=10_000),
       adapter=WalletAdapter(allow_daily_limit_bug=False),
       invariants=WALLET_INVARIANTS,
       scenario_name="wallet_fixed_replay",
   ).run_sequence(failing_ops)
   assert replay_report.passed
   ```

See [examples/wallet_domain.py](../examples/wallet_domain.py) for a full
end-to-end demonstration of bug discovery, shrinking, metrics, custom
milestones, and deterministic replay.
