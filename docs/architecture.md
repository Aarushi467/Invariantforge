# InvariantForge Architecture

## Overview

InvariantForge is an in-memory modeled-system prototype of a stateful API
correctness testing engine. Rather than asserting isolated happy-path unit
examples, it uses Hypothesis's `RuleBasedStateMachine` with state-aware target
selection to generate sequences of domain operations, executes them against a
simulated e-commerce backend, checks business invariants after every single
step, halts immediately with a reproducible failure report when any invariant is
violated, and collects passive operation and milestone metrics across runs.

## Separation of Concerns

The codebase separates **system behavior**, **business invariants**, **test
execution and metrics**, and **scenario configuration** into distinct modules
under `src/invariantforge/`:

```text
Generic Core (zero top-level e-commerce imports):
  metrics.py   -> Domain-agnostic ExplorationMetrics, MetricsAccumulator,
                  StateTransition, and MilestoneExtractor protocol
  adapter.py   -> Generic SystemAdapter protocol, GenericOutcome, OperationResult,
                  InvariantViolation, InvariantCheck, and evaluate_invariants
  runner.py    -> Domain-agnostic Hypothesis runner (InvariantStateMachine,
                  run_stateful_test, StatefulTestResult, InvariantViolationError)
  engine.py    -> Generic InvariantEngine (history, invariant loop,
                  halt-on-failure, FailureReport) and run_stateful_test entry point
  __init__.py  -> Eagerly exports the generic core; lazily exposes legacy
                  e-commerce and artifact symbols via PEP 562 __getattr__

Opt-in External & Concurrency Layers (zero domain imports, not loaded by core):
  http_adapter.py -> Reusable stdlib HTTP JSON client (HttpJsonClient),
                     declarative HttpRequest/HttpResponse, HttpOutcome taxonomy,
                     and SystemAdapter-compatible BaseHttpApiAdapter
  concurrency.py     -> Reusable stdlib multi-threaded concurrency engine
                        (ConcurrentBatch, ConcurrentEngine, HistoryInvariantCheck,
                        run_concurrent_trials, replay_concurrent_plan)
  linearizability.py -> Opt-in history-based linearizability checker
                        (LinearizabilityEvent, LinearizabilityStatus,
                        check_linearizability, events_from_concurrent_history,
                        make_linearizability_invariant)
  scheduler.py       -> Opt-in cooperative controlled interleaving scheduler
                        (YieldPoint, CooperativeAdapter, Schedule, run_schedule,
                        replay_schedule, explore_schedules)
  shrinking.py       -> Opt-in generic cooperative schedule shrinking
                        (FailureSignature, ShrinkResult, shrink_schedule,
                        shrink_failure_result, failure identity predicates)
  counterexample.py  -> Opt-in generic versioned ("1.0") portable counterexample
                        artifacts for cooperative schedules (save, load, strict
                        validation, and strict replay)

E-Commerce Reference Domain:
  domains/ecommerce/
    __init__.py      -> Cohesive reference-domain public entry point
    adapter.py       -> EcommerceAdapter, _state_fingerprint, ECOMMERCE_MILESTONES,
                        and EcommerceMilestoneExtractor
    state_machine.py -> _BaseEcommerceStateMachine, EcommerceStateMachine,
                        CoverageGuidedStateMachine, Probing* variants,
                        create_state_machine, and upgrade resolution
  models.py          -> Pure typed e-commerce state dataclasses and enums
  operations.py      -> E-commerce commands, preconditions, deserializer, and
                        PaymentProcessor implementations (re-exports OperationResult)
  invariants.py      -> 5 e-commerce business invariant checks and DEFAULT_INVARIANTS
                        (re-exports InvariantViolation / InvariantCheck)
  guidance.py        -> Deterministic within-run e-commerce coverage guidance
  probes.py          -> Targeted e-commerce negative-path probe builder
  scenarios.py       -> Named ScenarioConfig presets and replay helpers

CLI & Artifacts:
  artifacts.py       -> Versioned ("1.0") JSON failure artifacts and replay helpers
  cli.py             -> invariantforge scenarios | run | replay CLI
```

This separation ensures that importing and running custom domains against the
generic core (`adapter.py`, `metrics.py`, `runner.py`, `engine.py`, and
top-level `invariantforge`) loads **zero** e-commerce modules at runtime, while
existing e-commerce imports from `invariantforge`, `invariantforge.adapter`,
and `invariantforge.engine` continue working seamlessly via lazy PEP 562
compatibility shims.

## State Model (`models.py`)

`SystemState` holds the full mutable state of the simulated e-commerce backend:

- `inventory: dict[str, int]` — Available (unreserved) stock quantity per SKU.
- `orders: dict[str, Order]` — All created orders keyed by `order_id`.
- `reservations: dict[str, Reservation]` — Inventory reservations keyed by
  `reservation_id`.
- `payments: list[PaymentRecord]` — Append-only payment ledger recording every
  charge attempt (`SUCCEEDED`, `FAILED`, or `REFUNDED`).
- `idempotency_keys: dict[str, str]` — Server-side mapping from
  `idempotency_key` to `payment_id`, used by `IdempotentPaymentProcessor`.

### Order Lifecycle and Confirmation State

Each `Order` tracks three orthogonal state dimensions:

1. **Order lifecycle (`OrderStatus`)**: `PENDING` -> `CONFIRMED` or `CANCELLED`.
2. **Explicit confirmation state (`confirmed: bool`)**: Kept synchronized with
   `OrderStatus.CONFIRMED` so invariants can detect bugs where cancellation
   leaves confirmation flags stale.
3. **Order-side payment view (`OrderPaymentState`)**:
   - `UNPAID`: No payment attempt has been made.
   - `TIMEOUT_AMBIGUOUS`: A payment request timed out after being sent; the
     order service does not know whether the payment gateway committed it, and
     holds `pending_idempotency_key` for safe retry.
   - `FAILED`: The most recent payment attempt cleanly failed.
   - `PAID`: A `SUCCEEDED` payment is acknowledged and linked via `payment_id`.
   - `REFUNDED`: A previously settled payment was refunded on cancellation.

## Operation Execution (`operations.py`)

Every system action is modeled as a frozen command dataclass (`Operation`):

| Operation | Key Preconditions | State Effects |
| --- | --- | --- |
| `ReserveInventory` | New `order_id`, valid SKU, `quantity > 0`, `inventory[sku] >= quantity` | Decrements `inventory[sku]`, creates `ACTIVE` `Reservation` and `PENDING`/`UNPAID` `Order` |
| `ReleaseInventory` | Order exists, not confirmed, has `ACTIVE` reservation | Marks reservation `RELEASED`, returns `quantity` to `inventory[sku]` |
| `ChargePayment` | Order `PENDING` & `UNPAID`, `ACTIVE` reservation, non-empty key | Delegates to `PaymentProcessor.process_payment(...)` |
| `RetryPayment` | Order `PENDING`, `TIMEOUT_AMBIGUOUS` or `FAILED`, `ACTIVE` reservation | Reuses `pending_idempotency_key` on timeout or allocates a fresh key after clean failure; delegates to `PaymentProcessor` |
| `ConfirmOrder` | Order `PENDING` & `PAID` with linked `payment_id` and `ACTIVE` reservation | Sets `status = CONFIRMED` and `confirmed = True` |
| `CancelOrder` | Order exists and is not already `CANCELLED` | Sets `status = CANCELLED`, `confirmed = False`, releases any `ACTIVE` reservation, refunds any `SUCCEEDED` payments |

`execute_operation()` always evaluates `check_preconditions()` first. If a
precondition is not satisfied, `SystemState` is left completely untouched and an
`OperationResult(executed=False, outcome=PRECONDITION_FAILED)` is returned.

### Payment Processor Boundary

Payment handling is isolated behind the `PaymentProcessor` protocol with two
implementations:

- **`BuggyPaymentProcessor`**: When `simulate_timeout=True`, it commits a
  `SUCCEEDED` `PaymentRecord` to `state.payments` internally, then simulates a
  lost response by placing the order in `TIMEOUT_AMBIGUOUS` without setting
  `order.payment_id`. On `RetryPayment`, it ignores `idempotency_key` and
  appends a **second** `SUCCEEDED` `PaymentRecord` for the same order.
- **`IdempotentPaymentProcessor`**: Indexes every finalized `PaymentRecord`
  under `state.idempotency_keys[idempotency_key] = payment_id`. When a retry
  arrives with the same `idempotency_key`, it replays the existing `SUCCEEDED`
  record (`IDEMPOTENT_REPLAY`) and reconciles the order to `PAID` without
  creating another charge.

## Invariant Checking (`invariants.py`)

Five standalone validation functions run after every operation:

1. `check_inventory_non_negative`: Every SKU quantity is `>= 0` and every
   reservation holds `quantity > 0`.
2. `check_no_duplicate_order_charges`: No order has more than one settled
   (`SUCCEEDED` or `REFUNDED`) payment record.
3. `check_confirmed_orders_have_valid_reservation`: Every confirmed order
   references an existing `ACTIVE` reservation matching its `order_id`, `sku`,
   and `quantity`.
4. `check_cancelled_orders_not_confirmed`: No cancelled order remains
   `confirmed=True`, and `status == CONFIRMED` agrees with `confirmed`.
5. `check_payment_and_order_state_consistency`: Every payment references an
   existing order with a matching amount, confirmed orders have a linked
   `SUCCEEDED` payment, cancelled orders have no unrefunded `SUCCEEDED`
   payments, and every `OrderPaymentState` matches the payment ledger.

## Testing Engine and Hypothesis Integration (`engine.py`)

### Execution Loop

For each operation passed to `InvariantEngine.execute()`:

```text
Operation
   │
   ▼
execute_operation(state, operation, payment_processor)
   │
   ▼
Append OperationHistoryEntry(step, operation, result)
   │
   ▼
check_all_invariants(state, invariants)
   │
   ├── No violations ──► return entry, ready for next step
   │
   └── Violation(s)  ──► snapshot final_state
                         construct FailureReport
                         halt engine (reject further steps)
                         raise InvariantViolationError (if requested)
```

### Generic Stateful Runner Boundary (`runner.py`)

`src/invariantforge/runner.py` isolates Hypothesis stateful orchestration from
all domain-specific code (importing only the standard library, Hypothesis, and
`invariantforge.metrics`):

- **`InvariantStateMachine`** subclasses `hypothesis.stateful.RuleBasedStateMachine`
  and provides the reusable engine lifecycle:
  - Subclasses implement `create_engine()` to return a fresh `InvariantEngine`
    configured with their own `SystemAdapter`, initial state, and invariants.
  - Subclasses define domain-specific Hypothesis `@rule` / `@precondition`
    methods that call `self.execute(operation)` (or
    `self.engine.execute(operation, raise_on_violation=True)`).
  - Automatic `@invariant()` verification (`check_all_invariants_hold()`)
    delegates to `self.engine.assert_invariants()`, which snapshots state
    exclusively through `self.engine.adapter.snapshot(self.engine.state)`.
  - `teardown()` automatically records observed state fingerprints and
    transitions into the runner's `MetricsAccumulator`.
  - An optional `milestone_extractor` class attribute (default `None`) lets
    domains plug in a `MilestoneExtractor` without touching core metrics.
- **`runner.run_stateful_test(state_machine_cls, ...)`** runs any
  `InvariantStateMachine` (or plain `RuleBasedStateMachine` exposing
  `self.engine`) with configurable `max_examples`, `stateful_step_count`,
  `seed`, `derandomize`, `raise_on_violation`, and optional
  `milestone_extractor` override, returning a `StatefulTestResult` with passive
  `ExplorationMetrics` and any shrunk `FailureReport`.
- **`engine.run_stateful_test(...)`** preserves backward compatibility for
  existing callers: when `coverage_guided=False` and
  `enable_negative_probes=False` (the default), it delegates directly to
  `runner.run_stateful_test(...)` without importing e-commerce modules; when
  either flag is `True`, it lazily delegates machine upgrade resolution to
  `invariantforge.domains.ecommerce.state_machine.resolve_ecommerce_state_machine()`
  (which upgrades `_BaseEcommerceStateMachine` subclasses and rejects those
  flags cleanly for custom domains).

### Hypothesis Stateful Exploration (E-Commerce Reference Domain)

Defined in `src/invariantforge/domains/ecommerce/state_machine.py` (and
re-exported from `invariantforge.domains.ecommerce` plus lazily from
`invariantforge.engine` for backward compatibility),
`_BaseEcommerceStateMachine` subclasses `InvariantStateMachine` (inheriting
engine lifecycle, transition-coverage teardown, and `@invariant()` checking),
and `EcommerceStateMachine` drives `InvariantEngine` directly using
**state-aware eligible-target selection** (it does not use a flat
`Bundle("orders")` or `assume()`):

- Six `@rule` methods dispatch typed operations (`ReserveInventory`,
  `ReleaseInventory`, `ChargePayment`, `RetryPayment`, `ConfirmOrder`,
  `CancelOrder`) through `self.engine.execute(..., raise_on_violation=True)`.
- Each rule is gated by a `@precondition` backed by a deterministic, sorted
  eligible-target helper derived from `self.engine.state`:
  - `_eligible_skus_for_reserve()` (SKUs with available stock `> 0`), paired
    with `_active_order_count() < self.max_orders` so active non-cancelled
    orders stay bounded without causing Hypothesis `InvalidDefinition`
    dead-ends if all created orders are cancelled.
  - `_eligible_orders_for_release()` (unconfirmed orders with an `ACTIVE`
    reservation).
  - `_eligible_orders_for_charge()` (`PENDING`, `UNPAID`, `ACTIVE` reservation).
  - `_eligible_orders_for_retry()` (`PENDING`, `ACTIVE` reservation, and either
    `TIMEOUT_AMBIGUOUS` with `pending_idempotency_key` or `FAILED`).
  - `_eligible_orders_for_confirm()` (`PENDING`, `PAID`, `payment_id` set,
    `ACTIVE` reservation).
  - `_eligible_orders_for_cancel()` (orders whose status is not `CANCELLED`).
- Each rule draws a small integer index (`st.integers(min_value=0, max_value=15)`)
  and selects `eligible[idx % len(eligible)]`.
- In `reserve_inventory`, `_choose_reserve_quantity(available, quantity_choice)`
  maps `0 -> 1` (minimum quantity), `1 -> available` (exact stock depletion to
  `0`), and `>= 2 -> 1 + ((quantity_choice - 2) % available)`. `_order_counter`
  is incremented only when `entry.result.executed` is `True`, so failed
  reservations do not consume order numbers or active order slots.
- An `@invariant()` method (`check_all_invariants_hold`) provides an additional
  Hypothesis-level verification check across transitions.

When `InvariantViolationError` is raised, Hypothesis shrinks the failing
sequence before re-raising. `run_stateful_test()` captures the resulting
`FailureReport`, whose `operation_sequence` can be replayed deterministically
via `replay_sequence_for_scenario()`.

### Exploration Metrics (`ExplorationMetrics` & `_MetricsAccumulator`)

`run_stateful_test()` collects passive exploration metrics without modifying
`InvariantEngine.execute()`, operation rules, preconditions, or invariant
checking:

```text
run_stateful_test(state_machine_cls)
   │
   ├── creates local _MetricsAccumulator()
   ├── wraps state_machine_cls in MetricsCollectingStateMachine
   │     (overrides teardown() only -> accumulator.record_history(self.engine.history))
   ├── runs Hypothesis run_state_machine_as_test(...)
   └── builds a frozen ExplorationMetrics dataclass snapshot -> attached to StatefulTestResult.metrics
```

Because `MetricsCollectingStateMachine` overrides only `teardown()` (calling
`super().teardown()` inside a `finally` block), it observes `self.engine.history`
once per completed state-machine instance without altering Hypothesis rule
selection or draw streams.

#### Recorded Fields

`ExplorationMetrics` (a frozen dataclass exported from `invariantforge`) records:

- `runs`: Number of state-machine instances whose `teardown()` was observed.
- `total_steps`: Total `OperationHistoryEntry` records observed across all runs.
- `executed_steps`: Entries where `entry.result.executed` is `True`.
- `precondition_failed_steps`: Entries where `entry.result.outcome == OperationOutcome.PRECONDITION_FAILED`.
- `other_rejected_steps`: Entries where `entry.result.executed` is `False` and `outcome != PRECONDITION_FAILED`.
- `execution_rate`: Computed property `executed_steps / total_steps` (`0.0` when `total_steps == 0`).
- `operation_counts`: Attempted operations grouped by operation class name (sorted).
- `outcome_counts`: Entries grouped by `entry.result.outcome.value` (sorted).
- `milestone_counts`: Executed domain lifecycle milestone counts (sorted).

`ExplorationMetrics` exposes `to_dict()` (returning plain JSON-serializable
values with sorted count dicts) and `format_summary()` (returning a
deterministic human-readable summary). `StatefulTestResult.metrics` defaults to
`None` for backward compatibility and is populated by `run_stateful_test()` on
both passing runs and caught invariant-failure runs.

#### Lifecycle Milestones and Counting Semantics

Inside `_MetricsAccumulator.record_history(history)`, entries where
`entry.result.executed` is `False` are counted in `total_steps`,
`operation_counts`, `outcome_counts`, and the rejection counters, but **do not**
contribute to `milestone_counts`. For executed entries (`entry.result.executed
is True`), `_MetricsAccumulator` tracks five milestones (initialized to `0` for
every run):

1. `orders_confirmed`: Incremented for every executed `ConfirmOrder`. Its
   `order_id` is added to a per-run `confirmed_order_ids` set.
2. `confirmed_orders_cancelled`: Incremented for every executed `CancelOrder`
   whose `order_id` is currently in that run's `confirmed_order_ids` set (and
   then discarded from the set). Scoping `confirmed_order_ids` per
   `record_history()` call prevents confirmation state from leaking across
   separate state-machine instances.
3. `refunded_cancellations`: Incremented for every executed `CancelOrder` whose
   `entry.result.details.get("refunded_payment_ids")` is truthy (non-empty).
4. `ambiguous_timeouts`: Incremented for every executed entry with
   `OperationOutcome.AMBIGUOUS_TIMEOUT`.
5. `idempotent_replays`: Incremented for every executed entry with
   `OperationOutcome.IDEMPOTENT_REPLAY`.

> Aggregation semantics: Because Hypothesis instantiates and tears down the
> state machine across exploration examples, shrinking trials, and final
> counterexample replays, `ExplorationMetrics` aggregates **all** observed
> state-machine instances from the Hypothesis session. `runs` does not mean
> unique test cases or successful Hypothesis examples.

## Implemented Functionality vs. Future Plans

### Implemented Today

- In-memory e-commerce state model, 6 typed operations with explicit
  preconditions, and swappable `BuggyPaymentProcessor` /
  `IdempotentPaymentProcessor` implementations.
- 5 standalone business invariant checks enforced after every operation.
- Sequential `InvariantEngine` with halt-on-violation `FailureReport` and
  deterministic sequence replay (`replay_sequence_for_scenario()`).
- Hypothesis `RuleBasedStateMachine` with state-aware eligible-target selection
  and boundary reservation quantities.
- Passive `ExplorationMetrics` (activity counts, outcome counts, 5 lifecycle
  milestones, `to_dict()`, and `format_summary()`).

### Not Yet Implemented (Future Work)

- Targeted negative-path / invalid-operation probes during Hypothesis stateful
  exploration (precondition rejections are currently verified via unit tests).
- Configurable generation policies or comparative baseline benchmarks.
- Execution against live HTTP APIs, real payment gateways, or relational
  databases.
- Dynamic loading of external OpenAPI/JSON schemas or distributed fault proxies.
