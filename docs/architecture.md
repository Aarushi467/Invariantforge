# InvariantForge Architecture (Milestone 1)

## Overview

InvariantForge Milestone 1 is a modeled-system prototype of a stateful API
correctness testing engine. Rather than asserting isolated happy-path unit
examples, it uses Hypothesis's `RuleBasedStateMachine` to generate sequences of
domain operations, executes them against a simulated e-commerce backend, checks
business invariants after every single step, and halts immediately with a
minimal reproducible failure report when any invariant is violated.

## Separation of Concerns

The codebase separates **system behavior**, **business invariants**, **test
execution**, and **scenario configuration** into distinct modules under
`src/invariantforge/`:

```text
models.py       -> Pure typed state dataclasses and enums (no test logic)
operations.py   -> Command dataclasses, explicit preconditions, state transitions,
                   and swappable PaymentProcessor implementations
invariants.py   -> Standalone validation functions returning InvariantViolation | None
engine.py       -> InvariantEngine (history, invariant loop, halt-on-failure,
                   FailureReport) and Hypothesis EcommerceStateMachine
scenarios.py    -> Named ScenarioConfig presets, engine/state-machine builders,
                   and deterministic replay helpers
```

This separation ensures that system logic does not depend on Hypothesis or
pytest, and invariant checks inspect state purely as external observers.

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

### Hypothesis Stateful Exploration

`EcommerceStateMachine` subclasses `hypothesis.stateful.RuleBasedStateMachine`:

- A `Bundle("orders")` tracks successfully reserved order IDs.
- Six `@rule` methods dispatch typed operations (`ReserveInventory`,
  `ReleaseInventory`, `ChargePayment`, `RetryPayment`, `ConfirmOrder`,
  `CancelOrder`) through `self.engine.execute(..., raise_on_violation=True)`.
- `@precondition` guards keep exploration focused on reachable transitions
  (e.g., `retry_payment` activates when at least one order is in
  `TIMEOUT_AMBIGUOUS` or `FAILED`).
- An `@invariant()` method provides an additional Hypothesis-level verification
  hook.

When `InvariantViolationError` is raised, Hypothesis automatically **shrinks**
the failing sequence to a minimal counterexample (typically 3 steps for the
timeout double-charge bug: `ReserveInventory` -> `ChargePayment(timeout=True)`
-> `RetryPayment`). `run_stateful_test()` captures the shrunk `FailureReport`,
whose `operation_sequence` can be replayed deterministically via
`replay_sequence_for_scenario()`.

## Milestone 1 Scope and Limitations

This milestone is intentionally a modeled-system prototype:

- All operations run sequentially in-memory against a Python state model rather
  than against live HTTP endpoints or a database.
- True multi-threaded / async race-condition scheduling (interleaving concurrent
  requests) is not yet implemented.
- Payment timeouts are simulated explicitly via operation flags rather than
  injected by a network fault proxy.
- The domain is fixed to the modeled e-commerce checkout workflow rather than
  loaded dynamically from an OpenAPI or user-supplied specification.
