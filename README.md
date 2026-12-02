# InvariantForge — Milestone 1: Core Testing Engine

**InvariantForge** is a stateful API correctness testing engine. This repository
contains **Milestone 1**, a modeled-system prototype that automatically generates
sequences of e-commerce operations using Hypothesis stateful testing, executes
them against a simulated backend, checks business invariants after every step,
and produces minimal reproducible failure reports when invariants break.

> Note: This milestone is a modeled-system prototype — not yet a general-purpose
> HTTP API or concurrency testing platform.

## The Problem

Many high-impact backend bugs do not fail on a single isolated request; they
emerge from **sequences of stateful transitions combined with partial failures**.
A classic example is an **ambiguous payment timeout**:

1. A client reserves inventory and sends a payment charge request.
2. The payment succeeds internally in the payment ledger, but the response is
   lost in transit (timeout).
3. Because the client does not know whether the payment succeeded, it retries.
4. Without idempotency-key deduplication, the server charges the order a second
   time.

InvariantForge models the system's operations and business invariants, then lets
Hypothesis explore arbitrary sequences of operations to discover such bugs
automatically and shrink them to minimal, deterministic reproduction traces.

## Architecture

See [docs/architecture.md](docs/architecture.md) for a detailed design overview.

```text
invariantforge/
├── src/
│   └── invariantforge/
│       ├── __init__.py       # Public package exports
│       ├── models.py         # Typed domain state (Inventory, Order, Reservation, PaymentRecord)
│       ├── operations.py     # 6 typed operations, preconditions, buggy & idempotent payment processors
│       ├── invariants.py     # 5 standalone business invariant validation functions
│       ├── engine.py         # InvariantEngine, FailureReport, and Hypothesis RuleBasedStateMachine
│       └── scenarios.py      # Predefined buggy/idempotent scenarios and replay helpers
├── tests/
│   ├── __init__.py
│   ├── test_invariants.py    # Unit tests for all 5 invariants
│   ├── test_engine.py        # Operation semantics, engine halt/reporting, stateful tests
│   └── test_bug_detection.py # Automated Hypothesis discovery of the double-charge bug & fix verification
├── docs/
│   └── architecture.md
├── pyproject.toml
├── requirements.txt
└── README.md
```

### Modeled Operations

1. `ReserveInventory` — Reserve stock for a new pending order.
2. `ReleaseInventory` — Release an active reservation for an unconfirmed order.
3. `ChargePayment` — Attempt initial payment (supports normal, failure, and ambiguous-timeout outcomes).
4. `RetryPayment` — Retry payment after an ambiguous timeout or payment failure.
5. `ConfirmOrder` — Confirm a paid pending order with an active reservation.
6. `CancelOrder` — Cancel an order, releasing active stock and refunding settled payments.

### Enforced Invariants

1. **Inventory non-negative** (`check_inventory_non_negative`): SKU stock never drops below zero and reservations hold positive quantities.
2. **No duplicate charges** (`check_no_duplicate_order_charges`): A single order is never charged more than once.
3. **Confirmed order reservation** (`check_confirmed_orders_have_valid_reservation`): Every confirmed order holds a matching active reservation.
4. **Cancelled order not confirmed** (`check_cancelled_orders_not_confirmed`): A cancelled order never remains confirmed.
5. **Payment/order consistency** (`check_payment_and_order_state_consistency`): Payment ledger records and order payment/lifecycle states remain mutually consistent.

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Tests

Run the full pytest suite:

```bash
pytest -v
```

Run a specific test module:

```bash
pytest -v tests/test_invariants.py
pytest -v tests/test_engine.py
pytest -v tests/test_bug_detection.py
```

## Example: Inspecting a Bug Discovery Report Programmatically

```python
from invariantforge.scenarios import buggy_timeout_payment_scenario, run_scenario

result = run_scenario(buggy_timeout_payment_scenario())
assert not result.passed
assert result.failure_report is not None
print(result.failure_report.format_report())
```

## Current Limitations (Milestone 1)

- Executes against an in-memory simulated Python model rather than real HTTP APIs or databases.
- Operations run sequentially; concurrent/interleaved execution is planned for later milestones.
- Faults (timeouts and payment failures) are simulated via explicit operation flags rather than live network fault injection.
- Domain operations and invariants are coded specifically for the e-commerce model.
