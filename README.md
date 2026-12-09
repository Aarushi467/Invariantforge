# InvariantForge

**InvariantForge** is a stateful API correctness testing engine prototype built
with Python and Hypothesis. It generates state-aware sequences of e-commerce
operations, executes them against a simulated in-memory backend, checks business
invariants after every step, halts with a structured reproducible failure report
when an invariant breaks, and collects passive exploration metrics across runs.

> Note: InvariantForge is currently an in-memory modeled-system prototype — not
> a live HTTP API testing tool or a concurrency testing platform.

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

InvariantForge models the system's operations and business invariants, uses
Hypothesis to explore sequences of operations with state-aware target selection,
shrinks failing sequences into reproducible traces, and records passive
exploration metrics so you can inspect what operations, outcomes, and lifecycle
milestones were exercised.

## Custom Domains & Opt-In Concurrency Layers

InvariantForge's generic core (`adapter`, `metrics`, `runner`, and `engine`)
can test custom stateful domains without importing the built-in e-commerce
reference domain, and provides opt-in layers for external HTTP APIs,
multi-threaded concurrency, linearizability checking, cooperative interleaving,
and schedule shrinking:

- **Custom-domain quickstart & Digital Wallet example**: [docs/custom-domain-quickstart.md](docs/custom-domain-quickstart.md), [examples/wallet_domain.py](examples/wallet_domain.py)
- **HTTP API adapter & fault-injection example**: [docs/http-api-integration.md](docs/http-api-integration.md), [examples/http_api_domain.py](examples/http_api_domain.py)
- **Threaded concurrency testing**: [docs/concurrency-testing.md](docs/concurrency-testing.md), [examples/concurrency_race_domain.py](examples/concurrency_race_domain.py)
- **History-based linearizability checking**: [docs/linearizability-checking.md](docs/linearizability-checking.md), [examples/linearizability_cas_domain.py](examples/linearizability_cas_domain.py)
- **Cooperative controlled interleaving, shrinking & portable artifacts**: [docs/cooperative-scheduling.md](docs/cooperative-scheduling.md), [docs/cooperative-schedule-shrinking.md](docs/cooperative-schedule-shrinking.md), [docs/counterexample-artifacts.md](docs/counterexample-artifacts.md), [examples/cooperative_counter_domain.py](examples/cooperative_counter_domain.py), [examples/counterexample_artifact_domain.py](examples/counterexample_artifact_domain.py)

Run the examples from the repository root:

```bash
.venv/bin/python examples/wallet_domain.py
.venv/bin/python examples/http_api_domain.py
.venv/bin/python examples/concurrency_race_domain.py
.venv/bin/python examples/linearizability_cas_domain.py
.venv/bin/python examples/cooperative_counter_domain.py
.venv/bin/python examples/counterexample_artifact_domain.py
```

## Architecture

See [docs/architecture.md](docs/architecture.md) for a detailed design overview.

```text
invariantforge/
├── src/
│   └── invariantforge/
│       ├── __init__.py       # Public package exports
│       ├── models.py         # Typed domain state (Inventory, Order, Reservation, PaymentRecord)
│       ├── operations.py     # 6 typed operations, preconditions, strict deserializer, payment processors
│       ├── invariants.py     # 5 standalone business invariant validation functions
│       ├── guidance.py       # Deterministic within-run coverage guidance helpers
│       ├── probes.py         # Targeted negative-path probe candidate builder and validator
│       ├── engine.py         # InvariantEngine, FailureReport, ExplorationMetrics, and Hypothesis state machines
│       ├── scenarios.py      # Predefined buggy/idempotent scenarios and replay helpers
│       └── artifacts.py      # Versioned JSON failure artifacts and replay helpers
├── tests/
│   ├── __init__.py
│   ├── test_invariants.py          # Unit tests for all 5 invariants
│   ├── test_engine.py              # Operation semantics, engine halt/reporting, stateful tests
│   ├── test_bug_detection.py       # Automated Hypothesis discovery of the double-charge bug & fix verification
│   ├── test_sequence_generation.py # State-aware target selection, order accounting, and boundary quantities
│   ├── test_exploration_metrics.py # Passive exploration metrics, milestone counts, summary, and serialization
│   ├── test_coverage_guidance.py   # Deterministic within-run coverage-guided operation selection
│   ├── test_negative_probes.py     # Targeted negative-path probes and rejected-operation immutability
│   └── test_artifacts.py           # Portable JSON failure artifacts, operation round-trip, and replay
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

## Exploration Metrics

`run_stateful_test()` and `run_scenario()` return a `StatefulTestResult` whose
optional `metrics` attribute holds an `ExplorationMetrics` snapshot collected
passively from recorded `InvariantEngine` histories during state-machine
teardown. Metrics are returned on both passing runs and caught invariant-failure
runs.

### Available Metrics

- `runs` — Number of state-machine instances whose `teardown()` was observed.
- `total_steps` — Total recorded operation history entries, including rejected attempts.
- `executed_steps` — Entries where `entry.result.executed` is `True`.
- `precondition_failed_steps` — Entries with outcome `OperationOutcome.PRECONDITION_FAILED`.
- `other_rejected_steps` — Entries where `entry.result.executed` is `False` and the outcome is not `PRECONDITION_FAILED`.
- `execution_rate` — `executed_steps / total_steps` (or `0.0` when `total_steps == 0`).
- `unique_states` — Distinct `SystemState` fingerprints observed across all state-machine instances, including the initial state.
- `unique_transitions` — Distinct state-changing transitions `(operation_name, before_state, after_state)` observed across all state-machine instances.
- `unique_transitions_by_operation` — Distinct state-changing transitions grouped by operation class name (counts unique transitions per operation, not total executions).
- `state_changing_steps` — Total executed steps that changed system state (rejected and no-mutation steps are not counted).
- `operation_counts` — Attempted operations grouped by operation class name.
- `outcome_counts` — Recorded entries grouped by `OperationOutcome.value`.
- `milestone_counts` — Executed lifecycle milestone counts:
  - `orders_confirmed` — Executed `ConfirmOrder` operations.
  - `confirmed_orders_cancelled` — Executed `CancelOrder` operations on orders confirmed earlier in the same state-machine run.
  - `refunded_cancellations` — Executed `CancelOrder` operations that refunded one or more settled payments.
  - `ambiguous_timeouts` — Executed operations ending in `OperationOutcome.AMBIGUOUS_TIMEOUT`.
  - `idempotent_replays` — Executed operations ending in `OperationOutcome.IDEMPOTENT_REPLAY`.

> Important: Metrics aggregate **all** state-machine instances observed during a
> Hypothesis run, including exploration examples, shrinking attempts, and
> counterexample replay instances. `runs` is not a count of unique test cases or
> successful Hypothesis examples.

### Accessing Metrics

```python
from invariantforge.scenarios import idempotent_payment_scenario, run_scenario

result = run_scenario(idempotent_payment_scenario())
assert result.passed
assert result.metrics is not None

print(result.metrics.format_summary())
metrics_dict = result.metrics.to_dict()
```

`format_summary()` returns a deterministic human-readable summary of runs,
steps, execution rate, state-transition coverage, operations, outcomes, and
milestones. `to_dict()` returns a JSON-serializable dictionary with sorted
count mappings.

## Portable Failure Artifacts

When a stateful run detects an invariant violation, you can save the resulting
`FailureReport` as a portable, versioned JSON artifact (`schema_version = "1.0"`),
load it back into typed `Operation` objects with strict validation, and replay
the exact sequence deterministically against an explicitly supplied
`ScenarioConfig`.

### Artifact JSON Schema (`schema_version: "1.0"`)

- `schema_version` — Artifact format version string (`"1.0"`). Unsupported versions are rejected on load.
- `scenario_name` — Recorded scenario name from the originating `FailureReport`.
- `violated_invariant` — Primary violation metadata (`invariant_name`, `message`, `details`).
- `all_violations` — List of all violations recorded at the failing step.
- `operations` — Ordered list of serialized operations (`Operation.to_dict()`), strictly validated and reconstructed by `operation_from_dict()`.
- `final_state` — Serialized `SystemState` snapshot at the moment of violation.

`FailureReport.to_dict()` remains unchanged for backward compatibility.

### Save, Load, and Replay Example

```python
from invariantforge import (
    buggy_timeout_payment_scenario,
    idempotent_payment_scenario,
    load_failure_artifact,
    replay_failure_artifact,
    run_scenario,
    save_failure_artifact,
)

buggy = buggy_timeout_payment_scenario()
result = run_scenario(buggy)
assert not result.passed and result.failure_report is not None

save_failure_artifact(result.failure_report, "failure.json")
artifact = load_failure_artifact("failure.json")

# Replay requires an explicitly supplied ScenarioConfig (never inferred by name).
repro = replay_failure_artifact(artifact, buggy)
assert not repro.passed
assert repro.failure is not None
assert repro.failure.violated_invariant.invariant_name == artifact.violated_invariant

# Verify the fix against the exact same saved sequence.
fixed = replay_failure_artifact(artifact, idempotent_payment_scenario())
assert fixed.passed
```

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Installing the package in editable mode (`pip install -e .`) registers the
`invariantforge` console command defined in `pyproject.toml`.

## Quick CLI Demo

The `invariantforge` CLI can list built-in scenarios, run a scenario to check
its invariants and exploration metrics, and replay a saved JSON failure
artifact against different scenario configurations. Replay always requires an
explicitly selected `--scenario` and does not infer configuration from the
artifact.

### List available scenarios

```bash
invariantforge scenarios
```

This lists the three built-in scenarios:

- `buggy_timeout_payment`
- `constrained_inventory`
- `idempotent_payment`

### Run a passing scenario

```bash
invariantforge run idempotent_payment
```

Runs the idempotent scenario, prints `Result: PASS` along with the exploration
metrics summary, and exits with code `0`.

### Run a buggy scenario and save a failure artifact

```bash
invariantforge run buggy_timeout_payment
```

Runs the buggy timeout scenario, prints `Result: FAIL` along with the violated
invariant (`no_duplicate_order_charges`), failure details, and exploration
metrics, and exits with code `1`.

To save the failure as a portable JSON artifact automatically when a violation
is detected:

```bash
invariantforge run buggy_timeout_payment --artifact double_charge.json
```

When the duplicate-charge bug is detected, this writes `double_charge.json` and
prints the saved path. Passing runs never create an artifact file even if
`--artifact` is provided.

### Replay against the buggy scenario

```bash
invariantforge replay double_charge.json --scenario buggy_timeout_payment
```

This replays the saved operation sequence against the buggy payment processor
and reproduces the `no_duplicate_order_charges` invariant failure (exit code
`1`).

### Replay the same artifact against the fixed scenario

```bash
invariantforge replay double_charge.json --scenario idempotent_payment
```

This replays the exact same saved operation sequence against the idempotent
payment processor and passes (exit code `0`), demonstrating that idempotency
keys prevent the duplicate charge.

### Reproducible runs with `--seed`, `--examples`, and `--steps`

Every `invariantforge run` invocation prints the concrete `Seed`, `Examples`,
and `Steps` settings used. If `--seed` is omitted, the CLI generates a random
64-bit integer seed for that run and prints it so you can reproduce the
exploration directly:

```bash
invariantforge run buggy_timeout_payment --seed 42 --examples 60 --steps 25
invariantforge run idempotent_payment --seed 42 --examples 10 --steps 25
```

- `--seed <int>` seeds Hypothesis's PRNG for that run. Rerunning with the same
  scenario, `--seed`, `--examples`, and `--steps` reproduces the same failing
  operation sequence on the same code, Python version, and Hypothesis version.
- `--examples <int>` controls Hypothesis's `max_examples` budget (default `60`;
  must be `>= 1`). Note that `ExplorationMetrics.runs` counts all observed
  state-machine teardowns (including shrinking/replay instances) and may differ
  from `--examples`.
- `--steps <int>` controls the state-machine step budget (`stateful_step_count`)
  per generated example (default `25`; must be `>= 1`), which is distinct from
  the `--examples` count and the total observed steps aggregated across runs in
  `ExplorationMetrics`.
- For portable reproduction across versions or comparing a buggy trace against
  the fixed scenario, save a failure artifact with `--artifact` and use
  `invariantforge replay`.

### Machine-readable JSON output

```bash
invariantforge run idempotent_payment --seed 42 --examples 10 --steps 25 --json
```

With `--json`, `invariantforge run` emits valid JSON only to `stdout`
containing the scenario name, pass/fail status (`passed` and `status`),
exploration `settings` (`seed`, `examples`, and `steps`), failure information
(`failure`, or `null` when passing), exploration `metrics`, and
`artifact_path` when an artifact was written. Errors and diagnostics are sent
to `stderr`.

### CLI exit codes

- `0`: Scenario run or replay passed, or `scenarios` succeeded.
- `1`: Scenario run or replay detected an invariant failure.
- `2`: Unknown scenario, invalid arguments, unreadable/unwritable artifact,
  malformed JSON, or unexpected runtime error.

> Note: `double_charge.json` is a generated demo artifact and is not required to
> run the test suite.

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
pytest -v tests/test_sequence_generation.py
pytest -v tests/test_exploration_metrics.py
pytest -v tests/test_coverage_guidance.py
pytest -v tests/test_negative_probes.py
pytest -v tests/test_artifacts.py
```

## Example: Inspecting a Bug Discovery Report Programmatically

```python
from invariantforge.scenarios import buggy_timeout_payment_scenario, run_scenario

result = run_scenario(buggy_timeout_payment_scenario())
assert not result.passed
assert result.failure_report is not None
print(result.failure_report.format_report())
if result.metrics is not None:
    print(result.metrics.format_summary())
```

## Current Limitations

- Built-in CLI scenarios run against in-memory Python models (a reusable stdlib HTTP adapter and loopback integration are provided in `src/invariantforge/http_adapter.py` and `examples/http_api_domain.py`; authentication frameworks, external databases, and live network fault proxies are not built in).
- Multi-threaded concurrency testing (`invariantforge.concurrency`) synchronizes worker start via `threading.Barrier` but relies on OS/Python scheduling; deterministic interleaving and schedule shrinking (`invariantforge.scheduler`, `invariantforge.shrinking`) apply only to explicitly instrumented cooperative yield points.
- The built-in CLI (`scenarios`, `run`, `replay`) and JSON artifact deserializer currently target the reference e-commerce scenarios; custom domains and opt-in concurrency/linearizability/scheduling layers run programmatically.
