# Concurrency & Race-Condition Testing Guide

Sequential stateful testing (`InvariantEngine` and `InvariantStateMachine`)
excels at finding business-logic, retry, and lifecycle bugs, but cannot expose
multi-threaded check-then-act (TOCTOU) over-allocation or lost-update races.

InvariantForge provides an opt-in, stdlib-only concurrency testing layer at
[src/invariantforge/concurrency.py](../src/invariantforge/concurrency.py) that
reuses the existing `SystemAdapter`, `OperationResult`, `InvariantCheck`, and
`InvariantViolation` contracts with zero domain or HTTP dependencies.

## Run the Reference Concurrency Example & Tests

From the repository root:

```bash
.venv/bin/python examples/concurrency_race_domain.py
.venv/bin/python examples/concurrency_race_domain.py --seed 42
```

To run the concurrency test suite:

```bash
.venv/bin/pytest -v tests/test_concurrency.py
```

[examples/concurrency_race_domain.py](../examples/concurrency_race_domain.py)
implements an independent **Event Seat-Pool Allocator** (`CreatePool`,
`ClaimSeats`, `ReleaseClaim`) and executes four stages:

1. **Sequential baseline (buggy unlocked adapter)**: Passes completely under
   `InvariantEngine`, demonstrating why sequential testing misses the race.
2. **Concurrent race discovery**: `run_concurrent_trials()` runs seeded plans
   combining sequential setup (`CreatePool`) with barrier-synchronized
   `ConcurrentBatch` bursts of `ClaimSeats`, discovering over-allocation and
   lost-update counter drift on the unlocked adapter.
3. **Repeated concurrent plan replay**: `replay_concurrent_plan()` performs
   exact-plan replay of the captured failing plan across repeated OS-scheduled
   attempts against a fresh unlocked adapter (reproduces failure) and a fixed
   locked adapter (passes all attempts).
4. **Synchronized concurrent exploration**: `run_concurrent_trials()` confirms
   the locked adapter passes every seeded concurrent trial.

## Core Concepts (`invariantforge.concurrency`)

| Primitive | Purpose |
| --- | --- |
| `ConcurrentBatch(operations, label=...)` | Declarative burst of `>= 2` operations released simultaneously across worker threads via `threading.Barrier`. |
| `ConcurrentEngine` | Executes mixed sequential (`OpT`) and concurrent (`ConcurrentBatch[OpT]`) steps on any `SystemAdapter`, joins worker threads up to a shared `worker_timeout_seconds` deadline, captures barrier timeouts, worker timeouts/deadlocks, and unhandled exceptions, enforces rejected-operation immutability on sequential steps, and evaluates invariants after every step. |
| `HistoryInvariantCheck` | Optional `(state, step_history) -> InvariantViolation \| None` check inspecting both final state and recorded `worker_outcomes` (for order-independent conservation checks or custom linearizability-aware oracles). |
| `run_concurrent_trials(...)` | Runs repeated fresh trials using either a fixed plan or a seeded `plan_factory(rng)`, returning `ConcurrentTestResult` and a JSON-serializable `ConcurrentFailureReport`. |
| `replay_concurrent_plan(...)` | Performs exact-plan replay of a captured failing `plan` across repeated `attempts` to verify reproduction against a buggy system and confirm a synchronization fix. |

## Scheduling, Replay, Timeout & History Semantics

Understanding what `invariantforge.concurrency` guarantees — and what it does
not — is essential for writing reliable concurrency tests:

### Scheduling & Exact-Plan Replay

- **Synchronized start only**: `threading.Barrier` synchronizes worker start
  only. There is **no** controlled OS thread scheduler in `concurrency.py`;
  the OS and Python runtime (including the GIL) govern the actual interleaving.
  For single-threaded deterministic interleaving and exact-schedule replay on
  cooperatively instrumented Python adapters, see
  [docs/cooperative-scheduling.md](cooperative-scheduling.md).
- **Seeded plans vs. execution order**: Seeded plan generation (`seed=...`
  with `plan_factory(rng)`) is deterministic, whereas concurrent execution
  order across threads is **not** guaranteed deterministic.
- **Exact-plan replay**: `replay_concurrent_plan()` repeats the exact operation
  plan (sequential operations and `ConcurrentBatch` groups) across fresh
  OS-scheduled attempts; it does **not** replay a captured thread schedule.
- **CPython GIL note**: Pure in-memory Python critical sections with zero I/O,
  locks, or yields may rarely preempt within a single GIL switch interval.
  Barrier contention is most effective against realistic I/O, network/HTTP,
  database, or yielding critical sections.

### Barrier Timeouts vs. Worker Timeouts

- **`barrier_timeout_seconds` (default `5.0`)**: Bounds only waiting at the
  start barrier. Failure reports `barrier_timeout`.
- **`worker_timeout_seconds` (default `30.0`, or `None` to disable)**: Enforces
  **one shared monotonic deadline** for joining all worker threads in a
  `ConcurrentBatch` (not a fresh full timeout per worker). If any worker
  remains alive after the deadline, the engine records
  `worker_timeout_or_deadlock`.
- **Daemon threads & lingering work limitation**: Worker threads are created as
  `daemon=True` so timed-out workers cannot block process exit. However,
  Python cannot safely cancel or forcibly terminate a running thread: a
  timed-out adapter call is **not** cancelled and may continue executing and
  affecting shared memory or external systems in the background.

### History Invariant Ordering (`HistoryInvariantCheck`)

- `ConcurrentStepEntry.worker_outcomes` is ordered by `worker_id` (`0..N-1`).
- `WorkerOutcome.start_order` and `finish_order` record harness-observed order
  around `adapter.execute()`, **not** the SUT's internal commit or
  linearization order.
- `WorkerOutcome.invoke_seq` and `response_seq` record invocation and response
  boundaries from a single engine-wide monotonic sequence counter for real-time
  precedence extraction.
- A plain `HistoryInvariantCheck` must **not** assume `worker_outcomes`
  represents a valid serialized history for non-commutative concurrent
  operations. Use order-independent checks (such as total-sum conservation or
  disjoint keys) or plug in InvariantForge's opt-in history-based
  linearizability checker (`invariantforge.linearizability`, see
  [docs/linearizability-checking.md](linearizability-checking.md)).

## Testing External HTTP / Network Services Concurrently

When testing an external service (such as an HTTP API built on
`BaseHttpApiAdapter`) where multiple worker threads should not mutate the same
client-side Python state object concurrently:

1. Pass `isolate_worker_state=True` to `ConcurrentEngine`,
   `run_concurrent_trials()`, or `replay_concurrent_plan()` so each worker
   receives an isolated `adapter.snapshot(state)` before entering the barrier.
2. Pass a `sync_state` callback to refresh the canonical observed state from
   the remote service after workers join and before invariants run.

See `test_concurrent_engine_integrates_with_base_http_api_adapter` in
[tests/test_concurrency.py](../tests/test_concurrency.py) for a complete
working example against a live loopback HTTP server.
