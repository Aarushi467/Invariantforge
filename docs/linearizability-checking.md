# Generic Linearizability Checking Guide

Simple state invariants (`balance >= 0`) and order-independent conservation
sums catch many races, but **non-commutative concurrent operations** (such as
concurrent `Put`/`Get`/`CompareAndSwap` on the same key) can violate
correctness even when the final state looks valid.

InvariantForge provides an opt-in, stdlib-only history-based linearizability
checker at [src/invariantforge/linearizability.py](../src/invariantforge/linearizability.py)
that reuses any existing `SystemAdapter` as a pure sequential reference
specification without modifying `SystemAdapter` or `OperationResult`.

## Run the Reference KV/CAS Example & Tests

From the repository root:

```bash
.venv/bin/python examples/linearizability_cas_domain.py
.venv/bin/python examples/linearizability_cas_domain.py --seed 42
```

To run the linearizability test suite:

```bash
.venv/bin/pytest -v tests/test_linearizability.py
```

[examples/linearizability_cas_domain.py](../examples/linearizability_cas_domain.py)
models a **Key-Value Register with Compare-And-Swap (`CAS`)** and runs four
stages:

1. **Direct double-CAS history check**: Proves a history where two concurrent
   `CompareAndSwap("k", 0, ...)` operations both claim `SUCCEEDED` is
   `NON_LINEARIZABLE`.
2. **Concurrent unlocked CAS discovery**: `run_concurrent_trials()` paired with
   `make_linearizability_invariant()` discovers a non-linearizable race on an
   unlocked check-then-act CAS adapter.
3. **Concurrent locked CAS & witness**: Runs seeded concurrent trials on the
   locked adapter and emits a concrete `LINEARIZABLE` witness sequence
   (`linearization_order`).
4. **Repeated concurrent plan replay**: Replays the exact failing plan against
   fresh unlocked (fails with `linearizability`) and locked (passes all
   attempts) adapters.

## What Linearizability Means Here

A concurrent history of operations is **linearizable** (Herlihy & Wing) with
respect to a sequential reference specification if there exists a sequential
execution of those operations such that:

1. **Sequential validity**: Every completed operation produces an outcome
   matching the reference specification (`spec_adapter.execute(...)`) under
   `result_matcher`.
2. **Real-time precedence**: Whenever operation `A` finished strictly before
   operation `B` was invoked (`A.response_tick is not None and A.response_tick < B.invoke_tick`),
   `A` must appear before `B` in the sequential execution.

Operations whose intervals overlap (`[invoke_tick, response_tick]`) may be
ordered in any way consistent with the reference specification. The checker
never assumes `worker_id` order is the true execution order.

## Real-Time Precedence & Phase 9 History Extraction

- `ConcurrentEngine` records `WorkerOutcome.invoke_seq` and `response_seq`
  using **one single engine-wide monotonic sequence counter** (separate from
  the per-step `start_order` / `finish_order` counters).
- `events_from_concurrent_history(history)` uses `(invoke_seq, response_seq)`
  whenever all invoked worker outcomes carry them, and otherwise falls back to
  sound step-level intervals `(step * 2, step * 2 + 1)` where all operations in
  step `s` strictly precede step `s + 1` and operations inside the same
  `ConcurrentBatch` overlap.
- Workers that failed at the start barrier (`BrokenBarrierError`) before
  invoking `adapter.execute()` are omitted because they never entered the SUT.

## Reference Specification & Result Matching

- **Reference specification**: Pass a deterministic, pure in-memory
  `SystemAdapter[StateT, OpT]` (`snapshot`, `execute`, `fingerprint`).
  `check_linearizability()` clones `spec_adapter.snapshot(state)` before every
  candidate transition so failed branches never leak state mutations.
- **Result matching (`result_matcher`)**:
  - `default_result_matcher` compares `observed.executed == expected.executed`
    and `observed.outcome == expected.outcome`.
  - When operations return semantic values in `OperationResult.details` (such
    as `Get` returning `details["value"]` or `CAS_MISMATCH` returning
    `details["actual"]`), supply a custom `ResultMatcher` that compares those
    semantic fields while ignoring incidental metadata (messages, timestamps,
    status codes).

## Incomplete & Timed-Out Operations

Following Herlihy & Wing semantics, operations without a confirmed result
(`result is None`) are handled explicitly in two cases:

- **Pending / timed-out** (`response_tick is None`, `result is None`): Never
  completed, so it never strictly precedes any other event. In the search, it
  may either have **had no effect** (omitted from the witness) or **taken
  effect** at any valid point after its `invoke_tick` (applied to the reference
  state without return-value matching, included in the witness).
- **Indeterminate completion** (`response_tick is not None`, `result is None`,
  e.g., an unhandled worker exception after invoking): Its effect, if any, must
  have occurred at or before `response_tick`; it may either be omitted (no
  effect) or applied before any event invoked after `response_tick`.

## Search Complexity, Memoization & `INCONCLUSIVE` Semantics

- Linearizability checking is NP-complete in concurrency width in the worst
  case.
- `check_linearizability()` prunes equivalent search branches by memoizing
  proven dead-end `(remaining_mask, spec_adapter.fingerprint(state))` states
  and searches ready events in deterministic `event_id` order so the returned
  `linearization_order` witness is stable and independent of input list order.
- A finite `max_search_states` budget (default `10_000`) bounds runtime:
  - `LINEARIZABLE`: A concrete valid witness `linearization_order` was found.
  - `NON_LINEARIZABLE`: Search completed exhaustively with no valid
    linearization.
  - `INCONCLUSIVE`: `max_search_states` was exhausted before proving either
    verdict. `check_linearizability()` **never** falsely reports
    `NON_LINEARIZABLE` on budget exhaustion, and
    `make_linearizability_invariant(..., fail_on_inconclusive=False)` defaults
    to not failing on `INCONCLUSIVE`.

## Limitations & Scope Boundary

- **External HTTP / database services**: Always pair an external SUT with a
  lightweight, deterministic in-memory sequential `SystemAdapter` as its
  reference specification — do **not** use a live HTTP or database adapter as
  its own correctness oracle.
- **Large concurrency widths**: Wide batches with many distinct non-commutative
  states may hit `max_search_states` and return `INCONCLUSIVE`. Keep concurrent
  batches focused (e.g., 2–6 operations) or refine `fingerprint()` to collapse
  irrelevant state fields.
- **Cooperative controlled interleaving**: `ConcurrentEngine` execution in
  `concurrency.py` remains OS-scheduled; for deterministic cooperative
  interleaving exploration and exact-schedule replay with built-in
  `LinearizabilityEvent` integration, use `invariantforge.scheduler` (see
  [docs/cooperative-scheduling.md](cooperative-scheduling.md)).
