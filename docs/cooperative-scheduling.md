# Cooperative Controlled Interleaving Scheduler Guide

Phase 9's multi-threaded `ConcurrentEngine` relies on the OS and Python runtime
to schedule threads after a synchronized start barrier. To systematically
explore and **exactly replay** operation interleavings without thread timing or
sleep hacks, InvariantForge provides an opt-in, stdlib-only **Cooperative
Controlled Interleaving Scheduler** at
[src/invariantforge/scheduler.py](../src/invariantforge/scheduler.py).

## Run the Controlled Lost-Update Example & Tests

From the repository root:

```bash
.venv/bin/python examples/cooperative_counter_domain.py
```

To run the focused scheduler test suite:

```bash
.venv/bin/pytest -v tests/test_cooperative_scheduler.py
```

[examples/cooperative_counter_domain.py](../examples/cooperative_counter_domain.py)
models a shared counter with **zero OS threads and zero `time.sleep()` calls**,
running five stages:

1. **Unsafe counter exploration**: Explores cooperative interleavings of two
   `Increment` operations that yield at `"after_read"` and `"after_compute"`,
   immediately exposing a lost-update schedule (violating both the final-sum
   invariant and Phase 10 linearizability).
2. **Exact schedule replay**: Serializes the failing `Schedule` to JSON and
   replays it with `replay_schedule()`, reproducing the exact same trace,
   final state, and failure.
3. **Invalid schedule detection**: Supplies a schedule that selects an already
   completed operation and verifies `ScheduleStatus.INVALID_SCHEDULE` with the
   exact `invalid_decision_index` and reason.
4. **Safe cooperative-lock exploration**: Explores all 6 reachable schedules of
   a cooperatively locked counter (`complete=True`, `passed=True`, every
   schedule proven `LINEARIZABLE`).
5. **Schedule shrinking & minimized replay**: Discovers an 8-decision failing
   schedule on a 4-operation workload and shrinks it to a 6-decision 1-minimal
   counterexample via `invariantforge.shrinking` (see
   [docs/cooperative-schedule-shrinking.md](cooperative-schedule-shrinking.md)).

## Cooperative Execution Protocol

Cooperative operations use Python-native generators (`CooperativeProgram`):

- Implement the opt-in `CooperativeAdapter[StateT, OpT]` protocol (extending
  `SystemAdapter[StateT, OpT]`) by adding
  `execute_cooperative(self, state, operation) -> CooperativeProgram`.
- Inside `execute_cooperative(...)`:
  - Perform a deterministic segment of work.
  - Pause control by yielding either a `YieldPoint(label=...)` or a plain
    non-empty string label (e.g., `yield "after_read"`).
  - Optionally gate resumability with `YieldPoint(label="wait_lock", blocked_reason=..., can_resume=lambda: ...)` so the scheduler knows when an operation is blocked (and can detect `ScheduleStatus.DEADLOCKED` when no unfinished operations are runnable).
  - Complete by returning an `OperationResult`.
- Sequential `execute(self, state, operation)` can delegate directly to
  `run_cooperative_to_completion(self.execute_cooperative(state, operation))`.

```python
def execute_cooperative(self, state: CounterState, operation: Increment) -> CooperativeProgram:
    observed = state.value
    yield YieldPoint("after_read")
    computed = observed + operation.delta
    yield YieldPoint("after_compute")
    state.value = computed
    return OperationResult(
        executed=True,
        outcome=CounterOutcome.SUCCEEDED,
        message=f"Wrote {computed}",
        details={"new_value": computed},
    )
```

## Schedule Format & Exact Replay

- A `Schedule` stores `decisions: tuple[str, ...]` — the exact ordered sequence
  of stable `op_id`s selected at each scheduling step — and round-trips cleanly
  via `Schedule.to_dict()` and `Schedule.from_dict(...)`.
- `run_schedule(...)` and `replay_schedule(...)` execute the supplied schedule
  **strictly** without substituting or skipping decisions:
  - Unknown `op_id`, already-completed `op_id`, or currently blocked
    (`can_resume() == False`) `op_id` → immediately halts with
    `ScheduleStatus.INVALID_SCHEDULE`, recording `invalid_decision_index` and
    `invalid_reason`.
  - Truncated schedule (ends while runnable operations remain) or extra
    decisions after completion → `ScheduleStatus.INVALID_SCHEDULE`.
  - Unfinished operations remaining with zero runnable operations →
    `ScheduleStatus.DEADLOCKED` (`cooperative_deadlock` violation).
  - Assuming deterministic adapter code, the same initial state, operations,
    and `Schedule` produce the exact same trace, outcomes, fingerprint, and
    final state on every replay.

## Bounded Exploration & Completeness Semantics

`explore_schedules(...)` uses iterative LIFO prefix-DFS (no recursion limits)
to explore distinct valid schedules within explicit bounds:

- `max_schedules`: Maximum distinct schedules to execute (default `256`).
- `max_steps`: Maximum scheduling decisions per schedule (default `64`; hitting
  this returns `ScheduleStatus.STEP_LIMIT_EXCEEDED`).
- `stop_on_first_failure`: Stop on the first failing/deadlocked schedule
  (default `True`).
- `seed`: Optional integer seed for deterministic randomized branch ordering
  under tight budgets (when `None`, explores in deterministic `op_id` order).

**Honest completeness reporting**: `ExplorationResult.complete` is `True` **only**
when every reachable branch prefix finished without hitting `max_schedules`,
hitting `max_steps`, or stopping early on a failure. Otherwise `complete` is
`False` and `incomplete_reason` explains why exploration was bounded.

## Comparison with Phase 9 Threaded Concurrency & Phase 10 Linearizability

| Layer | Module | Execution Model | Best For |
| --- | --- | --- | --- |
| Threaded concurrency (Phase 9) | `invariantforge.concurrency` | Real OS threads + `threading.Barrier` | Black-box services, live HTTP/DB APIs, uninstrumented code with I/O |
| Linearizability checker (Phase 10) | `invariantforge.linearizability` | Deterministic Wing & Gong history search | Validating non-commutative concurrent histories against a sequential spec |
| Cooperative scheduler (Phase 11) | `invariantforge.scheduler` | Single-threaded deterministic generator stepping | Systematic interleaving search, deadlock detection, and **exact schedule replay** on instrumented Python models |

Every `ScheduleExecutionResult` automatically emits `linearizability_events`
(`tuple[LinearizabilityEvent[OpT], ...]`) using exact logical invocation and
response ticks. Passing `linearizability_spec` (and optional `result_matcher`)
to `run_schedule()`, `replay_schedule()`, or `explore_schedules()` invokes
Phase 10's `check_linearizability()` directly without a competing history model.

## Limitations

- **Explicit cooperative yield points only**: The scheduler controls
  interleaving **only** at `yield` boundaries written into a
  `CooperativeAdapter`. It cannot deterministically schedule arbitrary OS
  threads, uninstrumented Python code, C extensions, or external HTTP/database
  processes.
- **No partial-order reduction (POR) yet**: Exploration enumerates all distinct
  valid schedules within `max_schedules` / `max_steps`; large workloads with
  many operations and yield points grow combinatorially and should use explicit
  bounds or seeded sampling.
