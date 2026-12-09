# Cooperative Schedule Shrinking Guide

When [cooperative interleaving exploration](cooperative-scheduling.md) discovers
a failing `Schedule`, the counterexample often includes irrelevant prefix or
suffix operations (such as read-only audits or unrelated workers) that happened
to execute before the actual race.

InvariantForge provides an opt-in, generic schedule shrinker at
[src/invariantforge/shrinking.py](../src/invariantforge/shrinking.py) that
reduces a failing cooperative `Schedule` to a smaller valid schedule reproducing
the same failure, without modifying `Schedule`, `SystemAdapter`, or Phase 11's
strict replay semantics.

## Run the Shrinking Example & Tests

From the repository root:

```bash
.venv/bin/python examples/cooperative_counter_domain.py
.venv/bin/pytest -v tests/test_schedule_shrinking.py
```

Stage 5 of [examples/cooperative_counter_domain.py](../examples/cooperative_counter_domain.py)
discovers an 8-decision lost-update schedule on a 4-operation workload
(`audit_pre`, `inc_a`, `inc_b`, `audit_post`), shrinks it down to a 6-decision
1-minimal schedule (`inc_a`, `inc_b` only), and confirms the exact same
`counter_no_lost_update` violation via strict replay.

## Shrinker API (`invariantforge.shrinking`)

| Symbol | Purpose |
| --- | --- |
| `shrink_schedule(operations, schedule, ...)` | Minimizes a failing `Schedule` via delta-debugging chunk removal, returning `ShrinkResult`. |
| `shrink_failure_result(operations, failure_result, ...)` | Convenience wrapper accepting a `ScheduleExecutionResult` (such as `exploration.first_failure`). |
| `FailureSignature` / `failure_signature(result)` | Captures `(status, primary_invariant, linearizability_status)` to preserve failure identity. |
| `match_failure_signature(sig)` | Default predicate requiring an exact `FailureSignature` match. |
| `match_invariant(name)` | Matches `ScheduleStatus.INVARIANT_FAILED` runs containing violation `name`. |
| `match_non_linearizable()` | Matches runs proven `LinearizabilityStatus.NON_LINEARIZABLE`. |
| `match_status(status)` | Matches a specific terminal failure status (e.g., `DEADLOCKED`, `WORKER_ERROR`). |
| `ShrinkResult` | Structured result reporting `original_schedule`, `reduced_schedule`, lengths, `candidates_tested`, `failure_preserved`, `is_local_minimum`, `complete`, `incomplete_reason`, and replay results. |

### Usage Example

```python
from invariantforge.scheduler import explore_schedules, replay_schedule
from invariantforge.shrinking import match_invariant, shrink_failure_result

exploration = explore_schedules(
    workload,
    create_state=MyState,
    create_adapter=MyCooperativeAdapter,
    invariants=(check_my_invariant,),
    check_invariants_each_step=True,
)
assert exploration.first_failure is not None

shrunk = shrink_failure_result(
    workload,
    exploration.first_failure,
    create_state=MyState,
    create_adapter=MyCooperativeAdapter,
    invariants=(check_my_invariant,),
    check_invariants_each_step=True,
    failure_predicate=match_invariant("my_invariant"),
    max_candidates=128,
)
print(shrunk.format_summary())

# Verify reduced schedule with Phase 11 strict replay:
replayed = replay_schedule(
    workload,
    shrunk.reduced_schedule,
    create_state=MyState,
    create_adapter=MyCooperativeAdapter,
    invariants=(check_my_invariant,),
    check_invariants_each_step=True,
)
assert not replayed.passed
```

To persist a minimized failing schedule as a portable v1.0 JSON file and replay
it later, pass `shrunk` to `counterexample_from_shrink_result()` (see
[docs/counterexample-artifacts.md](counterexample-artifacts.md)).

## Failure Predicates & Preserving Failure Identity

Shrinking can accidentally turn one bug into a completely different failure
(for example, removing a setup operation so a later step triggers a different
invariant or crashes). To prevent failure drift:

- When `failure_predicate` is omitted, `shrink_schedule()` extracts
  `FailureSignature(status, primary_invariant, linearizability_status)` from
  the original failing run and accepts a reduced candidate **only** when it
  produces the exact same `FailureSignature`.
- Callers can pass `match_invariant(...)`, `match_non_linearizable()`,
  `match_status(...)`, or any custom
  `Callable[[ScheduleExecutionResult], bool]` when finer control is needed.
- **Strict invalid-schedule guard**: Candidates that fail with
  `ScheduleStatus.INVALID_SCHEDULE` are **always** rejected before evaluating
  `failure_predicate` — the shrinker never repairs or substitutes invalid
  decisions.
- If the original schedule does not reproduce the target failure (e.g., passes,
  is `INVALID_SCHEDULE`, or fails `failure_predicate`), `shrink_schedule()`
  returns immediately with `failure_preserved=False`, `candidates_tested=0`,
  and the original schedule unchanged.

## Strict Replay & Fresh Execution Requirements

Every baseline check and every candidate schedule runs through Phase 11's
strict `replay_schedule()`, calling `create_state()` and `create_adapter()`
fresh each time. Already-consumed cooperative generators and mutated states
from earlier candidates are never reused.

## Shrinking Algorithm, Budgets & Local vs. Global Minimality

`shrink_schedule()` uses deterministic delta-debugging chunk removal over
`Schedule.decisions`:

1. Starts at `chunk_size = max(1, len(current) // 2)` and tries removing
   contiguous decision chunks, deduplicating candidates in `seen_candidates`.
2. When a candidate is valid and satisfies the failure predicate, it becomes
   the new `current` schedule and shrinking continues from the reduced length.
3. When no chunk of size `chunk_size` can be removed, `chunk_size` halves until
   reaching `chunk_size = 1` (single-decision removal).
4. Stops when a full `chunk_size = 1` pass finds no reduction or when
   `candidates_tested` reaches `max_candidates` (default `128`).

**Local minimality vs. globally shortest schedule**:
- `is_local_minimum=True` and `complete=True` mean the reduced schedule is
  **1-minimal** (no single scheduling decision can be removed while remaining
  valid and reproducing the target failure) and shrinking finished without
  hitting `max_candidates`.
- Delta debugging does **not** prove a globally shortest schedule: removing two
  non-contiguous decisions simultaneously or reordering decisions might produce
  an even shorter failing schedule.
- When `max_candidates` is reached early, `complete=False`,
  `is_local_minimum=False`, and `incomplete_reason` reports the budget limit.

## Limitations

- **Strict fixed-workload replay**: Because `shrink_schedule()` replays every
  candidate strictly against the exact same `operations` workload without
  dropping operations behind the scenes, end-of-schedule checks
  (`check_invariants_each_step=False`) require every operation in `operations`
  to complete. In that mode, removing an operation's decisions causes
  `INVALID_SCHEDULE` unless the failure triggers mid-schedule (such as
  `check_invariants_each_step=True` or `WORKER_ERROR`) or removes redundant
  cooperative yield/retry steps within an operation.
- **Deterministic cooperative adapters only**: Shrinking assumes deterministic
  adapter code; non-deterministic adapters will produce unstable replay results.
