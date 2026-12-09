# Generic Portable Counterexample Artifacts Guide

When [cooperative interleaving exploration](cooperative-scheduling.md) and
[schedule shrinking](cooperative-schedule-shrinking.md) discover a minimal
failing schedule, you often want to save that counterexample as a portable JSON
file for bug reports, CI regression checks, or local debugging.

InvariantForge provides an opt-in, domain-agnostic artifact module at
[src/invariantforge/counterexample.py](../src/invariantforge/counterexample.py)
using only Python's standard library and existing scheduler/shrinking types.

## Run the Artifact Example & Tests

From the repository root:

```bash
.venv/bin/python examples/counterexample_artifact_domain.py
.venv/bin/pytest -v tests/test_counterexample_artifacts.py
```

[examples/counterexample_artifact_domain.py](../examples/counterexample_artifact_domain.py)
models a **Single-Use Voucher Redemption** cooperative domain and runs four
stages:

1. Explores a 3-operation workload and shrinks a 6-decision double-redemption
   schedule down to 4 decisions.
2. Captures a v1.0 portable JSON artifact via
   `counterexample_from_shrink_result()` and persists/reloads it via
   `save_counterexample_artifact()` and `load_counterexample_artifact()`.
3. Strictly replays the loaded artifact against the compatible buggy adapter
   via `replay_counterexample_artifact()`, confirming `signature_preserved=True`.
4. Demonstrates the compatibility boundary when replaying against a locked
   adapter with different yield/blocking behavior (`INVALID_SCHEDULE`), then
   exhaustively verifies the fixed adapter passes all 50 reachable schedules.

## Schema (`schema_version: "1.0"`)

A `CounterexampleArtifact` serializes strictly to plain JSON with exact keys:

| Field | Type | Description |
| --- | --- | --- |
| `schema_version` | `str` (`"1.0"`) | Format version validated strictly on load. |
| `adapter_id` | `str` | Caller-chosen identifier for the target adapter/domain version. |
| `operation_ids` | `list[str]` | Unique scheduler `op_id`s for the workload; every scheduled decision must belong to this set. |
| `schedule` | `{"decisions": list[str]}` | Replayable `Schedule` (minimized schedule when captured from `ShrinkResult`). |
| `original_schedule` | `{"decisions": list[str]} \| null` | Unshrunk failing `Schedule` when captured from `ShrinkResult`. |
| `shrinking_summary` | `dict \| null` | Length reduction, `candidates_tested`, `is_local_minimum`, `complete`, and `incomplete_reason` when shrunk. |
| `failure_status` | `str \| null` | Terminal failure `ScheduleStatus` (`INVARIANT_FAILED`, `DEADLOCKED`, `STEP_LIMIT_EXCEEDED`, `WORKER_ERROR`). |
| `failure_signature` | `dict \| null` | `FailureSignature` (`status`, `primary_invariant`, `linearizability_status`). |
| `failure_message` | `str \| null` | Concise human-readable failure message. |
| `metadata` | `dict` | Optional user-provided plain JSON primitives (`None`, `bool`, `int`, finite `float`, `str`, `list`, `dict`). |

**What the artifact intentionally omits**:
- No domain-specific state snapshots or business logic.
- No pickled Python objects, class paths, or executable code.
- No automatic dynamic instantiation of adapters or operations from `adapter_id`
  or `operation_ids`.

## Capture, Save, Load & Replay API

```python
from invariantforge.counterexample import (
    counterexample_from_shrink_result,
    load_counterexample_artifact,
    replay_counterexample_artifact,
    save_counterexample_artifact,
)

artifact = counterexample_from_shrink_result(
    shrink_result,
    adapter_id="voucher_redemption.cooperative.v1",
    operations=workload,
    metadata={"workload": "audit_plus_two_redemptions"},
)
save_counterexample_artifact(artifact, "voucher_counterexample.json")

loaded = load_counterexample_artifact("voucher_counterexample.json")
replayed = replay_counterexample_artifact(
    loaded,
    workload,
    create_state=VoucherState,
    create_adapter=UnsafeVoucherAdapter,
    expected_adapter_id="voucher_redemption.cooperative.v1",
    invariants=(check_voucher_single_use,),
    check_invariants_each_step=True,
)
assert loaded.matches_failure_signature(replayed)
```

Use `counterexample_from_execution_result(...)` when capturing directly from a
failing `ScheduleExecutionResult` without shrinking, and pass
`use_original_schedule=True` to `replay_counterexample_artifact(...)` to replay
the pre-shrinking schedule when present.

## What This Artifact Cannot Guarantee

- **No OS thread or external HTTP exact replay**: Portable counterexample
  artifacts replay cooperative `Schedule` decisions at explicit yield points
  only. They do **not** capture or replay OS thread scheduling
  (`invariantforge.concurrency`) or live external HTTP/database behavior
  (`invariantforge.http_adapter`).
- **No replay across incompatible adapter versions**: If an adapter changes its
  operation IDs, yield points, or blocking semantics (for example, adding a
  cooperative lock that blocks a previously runnable step), strict replay
  either raises `ValueError` (on `expected_adapter_id` or `operation_ids`
  mismatch) or returns `ScheduleStatus.INVALID_SCHEDULE` cleanly rather than
  silently altering the schedule.
- **Explicit replay wiring required**: Callers must supply the matching
  `operations`, `create_state`, `create_adapter`, `invariants`, and optional
  `linearizability_spec` explicitly at replay time.
