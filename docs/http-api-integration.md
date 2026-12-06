# HTTP API Integration Guide

InvariantForge's generic core (`adapter`, `metrics`, `runner`, and `engine`)
has zero HTTP or e-commerce dependencies. This guide explains how
[examples/http_api_domain.py](../examples/http_api_domain.py) drives a real
local HTTP service through the existing generic `SystemAdapter` and
`InvariantStateMachine` contracts.

## Run the Reference Example

From the repository root:

```bash
.venv/bin/python examples/http_api_domain.py
```

Or pass an explicit seed:

```bash
.venv/bin/python examples/http_api_domain.py --seed 42
```

The script runs three stages using Python's standard library (`http.server` and
`http.client`) with zero extra dependencies:

1. **Passing HTTP exploration**: Exercises a healthy local loopback server
   (`127.0.0.1:0`) across `POST /resources`, `POST /resources/{id}/consume`
   (with `Idempotency-Key`), `POST /resources/{id}/archive`, and
   `GET /resources/{id}`, reporting `ExplorationMetrics` and custom milestones.
2. **Bug discovery & shrinking**: Runs the same state machine against a server
   configured with `ignore_idempotency_key_bug=True`, automatically discovering
   and shrinking a 3-step non-idempotent retry violation
   (`CreateResource` -> `ConsumeQuota` -> duplicate `ConsumeQuota` with the
   same `Idempotency-Key`).
3. **Deterministic HTTP replay**: Replays the exact captured operation sequence
   against fresh buggy (fails) and fixed (passes) HTTP servers.

## How the Generic Runner Interacts with HTTP

```text
Hypothesis (run_stateful_test)
   │
   ▼
HttpApiStateMachine (InvariantStateMachine)
   ├── create_engine()  ──► reset remote service (POST /_reset) or start ephemeral server
   ├── @rule methods    ──► self.execute(CreateResource | ConsumeQuota | ArchiveResource | GetResource)
   ├── @invariant()     ──► self.engine.assert_invariants() against observed HttpApiState
   └── teardown()       ──► record transition metrics + stop any owned server
   │
   ▼
HttpApiAdapter (SystemAdapter)
   └── http.client.HTTPConnection ──► real HTTP requests to LocalQuotaHttpServer
```

- **No direct server mutation**: `HttpApiAdapter` never touches server Python
  attributes. Every write, read, and state observation (`GET /resources`) goes
  over real loopback HTTP connections.
- **Observed state + reference oracle (`HttpApiState`)**: The adapter stores
  what the server reports (`observed_resources`), what the client expects for
  accepted idempotent calls (`expected_resources`), and the most recent
  single-resource `GET` (`last_get_snapshot`), allowing three invariants to run
  after every step:
  1. `check_quota_within_bounds`: `quota_limit > 0`, `0 <= used <= quota_limit`,
     and `version >= 1`.
  2. `check_observed_matches_expected_oracle`: server state matches the
     idempotent client oracle (catches duplicate consumption on retries).
  3. `check_read_your_writes_consistency`: `GET /resources/{id}` agrees with
     both `observed_resources` and `expected_resources`.

## Separating Transport Errors, API Rejections, and Successes

`HttpApiOutcome` separates failures by layer so metrics and invariant checks
remain accurate:

| Outcome | Trigger | `executed` | State handling |
| --- | --- | --- | --- |
| `SUCCEEDED` | HTTP `200`/`201` fresh mutation or `GET` | `True` | Updates `observed_resources` and reference oracle |
| `IDEMPOTENT_REPLAY` | HTTP `200` with `idempotent_replay: true` | `True` | Updates `observed_resources`; oracle expects no duplicate mutation |
| `PRECONDITION_FAILED` | HTTP `400` malformed/invalid request | `False` | Refreshes `observed_resources` without updating oracle |
| `API_REJECTED` | HTTP `404`/`409`/`422` domain rejection | `False` | Refreshes `observed_resources` without updating oracle |
| `TRANSPORT_ERROR` | Connection refused, timeout, socket error, or non-JSON body | `False` | Leaves `HttpApiState` untouched |

Refreshing `observed_resources` on `4xx` API rejections ensures that if a buggy
HTTP endpoint returns `4xx` while still mutating server state, `InvariantEngine`
automatically detects `rejected_operation_no_state_mutation`. Leaving state
untouched on `TRANSPORT_ERROR` keeps network/availability errors clearly
distinct from rejected-operation state mutations.

## Deterministic Lifecycle and State Isolation

Hypothesis instantiates a fresh state machine for every exploration example,
shrinking trial, and final counterexample replay. To prevent leaked ports,
threads, or cross-example state:

- Bind local test servers to `("127.0.0.1", 0)` so the OS assigns an available
  ephemeral port.
- Use a short shutdown poll interval (`serve_forever(poll_interval=0.01)`) and
  always call `shutdown()`, `server_close()`, and `thread.join()` in a
  context manager (`with LocalQuotaHttpServer(...) as server:`) or
  `teardown()`'s `finally:` block.
- When reusing one local server across Hypothesis examples, call an explicit
  test-only reset endpoint (`POST /_reset`) inside `create_engine()` so each
  example starts from an identical clean slate.

## Adapting Your Own HTTP API

To test your own HTTP service with InvariantForge:

1. **Target a disposable local or test instance**: Provide a deterministic way
   to reset state between Hypothesis examples (e.g., a test reset endpoint,
   per-run namespace/tenant ID, or ephemeral local server process).
2. **Define typed operation dataclasses**: Create frozen dataclasses with
   `to_dict()` for each endpoint action you want Hypothesis to sequence.
3. **Implement `SystemAdapter`**:
   - Map operations to HTTP requests using `http.client` (or your preferred
     HTTP library in your own repository).
   - Classify transport errors vs. `4xx` rejections vs. `2xx` successes into
     `OperationResult`.
   - Populate your observed state dataclass from API responses (and optionally
     a lightweight client-side reference model for idempotency or consistency
     checks).
4. **Write domain invariants**: Implement plain
   `(state) -> InvariantViolation | None` functions checking business bounds,
   oracle agreement, or read-your-writes guarantees.
5. **Subclass `InvariantStateMachine` and run**: Implement `create_engine()`,
   add `@rule` / `@precondition` methods calling `self.execute(op)`, run with
   `invariantforge.runner.run_stateful_test(..., seed=...)`, and replay any
   discovered `failure_report.operation_sequence` via
   `InvariantEngine(...).run_sequence(...)`.
