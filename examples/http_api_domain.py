"""Self-contained HTTP API reference integration for InvariantForge.

Demonstrates stateful exploration across a real local HTTP service boundary
using only Python's standard library (``http.server`` + ``http.client``),
Hypothesis, and InvariantForge's domain-agnostic core (zero imports of
e-commerce modules):

1. Minimal deterministic local HTTP service (``LocalQuotaHttpServer``) exposing:
   - ``POST /resources`` (create with ``Idempotency-Key``)
   - ``POST /resources/{id}/consume`` (idempotent quota update with ``Idempotency-Key``)
   - ``POST /resources/{id}/archive`` (archive resource)
   - ``GET /resources/{id}`` (retrieve single resource)
   - ``GET /resources`` (observe all resources over HTTP)
   - ``POST /_reset`` (deterministic state reset between runs)
2. ``HttpApiAdapter`` implementing ``SystemAdapter`` purely via HTTP requests
   with clear distinction between:
   - ``TRANSPORT_ERROR`` (connection/socket/protocol failure)
   - ``PRECONDITION_FAILED`` (HTTP 400 invalid input)
   - ``API_REJECTED`` (HTTP 404/409/422 domain rejection)
   - ``SUCCEEDED`` / ``IDEMPOTENT_REPLAY`` (HTTP 2xx)
3. Observed service state + client reference oracle (``HttpApiState``) and
   three invariants (``check_quota_within_bounds``,
   ``check_observed_matches_expected_oracle``,
   ``check_read_your_writes_consistency``)
4. Custom ``InvariantStateMachine`` (``HttpApiStateMachine`` &
   ``BuggyHttpApiStateMachine``) with deterministic setup/teardown
5. Reproducible seeded exploration, bug discovery & shrinking when
   ``Idempotency-Key`` deduplication is broken, and deterministic HTTP replay

Run directly from the repository root:

    .venv/bin/python examples/http_api_domain.py
    .venv/bin/python examples/http_api_domain.py --seed 42
"""

from __future__ import annotations

import argparse
import http.client
import json
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

from hypothesis import strategies as st
from hypothesis.stateful import precondition, rule

from invariantforge.adapter import (
    InvariantCheck,
    InvariantViolation,
    OperationResult,
    StateFingerprint,
    SystemAdapter,
)
from invariantforge.engine import ExecutionReport, InvariantEngine
from invariantforge.metrics import HistoryStep, MilestoneExtractor
from invariantforge.runner import (
    InvariantStateMachine,
    StatefulTestResult,
    run_stateful_test,
)


# ---------------------------------------------------------------------------
# 1. Minimal Deterministic Local HTTP Service (stdlib only)
# ---------------------------------------------------------------------------


class _QuotaHttpServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to loopback with clean socket reuse."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        *,
        ignore_idempotency_key_bug: bool = False,
    ) -> None:
        self.ignore_idempotency_key_bug: bool = ignore_idempotency_key_bug
        self.state_lock = threading.Lock()
        self.resources: dict[str, dict[str, Any]] = {}
        self.create_keys: dict[str, dict[str, Any]] = {}
        self.consume_keys: dict[tuple[str, str], dict[str, Any]] = {}
        self.request_count: int = 0
        super().__init__(server_address, _QuotaRequestHandler)

    def reset_state(self) -> None:
        with self.state_lock:
            self.resources.clear()
            self.create_keys.clear()
            self.consume_keys.clear()


class _QuotaRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler implementing the stateful quota resource API."""

    server: _QuotaHttpServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Suppress stderr access logs during automated runs and tests.
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_length)
        except ValueError:
            return None
        if content_length == 0:
            return {}
        raw_bytes = self.rfile.read(content_length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(parsed, dict):
            return None
        return parsed

    def _increment_requests(self) -> None:
        with self.server.state_lock:
            self.server.request_count += 1

    def do_GET(self) -> None:  # noqa: N802
        self._increment_requests()
        path = urlparse(self.path).path

        if path == "/resources":
            with self.server.state_lock:
                snapshot = {
                    rid: dict(record)
                    for rid, record in sorted(self.server.resources.items())
                }
            self._send_json(200, {"resources": snapshot})
            return

        if path.startswith("/resources/"):
            rest = path[len("/resources/") :]
            if "/" not in rest and rest:
                resource_id = unquote(rest)
                with self.server.state_lock:
                    record = self.server.resources.get(resource_id)
                    if record is None:
                        self._send_json(
                            404,
                            {"error": f"Resource {resource_id!r} not found."},
                        )
                        return
                    self._send_json(200, {"resource": dict(record)})
                return

        self._send_json(404, {"error": f"Unknown endpoint {path!r}."})

    def do_POST(self) -> None:  # noqa: N802
        self._increment_requests()
        path = urlparse(self.path).path

        if path == "/_reset":
            self.server.reset_state()
            self._send_json(200, {"reset": True})
            return

        if path == "/resources":
            self._handle_create_resource()
            return

        if path.startswith("/resources/"):
            rest = path[len("/resources/") :]
            parts = rest.split("/")
            if len(parts) == 2 and parts[0]:
                resource_id = unquote(parts[0])
                action = parts[1]
                if action == "consume":
                    self._handle_consume_quota(resource_id)
                    return
                if action == "archive":
                    self._handle_archive_resource(resource_id)
                    return

        self._send_json(404, {"error": f"Unknown endpoint {path!r}."})

    def _handle_create_resource(self) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": "Request body must be a JSON object."})
            return

        idempotency_key = self.headers.get("Idempotency-Key", "").strip()
        resource_id = body.get("resource_id")
        quota_limit = body.get("quota_limit")

        if (
            not idempotency_key
            or not isinstance(resource_id, str)
            or not resource_id
            or isinstance(quota_limit, bool)
            or not isinstance(quota_limit, int)
            or quota_limit <= 0
        ):
            self._send_json(
                400,
                {
                    "error": (
                        "Idempotency-Key header, non-empty resource_id, and "
                        "positive integer quota_limit are required."
                    )
                },
            )
            return

        with self.server.state_lock:
            existing_by_key = self.server.create_keys.get(idempotency_key)
            if existing_by_key is not None:
                self._send_json(
                    200,
                    {
                        "resource": dict(existing_by_key),
                        "idempotent_replay": True,
                    },
                )
                return

            if resource_id in self.server.resources:
                self._send_json(
                    409,
                    {"error": f"Resource {resource_id!r} already exists."},
                )
                return

            record = {
                "resource_id": resource_id,
                "quota_limit": quota_limit,
                "used": 0,
                "version": 1,
                "archived": False,
            }
            self.server.resources[resource_id] = record
            self.server.create_keys[idempotency_key] = dict(record)
            self._send_json(
                201,
                {"resource": dict(record), "idempotent_replay": False},
            )

    def _handle_consume_quota(self, resource_id: str) -> None:
        body = self._read_json_body()
        if body is None:
            self._send_json(400, {"error": "Request body must be a JSON object."})
            return

        idempotency_key = self.headers.get("Idempotency-Key", "").strip()
        amount = body.get("amount")
        if (
            not idempotency_key
            or isinstance(amount, bool)
            or not isinstance(amount, int)
            or amount <= 0
        ):
            self._send_json(
                400,
                {
                    "error": (
                        "Idempotency-Key header and positive integer amount "
                        "are required."
                    )
                },
            )
            return

        with self.server.state_lock:
            record = self.server.resources.get(resource_id)
            if record is None:
                self._send_json(
                    404,
                    {"error": f"Resource {resource_id!r} not found."},
                )
                return

            key_tuple = (resource_id, idempotency_key)
            if (
                not self.server.ignore_idempotency_key_bug
                and key_tuple in self.server.consume_keys
            ):
                self._send_json(
                    200,
                    {
                        "resource": dict(self.server.consume_keys[key_tuple]),
                        "idempotent_replay": True,
                    },
                )
                return

            if record["archived"]:
                self._send_json(
                    409,
                    {"error": f"Resource {resource_id!r} is archived."},
                )
                return

            if record["used"] + amount > record["quota_limit"]:
                self._send_json(
                    422,
                    {
                        "error": (
                            f"Quota exceeded for {resource_id!r}: "
                            f"{record['used']} + {amount} > {record['quota_limit']}."
                        )
                    },
                )
                return

            record["used"] += amount
            record["version"] += 1
            snapshot = dict(record)
            self.server.consume_keys[key_tuple] = snapshot
            self._send_json(
                200,
                {"resource": snapshot, "idempotent_replay": False},
            )

    def _handle_archive_resource(self, resource_id: str) -> None:
        with self.server.state_lock:
            record = self.server.resources.get(resource_id)
            if record is None:
                self._send_json(
                    404,
                    {"error": f"Resource {resource_id!r} not found."},
                )
                return
            if record["archived"]:
                self._send_json(
                    409,
                    {"error": f"Resource {resource_id!r} is already archived."},
                )
                return
            record["archived"] = True
            record["version"] += 1
            self._send_json(200, {"resource": dict(record)})


class LocalQuotaHttpServer:
    """Lifecycle manager for the local loopback quota HTTP service.

    Binds to ``127.0.0.1:0`` (ephemeral OS-assigned port) and shuts down its
    server thread and listening socket deterministically on ``stop()`` or
    context-manager exit.
    """

    def __init__(self, *, ignore_idempotency_key_bug: bool = False) -> None:
        self.ignore_idempotency_key_bug = ignore_idempotency_key_bug
        self._httpd: _QuotaHttpServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("Server is not running.")
        return int(self._httpd.server_port)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def request_count(self) -> int:
        if self._httpd is None:
            return 0
        with self._httpd.state_lock:
            return self._httpd.request_count

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> LocalQuotaHttpServer:
        if self._httpd is not None:
            return self
        self._httpd = _QuotaHttpServer(
            ("127.0.0.1", 0),
            ignore_idempotency_key_bug=self.ignore_idempotency_key_bug,
        )
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.01},
            name=f"quota-http-{self._httpd.server_port}",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        httpd = self._httpd
        thread = self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=2.0)

    def __enter__(self) -> LocalQuotaHttpServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# 2. Domain State, Operations, and Outcomes
# ---------------------------------------------------------------------------


class HttpApiOutcome(StrEnum):
    """Distinct outcomes separating HTTP transport, API rejections, and successes."""

    SUCCEEDED = "SUCCEEDED"
    IDEMPOTENT_REPLAY = "IDEMPOTENT_REPLAY"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    API_REJECTED = "API_REJECTED"
    TRANSPORT_ERROR = "TRANSPORT_ERROR"


@dataclass(frozen=True)
class ResourceSnapshot:
    """Immutable view of one quota resource returned by or expected from the API."""

    resource_id: str
    quota_limit: int
    used: int
    version: int
    archived: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_id": self.resource_id,
            "quota_limit": self.quota_limit,
            "used": self.used,
            "version": self.version,
            "archived": self.archived,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ResourceSnapshot:
        return cls(
            resource_id=str(raw["resource_id"]),
            quota_limit=int(raw["quota_limit"]),
            used=int(raw["used"]),
            version=int(raw["version"]),
            archived=bool(raw["archived"]),
        )


@dataclass
class HttpApiState:
    """Observed HTTP service state paired with a lightweight reference oracle."""

    observed_resources: dict[str, ResourceSnapshot] = field(default_factory=dict)
    expected_resources: dict[str, ResourceSnapshot] = field(default_factory=dict)
    seen_create_keys: set[str] = field(default_factory=set)
    seen_consume_keys: set[tuple[str, str]] = field(default_factory=set)
    last_get_resource_id: str | None = None
    last_get_snapshot: ResourceSnapshot | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_resources": {
                rid: snap.to_dict()
                for rid, snap in sorted(self.observed_resources.items())
            },
            "expected_resources": {
                rid: snap.to_dict()
                for rid, snap in sorted(self.expected_resources.items())
            },
            "seen_create_keys": sorted(self.seen_create_keys),
            "seen_consume_keys": sorted(
                f"{rid}:{key}" for rid, key in self.seen_consume_keys
            ),
            "last_get_resource_id": self.last_get_resource_id,
            "last_get_snapshot": (
                self.last_get_snapshot.to_dict()
                if self.last_get_snapshot is not None
                else None
            ),
        }


@dataclass(frozen=True)
class CreateResource:
    """POST /resources with Idempotency-Key."""

    resource_id: str
    quota_limit: int
    idempotency_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "CreateResource",
            "resource_id": self.resource_id,
            "quota_limit": self.quota_limit,
            "idempotency_key": self.idempotency_key,
        }


@dataclass(frozen=True)
class ConsumeQuota:
    """POST /resources/{resource_id}/consume with Idempotency-Key."""

    resource_id: str
    amount: int
    idempotency_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "ConsumeQuota",
            "resource_id": self.resource_id,
            "amount": self.amount,
            "idempotency_key": self.idempotency_key,
        }


@dataclass(frozen=True)
class ArchiveResource:
    """POST /resources/{resource_id}/archive."""

    resource_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "ArchiveResource",
            "resource_id": self.resource_id,
        }


@dataclass(frozen=True)
class GetResource:
    """GET /resources/{resource_id}."""

    resource_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": "GetResource",
            "resource_id": self.resource_id,
        }


HttpApiOperation = CreateResource | ConsumeQuota | ArchiveResource | GetResource


# ---------------------------------------------------------------------------
# 3. HTTP SystemAdapter
# ---------------------------------------------------------------------------


class _HttpTransportFailure(Exception):
    """Internal marker separating transport/protocol errors from HTTP responses."""


class HttpApiAdapter:
    """``SystemAdapter`` exercising a live HTTP service strictly over HTTP.

    Never reads or mutates server Python internals directly; every operation
    and state observation travels over ``http.client.HTTPConnection``.
    """

    def __init__(self, base_url: str, *, timeout_seconds: float = 2.0) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme != "http" or not parsed.hostname or parsed.port is None:
            raise ValueError(
                f"base_url must be an explicit http://host:port URL, got {base_url!r}."
            )
        self.base_url = base_url.rstrip("/")
        self._host = parsed.hostname
        self._port = parsed.port
        self._timeout = timeout_seconds

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        req_headers = dict(headers or {})
        payload_bytes: bytes | None = None
        if body is not None:
            payload_bytes = json.dumps(body, sort_keys=True).encode("utf-8")
            req_headers["Content-Type"] = "application/json"

        conn = http.client.HTTPConnection(
            self._host,
            self._port,
            timeout=self._timeout,
        )
        try:
            conn.request(method, path, body=payload_bytes, headers=req_headers)
            response = conn.getresponse()
            raw = response.read()
            status_code = response.status
        except (OSError, http.client.HTTPException) as exc:
            raise _HttpTransportFailure(f"{type(exc).__name__}: {exc}") from exc
        finally:
            conn.close()

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _HttpTransportFailure(
                f"Invalid JSON response (HTTP {status_code}): {exc}"
            ) from exc

        if not isinstance(decoded, dict):
            raise _HttpTransportFailure(
                f"Expected JSON object response (HTTP {status_code}), "
                f"got {type(decoded).__name__}."
            )
        return status_code, decoded

    def reset_remote_service(self) -> None:
        """Invoke ``POST /_reset`` over HTTP to clear service state before a run."""
        status_code, _ = self._request_json("POST", "/_reset")
        if status_code != 200:
            raise _HttpTransportFailure(
                f"POST /_reset returned unexpected HTTP {status_code}."
            )

    def _fetch_observed_resources(self) -> dict[str, ResourceSnapshot]:
        status_code, payload = self._request_json("GET", "/resources")
        if status_code != 200 or not isinstance(payload.get("resources"), dict):
            raise _HttpTransportFailure(
                f"GET /resources returned unexpected HTTP {status_code}."
            )
        return {
            rid: ResourceSnapshot.from_dict(record)
            for rid, record in payload["resources"].items()
        }

    def snapshot(self, state: HttpApiState) -> HttpApiState:
        return HttpApiState(
            observed_resources=dict(state.observed_resources),
            expected_resources=dict(state.expected_resources),
            seen_create_keys=set(state.seen_create_keys),
            seen_consume_keys=set(state.seen_consume_keys),
            last_get_resource_id=state.last_get_resource_id,
            last_get_snapshot=state.last_get_snapshot,
        )

    def fingerprint(self, state: HttpApiState) -> StateFingerprint:
        return (
            tuple(sorted(state.observed_resources.items())),
            tuple(sorted(state.expected_resources.items())),
            tuple(sorted(state.seen_create_keys)),
            tuple(sorted(state.seen_consume_keys)),
            state.last_get_resource_id,
            state.last_get_snapshot,
        )

    def may_reject(self, state: HttpApiState, operation: HttpApiOperation) -> bool:
        return True

    def execute(
        self,
        state: HttpApiState,
        operation: HttpApiOperation,
    ) -> OperationResult:
        try:
            if isinstance(operation, CreateResource):
                status_code, payload = self._request_json(
                    "POST",
                    "/resources",
                    body={
                        "resource_id": operation.resource_id,
                        "quota_limit": operation.quota_limit,
                    },
                    headers={"Idempotency-Key": operation.idempotency_key},
                )
            elif isinstance(operation, ConsumeQuota):
                status_code, payload = self._request_json(
                    "POST",
                    f"/resources/{operation.resource_id}/consume",
                    body={"amount": operation.amount},
                    headers={"Idempotency-Key": operation.idempotency_key},
                )
            elif isinstance(operation, ArchiveResource):
                status_code, payload = self._request_json(
                    "POST",
                    f"/resources/{operation.resource_id}/archive",
                )
            elif isinstance(operation, GetResource):
                status_code, payload = self._request_json(
                    "GET",
                    f"/resources/{operation.resource_id}",
                )
            else:
                raise TypeError(
                    f"Unsupported HTTP operation: {type(operation).__name__}"
                )

            observed_after = self._fetch_observed_resources()
        except _HttpTransportFailure as exc:
            return OperationResult(
                executed=False,
                outcome=HttpApiOutcome.TRANSPORT_ERROR,
                message=f"HTTP transport error: {exc}",
                details={"base_url": self.base_url, "error": str(exc)},
            )

        # Always record what the HTTP service actually reports via GET /resources.
        # If an API rejection (4xx) secretly mutated server state, updating
        # observed_resources lets InvariantEngine catch rejected_operation_no_state_mutation.
        state.observed_resources = observed_after

        if status_code == 400:
            return OperationResult(
                executed=False,
                outcome=HttpApiOutcome.PRECONDITION_FAILED,
                message=str(payload.get("error", "Bad request.")),
                details={"status_code": status_code},
            )

        if status_code >= 400:
            return OperationResult(
                executed=False,
                outcome=HttpApiOutcome.API_REJECTED,
                message=str(payload.get("error", f"HTTP {status_code} rejected.")),
                details={"status_code": status_code},
            )

        is_replay = bool(payload.get("idempotent_replay", False))
        outcome = (
            HttpApiOutcome.IDEMPOTENT_REPLAY
            if is_replay
            else HttpApiOutcome.SUCCEEDED
        )

        if isinstance(operation, CreateResource):
            state.last_get_resource_id = None
            state.last_get_snapshot = None
            if operation.idempotency_key not in state.seen_create_keys:
                state.seen_create_keys.add(operation.idempotency_key)
                state.expected_resources[operation.resource_id] = ResourceSnapshot(
                    resource_id=operation.resource_id,
                    quota_limit=operation.quota_limit,
                    used=0,
                    version=1,
                    archived=False,
                )
            return OperationResult(
                executed=True,
                outcome=outcome,
                message=f"HTTP {status_code}: create {operation.resource_id}.",
                details={"status_code": status_code, "idempotent_replay": is_replay},
            )

        if isinstance(operation, ConsumeQuota):
            state.last_get_resource_id = None
            state.last_get_snapshot = None
            key_tuple = (operation.resource_id, operation.idempotency_key)
            if key_tuple not in state.seen_consume_keys:
                state.seen_consume_keys.add(key_tuple)
                expected = state.expected_resources.get(operation.resource_id)
                if expected is not None:
                    state.expected_resources[operation.resource_id] = ResourceSnapshot(
                        resource_id=expected.resource_id,
                        quota_limit=expected.quota_limit,
                        used=expected.used + operation.amount,
                        version=expected.version + 1,
                        archived=expected.archived,
                    )
            return OperationResult(
                executed=True,
                outcome=outcome,
                message=(
                    f"HTTP {status_code}: consume {operation.amount} from "
                    f"{operation.resource_id}."
                ),
                details={"status_code": status_code, "idempotent_replay": is_replay},
            )

        if isinstance(operation, ArchiveResource):
            state.last_get_resource_id = None
            state.last_get_snapshot = None
            expected = state.expected_resources.get(operation.resource_id)
            if expected is not None:
                state.expected_resources[operation.resource_id] = ResourceSnapshot(
                    resource_id=expected.resource_id,
                    quota_limit=expected.quota_limit,
                    used=expected.used,
                    version=expected.version + 1,
                    archived=True,
                )
            return OperationResult(
                executed=True,
                outcome=HttpApiOutcome.SUCCEEDED,
                message=f"HTTP {status_code}: archive {operation.resource_id}.",
                details={"status_code": status_code},
            )

        # GetResource (HTTP 200)
        fetched = ResourceSnapshot.from_dict(payload["resource"])
        state.last_get_resource_id = operation.resource_id
        state.last_get_snapshot = fetched
        return OperationResult(
            executed=True,
            outcome=HttpApiOutcome.SUCCEEDED,
            message=f"HTTP {status_code}: retrieved {operation.resource_id}.",
            details={"status_code": status_code, "version": fetched.version},
        )


# ---------------------------------------------------------------------------
# 4. Domain Invariants & Optional Milestone Extractor
# ---------------------------------------------------------------------------


def check_quota_within_bounds(state: HttpApiState) -> InvariantViolation | None:
    """Every observed HTTP resource must obey quota and version bounds."""
    for rid, snap in sorted(state.observed_resources.items()):
        if snap.quota_limit <= 0 or snap.used < 0 or snap.used > snap.quota_limit:
            return InvariantViolation(
                invariant_name="quota_within_bounds",
                message=(
                    f"Resource {rid} violated quota bounds: "
                    f"used={snap.used}, quota_limit={snap.quota_limit}."
                ),
                details=snap.to_dict(),
            )
        if snap.version < 1:
            return InvariantViolation(
                invariant_name="quota_within_bounds",
                message=f"Resource {rid} has invalid version {snap.version}.",
                details=snap.to_dict(),
            )
    return None


def check_observed_matches_expected_oracle(
    state: HttpApiState,
) -> InvariantViolation | None:
    """Observed HTTP service state must agree with the idempotent client oracle."""
    if state.observed_resources != state.expected_resources:
        return InvariantViolation(
            invariant_name="observed_matches_expected_oracle",
            message="Observed HTTP service state diverged from client reference oracle.",
            details={
                "observed": {
                    rid: snap.to_dict()
                    for rid, snap in sorted(state.observed_resources.items())
                },
                "expected": {
                    rid: snap.to_dict()
                    for rid, snap in sorted(state.expected_resources.items())
                },
            },
        )
    return None


def check_read_your_writes_consistency(
    state: HttpApiState,
) -> InvariantViolation | None:
    """GET /resources/{id} must match the observed and expected resource state."""
    rid = state.last_get_resource_id
    if rid is None:
        return None
    observed = state.observed_resources.get(rid)
    expected = state.expected_resources.get(rid)
    if state.last_get_snapshot != observed or state.last_get_snapshot != expected:
        return InvariantViolation(
            invariant_name="read_your_writes_consistency",
            message=f"GET /resources/{rid} returned stale or inconsistent state.",
            details={
                "resource_id": rid,
                "get_response": (
                    state.last_get_snapshot.to_dict()
                    if state.last_get_snapshot is not None
                    else None
                ),
                "observed": observed.to_dict() if observed is not None else None,
                "expected": expected.to_dict() if expected is not None else None,
            },
        )
    return None


HTTP_API_INVARIANTS: tuple[InvariantCheck[HttpApiState], ...] = (
    check_quota_within_bounds,
    check_observed_matches_expected_oracle,
    check_read_your_writes_consistency,
)


class HttpApiMilestoneExtractor:
    """Optional ``MilestoneExtractor`` tracking HTTP API lifecycle milestones."""

    @property
    def milestone_names(self) -> tuple[str, ...]:
        return ("api_rejections", "idempotent_replays", "resources_archived")

    def extract_milestones(
        self,
        history: Sequence[HistoryStep],
    ) -> dict[str, int]:
        counts = {name: 0 for name in self.milestone_names}
        for entry in history:
            if entry.result.outcome == HttpApiOutcome.IDEMPOTENT_REPLAY:
                counts["idempotent_replays"] += 1
            elif entry.result.executed and isinstance(entry.operation, ArchiveResource):
                counts["resources_archived"] += 1
            elif (
                not entry.result.executed
                and entry.result.outcome == HttpApiOutcome.API_REJECTED
            ):
                counts["api_rejections"] += 1
        return counts


# ---------------------------------------------------------------------------
# 5. Custom InvariantStateMachine Driving the HTTP Service
# ---------------------------------------------------------------------------


class HttpApiStateMachine(InvariantStateMachine):
    """Hypothesis stateful machine driving ``LocalQuotaHttpServer`` via HTTP.

    When ``server_base_url`` is configured (e.g., from a context-managed
    ``LocalQuotaHttpServer``), ``create_engine()`` resets the remote service via
    ``POST /_reset`` at the start of every Hypothesis example. When
    ``server_base_url`` is ``None``, the machine starts a dedicated ephemeral
    local server in ``create_engine()`` and stops it deterministically in
    ``teardown()``.
    """

    scenario_name: str = "http_quota_api"
    server_base_url: str | None = None
    ignore_idempotency_key_bug: bool = False
    engine: InvariantEngine[HttpApiState, HttpApiOperation]

    def __init__(self) -> None:
        self._owned_server: LocalQuotaHttpServer | None = None
        self._key_seq: int = 0
        self._consume_history: list[ConsumeQuota] = []
        super().__init__()

    def create_engine(self) -> InvariantEngine[HttpApiState, HttpApiOperation]:
        if self.server_base_url is not None:
            base_url = self.server_base_url
        else:
            self._owned_server = LocalQuotaHttpServer(
                ignore_idempotency_key_bug=self.ignore_idempotency_key_bug,
            ).start()
            base_url = self._owned_server.base_url

        adapter: SystemAdapter[HttpApiState, HttpApiOperation] = HttpApiAdapter(
            base_url=base_url,
        )
        if self.server_base_url is not None:
            adapter.reset_remote_service()  # type: ignore[attr-defined]

        return InvariantEngine(
            initial_state=HttpApiState(),
            adapter=adapter,
            invariants=HTTP_API_INVARIANTS,
            scenario_name=self.scenario_name,
            track_transitions=True,
        )

    def teardown(self) -> None:
        try:
            super().teardown()
        finally:
            if self._owned_server is not None:
                self._owned_server.stop()
                self._owned_server = None

    def _next_key(self, prefix: str) -> str:
        self._key_seq += 1
        return f"{prefix}-{self._key_seq}"

    @rule(
        resource_id=st.sampled_from(["RES-A", "RES-B"]),
        quota_limit=st.sampled_from([5, 10]),
    )
    def create_resource(self, resource_id: str, quota_limit: int) -> None:
        self.execute(
            CreateResource(
                resource_id=resource_id,
                quota_limit=quota_limit,
                idempotency_key=self._next_key("create"),
            )
        )

    @precondition(lambda self: bool(self.engine.state.observed_resources))
    @rule(
        res_idx=st.integers(min_value=0, max_value=7),
        amount=st.sampled_from([1, 2, 4, 6]),
    )
    def consume_quota(self, res_idx: int, amount: int) -> None:
        ids = sorted(self.engine.state.observed_resources.keys())
        resource_id = ids[res_idx % len(ids)]
        op = ConsumeQuota(
            resource_id=resource_id,
            amount=amount,
            idempotency_key=self._next_key("consume"),
        )
        entry = self.execute(op)
        if entry.result.executed:
            self._consume_history.append(op)

    @precondition(lambda self: bool(self._consume_history))
    @rule(retry_idx=st.integers(min_value=0, max_value=15))
    def retry_consume_quota(self, retry_idx: int) -> None:
        original = self._consume_history[retry_idx % len(self._consume_history)]
        # Re-send the exact ConsumeQuota operation with the same Idempotency-Key.
        self.execute(original)

    @precondition(lambda self: bool(self.engine.state.observed_resources))
    @rule(res_idx=st.integers(min_value=0, max_value=7))
    def get_resource(self, res_idx: int) -> None:
        ids = sorted(self.engine.state.observed_resources.keys())
        resource_id = ids[res_idx % len(ids)]
        self.execute(GetResource(resource_id=resource_id))

    @precondition(lambda self: bool(self.engine.state.observed_resources))
    @rule(res_idx=st.integers(min_value=0, max_value=7))
    def archive_resource(self, res_idx: int) -> None:
        ids = sorted(self.engine.state.observed_resources.keys())
        resource_id = ids[res_idx % len(ids)]
        self.execute(ArchiveResource(resource_id=resource_id))


def build_http_state_machine(
    *,
    scenario_name: str,
    server_base_url: str | None = None,
    ignore_idempotency_key_bug: bool = False,
) -> type[HttpApiStateMachine]:
    """Create a configured ``HttpApiStateMachine`` subclass bound to a server."""

    class ConfiguredHttpApiStateMachine(HttpApiStateMachine):
        pass

    ConfiguredHttpApiStateMachine.__name__ = f"HttpStateMachine_{scenario_name}"
    ConfiguredHttpApiStateMachine.scenario_name = scenario_name
    ConfiguredHttpApiStateMachine.server_base_url = server_base_url
    ConfiguredHttpApiStateMachine.ignore_idempotency_key_bug = ignore_idempotency_key_bug
    return ConfiguredHttpApiStateMachine


# ---------------------------------------------------------------------------
# 6. End-to-End Exploration, Bug Discovery, and Deterministic HTTP Replay
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HttpDemoResults:
    """Structured results returned by ``run_demo()`` for inspection and testing."""

    passing_run: StatefulTestResult
    buggy_discovery: StatefulTestResult
    buggy_replay: ExecutionReport[HttpApiState, HttpApiOperation]
    fixed_replay: ExecutionReport[HttpApiState, HttpApiOperation]
    passing_http_requests: int
    buggy_http_requests: int


def replay_http_sequence(
    operations: Sequence[HttpApiOperation],
    *,
    ignore_idempotency_key_bug: bool,
    scenario_name: str = "http_quota_replay",
) -> ExecutionReport[HttpApiState, HttpApiOperation]:
    """Deterministically replay a captured operation sequence against a fresh HTTP server."""
    with LocalQuotaHttpServer(
        ignore_idempotency_key_bug=ignore_idempotency_key_bug,
    ) as server:
        engine = InvariantEngine(
            initial_state=HttpApiState(),
            adapter=HttpApiAdapter(base_url=server.base_url),
            invariants=HTTP_API_INVARIANTS,
            scenario_name=scenario_name,
        )
        return engine.run_sequence(operations)


def run_demo(
    *,
    seed: int = 42,
    max_examples: int = 25,
    stateful_step_count: int = 12,
) -> HttpDemoResults:
    """Run passing HTTP exploration, buggy discovery + shrinking, and replay."""
    extractor: MilestoneExtractor = HttpApiMilestoneExtractor()

    with LocalQuotaHttpServer(ignore_idempotency_key_bug=False) as healthy_server:
        healthy_machine = build_http_state_machine(
            scenario_name="http_quota_api_healthy",
            server_base_url=healthy_server.base_url,
        )
        passing_run = run_stateful_test(
            healthy_machine,
            max_examples=max_examples,
            stateful_step_count=stateful_step_count,
            seed=seed,
            milestone_extractor=extractor,
        )
        passing_http_requests = healthy_server.request_count

    with LocalQuotaHttpServer(ignore_idempotency_key_bug=True) as buggy_server:
        buggy_machine = build_http_state_machine(
            scenario_name="http_quota_api_non_idempotent_bug",
            server_base_url=buggy_server.base_url,
        )
        buggy_discovery = run_stateful_test(
            buggy_machine,
            max_examples=max(max_examples, 30),
            stateful_step_count=stateful_step_count,
            seed=seed,
        )
        buggy_http_requests = buggy_server.request_count

    if buggy_discovery.failure_report is None:
        raise RuntimeError(
            "Expected buggy HTTP server to violate observed_matches_expected_oracle."
        )

    sequence = buggy_discovery.failure_report.operation_sequence
    buggy_replay = replay_http_sequence(
        sequence,
        ignore_idempotency_key_bug=True,
        scenario_name="http_quota_api_buggy_replay",
    )
    fixed_replay = replay_http_sequence(
        sequence,
        ignore_idempotency_key_bug=False,
        scenario_name="http_quota_api_fixed_replay",
    )

    return HttpDemoResults(
        passing_run=passing_run,
        buggy_discovery=buggy_discovery,
        buggy_replay=buggy_replay,
        fixed_replay=fixed_replay,
        passing_http_requests=passing_http_requests,
        buggy_http_requests=buggy_http_requests,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the InvariantForge HTTP API reference integration example.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Integer seed for reproducible Hypothesis exploration (default: 42).",
    )
    args = parser.parse_args(argv)

    results = run_demo(seed=args.seed)

    print("=== 1. Passing HTTP API Exploration ===")
    print(
        f"Scenario: {results.passing_run.scenario_name} "
        f"(seed={args.seed}, http_requests={results.passing_http_requests})"
    )
    print(f"Passed: {results.passing_run.passed}")
    if results.passing_run.metrics is not None:
        print(results.passing_run.metrics.format_summary())

    print("\n=== 2. Bug Discovery & Shrinking (Non-Idempotent Retry Bug) ===")
    print(
        f"Scenario: {results.buggy_discovery.scenario_name} "
        f"(seed={args.seed}, http_requests={results.buggy_http_requests})"
    )
    print(f"Passed: {results.buggy_discovery.passed}")
    if results.buggy_discovery.failure_report is not None:
        print(results.buggy_discovery.failure_report.format_report())

    print("\n=== 3. Deterministic HTTP Replay Verification ===")
    buggy_inv = (
        results.buggy_replay.failure.violated_invariant.invariant_name
        if results.buggy_replay.failure is not None
        else None
    )
    print(
        f"Replay on buggy HTTP server -> passed={results.buggy_replay.passed} "
        f"(steps={results.buggy_replay.steps_executed}, violation={buggy_inv})"
    )
    fixed_inv = (
        results.fixed_replay.failure.violated_invariant.invariant_name
        if results.fixed_replay.failure is not None
        else None
    )
    print(
        f"Replay on fixed HTTP server -> passed={results.fixed_replay.passed} "
        f"(steps={results.fixed_replay.steps_executed}, violation={fixed_inv})"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
