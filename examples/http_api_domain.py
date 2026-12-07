"""Self-contained HTTP API reference integration with deterministic fault injection.

Demonstrates stateful exploration across a real local HTTP service boundary
under realistic network and server failure conditions using only Python's
standard library (``http.server`` + ``http.client``), Hypothesis, and
InvariantForge's domain-agnostic core (zero imports of e-commerce modules):

1. Minimal deterministic local HTTP service (``LocalQuotaHttpServer``) exposing:
   - ``POST /resources`` (create with ``Idempotency-Key``)
   - ``POST /resources/{id}/consume`` (idempotent quota update with ``Idempotency-Key``)
   - ``POST /resources/{id}/archive`` (archive resource)
   - ``GET /resources/{id}`` (retrieve single resource)
   - ``GET /resources`` (observe all resources over HTTP)
   - ``POST /_reset`` (deterministic state reset between runs)
   - Deterministic per-request fault injection via ``X-Inject-Fault`` header
     (post-commit timeout, post-commit disconnect, pre/post-commit 5xx errors,
     pre/post-commit malformed bodies, and missing-field JSON responses)
2. ``HttpApiAdapter`` implementing ``SystemAdapter`` purely via HTTP requests
   with clear distinction between:
   - ``TRANSPORT_ERROR`` (connection refused, abrupt socket disconnect)
   - ``TIMEOUT`` (client socket timeout)
   - ``MALFORMED_RESPONSE`` (invalid JSON or missing required response fields)
   - ``SERVER_ERROR`` (HTTP 5xx)
   - ``PRECONDITION_FAILED`` (HTTP 400 invalid input)
   - ``API_REJECTED`` (HTTP 404/409/422 domain rejection)
   - ``SUCCEEDED`` / ``IDEMPOTENT_REPLAY`` (HTTP 2xx)
3. Observed service state + fault-aware reference oracle (``HttpApiState``)
   tracking pending ambiguous in-flight mutations so healthy idempotent servers
   produce zero false positives under pre/post-commit faults while buggy
   non-idempotent retries are caught immediately.
4. Custom ``InvariantStateMachine`` (``HttpApiStateMachine``) with opt-in
   deterministic fault injection (``enable_fault_injection=True``), shrinking,
   seed reproducibility, and deterministic HTTP replay.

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
# 1. Deterministic Fault Injection Modes
# ---------------------------------------------------------------------------


class HttpFault(StrEnum):
    """Deterministic per-request HTTP fault modes sent via ``X-Inject-Fault``."""

    TIMEOUT_AFTER_COMMIT = "timeout_after_commit"
    DISCONNECT_AFTER_COMMIT = "disconnect_after_commit"
    SERVER_ERROR_BEFORE_COMMIT = "server_error_before_commit"
    SERVER_ERROR_AFTER_COMMIT = "server_error_after_commit"
    MALFORMED_BODY_BEFORE_COMMIT = "malformed_body_before_commit"
    MALFORMED_BODY_AFTER_COMMIT = "malformed_body_after_commit"
    MISSING_FIELDS_RESPONSE = "missing_fields_response"


_PRE_COMMIT_FAULTS: frozenset[HttpFault] = frozenset(
    {
        HttpFault.SERVER_ERROR_BEFORE_COMMIT,
        HttpFault.MALFORMED_BODY_BEFORE_COMMIT,
    }
)


# ---------------------------------------------------------------------------
# 2. Minimal Deterministic Local HTTP Service (stdlib only)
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
        fault_timeout_delay_seconds: float = 0.35,
    ) -> None:
        self.ignore_idempotency_key_bug: bool = ignore_idempotency_key_bug
        self.fault_timeout_delay_seconds: float = fault_timeout_delay_seconds
        self.shutdown_event = threading.Event()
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

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Expected client disconnects after injected timeouts or abrupt socket
        # closures should not pollute stderr during tests.
        return


class _QuotaRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler implementing the stateful quota resource API."""

    server: _QuotaHttpServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            # Client may have timed out and closed the connection.
            return

    def _send_raw(
        self,
        status_code: int,
        content_type: str,
        body: bytes,
    ) -> None:
        try:
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            return

    def _parse_fault_header(self) -> HttpFault | None:
        raw = self.headers.get("X-Inject-Fault", "").strip()
        if not raw:
            return None
        try:
            return HttpFault(raw)
        except ValueError:
            return None

    def _apply_pre_commit_fault(self, fault: HttpFault | None) -> bool:
        if fault == HttpFault.SERVER_ERROR_BEFORE_COMMIT:
            self._send_json(
                503,
                {"error": "Injected 503 service unavailable before commit."},
            )
            return True
        if fault == HttpFault.MALFORMED_BODY_BEFORE_COMMIT:
            self._send_raw(
                502,
                "text/html",
                b"<html><body>502 Bad Gateway</body></html>",
            )
            return True
        return False

    def _apply_post_commit_fault(
        self,
        fault: HttpFault | None,
        *,
        resource_id: str,
    ) -> bool:
        if fault is None or fault in _PRE_COMMIT_FAULTS:
            return False
        if fault == HttpFault.TIMEOUT_AFTER_COMMIT:
            # Interruptible wait so server.stop() wakes immediately with zero lag.
            self.server.shutdown_event.wait(self.server.fault_timeout_delay_seconds)
            if not self.server.shutdown_event.is_set():
                self._send_json(
                    200,
                    {"delayed_response": True, "resource_id": resource_id},
                )
            return True
        if fault == HttpFault.DISCONNECT_AFTER_COMMIT:
            # Close the underlying socket abruptly before writing a status line.
            self.close_connection = True
            try:
                self.connection.close()
            except OSError:
                pass
            return True
        if fault == HttpFault.SERVER_ERROR_AFTER_COMMIT:
            self._send_json(
                500,
                {"error": "Injected 500 internal server error after commit."},
            )
            return True
        if fault == HttpFault.MALFORMED_BODY_AFTER_COMMIT:
            self._send_raw(
                200,
                "application/json",
                b'{"resource": {"resource_id": "truncated',
            )
            return True
        if fault == HttpFault.MISSING_FIELDS_RESPONSE:
            self._send_json(
                200,
                {"resource": {"resource_id": resource_id}},
            )
            return True
        return False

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
                fault = self._parse_fault_header()
                if self._apply_pre_commit_fault(fault):
                    return
                with self.server.state_lock:
                    record = self.server.resources.get(resource_id)
                    if record is None:
                        self._send_json(
                            404,
                            {"error": f"Resource {resource_id!r} not found."},
                        )
                        return
                    snapshot_record = dict(record)
                if self._apply_post_commit_fault(fault, resource_id=resource_id):
                    return
                self._send_json(200, {"resource": snapshot_record})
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
        fault = self._parse_fault_header()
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

        if self._apply_pre_commit_fault(fault):
            return

        with self.server.state_lock:
            existing_by_key = self.server.create_keys.get(idempotency_key)
            if existing_by_key is not None:
                replay_record = dict(existing_by_key)
                is_replay = True
            elif resource_id in self.server.resources:
                self._send_json(
                    409,
                    {"error": f"Resource {resource_id!r} already exists."},
                )
                return
            else:
                record = {
                    "resource_id": resource_id,
                    "quota_limit": quota_limit,
                    "used": 0,
                    "version": 1,
                    "archived": False,
                }
                self.server.resources[resource_id] = record
                self.server.create_keys[idempotency_key] = dict(record)
                replay_record = dict(record)
                is_replay = False

        if self._apply_post_commit_fault(fault, resource_id=resource_id):
            return

        self._send_json(
            200 if is_replay else 201,
            {"resource": replay_record, "idempotent_replay": is_replay},
        )

    def _handle_consume_quota(self, resource_id: str) -> None:
        fault = self._parse_fault_header()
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

        if self._apply_pre_commit_fault(fault):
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
                snapshot = dict(self.server.consume_keys[key_tuple])
                is_replay = True
            else:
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
                is_replay = False

        if self._apply_post_commit_fault(fault, resource_id=resource_id):
            return

        self._send_json(
            200,
            {"resource": snapshot, "idempotent_replay": is_replay},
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
    context-manager exit (interrupting any sleeping fault-timeout handlers).
    """

    def __init__(
        self,
        *,
        ignore_idempotency_key_bug: bool = False,
        fault_timeout_delay_seconds: float = 0.35,
    ) -> None:
        self.ignore_idempotency_key_bug = ignore_idempotency_key_bug
        self.fault_timeout_delay_seconds = fault_timeout_delay_seconds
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
            fault_timeout_delay_seconds=self.fault_timeout_delay_seconds,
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
            httpd.shutdown_event.set()
            httpd.shutdown()
            httpd.server_close()
        if thread is not None:
            thread.join(timeout=2.0)

    def __enter__(self) -> LocalQuotaHttpServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# 3. Domain State, Operations, and Outcomes
# ---------------------------------------------------------------------------


class HttpApiOutcome(StrEnum):
    """Distinct outcomes separating transport, timeout, schema, server, API, and success."""

    SUCCEEDED = "SUCCEEDED"
    IDEMPOTENT_REPLAY = "IDEMPOTENT_REPLAY"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    API_REJECTED = "API_REJECTED"
    SERVER_ERROR = "SERVER_ERROR"
    TIMEOUT = "TIMEOUT"
    MALFORMED_RESPONSE = "MALFORMED_RESPONSE"
    TRANSPORT_ERROR = "TRANSPORT_ERROR"


class _HttpSchemaError(ValueError):
    """Raised when an HTTP response payload violates the expected JSON schema."""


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
    def from_dict(cls, raw: Any) -> ResourceSnapshot:
        if not isinstance(raw, dict):
            raise _HttpSchemaError(
                f"Expected resource object dict, got {type(raw).__name__}."
            )
        required = ("resource_id", "quota_limit", "used", "version", "archived")
        missing = [k for k in required if k not in raw]
        if missing:
            raise _HttpSchemaError(
                f"Resource payload missing required field(s): {missing}."
            )
        resource_id = raw["resource_id"]
        quota_limit = raw["quota_limit"]
        used = raw["used"]
        version = raw["version"]
        archived = raw["archived"]
        if (
            not isinstance(resource_id, str)
            or isinstance(quota_limit, bool)
            or not isinstance(quota_limit, int)
            or isinstance(used, bool)
            or not isinstance(used, int)
            or isinstance(version, bool)
            or not isinstance(version, int)
            or not isinstance(archived, bool)
        ):
            raise _HttpSchemaError(f"Resource payload has invalid field types: {raw!r}.")
        return cls(
            resource_id=resource_id,
            quota_limit=quota_limit,
            used=used,
            version=version,
            archived=archived,
        )


@dataclass(frozen=True)
class CreateResource:
    """POST /resources with Idempotency-Key and optional deterministic fault."""

    resource_id: str
    quota_limit: int
    idempotency_key: str
    inject_fault: HttpFault | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "operation": "CreateResource",
            "resource_id": self.resource_id,
            "quota_limit": self.quota_limit,
            "idempotency_key": self.idempotency_key,
        }
        if self.inject_fault is not None:
            data["inject_fault"] = self.inject_fault.value
        return data


@dataclass(frozen=True)
class ConsumeQuota:
    """POST /resources/{resource_id}/consume with Idempotency-Key and optional fault."""

    resource_id: str
    amount: int
    idempotency_key: str
    inject_fault: HttpFault | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "operation": "ConsumeQuota",
            "resource_id": self.resource_id,
            "amount": self.amount,
            "idempotency_key": self.idempotency_key,
        }
        if self.inject_fault is not None:
            data["inject_fault"] = self.inject_fault.value
        return data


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
    """GET /resources/{resource_id} with optional deterministic fault."""

    resource_id: str
    inject_fault: HttpFault | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "operation": "GetResource",
            "resource_id": self.resource_id,
        }
        if self.inject_fault is not None:
            data["inject_fault"] = self.inject_fault.value
        return data


HttpApiOperation = CreateResource | ConsumeQuota | ArchiveResource | GetResource


@dataclass
class HttpApiState:
    """Observed HTTP service state paired with a fault-aware reference oracle.

    ``pending_ambiguous_creates`` and ``pending_ambiguous_consumes`` track
    mutating requests whose HTTP response failed ambiguously (timeout, abrupt
    disconnect, 5xx, or malformed body). While an operation is ambiguous, both
    pre-commit and post-commit effects are valid in the oracle; once a retry
    succeeds (or replays idempotently), ambiguity resolves to a single
    committed transition so any duplicate application is detected immediately.
    """

    observed_resources: dict[str, ResourceSnapshot] = field(default_factory=dict)
    expected_resources: dict[str, ResourceSnapshot] = field(default_factory=dict)
    seen_create_keys: set[str] = field(default_factory=set)
    seen_consume_keys: set[tuple[str, str]] = field(default_factory=set)
    pending_ambiguous_creates: dict[str, CreateResource] = field(default_factory=dict)
    pending_ambiguous_consumes: dict[tuple[str, str], ConsumeQuota] = field(
        default_factory=dict
    )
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
            "pending_ambiguous_creates": {
                key: op.to_dict()
                for key, op in sorted(self.pending_ambiguous_creates.items())
            },
            "pending_ambiguous_consumes": {
                f"{rid}:{key}": op.to_dict()
                for (rid, key), op in sorted(self.pending_ambiguous_consumes.items())
            },
            "last_get_resource_id": self.last_get_resource_id,
            "last_get_snapshot": (
                self.last_get_snapshot.to_dict()
                if self.last_get_snapshot is not None
                else None
            ),
        }


# ---------------------------------------------------------------------------
# 4. HTTP SystemAdapter
# ---------------------------------------------------------------------------


class _HttpRequestError(Exception):
    """Internal marker carrying classified HTTP failure outcome and reachability."""

    def __init__(
        self,
        outcome: HttpApiOutcome,
        message: str,
        *,
        may_have_reached_server: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.may_have_reached_server = may_have_reached_server
        self.status_code = status_code


class HttpApiAdapter:
    """``SystemAdapter`` exercising a live HTTP service strictly over HTTP.

    Never reads or mutates server Python internals directly; every operation
    and state observation travels over ``http.client.HTTPConnection``.
    """

    def __init__(self, base_url: str, *, timeout_seconds: float = 0.25) -> None:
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
        connected = False
        try:
            conn.connect()
            connected = True
            conn.request(method, path, body=payload_bytes, headers=req_headers)
            response = conn.getresponse()
            raw = response.read()
            status_code = response.status
        except TimeoutError as exc:
            raise _HttpRequestError(
                HttpApiOutcome.TIMEOUT,
                f"TimeoutError: {exc}",
                may_have_reached_server=connected,
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            raise _HttpRequestError(
                HttpApiOutcome.TRANSPORT_ERROR,
                f"{type(exc).__name__}: {exc}",
                may_have_reached_server=connected,
            ) from exc
        finally:
            conn.close()

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise _HttpRequestError(
                HttpApiOutcome.MALFORMED_RESPONSE,
                f"Invalid JSON response (HTTP {status_code}): {exc}",
                may_have_reached_server=True,
                status_code=status_code,
            ) from exc

        if not isinstance(decoded, dict):
            raise _HttpRequestError(
                HttpApiOutcome.MALFORMED_RESPONSE,
                f"Expected JSON object response (HTTP {status_code}), "
                f"got {type(decoded).__name__}.",
                may_have_reached_server=True,
                status_code=status_code,
            )
        return status_code, decoded

    def reset_remote_service(self) -> None:
        """Invoke ``POST /_reset`` over HTTP to clear service state before a run."""
        status_code, _ = self._request_json("POST", "/_reset")
        if status_code != 200:
            raise _HttpRequestError(
                HttpApiOutcome.SERVER_ERROR
                if status_code >= 500
                else HttpApiOutcome.TRANSPORT_ERROR,
                f"POST /_reset returned unexpected HTTP {status_code}.",
                may_have_reached_server=True,
                status_code=status_code,
            )

    def _fetch_observed_resources(self) -> dict[str, ResourceSnapshot]:
        status_code, payload = self._request_json("GET", "/resources")
        if status_code != 200 or not isinstance(payload.get("resources"), dict):
            raise _HttpRequestError(
                HttpApiOutcome.MALFORMED_RESPONSE
                if status_code == 200
                else HttpApiOutcome.SERVER_ERROR,
                f"GET /resources returned unexpected HTTP {status_code}.",
                may_have_reached_server=True,
                status_code=status_code,
            )
        try:
            return {
                rid: ResourceSnapshot.from_dict(record)
                for rid, record in payload["resources"].items()
            }
        except _HttpSchemaError as exc:
            raise _HttpRequestError(
                HttpApiOutcome.MALFORMED_RESPONSE,
                f"Malformed GET /resources payload: {exc}",
                may_have_reached_server=True,
                status_code=status_code,
            ) from exc

    def snapshot(self, state: HttpApiState) -> HttpApiState:
        return HttpApiState(
            observed_resources=dict(state.observed_resources),
            expected_resources=dict(state.expected_resources),
            seen_create_keys=set(state.seen_create_keys),
            seen_consume_keys=set(state.seen_consume_keys),
            pending_ambiguous_creates=dict(state.pending_ambiguous_creates),
            pending_ambiguous_consumes=dict(state.pending_ambiguous_consumes),
            last_get_resource_id=state.last_get_resource_id,
            last_get_snapshot=state.last_get_snapshot,
        )

    def fingerprint(self, state: HttpApiState) -> StateFingerprint:
        return (
            tuple(sorted(state.observed_resources.items())),
            tuple(sorted(state.expected_resources.items())),
            tuple(sorted(state.seen_create_keys)),
            tuple(sorted(state.seen_consume_keys)),
            tuple(sorted(state.pending_ambiguous_creates.items())),
            tuple(sorted(state.pending_ambiguous_consumes.items())),
            state.last_get_resource_id,
            state.last_get_snapshot,
        )

    def may_reject(self, state: HttpApiState, operation: HttpApiOperation) -> bool:
        return True

    @staticmethod
    def _fault_headers(
        base_headers: dict[str, str] | None,
        inject_fault: HttpFault | None,
    ) -> dict[str, str]:
        headers = dict(base_headers or {})
        if inject_fault is not None:
            headers["X-Inject-Fault"] = inject_fault.value
        return headers

    @staticmethod
    def _promote_pending_create_if_needed(
        state: HttpApiState,
        resource_id: str,
    ) -> None:
        """Promote a pending create once a subsequent op proves the resource exists."""
        if resource_id in state.expected_resources:
            return
        matching_keys = [
            key
            for key, op in sorted(state.pending_ambiguous_creates.items())
            if op.resource_id == resource_id
        ]
        if not matching_keys:
            return
        chosen_key = matching_keys[0]
        op = state.pending_ambiguous_creates.pop(chosen_key)
        state.seen_create_keys.add(chosen_key)
        state.expected_resources[resource_id] = ResourceSnapshot(
            resource_id=op.resource_id,
            quota_limit=op.quota_limit,
            used=0,
            version=1,
            archived=False,
        )

    def _record_ambiguous_mutation(
        self,
        state: HttpApiState,
        operation: HttpApiOperation,
        observed_after: dict[str, ResourceSnapshot],
        *,
        outcome: HttpApiOutcome,
        message: str,
        status_code: int | None = None,
    ) -> OperationResult:
        state.observed_resources = observed_after
        state.last_get_resource_id = None
        state.last_get_snapshot = None

        if isinstance(operation, CreateResource):
            if (
                operation.idempotency_key not in state.seen_create_keys
                and operation.resource_id not in state.expected_resources
            ):
                state.pending_ambiguous_creates[operation.idempotency_key] = (
                    CreateResource(
                        resource_id=operation.resource_id,
                        quota_limit=operation.quota_limit,
                        idempotency_key=operation.idempotency_key,
                    )
                )
        elif isinstance(operation, ConsumeQuota):
            key_tuple = (operation.resource_id, operation.idempotency_key)
            existing = state.expected_resources.get(operation.resource_id)
            has_pending_create = any(
                op.resource_id == operation.resource_id
                for op in state.pending_ambiguous_creates.values()
            )
            can_potentially_commit = (
                (existing is not None and not existing.archived)
                or (existing is None and has_pending_create)
            )
            if key_tuple not in state.seen_consume_keys and can_potentially_commit:
                state.pending_ambiguous_consumes[key_tuple] = ConsumeQuota(
                    resource_id=operation.resource_id,
                    amount=operation.amount,
                    idempotency_key=operation.idempotency_key,
                )

        details: dict[str, Any] = {
            "ambiguous": True,
        }
        if status_code is not None:
            details["status_code"] = status_code
        return OperationResult(
            executed=True,
            outcome=outcome,
            message=message,
            details=details,
        )

    def execute(
        self,
        state: HttpApiState,
        operation: HttpApiOperation,
    ) -> OperationResult:
        is_mutating = isinstance(
            operation, (CreateResource, ConsumeQuota, ArchiveResource)
        )
        try:
            if isinstance(operation, CreateResource):
                status_code, payload = self._request_json(
                    "POST",
                    "/resources",
                    body={
                        "resource_id": operation.resource_id,
                        "quota_limit": operation.quota_limit,
                    },
                    headers=self._fault_headers(
                        {"Idempotency-Key": operation.idempotency_key},
                        operation.inject_fault,
                    ),
                )
            elif isinstance(operation, ConsumeQuota):
                status_code, payload = self._request_json(
                    "POST",
                    f"/resources/{operation.resource_id}/consume",
                    body={"amount": operation.amount},
                    headers=self._fault_headers(
                        {"Idempotency-Key": operation.idempotency_key},
                        operation.inject_fault,
                    ),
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
                    headers=self._fault_headers(None, operation.inject_fault),
                )
            else:
                raise TypeError(
                    f"Unsupported HTTP operation: {type(operation).__name__}"
                )
        except _HttpRequestError as exc:
            if not exc.may_have_reached_server:
                return OperationResult(
                    executed=False,
                    outcome=exc.outcome,
                    message=f"HTTP {exc.outcome.value.lower()}: {exc}",
                    details={"base_url": self.base_url, "error": str(exc)},
                )
            # Request reached the wire; probe GET /resources if server is reachable.
            try:
                observed_after = self._fetch_observed_resources()
            except _HttpRequestError:
                return OperationResult(
                    executed=False,
                    outcome=exc.outcome,
                    message=f"HTTP {exc.outcome.value.lower()}: {exc}",
                    details={"base_url": self.base_url, "error": str(exc)},
                )

            if is_mutating:
                return self._record_ambiguous_mutation(
                    state,
                    operation,
                    observed_after,
                    outcome=exc.outcome,
                    message=f"Ambiguous HTTP fault ({exc.outcome.value}): {exc}",
                    status_code=exc.status_code,
                )

            # Read-only GET must not mutate state even on timeout/malformed body.
            state.observed_resources = observed_after
            return OperationResult(
                executed=False,
                outcome=exc.outcome,
                message=f"GET failed ({exc.outcome.value}): {exc}",
                details={"base_url": self.base_url, "error": str(exc)},
            )

        # Main request returned valid JSON; observe current resources over HTTP.
        try:
            observed_after = self._fetch_observed_resources()
        except _HttpRequestError as exc:
            return OperationResult(
                executed=False,
                outcome=exc.outcome,
                message=f"Failed to observe HTTP state: {exc}",
                details={"base_url": self.base_url, "error": str(exc)},
            )

        if status_code >= 500:
            err_msg = str(payload.get("error", f"HTTP {status_code} server error."))
            if is_mutating:
                return self._record_ambiguous_mutation(
                    state,
                    operation,
                    observed_after,
                    outcome=HttpApiOutcome.SERVER_ERROR,
                    message=f"HTTP {status_code}: {err_msg}",
                    status_code=status_code,
                )
            state.observed_resources = observed_after
            return OperationResult(
                executed=False,
                outcome=HttpApiOutcome.SERVER_ERROR,
                message=f"HTTP {status_code}: {err_msg}",
                details={"status_code": status_code},
            )

        # Refresh observed_resources for all non-5xx responses. On 4xx rejections,
        # any unexpected server-side mutation is caught by rejected_operation_no_state_mutation.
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

        # Validate 2xx resource payload schema strictly instead of crashing on KeyError.
        try:
            fetched = ResourceSnapshot.from_dict(payload.get("resource"))
        except _HttpSchemaError as exc:
            if is_mutating:
                return self._record_ambiguous_mutation(
                    state,
                    operation,
                    observed_after,
                    outcome=HttpApiOutcome.MALFORMED_RESPONSE,
                    message=f"Malformed HTTP {status_code} payload: {exc}",
                    status_code=status_code,
                )
            return OperationResult(
                executed=False,
                outcome=HttpApiOutcome.MALFORMED_RESPONSE,
                message=f"Malformed HTTP {status_code} GET payload: {exc}",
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
            state.pending_ambiguous_creates.pop(operation.idempotency_key, None)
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
            self._promote_pending_create_if_needed(state, operation.resource_id)
            key_tuple = (operation.resource_id, operation.idempotency_key)
            state.pending_ambiguous_consumes.pop(key_tuple, None)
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
            self._promote_pending_create_if_needed(state, operation.resource_id)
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
        state.last_get_resource_id = operation.resource_id
        state.last_get_snapshot = fetched
        return OperationResult(
            executed=True,
            outcome=HttpApiOutcome.SUCCEEDED,
            message=f"HTTP {status_code}: retrieved {operation.resource_id}.",
            details={"status_code": status_code, "version": fetched.version},
        )


# ---------------------------------------------------------------------------
# 5. Domain Invariants & Optional Milestone Extractor
# ---------------------------------------------------------------------------


def reachable_snapshots_for(
    state: HttpApiState,
    resource_id: str,
) -> set[ResourceSnapshot | None]:
    """Compute all valid oracle snapshots for ``resource_id`` given ambiguous ops.

    When no ambiguous operations are pending for ``resource_id``, this returns
    the singleton ``{state.expected_resources.get(resource_id)}`` — identical
    to strict equality. When ambiguous creates or consumes are in flight, both
    their pre-commit and post-commit effects are permissible until a retry
    resolves the ambiguity.
    """
    if resource_id in state.expected_resources:
        reachable: set[ResourceSnapshot | None] = {
            state.expected_resources[resource_id]
        }
    else:
        reachable = {None}
        for op in state.pending_ambiguous_creates.values():
            if op.resource_id == resource_id:
                reachable.add(
                    ResourceSnapshot(
                        resource_id=op.resource_id,
                        quota_limit=op.quota_limit,
                        used=0,
                        version=1,
                        archived=False,
                    )
                )

    pending_consumes = [
        op
        for (rid, _), op in sorted(state.pending_ambiguous_consumes.items())
        if rid == resource_id
    ]
    for pending_op in pending_consumes:
        next_reachable = set(reachable)
        for snap in reachable:
            if snap is not None and snap.used + pending_op.amount <= snap.quota_limit:
                next_reachable.add(
                    ResourceSnapshot(
                        resource_id=snap.resource_id,
                        quota_limit=snap.quota_limit,
                        used=snap.used + pending_op.amount,
                        version=snap.version + 1,
                        archived=snap.archived,
                    )
                )
        reachable = next_reachable

    return reachable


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
    """Observed HTTP service state must agree with the fault-aware client oracle."""
    all_resource_ids = sorted(
        set(state.observed_resources.keys())
        | set(state.expected_resources.keys())
        | {op.resource_id for op in state.pending_ambiguous_creates.values()}
        | {rid for rid, _ in state.pending_ambiguous_consumes.keys()}
    )
    for rid in all_resource_ids:
        observed = state.observed_resources.get(rid)
        allowed = reachable_snapshots_for(state, rid)
        if observed not in allowed:
            return InvariantViolation(
                invariant_name="observed_matches_expected_oracle",
                message="Observed HTTP service state diverged from client reference oracle.",
                details={
                    "resource_id": rid,
                    "observed": {
                        key: snap.to_dict()
                        for key, snap in sorted(state.observed_resources.items())
                    },
                    "expected": {
                        key: snap.to_dict()
                        for key, snap in sorted(state.expected_resources.items())
                    },
                },
            )
    return None


def check_read_your_writes_consistency(
    state: HttpApiState,
) -> InvariantViolation | None:
    """GET /resources/{id} must match the observed resource and a valid oracle state."""
    rid = state.last_get_resource_id
    if rid is None:
        return None
    observed = state.observed_resources.get(rid)
    allowed = reachable_snapshots_for(state, rid)
    if state.last_get_snapshot != observed or state.last_get_snapshot not in allowed:
        expected = state.expected_resources.get(rid)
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
# 6. Custom InvariantStateMachine Driving the HTTP Service
# ---------------------------------------------------------------------------


_CONSUME_FAULT_CHOICES: tuple[HttpFault | None, ...] = (
    None,
    None,
    HttpFault.TIMEOUT_AFTER_COMMIT,
    HttpFault.DISCONNECT_AFTER_COMMIT,
    HttpFault.SERVER_ERROR_BEFORE_COMMIT,
    HttpFault.SERVER_ERROR_AFTER_COMMIT,
    HttpFault.MALFORMED_BODY_BEFORE_COMMIT,
    HttpFault.MALFORMED_BODY_AFTER_COMMIT,
)


class HttpApiStateMachine(InvariantStateMachine):
    """Hypothesis stateful machine driving ``LocalQuotaHttpServer`` via HTTP.

    When ``server_base_url`` is configured (e.g., from a context-managed
    ``LocalQuotaHttpServer``), ``create_engine()`` resets the remote service via
    ``POST /_reset`` at the start of every Hypothesis example. When
    ``server_base_url`` is ``None``, the machine starts a dedicated ephemeral
    local server in ``create_engine()`` and stops it deterministically in
    ``teardown()``.

    Set ``enable_fault_injection=True`` to inject deterministic per-operation
    HTTP faults (timeouts, disconnects, 5xx errors, malformed bodies) into
    ``ConsumeQuota`` calls and exercise idempotent retries.
    """

    scenario_name: str = "http_quota_api"
    server_base_url: str | None = None
    ignore_idempotency_key_bug: bool = False
    enable_fault_injection: bool = False
    adapter_timeout_seconds: float = 0.25
    fault_timeout_delay_seconds: float = 0.35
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
                fault_timeout_delay_seconds=self.fault_timeout_delay_seconds,
            ).start()
            base_url = self._owned_server.base_url

        adapter: SystemAdapter[HttpApiState, HttpApiOperation] = HttpApiAdapter(
            base_url=base_url,
            timeout_seconds=self.adapter_timeout_seconds,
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
        fault_idx=st.integers(min_value=0, max_value=len(_CONSUME_FAULT_CHOICES) - 1),
    )
    def consume_quota(self, res_idx: int, amount: int, fault_idx: int) -> None:
        ids = sorted(self.engine.state.observed_resources.keys())
        resource_id = ids[res_idx % len(ids)]
        inject_fault = (
            _CONSUME_FAULT_CHOICES[fault_idx]
            if self.enable_fault_injection
            else None
        )
        op = ConsumeQuota(
            resource_id=resource_id,
            amount=amount,
            idempotency_key=self._next_key("consume"),
            inject_fault=inject_fault,
        )
        entry = self.execute(op)
        if entry.result.executed:
            # Store clean retry command with the same Idempotency-Key (no injected fault).
            self._consume_history.append(
                ConsumeQuota(
                    resource_id=op.resource_id,
                    amount=op.amount,
                    idempotency_key=op.idempotency_key,
                )
            )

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
    enable_fault_injection: bool = False,
    adapter_timeout_seconds: float = 0.25,
    fault_timeout_delay_seconds: float = 0.35,
) -> type[HttpApiStateMachine]:
    """Create a configured ``HttpApiStateMachine`` subclass bound to a server."""

    class ConfiguredHttpApiStateMachine(HttpApiStateMachine):
        pass

    ConfiguredHttpApiStateMachine.__name__ = f"HttpStateMachine_{scenario_name}"
    ConfiguredHttpApiStateMachine.scenario_name = scenario_name
    ConfiguredHttpApiStateMachine.server_base_url = server_base_url
    ConfiguredHttpApiStateMachine.ignore_idempotency_key_bug = ignore_idempotency_key_bug
    ConfiguredHttpApiStateMachine.enable_fault_injection = enable_fault_injection
    ConfiguredHttpApiStateMachine.adapter_timeout_seconds = adapter_timeout_seconds
    ConfiguredHttpApiStateMachine.fault_timeout_delay_seconds = (
        fault_timeout_delay_seconds
    )
    return ConfiguredHttpApiStateMachine


# ---------------------------------------------------------------------------
# 7. End-to-End Exploration, Fault Injection, Bug Discovery, and Replay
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
    fault_passing_run: StatefulTestResult | None = None
    fault_buggy_discovery: StatefulTestResult | None = None
    fault_buggy_replay: ExecutionReport[HttpApiState, HttpApiOperation] | None = None
    fault_fixed_replay: ExecutionReport[HttpApiState, HttpApiOperation] | None = None


def replay_http_sequence(
    operations: Sequence[HttpApiOperation],
    *,
    ignore_idempotency_key_bug: bool,
    scenario_name: str = "http_quota_replay",
    adapter_timeout_seconds: float = 0.06,
    fault_timeout_delay_seconds: float = 0.14,
) -> ExecutionReport[HttpApiState, HttpApiOperation]:
    """Deterministically replay a captured operation sequence against a fresh HTTP server."""
    with LocalQuotaHttpServer(
        ignore_idempotency_key_bug=ignore_idempotency_key_bug,
        fault_timeout_delay_seconds=fault_timeout_delay_seconds,
    ) as server:
        engine = InvariantEngine(
            initial_state=HttpApiState(),
            adapter=HttpApiAdapter(
                base_url=server.base_url,
                timeout_seconds=adapter_timeout_seconds,
            ),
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
    """Run passing HTTP exploration, buggy discovery, fault injection, and replay."""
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

    # Stage 4: Deterministic fault injection (timeouts, disconnects, 5xx, malformed bodies)
    with LocalQuotaHttpServer(
        ignore_idempotency_key_bug=False,
        fault_timeout_delay_seconds=0.12,
    ) as fault_healthy_server:
        fault_healthy_machine = build_http_state_machine(
            scenario_name="http_quota_api_fault_resilient",
            server_base_url=fault_healthy_server.base_url,
            enable_fault_injection=True,
            adapter_timeout_seconds=0.05,
            fault_timeout_delay_seconds=0.12,
        )
        fault_passing_run = run_stateful_test(
            fault_healthy_machine,
            max_examples=max(10, max_examples // 2),
            stateful_step_count=stateful_step_count,
            seed=seed,
        )

    with LocalQuotaHttpServer(
        ignore_idempotency_key_bug=True,
        fault_timeout_delay_seconds=0.12,
    ) as fault_buggy_server:
        fault_buggy_machine = build_http_state_machine(
            scenario_name="http_quota_api_fault_bug",
            server_base_url=fault_buggy_server.base_url,
            enable_fault_injection=True,
            adapter_timeout_seconds=0.05,
            fault_timeout_delay_seconds=0.12,
        )
        fault_buggy_discovery = run_stateful_test(
            fault_buggy_machine,
            max_examples=max(max_examples, 30),
            stateful_step_count=stateful_step_count,
            seed=seed,
        )

    if fault_buggy_discovery.failure_report is None:
        raise RuntimeError(
            "Expected fault-injected buggy HTTP server to violate oracle invariant."
        )

    fault_seq = fault_buggy_discovery.failure_report.operation_sequence
    fault_buggy_replay = replay_http_sequence(
        fault_seq,
        ignore_idempotency_key_bug=True,
        scenario_name="http_quota_api_fault_buggy_replay",
    )
    fault_fixed_replay = replay_http_sequence(
        fault_seq,
        ignore_idempotency_key_bug=False,
        scenario_name="http_quota_api_fault_fixed_replay",
    )

    return HttpDemoResults(
        passing_run=passing_run,
        buggy_discovery=buggy_discovery,
        buggy_replay=buggy_replay,
        fixed_replay=fixed_replay,
        passing_http_requests=passing_http_requests,
        buggy_http_requests=buggy_http_requests,
        fault_passing_run=fault_passing_run,
        fault_buggy_discovery=fault_buggy_discovery,
        fault_buggy_replay=fault_buggy_replay,
        fault_fixed_replay=fault_fixed_replay,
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

    if (
        results.fault_passing_run is not None
        and results.fault_buggy_discovery is not None
        and results.fault_buggy_replay is not None
        and results.fault_fixed_replay is not None
    ):
        print("\n=== 4. Deterministic Fault Injection & Replay ===")
        print(
            f"Healthy server under faults -> passed={results.fault_passing_run.passed}"
        )
        if results.fault_passing_run.metrics is not None:
            print(
                "Observed outcomes under faults:",
                results.fault_passing_run.metrics.outcome_counts,
            )
        fault_bug_inv = (
            results.fault_buggy_discovery.failure_report.violated_invariant.invariant_name
            if results.fault_buggy_discovery.failure_report is not None
            else None
        )
        fault_seq_len = (
            len(results.fault_buggy_discovery.failure_report.operation_sequence)
            if results.fault_buggy_discovery.failure_report is not None
            else 0
        )
        print(
            f"Buggy server under faults -> passed={results.fault_buggy_discovery.passed} "
            f"(shrunk_steps={fault_seq_len}, violation={fault_bug_inv})"
        )
        print(
            f"Fault replay on buggy server -> passed={results.fault_buggy_replay.passed} "
            f"(steps={results.fault_buggy_replay.steps_executed})"
        )
        print(
            f"Fault replay on fixed server -> passed={results.fault_fixed_replay.passed} "
            f"(steps={results.fault_fixed_replay.steps_executed})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
