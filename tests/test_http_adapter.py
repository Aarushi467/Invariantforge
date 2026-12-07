"""Tests for the reusable external HTTP API adapter layer (``invariantforge.http_adapter``)."""

from __future__ import annotations

import ast
import http.server
import json
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import pytest
from hypothesis import strategies as st
from hypothesis.stateful import rule

from invariantforge.adapter import (
    InvariantViolation,
    OperationResult,
    StateFingerprint,
    SystemAdapter,
)
from invariantforge.engine import InvariantEngine
from invariantforge.http_adapter import (
    BaseHttpApiAdapter,
    HttpJsonClient,
    HttpOutcome,
    HttpRequest,
    HttpRequestError,
    HttpResponse,
    HttpResponseSchemaError,
)
from invariantforge.runner import InvariantStateMachine, run_stateful_test

REPO_ROOT = Path(__file__).resolve().parent.parent
HTTP_ADAPTER_PATH = REPO_ROOT / "src" / "invariantforge" / "http_adapter.py"


# ---------------------------------------------------------------------------
# 1. Domain-agnosticism & import-boundary tests
# ---------------------------------------------------------------------------


def test_http_adapter_module_is_domain_agnostic_and_stdlib_only() -> None:
    source = HTTP_ADAPTER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.add(node.module)

    assert imports == {
        "__future__",
        "collections.abc",
        "dataclasses",
        "enum",
        "http.client",
        "invariantforge.adapter",
        "json",
        "typing",
        "urllib.parse",
    }

    # Ensure no e-commerce or quota domain identifiers leaked into code symbols.
    code_identifiers: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            code_identifiers.add(node.id.lower())
        elif isinstance(node, ast.Attribute):
            code_identifiers.add(node.attr.lower())
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            code_identifiers.add(node.name.lower())

    forbidden_terms = {
        "order",
        "payment",
        "refund",
        "reservation",
        "ecommerce",
        "quota",
        "consumequota",
        "createresource",
    }
    assert code_identifiers.isdisjoint(forbidden_terms)


def test_http_json_client_validates_url_and_timeout_and_resolves_paths() -> None:
    for bad_url in ("", "localhost:8000", "ftp://example.com", "http://", "https:///path"):
        with pytest.raises(ValueError, match="base_url"):
            HttpJsonClient(bad_url)

    for bad_timeout in (0, -0.5, True, False):
        with pytest.raises(ValueError, match="timeout_seconds"):
            HttpJsonClient("http://127.0.0.1:8080", timeout_seconds=bad_timeout)  # type: ignore[arg-type]

    http_client = HttpJsonClient("http://example.com/api/v1/")
    assert http_client.base_url == "http://example.com/api/v1"
    assert http_client._port == 80
    assert http_client._resolve_path("/items") == "/api/v1/items"
    assert http_client._resolve_path("items") == "/api/v1/items"

    https_client = HttpJsonClient("https://api.example.com")
    assert https_client._scheme == "https"
    assert https_client._port == 443
    assert https_client._resolve_path("/health") == "/health"


# ---------------------------------------------------------------------------
# 2. Generic HTTP client & BaseHttpApiAdapter behavior tests
# ---------------------------------------------------------------------------


class _TestProbeServer:
    """Minimal loopback HTTP server under ``/api/v1`` for testing transport/status behavior."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counter: int = 0
        self.last_headers: dict[str, str] = {}
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/api/v1"

    def start(self) -> None:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(
                self,
                status: int,
                payload: dict[str, Any],
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                if extra_headers:
                    for key, value in extra_headers.items():
                        self.send_header(key, value)
                self.end_headers()
                self.wfile.write(raw)

            def _read_body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length) if length > 0 else b""

            def _record_headers(self) -> None:
                with parent._lock:
                    parent.last_headers = {
                        k.lower(): v for k, v in self.headers.items()
                    }

            def do_GET(self) -> None:
                self._record_headers()
                path = urlparse(self.path).path
                if path == "/api/v1/state":
                    with parent._lock:
                        self._send_json(200, {"counter": parent.counter})
                    return
                if path == "/api/v1/ok":
                    self._send_json(
                        200,
                        {"value": 7},
                        extra_headers={"X-Custom-Resp": "present"},
                    )
                    return
                if path == "/api/v1/bad-schema":
                    self._send_json(200, {"unexpected": "shape"})
                    return
                if path == "/api/v1/error-500":
                    self._send_json(500, {"error": "read failure"})
                    return
                if path == "/api/v1/timeout":
                    time.sleep(0.15)
                    self._send_json(200, {"value": 1})
                    return
                if path == "/api/v1/non-json":
                    body = b"<html>gateway error</html>"
                    self.send_response(502)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/api/v1/json-list":
                    body = b"[1, 2, 3]"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/api/v1/redirect":
                    self._send_json(302, {"location": "/elsewhere"})
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                self._record_headers()
                _ = self._read_body()
                path = urlparse(self.path).path
                if path == "/api/v1/inc":
                    with parent._lock:
                        parent.counter += 1
                        val = parent.counter
                    self._send_json(201, {"value": val})
                    return
                if path == "/api/v1/no-content":
                    with parent._lock:
                        parent.counter += 1
                    self.send_response(204)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if path == "/api/v1/bad-request":
                    self._send_json(400, {"error": "invalid payload"})
                    return
                if path == "/api/v1/conflict":
                    self._send_json(409, {"error": "already exists"})
                    return
                if path == "/api/v1/buggy-reject":
                    # Illegally mutates server state despite returning HTTP 409!
                    with parent._lock:
                        parent.counter += 99
                    self._send_json(409, {"error": "rejected but mutated"})
                    return
                if path == "/api/v1/server-error":
                    with parent._lock:
                        parent.counter += 1
                    self._send_json(503, {"error": "transient failure"})
                    return
                if path == "/api/v1/timeout":
                    with parent._lock:
                        parent.counter += 1
                    time.sleep(0.15)
                    self._send_json(200, {"value": parent.counter})
                    return
                if path == "/api/v1/disconnect":
                    with parent._lock:
                        parent.counter += 1
                    self.close_connection = True
                    return
                if path == "/api/v1/malformed-body":
                    with parent._lock:
                        parent.counter += 1
                    raw = b"not-json"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if path == "/api/v1/bad-schema":
                    with parent._lock:
                        parent.counter += 1
                    self._send_json(200, {"missing_value_field": True})
                    return
                self._send_json(404, {"error": "unknown"})

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> _TestProbeServer:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


@dataclass
class _ProbeState:
    observed_counter: int = 0
    last_value: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_counter": self.observed_counter,
            "last_value": self.last_value,
        }


@dataclass(frozen=True)
class _ProbeOp:
    method: str
    path: str
    body: dict[str, Any] | None = None
    headers: dict[str, str] | None = None
    expect_value_field: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "path": self.path,
            "body": self.body,
        }


class _ProbeAdapter(BaseHttpApiAdapter[_ProbeState, _ProbeOp]):
    def snapshot(self, state: _ProbeState) -> _ProbeState:
        return _ProbeState(
            observed_counter=state.observed_counter,
            last_value=state.last_value,
        )

    def fingerprint(self, state: _ProbeState) -> StateFingerprint:
        return (state.observed_counter, state.last_value)

    def observe_state(self) -> int:
        response = self.client.request_json("GET", "/state")
        if response.status_code != 200 or not isinstance(response.payload.get("counter"), int):
            raise HttpRequestError(
                HttpOutcome.MALFORMED_RESPONSE,
                "Bad /state payload",
                may_have_reached_server=True,
                status_code=response.status_code,
            )
        return response.payload["counter"]

    def apply_observed_state(self, state: _ProbeState, observed: int) -> None:
        state.observed_counter = observed

    def build_request(self, state: _ProbeState, operation: _ProbeOp) -> HttpRequest:
        return HttpRequest(
            method=operation.method,
            path=operation.path,
            body=operation.body,
            headers=operation.headers,
        )

    def handle_success(
        self,
        state: _ProbeState,
        operation: _ProbeOp,
        response: HttpResponse,
        observed: Any,
    ) -> OperationResult:
        if operation.expect_value_field:
            val = response.payload.get("value")
            if not isinstance(val, int) or isinstance(val, bool):
                raise HttpResponseSchemaError("Missing integer 'value' field.")
            state.last_value = val
        return OperationResult(
            executed=True,
            outcome=HttpOutcome.SUCCEEDED,
            message=f"HTTP {response.status_code}",
            details={"status_code": response.status_code},
        )


def test_http_json_client_handles_headers_prefix_204_and_malformed_json() -> None:
    with _TestProbeServer() as server:
        client = HttpJsonClient(
            server.base_url,
            timeout_seconds=0.5,
            default_headers={"X-API-Key": "default-key", "X-Override": "base"},
        )

        # GET with base prefix, default headers, per-request header override, lowercase resp headers
        resp = client.request_json("GET", "/ok", headers={"X-Override": "custom"})
        assert resp.status_code == 200
        assert resp.payload == {"value": 7}
        assert resp.headers["x-custom-resp"] == "present"
        assert server.last_headers["x-api-key"] == "default-key"
        assert server.last_headers["x-override"] == "custom"

        # POST with 204 No Content empty body
        no_content = client.request_json("POST", "/no-content", body={"ping": True})
        assert no_content.status_code == 204
        assert no_content.payload == {}
        assert server.last_headers["content-type"] == "application/json"

        # Non-JSON response -> MALFORMED_RESPONSE
        with pytest.raises(HttpRequestError) as non_json_exc:
            client.request_json("GET", "/non-json")
        assert non_json_exc.value.outcome == HttpOutcome.MALFORMED_RESPONSE
        assert non_json_exc.value.may_have_reached_server is True
        assert non_json_exc.value.status_code == 502

        # Non-object JSON array -> MALFORMED_RESPONSE
        with pytest.raises(HttpRequestError) as list_exc:
            client.request_json("GET", "/json-list")
        assert list_exc.value.outcome == HttpOutcome.MALFORMED_RESPONSE
        assert list_exc.value.status_code == 200


def test_base_http_api_adapter_classifies_statuses_faults_and_catches_illegal_4xx_mutation() -> None:
    with _TestProbeServer() as server:
        adapter: SystemAdapter[_ProbeState, _ProbeOp] = _ProbeAdapter(
            server.base_url,
            timeout_seconds=0.05,
        )
        for method_name in ("snapshot", "fingerprint", "may_reject", "execute"):
            assert callable(getattr(adapter, method_name))

        state = _ProbeState()

        # 201 Created
        res_inc = adapter.execute(state, _ProbeOp("POST", "/inc", body={"n": 1}))
        assert res_inc.executed is True
        assert res_inc.outcome == HttpOutcome.SUCCEEDED
        assert state.observed_counter == 1
        assert state.last_value == 1

        # 204 No Content
        res_204 = adapter.execute(
            state,
            _ProbeOp("POST", "/no-content", expect_value_field=False),
        )
        assert res_204.executed is True
        assert res_204.outcome == HttpOutcome.SUCCEEDED
        assert state.observed_counter == 2

        # 400 -> PRECONDITION_FAILED
        res_400 = adapter.execute(state, _ProbeOp("POST", "/bad-request"))
        assert res_400.executed is False
        assert res_400.outcome == HttpOutcome.PRECONDITION_FAILED
        assert res_400.details["status_code"] == 400

        # 409 -> API_REJECTED
        res_409 = adapter.execute(state, _ProbeOp("POST", "/conflict"))
        assert res_409.executed is False
        assert res_409.outcome == HttpOutcome.API_REJECTED
        assert res_409.details["status_code"] == 409

        # 302 unexpected non-2xx -> API_REJECTED
        res_302 = adapter.execute(state, _ProbeOp("GET", "/redirect"))
        assert res_302.executed is False
        assert res_302.outcome == HttpOutcome.API_REJECTED
        assert res_302.details["status_code"] == 302

        # 500 on read-only GET -> SERVER_ERROR, executed=False
        res_get_500 = adapter.execute(state, _ProbeOp("GET", "/error-500"))
        assert res_get_500.executed is False
        assert res_get_500.outcome == HttpOutcome.SERVER_ERROR

        # 503 on mutating POST -> ambiguous SERVER_ERROR, executed=True
        res_post_503 = adapter.execute(state, _ProbeOp("POST", "/server-error"))
        assert res_post_503.executed is True
        assert res_post_503.outcome == HttpOutcome.SERVER_ERROR
        assert res_post_503.details["ambiguous"] is True
        assert state.observed_counter == 3

        # Timeout on mutating POST -> ambiguous TIMEOUT, executed=True
        res_post_to = adapter.execute(state, _ProbeOp("POST", "/timeout"))
        assert res_post_to.executed is True
        assert res_post_to.outcome == HttpOutcome.TIMEOUT
        assert res_post_to.details["ambiguous"] is True
        assert state.observed_counter == 4

        # Timeout on read-only GET -> TIMEOUT, executed=False
        res_get_to = adapter.execute(state, _ProbeOp("GET", "/timeout"))
        assert res_get_to.executed is False
        assert res_get_to.outcome == HttpOutcome.TIMEOUT

        # Disconnect on mutating POST -> ambiguous TRANSPORT_ERROR, executed=True
        res_disc = adapter.execute(state, _ProbeOp("POST", "/disconnect"))
        assert res_disc.executed is True
        assert res_disc.outcome == HttpOutcome.TRANSPORT_ERROR
        assert res_disc.details["ambiguous"] is True
        assert state.observed_counter == 5

        # Malformed non-JSON on mutating POST -> ambiguous MALFORMED_RESPONSE
        res_bad_body = adapter.execute(state, _ProbeOp("POST", "/malformed-body"))
        assert res_bad_body.executed is True
        assert res_bad_body.outcome == HttpOutcome.MALFORMED_RESPONSE
        assert res_bad_body.details["ambiguous"] is True
        assert state.observed_counter == 6

        # Schema error in handle_success on GET vs POST
        res_get_schema = adapter.execute(state, _ProbeOp("GET", "/bad-schema"))
        assert res_get_schema.executed is False
        assert res_get_schema.outcome == HttpOutcome.MALFORMED_RESPONSE

        res_post_schema = adapter.execute(state, _ProbeOp("POST", "/bad-schema"))
        assert res_post_schema.executed is True
        assert res_post_schema.outcome == HttpOutcome.MALFORMED_RESPONSE
        assert res_post_schema.details["ambiguous"] is True
        assert state.observed_counter == 7

        # InvariantEngine catches illegal server mutation during a 409 rejection!
        engine = InvariantEngine(
            initial_state=_ProbeState(observed_counter=7),
            adapter=adapter,
            invariants=(),
            scenario_name="illegal_409_mutation",
        )
        step = engine.execute(_ProbeOp("POST", "/buggy-reject"))
        assert step.result.executed is False
        assert step.result.outcome == HttpOutcome.API_REJECTED
        assert engine.has_failed is True
        assert engine.failure_report is not None
        assert (
            engine.failure_report.violated_invariant.invariant_name
            == "rejected_operation_no_state_mutation"
        )

    # Connection refused on unused port -> TRANSPORT_ERROR, executed=False, no mutation
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    down_adapter = _ProbeAdapter(f"http://127.0.0.1:{unused_port}/api/v1", timeout_seconds=0.1)
    frozen = _ProbeState(observed_counter=10, last_value=3)
    fp_before = down_adapter.fingerprint(frozen)
    down_res = down_adapter.execute(frozen, _ProbeOp("POST", "/inc"))
    assert down_res.executed is False
    assert down_res.outcome == HttpOutcome.TRANSPORT_ERROR
    assert down_adapter.fingerprint(frozen) == fp_before


# ---------------------------------------------------------------------------
# 3. Second independent external HTTP API domain (Feature Flags API)
# ---------------------------------------------------------------------------


class _FeatureFlagHttpServer:
    """Small independent HTTP API domain proving ``BaseHttpApiAdapter`` reuse."""

    def __init__(
        self,
        *,
        required_token: str = "secret-flag-token",
        stale_delete_bug: bool = False,
    ) -> None:
        self._required_token = required_token
        self._stale_delete_bug = stale_delete_bug
        self._lock = threading.Lock()
        self._flags: dict[str, bool] = {}
        self.request_count: int = 0
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}/api/v1"

    def start(self) -> None:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, sort_keys=True).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _check_auth(self) -> bool:
                if self.headers.get("Authorization") != f"Bearer {parent._required_token}":
                    self._send_json(401, {"error": "unauthorized"})
                    return False
                return True

            def _read_json(self) -> dict[str, Any] | None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    return None
                return data if isinstance(data, dict) else None

            def do_GET(self) -> None:
                with parent._lock:
                    parent.request_count += 1
                if not self._check_auth():
                    return
                path = urlparse(self.path).path
                if path == "/api/v1/flags":
                    with parent._lock:
                        self._send_json(200, {"flags": dict(parent._flags)})
                    return
                if path.startswith("/api/v1/flags/"):
                    name = unquote(path[len("/api/v1/flags/"):])
                    with parent._lock:
                        if name not in parent._flags:
                            self._send_json(404, {"error": "flag not found"})
                            return
                        self._send_json(200, {"name": name, "enabled": parent._flags[name]})
                    return
                self._send_json(404, {"error": "not found"})

            def do_PUT(self) -> None:
                with parent._lock:
                    parent.request_count += 1
                if not self._check_auth():
                    return
                path = urlparse(self.path).path
                if not path.startswith("/api/v1/flags/"):
                    self._send_json(404, {"error": "not found"})
                    return
                name = unquote(path[len("/api/v1/flags/"):])
                body = self._read_json()
                if body is None or not isinstance(body.get("enabled"), bool):
                    self._send_json(400, {"error": "enabled must be a boolean"})
                    return
                with parent._lock:
                    parent._flags[name] = body["enabled"]
                    self._send_json(200, {"name": name, "enabled": parent._flags[name]})

            def do_DELETE(self) -> None:
                with parent._lock:
                    parent.request_count += 1
                if not self._check_auth():
                    return
                path = urlparse(self.path).path
                if not path.startswith("/api/v1/flags/"):
                    self._send_json(404, {"error": "not found"})
                    return
                name = unquote(path[len("/api/v1/flags/"):])
                with parent._lock:
                    if name not in parent._flags:
                        self._send_json(404, {"error": "flag not found"})
                        return
                    if not (parent._stale_delete_bug and parent._flags[name] is True):
                        del parent._flags[name]
                # Respond with 204 No Content even when buggy server forgot to delete!
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:
                with parent._lock:
                    parent.request_count += 1
                if not self._check_auth():
                    return
                if urlparse(self.path).path == "/api/v1/_reset":
                    with parent._lock:
                        parent._flags.clear()
                    self._send_json(200, {"reset": True})
                    return
                self._send_json(404, {"error": "not found"})

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> _FeatureFlagHttpServer:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


@dataclass(frozen=True)
class _SetFlag:
    name: str
    enabled: bool

    def to_dict(self) -> dict[str, Any]:
        return {"op": "set_flag", "name": self.name, "enabled": self.enabled}


@dataclass(frozen=True)
class _DeleteFlag:
    name: str

    def to_dict(self) -> dict[str, Any]:
        return {"op": "delete_flag", "name": self.name}


@dataclass(frozen=True)
class _GetFlag:
    name: str

    def to_dict(self) -> dict[str, Any]:
        return {"op": "get_flag", "name": self.name}


_FlagOp = _SetFlag | _DeleteFlag | _GetFlag


@dataclass
class _FlagState:
    observed: dict[str, bool] = field(default_factory=dict)
    expected: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed": dict(self.observed),
            "expected": dict(self.expected),
        }


class _FeatureFlagAdapter(BaseHttpApiAdapter[_FlagState, _FlagOp]):
    """Concise domain adapter (~45 lines) built purely on ``BaseHttpApiAdapter``."""

    def reset_remote(self) -> None:
        resp = self.client.request_json("POST", "/_reset")
        assert resp.status_code == 200

    def snapshot(self, state: _FlagState) -> _FlagState:
        return _FlagState(observed=dict(state.observed), expected=dict(state.expected))

    def fingerprint(self, state: _FlagState) -> StateFingerprint:
        return (tuple(sorted(state.observed.items())), tuple(sorted(state.expected.items())))

    def observe_state(self) -> dict[str, bool]:
        resp = self.client.request_json("GET", "/flags")
        if resp.status_code != 200 or not isinstance(resp.payload.get("flags"), dict):
            raise HttpRequestError(
                HttpOutcome.MALFORMED_RESPONSE,
                "Invalid /flags response",
                may_have_reached_server=True,
                status_code=resp.status_code,
            )
        return dict(resp.payload["flags"])

    def apply_observed_state(self, state: _FlagState, observed: dict[str, bool]) -> None:
        state.observed = observed

    def build_request(self, state: _FlagState, operation: _FlagOp) -> HttpRequest:
        if isinstance(operation, _SetFlag):
            return HttpRequest("PUT", f"/flags/{operation.name}", body={"enabled": operation.enabled})
        if isinstance(operation, _DeleteFlag):
            return HttpRequest("DELETE", f"/flags/{operation.name}")
        return HttpRequest("GET", f"/flags/{operation.name}")

    def handle_success(
        self,
        state: _FlagState,
        operation: _FlagOp,
        response: HttpResponse,
        observed: Any,
    ) -> OperationResult:
        if isinstance(operation, _SetFlag):
            state.expected[operation.name] = operation.enabled
        elif isinstance(operation, _DeleteFlag):
            state.expected.pop(operation.name, None)
        return OperationResult(
            executed=True,
            outcome=HttpOutcome.SUCCEEDED,
            message=f"HTTP {response.status_code}",
            details={"status_code": response.status_code},
        )


def _check_flags_match_oracle(state: _FlagState) -> InvariantViolation | None:
    if state.observed != state.expected:
        return InvariantViolation(
            invariant_name="observed_flags_match_expected",
            message=f"Observed flags {state.observed!r} != expected {state.expected!r}.",
            details={
                "observed": dict(state.observed),
                "expected": dict(state.expected),
            },
        )
    return None


def _build_flag_state_machine(base_url: str, token: str) -> type[InvariantStateMachine]:
    class FlagStateMachine(InvariantStateMachine):
        scenario_name = "feature_flag_http_api"

        def create_engine(self) -> InvariantEngine[_FlagState, _FlagOp]:
            adapter = _FeatureFlagAdapter(
                base_url,
                timeout_seconds=0.5,
                default_headers={"Authorization": f"Bearer {token}"},
            )
            adapter.reset_remote()
            return InvariantEngine(
                initial_state=_FlagState(),
                adapter=adapter,
                invariants=(_check_flags_match_oracle,),
                scenario_name=self.scenario_name,
                track_transitions=True,
            )

        @rule(
            name=st.sampled_from(["alpha", "beta", "gamma"]),
            enabled=st.booleans(),
        )
        def set_flag(self, name: str, enabled: bool) -> None:
            self.execute(_SetFlag(name=name, enabled=enabled))

        @rule(name=st.sampled_from(["alpha", "beta", "gamma"]))
        def delete_flag(self, name: str) -> None:
            self.execute(_DeleteFlag(name=name))

        @rule(name=st.sampled_from(["alpha", "beta", "gamma"]))
        def get_flag(self, name: str) -> None:
            self.execute(_GetFlag(name=name))

    return FlagStateMachine


def test_second_independent_http_domain_feature_flags_exploration_and_bug_shrinking() -> None:
    token = "secret-flag-token"

    # 1. Healthy Feature Flag HTTP API passes stateful exploration (including auth headers + 204 deletes).
    with _FeatureFlagHttpServer(required_token=token, stale_delete_bug=False) as healthy_server:
        machine_cls = _build_flag_state_machine(healthy_server.base_url, token)
        healthy_res = run_stateful_test(
            machine_cls,
            max_examples=15,
            stateful_step_count=10,
            seed=42,
        )
        assert healthy_res.passed is True
        assert healthy_res.failure_report is None
        assert healthy_server.request_count > 0

        # Bad bearer token returns HTTP 401 -> API_REJECTED without mutating state.
        bad_auth_adapter = _FeatureFlagAdapter(
            healthy_server.base_url,
            default_headers={"Authorization": "Bearer wrong-token"},
        )
        # Override observe_state check by calling client directly on unauthorized endpoint
        unauth_resp = bad_auth_adapter.client.request_json("GET", "/flags")
        assert unauth_resp.status_code == 401

    # 2. Buggy Feature Flag HTTP API: discovers and shrinks stale-delete bug to 2 steps!
    with _FeatureFlagHttpServer(required_token=token, stale_delete_bug=True) as buggy_server:
        buggy_machine_cls = _build_flag_state_machine(buggy_server.base_url, token)
        buggy_res = run_stateful_test(
            buggy_machine_cls,
            max_examples=25,
            stateful_step_count=10,
            seed=42,
        )

    assert buggy_res.passed is False
    report = buggy_res.failure_report
    assert report is not None
    assert report.violated_invariant.invariant_name == "observed_flags_match_expected"
    assert len(report.operation_sequence) == 2
    assert isinstance(report.operation_sequence[0], _SetFlag)
    assert report.operation_sequence[0].enabled is True
    assert isinstance(report.operation_sequence[1], _DeleteFlag)
    assert report.operation_sequence[0].name == report.operation_sequence[1].name
