"""Reusable, domain-agnostic external HTTP API integration layer.

Provides stdlib-only HTTP JSON transport, error/status classification, and a
``SystemAdapter``-compatible base class (``BaseHttpApiAdapter``) that any
external HTTP API domain can subclass without reimplementing connection
management, timeout handling, malformed-response handling, or HTTP status
classification.

This module intentionally has zero domain-specific concepts (no e-commerce,
order, payment, reservation, quota, or resource schemas) and is opt-in so the
non-HTTP generic core (``adapter``, ``metrics``, ``runner``, ``engine``)
remains completely free of HTTP imports.
"""

from __future__ import annotations

import http.client
import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Generic
from urllib.parse import urlparse

from invariantforge.adapter import (
    OpT,
    OperationResult,
    StateFingerprint,
    StateT,
)


class HttpOutcome(StrEnum):
    """Standard HTTP-layer outcomes compatible with ``OperationResult`` and metrics.

    ``PRECONDITION_FAILED`` matches ``invariantforge.metrics.PRECONDITION_FAILED_OUTCOME``
    so HTTP 400 validation rejections are counted cleanly under
    ``ExplorationMetrics.precondition_failed_steps``.
    """

    SUCCEEDED = "SUCCEEDED"
    IDEMPOTENT_REPLAY = "IDEMPOTENT_REPLAY"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"
    API_REJECTED = "API_REJECTED"
    SERVER_ERROR = "SERVER_ERROR"
    TIMEOUT = "TIMEOUT"
    MALFORMED_RESPONSE = "MALFORMED_RESPONSE"
    TRANSPORT_ERROR = "TRANSPORT_ERROR"


class HttpRequestError(Exception):
    """Classified HTTP transport, timeout, or JSON-decoding failure."""

    def __init__(
        self,
        outcome: HttpOutcome,
        message: str,
        *,
        may_have_reached_server: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.outcome = outcome
        self.may_have_reached_server = may_have_reached_server
        self.status_code = status_code


class HttpResponseSchemaError(ValueError):
    """Raised by domain parsers when an HTTP 2xx JSON payload has an invalid schema."""


@dataclass(frozen=True)
class HttpRequest:
    """Declarative HTTP JSON request built by a domain adapter for one operation."""

    method: str
    path: str
    body: Mapping[str, Any] | None = None
    headers: Mapping[str, str] | None = None
    mutating: bool | None = None

    @property
    def is_mutating(self) -> bool:
        """Return True if this request may mutate remote server state."""
        if self.mutating is not None:
            return self.mutating
        return self.method.upper() not in {"GET", "HEAD", "OPTIONS"}


@dataclass(frozen=True)
class HttpResponse:
    """Parsed JSON HTTP response returned by ``HttpJsonClient``."""

    status_code: int
    payload: dict[str, Any]
    headers: Mapping[str, str]


class HttpJsonClient:
    """Lightweight stdlib HTTP/HTTPS JSON client with strict error classification.

    Handles base-URL parsing (including optional base path prefix), timeouts,
    connection lifecycle cleanup, UTF-8 JSON object decoding, and accurate
    tracking of whether a failed request may have reached the remote server.
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 2.0,
        default_headers: Mapping[str, str] | None = None,
    ) -> None:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError(
                f"timeout_seconds must be a positive number, got {timeout_seconds!r}."
            )

        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(
                "base_url must be an explicit http:// or https:// URL with a host, "
                f"got {base_url!r}."
            )

        self.base_url: str = base_url.rstrip("/")
        self._scheme: str = parsed.scheme
        self._host: str = parsed.hostname
        self._port: int = (
            parsed.port
            if parsed.port is not None
            else (443 if parsed.scheme == "https" else 80)
        )
        self._base_path: str = parsed.path.rstrip("/")
        self.timeout_seconds: float = float(timeout_seconds)
        self._default_headers: dict[str, str] = dict(default_headers or {})

    def _resolve_path(self, path: str) -> str:
        normalized = path if path.startswith("/") else f"/{path}"
        if not self._base_path:
            return normalized
        return f"{self._base_path}{normalized}"

    def _open_connection(self) -> http.client.HTTPConnection:
        if self._scheme == "https":
            return http.client.HTTPSConnection(
                self._host,
                self._port,
                timeout=self.timeout_seconds,
            )
        return http.client.HTTPConnection(
            self._host,
            self._port,
            timeout=self.timeout_seconds,
        )

    def request_json(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        """Send an HTTP request and parse a JSON object response."""
        req_headers = dict(self._default_headers)
        if headers:
            req_headers.update(headers)

        payload_bytes: bytes | None = None
        if body is not None:
            payload_bytes = json.dumps(dict(body), sort_keys=True).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")

        full_path = self._resolve_path(path)
        conn = self._open_connection()
        connected = False
        try:
            conn.connect()
            connected = True
            conn.request(
                method.upper(),
                full_path,
                body=payload_bytes,
                headers=req_headers,
            )
            response = conn.getresponse()
            raw = response.read()
            status_code = response.status
            response_headers = {k.lower(): v for k, v in response.getheaders()}
        except TimeoutError as exc:
            raise HttpRequestError(
                HttpOutcome.TIMEOUT,
                f"TimeoutError: {exc}",
                may_have_reached_server=connected,
            ) from exc
        except (OSError, http.client.HTTPException) as exc:
            raise HttpRequestError(
                HttpOutcome.TRANSPORT_ERROR,
                f"{type(exc).__name__}: {exc}",
                may_have_reached_server=connected,
            ) from exc
        finally:
            conn.close()

        if status_code == 204 and not raw:
            return HttpResponse(
                status_code=status_code,
                payload={},
                headers=response_headers,
            )

        try:
            decoded = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HttpRequestError(
                HttpOutcome.MALFORMED_RESPONSE,
                f"Invalid JSON response (HTTP {status_code}): {exc}",
                may_have_reached_server=True,
                status_code=status_code,
            ) from exc

        if not isinstance(decoded, dict):
            raise HttpRequestError(
                HttpOutcome.MALFORMED_RESPONSE,
                f"Expected JSON object response (HTTP {status_code}), "
                f"got {type(decoded).__name__}.",
                may_have_reached_server=True,
                status_code=status_code,
            )

        return HttpResponse(
            status_code=status_code,
            payload=decoded,
            headers=response_headers,
        )

    def send(self, request: HttpRequest) -> HttpResponse:
        """Execute a declarative ``HttpRequest`` and return its ``HttpResponse``."""
        return self.request_json(
            request.method,
            request.path,
            body=request.body,
            headers=request.headers,
        )


class BaseHttpApiAdapter(Generic[StateT, OpT]):
    """Reusable ``SystemAdapter`` base for external HTTP JSON APIs.

    Encapsulates generic HTTP execution, timeout/transport/malformed-response
    error handling, status-code classification (``400`` vs ``4xx`` vs ``5xx``
    vs ``2xx``), optional post-request state observation, and safe handling of
    ambiguous faults on mutating requests.

    Domain subclasses keep all domain-specific state, operations, oracle logic,
    and schema validation by implementing:
    - ``snapshot(state)``
    - ``fingerprint(state)``
    - ``build_request(state, operation)``
    - ``handle_success(state, operation, response, observed)``

    And optionally overriding:
    - ``observe_state()`` & ``apply_observed_state(state, observed)``
    - ``handle_ambiguous_fault(...)`` (e.g., to record pending oracle state)
    - ``handle_api_rejection(...)``
    - ``classify_error_status(status_code)``
    - ``may_reject(state, operation)``
    """

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 2.0,
        default_headers: Mapping[str, str] | None = None,
        client: HttpJsonClient | None = None,
    ) -> None:
        self.client: HttpJsonClient = (
            client
            if client is not None
            else HttpJsonClient(
                base_url,
                timeout_seconds=timeout_seconds,
                default_headers=default_headers,
            )
        )
        self.base_url: str = self.client.base_url

    def snapshot(self, state: StateT) -> StateT:
        """Return an isolated copy of ``state`` safe from subsequent mutations."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement snapshot()."
        )

    def fingerprint(self, state: StateT) -> StateFingerprint:
        """Return a deterministic, hashable value fingerprint of ``state``."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement fingerprint()."
        )

    def may_reject(self, state: StateT, operation: OpT) -> bool:
        """Default to ``True`` so rejected-operation immutability is always checked."""
        return True

    def build_request(self, state: StateT, operation: OpT) -> HttpRequest:
        """Translate a domain ``operation`` into an ``HttpRequest``."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement build_request()."
        )

    def observe_state(self) -> Any:
        """Optionally query the remote API after a request to capture server state.

        Subclasses that inspect remote state via a follow-up ``GET`` override
        this method and ``apply_observed_state()``. Returns ``None`` by default.
        """
        return None

    def apply_observed_state(self, state: StateT, observed: Any) -> None:
        """Apply a value returned by ``observe_state()`` onto ``state``."""
        return None

    def classify_error_status(self, status_code: int) -> HttpOutcome:
        """Map an HTTP status code >= 400 to a standard ``HttpOutcome``."""
        if status_code >= 500:
            return HttpOutcome.SERVER_ERROR
        if status_code == 400:
            return HttpOutcome.PRECONDITION_FAILED
        return HttpOutcome.API_REJECTED

    def handle_ambiguous_fault(
        self,
        state: StateT,
        operation: OpT,
        observed: Any,
        *,
        outcome: HttpOutcome,
        message: str,
        status_code: int | None = None,
    ) -> OperationResult:
        """Handle an ambiguous fault (timeout, disconnect, 5xx, malformed body) on a mutation.

        Applies any observed server state and marks the step ``executed=True``
        with ``details["ambiguous"] = True`` so ``InvariantEngine`` does not
        misclassify a server-side commit as a rejected-operation mutation.
        Subclasses with a fault-aware oracle can override this hook to record
        pending ambiguous operations.
        """
        if observed is not None:
            self.apply_observed_state(state, observed)
        details: dict[str, Any] = {"ambiguous": True}
        if status_code is not None:
            details["status_code"] = status_code
        return OperationResult(
            executed=True,
            outcome=outcome,
            message=message,
            details=details,
        )

    def handle_api_rejection(
        self,
        state: StateT,
        operation: OpT,
        response: HttpResponse,
        observed: Any,
    ) -> OperationResult:
        """Handle a client/domain HTTP 4xx rejection response.

        Applies ``observed`` (if present) without updating domain oracle state
        so ``InvariantEngine`` automatically detects any illegal server-side
        state mutation that occurred despite the 4xx rejection.
        """
        if observed is not None:
            self.apply_observed_state(state, observed)
        outcome = self.classify_error_status(response.status_code)
        default_msg = (
            "Bad request."
            if response.status_code == 400
            else f"HTTP {response.status_code} rejected."
        )
        return OperationResult(
            executed=False,
            outcome=outcome,
            message=str(response.payload.get("error", default_msg)),
            details={"status_code": response.status_code},
        )

    def handle_success(
        self,
        state: StateT,
        operation: OpT,
        response: HttpResponse,
        observed: Any,
    ) -> OperationResult:
        """Interpret a successful HTTP 2xx JSON response and update domain state.

        Raise ``HttpResponseSchemaError`` if the response payload is missing
        required domain fields or has unexpected field types.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement handle_success()."
        )

    def execute(self, state: StateT, operation: OpT) -> OperationResult:
        """Execute one domain operation over HTTP with structured outcome handling."""
        request = self.build_request(state, operation)

        try:
            response = self.client.send(request)
        except HttpRequestError as exc:
            if not exc.may_have_reached_server:
                return OperationResult(
                    executed=False,
                    outcome=exc.outcome,
                    message=f"HTTP {exc.outcome.value.lower()}: {exc}",
                    details={"error": str(exc)},
                )
            try:
                observed_after = self.observe_state()
            except HttpRequestError:
                return OperationResult(
                    executed=False,
                    outcome=exc.outcome,
                    message=f"HTTP {exc.outcome.value.lower()}: {exc}",
                    details={"error": str(exc)},
                )

            if request.is_mutating:
                return self.handle_ambiguous_fault(
                    state,
                    operation,
                    observed_after,
                    outcome=exc.outcome,
                    message=f"Ambiguous HTTP fault ({exc.outcome.value}): {exc}",
                    status_code=exc.status_code,
                )

            if observed_after is not None:
                self.apply_observed_state(state, observed_after)
            return OperationResult(
                executed=False,
                outcome=exc.outcome,
                message=f"{request.method.upper()} failed ({exc.outcome.value}): {exc}",
                details={"error": str(exc)},
            )

        try:
            observed_after = self.observe_state()
        except HttpRequestError as exc:
            return OperationResult(
                executed=False,
                outcome=exc.outcome,
                message=f"Failed to observe HTTP state: {exc}",
                details={"error": str(exc)},
            )

        if response.status_code >= 500:
            err_msg = str(
                response.payload.get(
                    "error",
                    f"HTTP {response.status_code} server error.",
                )
            )
            if request.is_mutating:
                return self.handle_ambiguous_fault(
                    state,
                    operation,
                    observed_after,
                    outcome=HttpOutcome.SERVER_ERROR,
                    message=f"HTTP {response.status_code}: {err_msg}",
                    status_code=response.status_code,
                )
            if observed_after is not None:
                self.apply_observed_state(state, observed_after)
            return OperationResult(
                executed=False,
                outcome=HttpOutcome.SERVER_ERROR,
                message=f"HTTP {response.status_code}: {err_msg}",
                details={"status_code": response.status_code},
            )

        if response.status_code >= 400:
            return self.handle_api_rejection(
                state,
                operation,
                response,
                observed_after,
            )

        if not (200 <= response.status_code < 300):
            if observed_after is not None:
                self.apply_observed_state(state, observed_after)
            return OperationResult(
                executed=False,
                outcome=HttpOutcome.API_REJECTED,
                message=f"Unexpected HTTP {response.status_code} response.",
                details={"status_code": response.status_code},
            )

        if observed_after is not None:
            self.apply_observed_state(state, observed_after)

        try:
            return self.handle_success(state, operation, response, observed_after)
        except HttpResponseSchemaError as exc:
            if request.is_mutating:
                return self.handle_ambiguous_fault(
                    state,
                    operation,
                    observed_after,
                    outcome=HttpOutcome.MALFORMED_RESPONSE,
                    message=f"Malformed HTTP {response.status_code} payload: {exc}",
                    status_code=response.status_code,
                )
            return OperationResult(
                executed=False,
                outcome=HttpOutcome.MALFORMED_RESPONSE,
                message=f"Malformed HTTP {response.status_code} payload: {exc}",
                details={"status_code": response.status_code},
            )


__all__ = [
    "BaseHttpApiAdapter",
    "HttpJsonClient",
    "HttpOutcome",
    "HttpRequest",
    "HttpRequestError",
    "HttpResponse",
    "HttpResponseSchemaError",
]
