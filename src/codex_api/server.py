"""ThreadingHTTPServer exposing OpenAI-compatible endpoints over Codex."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from .auth import AuthError, AuthManager
from .config import DEFAULT_MODEL, Settings
from .models import ModelResolver
from .security import (
    SecurityPolicy,
    build_policy,
    cors_response_origin,
    is_allowed_host,
    is_allowed_origin,
    is_allowed_remote,
    is_authorized,
    validate_security_settings,
)
from .translate import (
    UpstreamStreamError,
    aggregate_chat_message,
    chat_to_responses,
    collect_final_response,
    iter_chat_chunks,
    normalize_responses_body,
)
from .upstream import Upstream, UpstreamError, iter_sse, parse_sse_events


class AppState:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = httpx.Client(timeout=httpx.Timeout(600.0, connect=30.0))
        self.auth = AuthManager(settings, self.client)
        self.upstream = Upstream(settings, self.client, self.auth)
        self.models = ModelResolver(self.upstream, settings)
        self.policy: SecurityPolicy = build_policy(settings)

    def close(self) -> None:
        self.client.close()


class CodexHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], app: AppState):
        super().__init__(address, CodexRequestHandler)
        self.app = app


def _uses_replay_state(body: dict[str, Any]) -> bool:
    if isinstance(body.get("previous_response_id"), str):
        return True
    items = body.get("input")
    if isinstance(items, list):
        return any(
            isinstance(item, dict)
            and item.get("type") == "item_reference"
            and isinstance(item.get("id"), str)
            for item in items
        )
    return False


def _is_json_content_type(value: str | None) -> bool:
    if not value:
        return False
    media_type = value.split(";", 1)[0].strip().lower()
    return media_type == "application/json" or media_type.endswith("+json")


class CodexRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "codex-api"
    _sent = False

    # --- logging -------------------------------------------------------- #
    def log_message(self, *args: Any) -> None:  # noqa: D401 - silence default logs
        pass

    @property
    def app(self) -> AppState:
        return self.server.app  # type: ignore[attr-defined]

    # --- helpers -------------------------------------------------------- #
    def _cors_origin(self) -> str | None:
        return cors_response_origin(self.headers.get("Origin"), self.app.policy)

    def _apply_cors(self) -> None:
        origin = self._cors_origin()
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            if origin != "*":
                self.send_header("Vary", "Origin")

    def _send_json(self, status: int, obj: Any) -> None:
        payload = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self._apply_cors()
        self.end_headers()
        self._sent = True
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _send_error_json(
        self, status: int, message: str, error_type: str = "invalid_request_error"
    ) -> None:
        self._send_json(status, {"error": {"message": message, "type": error_type}})

    def _safe_error(self, status: int, message: str, error_type: str) -> None:
        if self._sent:
            return
        try:
            self._send_error_json(status, message, error_type)
        except (BrokenPipeError, ConnectionError):
            pass

    def _start_stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self._apply_cors()
        self.end_headers()
        self._sent = True
        self.close_connection = True

    def _write_sse(self, obj: Any) -> None:
        self.wfile.write(b"data: " + json.dumps(obj).encode("utf-8") + b"\n\n")
        self.wfile.flush()

    def _read_body(self) -> bytes | None:
        encoding = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in encoding:
            self._send_error_json(411, "Chunked request bodies are not supported.")
            return None
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            return b""
        try:
            length = int(length_header)
        except ValueError:
            self._send_error_json(400, "Invalid Content-Length header.")
            return None
        if length < 0:
            self._send_error_json(400, "Invalid Content-Length header.")
            return None
        cap = self.app.policy.max_body_bytes
        if cap > 0 and length > cap:
            self._send_error_json(413, "Request body too large.", "payload_too_large")
            return None
        return self.rfile.read(length)

    def _read_json_body(self) -> dict[str, Any] | None:
        has_body = self.headers.get("Content-Length") not in (None, "0")
        if has_body and not _is_json_content_type(self.headers.get("Content-Type")):
            self._send_error_json(
                415,
                "Request body must use Content-Type: application/json.",
                "unsupported_media_type",
            )
            return None
        raw = self._read_body()
        if raw is None:
            return None
        try:
            obj = json.loads(raw or b"{}")
        except ValueError:
            self._send_error_json(400, "Request body must be valid JSON.")
            return None
        if not isinstance(obj, dict):
            self._send_error_json(400, "Request body must be a JSON object.")
            return None
        return obj

    def _gate(self, require_key: bool) -> bool:
        policy = self.app.policy
        if not is_allowed_remote(self.client_address[0], policy):
            self._send_error_json(403, "Forbidden.", "forbidden")
            return False
        if not is_allowed_host(self.headers.get("Host"), policy):
            self._send_error_json(403, "Invalid Host header.", "forbidden")
            return False
        if not is_allowed_origin(self.headers.get("Origin"), policy):
            self._send_error_json(403, "Origin not allowed.", "forbidden")
            return False
        if require_key and not is_authorized(self.headers.get("Authorization"), policy):
            self._send_error_json(401, "Missing or invalid API key.", "invalid_api_key")
            return False
        return True

    def _send_upstream_error(self, response: httpx.Response) -> None:
        text = response.read().decode("utf-8", "replace")
        message = text
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                message = (
                    parsed.get("detail")
                    or (parsed.get("error") or {}).get("message")
                    or text
                )
        except (ValueError, AttributeError):
            pass
        self._send_error_json(
            response.status_code, str(message) or "Upstream error.", "upstream_error"
        )

    # --- routes --------------------------------------------------------- #
    def do_OPTIONS(self) -> None:
        self._sent = False
        if not self._gate(require_key=False):
            return
        self.send_response(204)
        origin = self._cors_origin()
        if origin is not None:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            if origin != "*":
                self.send_header("Vary", "Origin")
        self.send_header("Content-Length", "0")
        self.end_headers()
        self._sent = True

    def do_GET(self) -> None:
        self._sent = False
        path = urlsplit(self.path).path
        if path == "/health":
            if not self._gate(require_key=False):
                return
            self._send_json(200, {"ok": True, "replay_state": "stateless"})
            return
        if path == "/v1/models":
            if not self._gate(require_key=True):
                return
            self._handle_models()
            return
        if not self._gate(require_key=False):
            return
        self._send_error_json(404, "Route not found.", "not_found_error")

    def do_POST(self) -> None:
        self._sent = False
        path = urlsplit(self.path).path
        if path == "/v1/chat/completions":
            if not self._gate(require_key=True):
                return
            self._handle_chat()
            return
        if path == "/v1/responses":
            if not self._gate(require_key=True):
                return
            self._handle_responses()
            return
        if not self._gate(require_key=False):
            return
        self._send_error_json(404, "Route not found.", "not_found_error")

    # --- handlers ------------------------------------------------------- #
    def _handle_models(self) -> None:
        try:
            models = self.app.models.resolve()
        except AuthError as exc:
            self._safe_error(500, str(exc), "server_error")
            return
        except UpstreamError as exc:
            self._safe_error(exc.status, exc.body, "upstream_error")
            return
        except httpx.HTTPError as exc:
            self._safe_error(502, f"Upstream request failed: {exc}", "upstream_error")
            return
        self._send_json(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": model,
                        "object": "model",
                        "created": 0,
                        "owned_by": "codex-oauth",
                    }
                    for model in models
                ],
            },
        )

    def _handle_chat(self) -> None:
        settings = self.app.settings
        body = self._read_json_body()
        if body is None:
            return
        if not isinstance(body.get("messages"), list):
            self._send_error_json(400, "`messages` must be an array.")
            return

        stream = body.get("stream") is True
        model = body.get("model") or DEFAULT_MODEL
        completion_id = f"chatcmpl_{uuid4().hex}"
        created = int(time.time())
        responses_body = chat_to_responses(body, settings)

        try:
            with self.app.upstream.stream("POST", "/responses", responses_body) as resp:
                if resp.status_code >= 400:
                    self._send_upstream_error(resp)
                    return
                events = parse_sse_events(iter_sse(resp.iter_lines()))
                chunks = iter_chat_chunks(
                    events, model=model, completion_id=completion_id, created=created
                )
                if stream:
                    self._stream_chat(chunks)
                else:
                    message, finish_reason, usage = aggregate_chat_message(chunks)
                    self._send_json(
                        200,
                        {
                            "id": completion_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": message,
                                    "finish_reason": finish_reason,
                                }
                            ],
                            "usage": usage
                            or {
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "total_tokens": 0,
                            },
                        },
                    )
        except AuthError as exc:
            self._safe_error(500, str(exc), "server_error")
        except UpstreamStreamError as exc:
            self._safe_error(502, str(exc), "upstream_error")
        except httpx.HTTPError as exc:
            self._safe_error(502, f"Upstream request failed: {exc}", "upstream_error")

    def _stream_chat(self, chunks: Any) -> None:
        self._start_stream()
        try:
            for chunk in chunks:
                self._write_sse(chunk)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except UpstreamStreamError as exc:
            self._write_sse({"error": {"message": str(exc), "type": "upstream_error"}})
        except (BrokenPipeError, ConnectionError):
            pass

    def _handle_responses(self) -> None:
        settings = self.app.settings
        body = self._read_json_body()
        if body is None:
            return
        if _uses_replay_state(body):
            self._send_error_json(
                400,
                "This stateless endpoint does not support `previous_response_id` or "
                "`item_reference`. Send the full conversation in `input` each time.",
            )
            return

        stream = body.get("stream") is True
        normalized = normalize_responses_body(body, settings)

        try:
            with self.app.upstream.stream("POST", "/responses", normalized) as resp:
                if resp.status_code >= 400:
                    self._send_upstream_error(resp)
                    return
                if stream:
                    self._stream_raw(resp)
                else:
                    events = parse_sse_events(iter_sse(resp.iter_lines()))
                    final = collect_final_response(events)
                    self._send_json(200, final)
        except AuthError as exc:
            self._safe_error(500, str(exc), "server_error")
        except UpstreamStreamError as exc:
            self._safe_error(502, str(exc), "upstream_error")
        except httpx.HTTPError as exc:
            self._safe_error(502, f"Upstream request failed: {exc}", "upstream_error")

    def _stream_raw(self, response: httpx.Response) -> None:
        self._start_stream()
        try:
            for data in response.iter_bytes():
                if data:
                    self.wfile.write(data)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionError):
            pass


def create_server(settings: Settings) -> CodexHTTPServer:
    security_error = validate_security_settings(settings)
    if security_error is not None:
        raise ValueError(security_error)
    app = AppState(settings)
    try:
        return CodexHTTPServer((settings.host, settings.port), app)
    except Exception:
        app.close()
        raise
