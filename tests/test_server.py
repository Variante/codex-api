import threading
import socket
from contextlib import contextmanager
from urllib.parse import urlsplit

import httpx
import pytest

from codex_api.config import Settings
from codex_api.server import create_server

TEXT_SSE = (
    "event: response.output_text.delta\n"
    'data: {"type":"response.output_text.delta","delta":"Hello"}\n'
    "\n"
    "event: response.completed\n"
    'data: {"type":"response.completed","response":{"status":"completed",'
    '"usage":{"input_tokens":3,"output_tokens":1,"total_tokens":4}}}\n'
    "\n"
)


class FakeResponse:
    def __init__(self, status: int, text: str):
        self.status_code = status
        self._text = text

    def iter_lines(self):
        yield from self._text.split("\n")

    def iter_bytes(self):
        yield self._text.encode("utf-8")

    def read(self):
        return self._text.encode("utf-8")


class FakeUpstream:
    def __init__(self, response: FakeResponse):
        self._response = response
        self.calls = []

    @contextmanager
    def stream(self, method, path, json_body=None):
        self.calls.append((method, path, json_body))
        yield self._response


@contextmanager
def running_server(settings: Settings, sse_text: str = TEXT_SSE):
    settings.host = "127.0.0.1"
    settings.port = 0
    settings.models = settings.models or ["gpt-5.2"]
    server = create_server(settings)
    server.app.upstream = FakeUpstream(FakeResponse(200, sse_text))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        server.app.close()


def test_health_and_models():
    with running_server(Settings()) as base:
        assert httpx.get(f"{base}/health").json() == {
            "ok": True,
            "replay_state": "stateless",
        }
        models = httpx.get(f"{base}/v1/models").json()
        assert models["data"][0]["id"] == "gpt-5.2"


def test_chat_completions_non_stream():
    with running_server(Settings()) as base:
        resp = httpx.post(
            f"{base}/v1/chat/completions",
            json={"model": "gpt-5.2", "messages": [{"role": "user", "content": "hi"}]},
        )
        data = resp.json()
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["content"] == "Hello"
        assert data["choices"][0]["finish_reason"] == "stop"
        assert data["usage"]["prompt_tokens"] == 3


def test_chat_completions_stream():
    with running_server(Settings()) as base:
        with httpx.stream(
            "POST",
            f"{base}/v1/chat/completions",
            json={
                "model": "gpt-5.2",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ) as resp:
            text = "".join(resp.iter_text())
    assert "Hello" in text
    assert "data: [DONE]" in text


def test_invalid_messages():
    with running_server(Settings()) as base:
        resp = httpx.post(
            f"{base}/v1/chat/completions", json={"model": "gpt-5.2", "messages": "nope"}
        )
        assert resp.status_code == 400


def test_host_header_rejected_when_restricted():
    settings = Settings()
    settings.allow_cidrs = ["10.0.0.0/8"]
    with running_server(settings) as base:
        # Connect over loopback (allowed) but spoof a hostname Host header.
        ok = httpx.get(f"{base}/health", headers={"Host": "127.0.0.1"})
        assert ok.status_code == 200
        bad = httpx.get(f"{base}/health", headers={"Host": "evil.example.com"})
        assert bad.status_code == 403


def test_api_key_required():
    settings = Settings()
    settings.api_key = "secret"
    with running_server(settings) as base:
        unauth = httpx.post(
            f"{base}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert unauth.status_code == 401
        ok = httpx.post(
            f"{base}/v1/chat/completions",
            headers={"Authorization": "Bearer secret"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert ok.status_code == 200


def test_origin_rejected_by_default():
    with running_server(Settings()) as base:
        resp = httpx.post(
            f"{base}/v1/chat/completions",
            headers={"Origin": "http://evil.example"},
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 403


def test_configured_origin_gets_cors_headers():
    settings = Settings()
    settings.api_key = "secret"
    settings.allow_origins = ["http://localhost:3000"]
    with running_server(settings) as base:
        options = httpx.options(
            f"{base}/v1/chat/completions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert options.status_code == 204
        assert options.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"

        post = httpx.post(
            f"{base}/v1/chat/completions",
            headers={
                "Authorization": "Bearer secret",
                "Origin": "http://localhost:3000",
            },
            json={"messages": [{"role": "user", "content": "hi"}]},
        )
        assert post.status_code == 200
        assert post.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"


def test_json_content_type_required_for_body():
    with running_server(Settings()) as base:
        resp = httpx.post(
            f"{base}/v1/chat/completions",
            headers={"Content-Type": "text/plain"},
            content='{"messages":[{"role":"user","content":"hi"}]}',
        )
        assert resp.status_code == 415


def test_negative_content_length_rejected():
    with running_server(Settings()) as base:
        parsed = urlsplit(base)
        request = (
            "POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: {parsed.hostname}:{parsed.port}\r\n"
            "Content-Type: application/json\r\n"
            "Content-Length: -1\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii")
        with socket.create_connection((parsed.hostname, parsed.port), timeout=5) as sock:
            sock.sendall(request)
            response = sock.recv(4096)
    assert b" 400 " in response


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
