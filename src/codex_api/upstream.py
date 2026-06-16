"""HTTP plumbing to the Codex backend and a tiny SSE parser."""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Iterable, Iterator

import httpx

from .auth import AuthManager
from .config import Settings


class UpstreamError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"upstream returned {status}")
        self.status = status
        self.body = body


class Upstream:
    """Forwards requests to the Codex responses/models endpoints with auth."""

    def __init__(self, settings: Settings, client: httpx.Client, auth: AuthManager):
        self._settings = settings
        self._client = client
        self._auth = auth

    def _url(self, path: str) -> str:
        return f"{self._settings.base_url.rstrip('/')}{path}"

    def request(
        self, method: str, path: str, json_body: dict[str, Any] | None = None
    ) -> httpx.Response:
        headers = {**self._auth.headers(), "Content-Type": "application/json"}
        return self._client.request(
            method, self._url(path), json=json_body, headers=headers
        )

    @contextmanager
    def stream(
        self, method: str, path: str, json_body: dict[str, Any] | None = None
    ) -> Iterator[httpx.Response]:
        headers = {
            **self._auth.headers(),
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        with self._client.stream(
            method, self._url(path), json=json_body, headers=headers
        ) as response:
            yield response


def iter_sse(lines: Iterable[str]) -> Iterator[tuple[str | None, str]]:
    """Yield (event, data) pairs from an iterable of SSE text lines.

    ``lines`` is expected to be newline-free (as produced by httpx
    ``Response.iter_lines``); blank lines delimit events.
    """
    event: str | None = None
    data_lines: list[str] = []

    for raw in lines:
        line = raw.rstrip("\r")
        if line == "":
            if data_lines:
                yield event, "\n".join(data_lines)
            event = None
            data_lines = []
            continue
        if line.startswith("event:"):
            event = line[len("event:") :].strip()
        elif line.startswith("data:"):
            data_lines.append(line[len("data:") :].lstrip())

    if data_lines:
        yield event, "\n".join(data_lines)


def parse_sse_events(
    pairs: Iterable[tuple[str | None, str]],
) -> Iterator[tuple[str | None, dict[str, Any]]]:
    """Parse the JSON ``data`` of each SSE event, skipping unparseable ones."""
    for event, data in pairs:
        if not data:
            continue
        try:
            obj = json.loads(data)
        except ValueError:
            continue
        if isinstance(obj, dict):
            yield event, obj
