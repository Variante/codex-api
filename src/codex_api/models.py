"""Model discovery: explicit override, or the account's Codex catalog."""

from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from urllib.parse import quote

from .config import DEFAULT_FALLBACK_CODEX_VERSION, Settings
from .upstream import Upstream, UpstreamError

_MODELS_TTL_SECONDS = 5 * 60
_VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")


def _normalize_version(value: str | None) -> str | None:
    if not value:
        return None
    match = _VERSION_RE.search(value)
    return match.group(0) if match else None


def resolve_codex_version(settings: Settings) -> str:
    if settings.codex_version and settings.codex_version.strip():
        return settings.codex_version.strip()
    try:
        result = subprocess.run(
            ["codex", "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        local = _normalize_version(result.stdout) or _normalize_version(result.stderr)
        if local:
            return local
    except (OSError, subprocess.SubprocessError):
        pass
    return DEFAULT_FALLBACK_CODEX_VERSION


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def fetch_models(upstream: Upstream, settings: Settings) -> list[str]:
    version = resolve_codex_version(settings)
    response = upstream.request(
        "GET", f"/models?client_version={quote(version)}"
    )
    body = response.text
    if response.status_code >= 400:
        message = body
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                message = (
                    parsed.get("detail")
                    or (parsed.get("error") or {}).get("message")
                    or body
                )
        except (ValueError, AttributeError):
            pass
        raise UpstreamError(response.status_code, str(message))

    try:
        parsed = json.loads(body)
    except ValueError as exc:
        raise UpstreamError(502, "Codex returned an invalid models response.") from exc

    entries = parsed.get("models") if isinstance(parsed, dict) else None
    if not isinstance(entries, list):
        raise UpstreamError(502, "Codex returned a malformed models response.")

    slugs = _dedupe(
        [e["slug"] for e in entries if isinstance(e, dict) and isinstance(e.get("slug"), str)]
    )
    if not slugs:
        raise UpstreamError(502, "Codex returned an empty models list.")
    return slugs


class ModelResolver:
    """Caches the resolved model list for a short TTL."""

    def __init__(self, upstream: Upstream, settings: Settings):
        self._upstream = upstream
        self._settings = settings
        self._lock = threading.Lock()
        self._cached: list[str] | None = None
        self._expires_at = 0.0

    def resolve(self) -> list[str]:
        if self._settings.models:
            return _dedupe(list(self._settings.models))

        now = time.time()
        cached = self._cached
        if cached is not None and now < self._expires_at:
            return list(cached)

        with self._lock:
            if self._cached is not None and time.time() < self._expires_at:
                return list(self._cached)
            models = fetch_models(self._upstream, self._settings)
            self._cached = models
            self._expires_at = time.time() + _MODELS_TTL_SECONDS
            return list(models)
