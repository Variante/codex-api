"""Configuration defaults and the resolved Settings object."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# OAuth / upstream defaults. These match the values the Codex CLI uses so the
# same auth.json works unchanged.
DEFAULT_CLIENT_ID = os.environ.get(
    "CHATGPT_LOCAL_CLIENT_ID", "app_EMoamEEZ73f0CkXaXp7hrann"
)
DEFAULT_ISSUER = os.environ.get("CHATGPT_LOCAL_ISSUER", "https://auth.openai.com")
DEFAULT_TOKEN_URL = f"{DEFAULT_ISSUER.rstrip('/')}/oauth/token"
DEFAULT_BASE_URL = "https://chatgpt.com/backend-api/codex"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 10531
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
DEFAULT_FALLBACK_CODEX_VERSION = "0.111.0"

# Default model used when a chat request omits "model".
DEFAULT_MODEL = "gpt-5.5"

AUTH_FILENAME = "auth.json"

# Refresh when the access token is within this window of expiry, or this long
# after the last refresh, whichever comes first.
REFRESH_EXPIRY_MARGIN_SECONDS = 5 * 60
REFRESH_INTERVAL_SECONDS = 55 * 60


def auth_file_candidates(explicit: str | None = None) -> list[Path]:
    """Ordered list of paths to look for auth.json."""
    if explicit:
        return [Path(explicit).expanduser()]

    candidates: list[Path] = []
    for env in ("CHATGPT_LOCAL_HOME", "CODEX_HOME"):
        home = os.environ.get(env)
        if home:
            candidates.append(Path(home).expanduser() / AUTH_FILENAME)

    candidates.append(Path.home() / ".chatgpt-local" / AUTH_FILENAME)
    candidates.append(Path.home() / ".codex" / AUTH_FILENAME)

    # De-duplicate while preserving order.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


@dataclass
class Settings:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    base_url: str = DEFAULT_BASE_URL
    client_id: str = DEFAULT_CLIENT_ID
    token_url: str = DEFAULT_TOKEN_URL
    auth_file: str | None = None
    models: list[str] | None = None
    codex_version: str | None = None
    instructions: str = ""
    # Access control.
    allow_cidrs: list[str] = field(default_factory=list)
    allow_hosts: list[str] = field(default_factory=list)
    allow_origins: list[str] = field(default_factory=list)
    api_key: str | None = None
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    ensure_fresh: bool = True
