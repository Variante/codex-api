"""Load, refresh, and cache Codex/ChatGPT OAuth tokens.

The token file (auth.json) is created by ``codex login``; we read the same file,
refresh the access token against auth.openai.com when it is close to expiry, and
write it back atomically with 0600 permissions.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .config import (
    REFRESH_EXPIRY_MARGIN_SECONDS,
    REFRESH_INTERVAL_SECONDS,
    Settings,
    auth_file_candidates,
)

ACCOUNT_CLAIM = "https://api.openai.com/auth"


class AuthError(Exception):
    """Raised when usable credentials cannot be loaded."""


@dataclass
class EffectiveAuth:
    access_token: str
    account_id: str
    id_token: str | None = None
    refresh_token: str | None = None
    source_path: Path | None = None
    last_refresh: str | None = None


def parse_jwt_claims(token: str | None) -> dict[str, Any] | None:
    """Decode the payload of a JWT without verifying the signature."""
    if not token or token.count(".") != 2:
        return None
    payload = token.split(".")[1]
    padding = "=" * (-len(payload) % 4)
    try:
        decoded = base64.urlsafe_b64decode(payload + padding)
        claims = json.loads(decoded)
    except (ValueError, json.JSONDecodeError):
        return None
    return claims if isinstance(claims, dict) else None


def derive_account_id(id_token: str | None) -> str | None:
    claims = parse_jwt_claims(id_token)
    if not claims:
        return None
    auth_claim = claims.get(ACCOUNT_CLAIM)
    if isinstance(auth_claim, dict):
        account_id = auth_claim.get("chatgpt_account_id")
        if isinstance(account_id, str) and account_id:
            return account_id
    return None


def _parse_iso(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def should_refresh(
    access_token: str | None, last_refresh: str | None, now: float
) -> bool:
    if not access_token:
        return True
    claims = parse_jwt_claims(access_token)
    exp = claims.get("exp") if claims else None
    if isinstance(exp, (int, float)):
        if exp <= now + REFRESH_EXPIRY_MARGIN_SECONDS:
            return True
    refreshed_at = _parse_iso(last_refresh)
    if refreshed_at is not None:
        return refreshed_at <= now - REFRESH_INTERVAL_SECONDS
    return False


def _read_auth_file(candidates: list[Path]) -> tuple[Path | None, dict[str, Any]]:
    for path in candidates:
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError:
            continue
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return path, data
    return None, {}


def _write_auth_file(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def _refresh_tokens(
    refresh_token: str, settings: Settings, client: httpx.Client
) -> dict[str, Any] | None:
    response = client.post(
        settings.token_url,
        json={
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": settings.client_id,
            "scope": "openid profile email offline_access",
        },
        headers={"Content-Type": "application/json"},
    )
    if response.status_code >= 400:
        return None
    try:
        payload = response.json()
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


class AuthManager:
    """Thread-safe holder for the current effective auth."""

    def __init__(self, settings: Settings, client: httpx.Client):
        self._settings = settings
        self._client = client
        self._lock = threading.Lock()
        self._auth: EffectiveAuth | None = None

    def _stale(self, auth: EffectiveAuth) -> bool:
        if not self._settings.ensure_fresh:
            return False
        return should_refresh(auth.access_token, auth.last_refresh, time.time())

    def ensure(self) -> EffectiveAuth:
        cached = self._auth
        if cached is not None and not self._stale(cached):
            return cached
        with self._lock:
            if self._auth is not None and not self._stale(self._auth):
                return self._auth
            self._auth = self._load()
            return self._auth

    def headers(self) -> dict[str, str]:
        auth = self.ensure()
        return {
            "Authorization": f"Bearer {auth.access_token}",
            "chatgpt-account-id": auth.account_id,
            "OpenAI-Beta": "responses=experimental",
        }

    def _load(self) -> EffectiveAuth:
        candidates = auth_file_candidates(self._settings.auth_file)
        source_path, data = _read_auth_file(candidates)
        tokens = data.get("tokens") if isinstance(data.get("tokens"), dict) else {}

        access_token = tokens.get("access_token")
        id_token = tokens.get("id_token")
        refresh_token = tokens.get("refresh_token")
        account_id = tokens.get("account_id") or derive_account_id(id_token)
        last_refresh = data.get("last_refresh")

        if (
            self._settings.ensure_fresh
            and isinstance(refresh_token, str)
            and should_refresh(access_token, last_refresh, time.time())
        ):
            refreshed = _refresh_tokens(refresh_token, self._settings, self._client)
            if refreshed:
                access_token = refreshed.get("access_token") or access_token
                id_token = refreshed.get("id_token") or id_token
                refresh_token = refreshed.get("refresh_token") or refresh_token
                account_id = derive_account_id(id_token) or account_id
                last_refresh = datetime.now(timezone.utc).isoformat()
                write_path = source_path or candidates[0]
                merged = dict(data)
                merged["tokens"] = {
                    "id_token": id_token,
                    "access_token": access_token,
                    "refresh_token": refresh_token,
                    "account_id": account_id,
                }
                merged["last_refresh"] = last_refresh
                try:
                    _write_auth_file(write_path, merged)
                    source_path = write_path
                except OSError:
                    pass

        if not isinstance(access_token, str) or not access_token:
            raise AuthError(
                "ChatGPT access token not found. Run `codex login` to create auth.json."
            )
        if not isinstance(account_id, str) or not account_id:
            raise AuthError(
                "ChatGPT account id not found in auth.json. Run `codex login` again."
            )

        return EffectiveAuth(
            access_token=access_token,
            account_id=account_id,
            id_token=id_token,
            refresh_token=refresh_token,
            source_path=source_path,
            last_refresh=last_refresh,
        )
