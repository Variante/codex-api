"""Command-line entry point: parse args, warn, start the server."""

from __future__ import annotations

import argparse
import signal
import sys

from . import __version__
from .config import (
    DEFAULT_BASE_URL,
    DEFAULT_HOST,
    DEFAULT_MAX_BODY_BYTES,
    DEFAULT_PORT,
    Settings,
    auth_file_candidates,
)
from .security import (
    is_loopback_bind,
    parse_networks,
    parse_origins,
    validate_security_settings,
)
from .server import create_server


def _split(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codex-api",
        description="Minimal OpenAI-compatible API server backed by your Codex/ChatGPT subscription.",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST}).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT}).")
    parser.add_argument("--allow-cidr", help="Comma-separated CIDRs/IPv4 addresses allowed to connect. Enables IP allowlist and Host-header validation. Loopback is always allowed.")
    parser.add_argument("--allow-host", help="Comma-separated extra hostnames accepted in the Host header (IP literals always accepted).")
    parser.add_argument("--allow-origin", help="Comma-separated browser origins allowed by CORS, or '*'. Requires --api-key.")
    parser.add_argument("--api-key", help="If set, clients must send 'Authorization: Bearer <key>'.")
    parser.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES, help="Max request body size in bytes. 0 disables the cap.")
    parser.add_argument("--models", help="Comma-separated model ids to expose from /v1/models (default: discover from your account).")
    parser.add_argument("--codex-version", help="Codex client version used for model discovery.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Override the upstream Codex base URL.")
    parser.add_argument("--oauth-client-id", help="Override the OAuth client id used for refresh.")
    parser.add_argument("--oauth-token-url", help="Override the OAuth token URL used for refresh.")
    parser.add_argument("--auth-file", help="Path to the local auth.json file.")
    parser.add_argument("--instructions", default="", help="Default instructions sent to Codex when a request omits them.")
    parser.add_argument("--no-refresh", action="store_true", help="Do not refresh the access token automatically.")
    parser.add_argument("--version", action="version", version=f"codex-api {__version__}")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings()
    settings.host = args.host
    settings.port = args.port
    settings.base_url = args.base_url
    settings.auth_file = args.auth_file
    settings.models = _split(args.models) or None
    settings.codex_version = args.codex_version
    settings.instructions = args.instructions
    settings.allow_cidrs = _split(args.allow_cidr)
    settings.allow_hosts = _split(args.allow_host)
    settings.allow_origins = _split(args.allow_origin)
    settings.api_key = args.api_key
    settings.max_body_bytes = args.max_body_bytes
    settings.ensure_fresh = not args.no_refresh
    if args.oauth_client_id:
        settings.client_id = args.oauth_client_id
    if args.oauth_token_url:
        settings.token_url = args.oauth_token_url
    return settings


def _print_warnings(settings: Settings) -> None:
    has_allowlist = bool(settings.allow_cidrs)
    loopback = is_loopback_bind(settings.host)
    if has_allowlist and loopback:
        print(
            "Warning: --allow-cidr is set but the proxy is bound to a loopback host, "
            "so the allowed ranges cannot reach it. Bind --host 0.0.0.0 (or a LAN IP).",
            file=sys.stderr,
        )
    if settings.allow_origins and loopback:
        print(
            "Warning: browser CORS is enabled for this local proxy. Keep --api-key "
            "unguessable and only allow trusted origins.",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        parse_networks(_split(args.allow_cidr))
        parse_origins(_split(args.allow_origin))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    settings = settings_from_args(args)
    security_error = validate_security_settings(settings)
    if security_error is not None:
        print(security_error, file=sys.stderr)
        return 1
    _print_warnings(settings)

    existing = next(
        (path for path in auth_file_candidates(settings.auth_file) if path.exists()),
        None,
    )
    if existing is None:
        searched = ", ".join(str(p) for p in auth_file_candidates(settings.auth_file))
        print(
            f"No auth.json found in: {searched}\nRun `codex login` and try again.",
            file=sys.stderr,
        )
        return 1

    try:
        server = create_server(settings)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Failed to bind {settings.host}:{settings.port}: {exc}", file=sys.stderr)
        return 1

    try:
        models = server.app.models.resolve()
        model_line = "Available models: " + ", ".join(models)
    except Exception as exc:  # noqa: BLE001 - banner is best-effort
        model_line = f"(could not list models yet: {exc})"

    auth_note = (
        "Clients must send Authorization: Bearer <api-key>."
        if settings.api_key
        else "No API key is required."
    )
    print(f"OpenAI-compatible endpoint ready at http://{settings.host}:{settings.port}/v1")
    print(auth_note)
    if settings.allow_cidrs:
        print("Allowed CIDRs: " + ", ".join(settings.allow_cidrs) + " (plus loopback)")
    if settings.allow_origins:
        print("Allowed CORS origins: " + ", ".join(settings.allow_origins))
    print(model_line)

    def _terminate(*_: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _terminate)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        server.app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
