"""Network access controls: IP allowlist, Host/Origin checks, API key, body cap.

The proxy forwards using your ChatGPT tokens, so when exposed beyond loopback
these checks are the only thing protecting your account.
"""

from __future__ import annotations

import ipaddress
import secrets
from dataclasses import dataclass
from urllib.parse import urlsplit

from .config import Settings

_LOOPBACK_NETS = [
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
]


def parse_networks(cidrs: list[str] | None) -> list[ipaddress._BaseNetwork]:
    networks: list[ipaddress._BaseNetwork] = []
    for entry in cidrs or []:
        entry = entry.strip()
        if not entry:
            continue
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError as exc:
            raise ValueError(
                f"Invalid CIDR or IP address in allowlist: {entry!r}. "
                "Use forms like 192.168.0.0/24 or 10.1.2.3."
            ) from exc
    return networks


def _normalize_origin(value: str, *, allow_wildcard: bool) -> str:
    value = value.strip()
    if allow_wildcard and value == "*":
        return value
    parts = urlsplit(value)
    if (
        parts.scheme.lower() not in ("http", "https")
        or not parts.netloc
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
    ):
        raise ValueError(
            f"Invalid CORS origin: {value!r}. Use forms like "
            "http://localhost:3000 or https://app.example."
        )
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def parse_origins(origins: list[str] | None) -> tuple[bool, set[str]]:
    allow_any = False
    allowed: set[str] = set()
    for entry in origins or []:
        entry = entry.strip()
        if not entry:
            continue
        normalized = _normalize_origin(entry, allow_wildcard=True)
        if normalized == "*":
            allow_any = True
        else:
            allowed.add(normalized)
    return allow_any, allowed


@dataclass
class SecurityPolicy:
    restricted: bool
    networks: list[ipaddress._BaseNetwork]
    allow_hosts: set[str]
    allow_any_origin: bool
    allow_origins: set[str]
    api_key: str | None
    max_body_bytes: int


def build_policy(settings: Settings) -> SecurityPolicy:
    user_networks = parse_networks(settings.allow_cidrs)
    allow_any_origin, allow_origins = parse_origins(settings.allow_origins)
    restricted = len(user_networks) > 0
    networks = (_LOOPBACK_NETS + user_networks) if restricted else user_networks
    allow_hosts = {
        host.strip().lower() for host in (settings.allow_hosts or []) if host.strip()
    }
    return SecurityPolicy(
        restricted=restricted,
        networks=networks,
        allow_hosts=allow_hosts,
        allow_any_origin=allow_any_origin,
        allow_origins=allow_origins,
        api_key=settings.api_key or None,
        max_body_bytes=settings.max_body_bytes,
    )


def _normalize_address(address: str | None):
    if not address:
        return None
    address = address.split("%", 1)[0]  # strip IPv6 zone id
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        return ip.ipv4_mapped
    return ip


def is_allowed_remote(address: str | None, policy: SecurityPolicy) -> bool:
    if not policy.restricted:
        return True
    ip = _normalize_address(address)
    if ip is None:
        return False
    return any(ip in network for network in policy.networks)


def _host_name(host_header: str) -> str:
    host = host_header.strip()
    if host.startswith("["):
        end = host.find("]")
        return host[1:end] if end != -1 else host[1:]
    if ":" in host:
        return host.rsplit(":", 1)[0]
    return host


def is_allowed_host(host_header: str | None, policy: SecurityPolicy) -> bool:
    # Reject hostname Host headers (other than localhost / configured names) so a
    # browser cannot reach the proxy via DNS rebinding; clients use IP literals.
    if not policy.restricted:
        return True
    if not host_header:
        return False
    name = _host_name(host_header).lower()
    if not name:
        return False
    if name == "localhost":
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    return name in policy.allow_hosts


def cors_response_origin(origin_header: str | None, policy: SecurityPolicy) -> str | None:
    if not origin_header:
        return None
    try:
        origin = _normalize_origin(origin_header, allow_wildcard=False)
    except ValueError:
        return None
    if policy.allow_any_origin or origin in policy.allow_origins:
        return origin
    return None


def is_allowed_origin(origin_header: str | None, policy: SecurityPolicy) -> bool:
    return not origin_header or cors_response_origin(origin_header, policy) is not None


def is_authorized(auth_header: str | None, policy: SecurityPolicy) -> bool:
    if not policy.api_key:
        return True
    if not auth_header:
        return False
    token = auth_header
    if auth_header[:7].lower() == "bearer ":
        token = auth_header[7:].strip()
    return secrets.compare_digest(token, policy.api_key)


def is_loopback_bind(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def validate_security_settings(settings: Settings) -> str | None:
    loopback = is_loopback_bind(settings.host)
    if settings.max_body_bytes < 0:
        return "--max-body-bytes must be 0 or greater."
    if not loopback and (not settings.allow_cidrs or not settings.api_key):
        return (
            "Refusing to bind to a non-loopback host without both --allow-cidr "
            "and --api-key."
        )
    if settings.allow_origins and not settings.api_key:
        return "Refusing to enable browser CORS without --api-key."
    return None
