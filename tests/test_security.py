from codex_api.config import Settings
from codex_api.security import (
    build_policy,
    cors_response_origin,
    is_allowed_host,
    is_allowed_origin,
    is_allowed_remote,
    is_authorized,
    is_loopback_bind,
    validate_security_settings,
)


def policy(**kwargs):
    settings = Settings()
    for key, value in kwargs.items():
        setattr(settings, key, value)
    return build_policy(settings)


def test_unrestricted_allows_everything():
    p = policy()
    assert p.restricted is False
    assert is_allowed_remote("8.8.8.8", p) is True
    assert is_allowed_host("evil.example.com", p) is True


def test_allowlist_matches_ranges():
    p = policy(allow_cidrs=["130.245.125.0/24", "192.168.191.0/24"])
    assert p.restricted is True
    assert is_allowed_remote("130.245.125.7", p) is True
    assert is_allowed_remote("192.168.191.250", p) is True
    assert is_allowed_remote("192.168.190.1", p) is False
    assert is_allowed_remote("8.8.8.8", p) is False


def test_loopback_always_allowed_when_restricted():
    p = policy(allow_cidrs=["10.0.0.0/8"])
    assert is_allowed_remote("127.0.0.1", p) is True
    assert is_allowed_remote("::1", p) is True


def test_ipv4_mapped_ipv6_is_normalized():
    p = policy(allow_cidrs=["130.245.125.0/24"])
    assert is_allowed_remote("::ffff:130.245.125.9", p) is True
    assert is_allowed_remote("::ffff:8.8.8.8", p) is False


def test_host_header_blocks_rebinding():
    p = policy(allow_cidrs=["10.0.0.0/8"])
    assert is_allowed_host("127.0.0.1:10531", p) is True
    assert is_allowed_host("130.245.125.4:10531", p) is True
    assert is_allowed_host("localhost:10531", p) is True
    assert is_allowed_host("attacker.example.com", p) is False
    assert is_allowed_host("[::1]:10531", p) is True


def test_host_header_allowlist():
    p = policy(allow_cidrs=["10.0.0.0/8"], allow_hosts=["proxy.internal"])
    assert is_allowed_host("proxy.internal:10531", p) is True
    assert is_allowed_host("other.internal", p) is False


def test_origin_rejected_by_default():
    p = policy()
    assert is_allowed_origin(None, p) is True
    assert is_allowed_origin("http://evil.example", p) is False
    assert cors_response_origin("http://evil.example", p) is None


def test_origin_allowlist():
    p = policy(allow_origins=["http://localhost:3000/"])
    assert is_allowed_origin("http://localhost:3000", p) is True
    assert cors_response_origin("http://localhost:3000", p) == "http://localhost:3000"
    assert is_allowed_origin("http://evil.example", p) is False


def test_api_key_enforcement():
    open_policy = policy()
    assert is_authorized(None, open_policy) is True

    keyed = policy(api_key="secret")
    assert is_authorized("Bearer secret", keyed) is True
    assert is_authorized("secret", keyed) is True
    assert is_authorized("Bearer nope", keyed) is False
    assert is_authorized(None, keyed) is False


def test_loopback_bind_detection():
    assert is_loopback_bind("127.0.0.1") is True
    assert is_loopback_bind("localhost") is True
    assert is_loopback_bind("::1") is True
    assert is_loopback_bind("0.0.0.0") is False
    assert is_loopback_bind("130.245.125.1") is False


def test_non_loopback_bind_requires_allowlist_and_api_key():
    settings = Settings(host="0.0.0.0")
    assert validate_security_settings(settings) is not None
    settings.allow_cidrs = ["192.168.1.0/24"]
    assert validate_security_settings(settings) is not None
    settings.api_key = "secret"
    assert validate_security_settings(settings) is None


def test_cors_requires_api_key():
    settings = Settings(allow_origins=["http://localhost:3000"])
    assert validate_security_settings(settings) is not None
    settings.api_key = "secret"
    assert validate_security_settings(settings) is None
