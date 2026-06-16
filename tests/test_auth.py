import base64
import json
import time

from codex_api.auth import derive_account_id, parse_jwt_claims, should_refresh


def make_jwt(payload: dict) -> str:
    def seg(data: dict) -> str:
        raw = json.dumps(data).encode("utf-8")
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    return f"{seg({'alg': 'none'})}.{seg(payload)}.sig"


def test_parse_jwt_claims_decodes_payload():
    token = make_jwt({"exp": 123, "sub": "abc"})
    claims = parse_jwt_claims(token)
    assert claims == {"exp": 123, "sub": "abc"}


def test_parse_jwt_claims_rejects_garbage():
    assert parse_jwt_claims("not-a-jwt") is None
    assert parse_jwt_claims(None) is None


def test_derive_account_id_from_claim():
    token = make_jwt(
        {"https://api.openai.com/auth": {"chatgpt_account_id": "acct-42"}}
    )
    assert derive_account_id(token) == "acct-42"


def test_derive_account_id_missing():
    assert derive_account_id(make_jwt({"sub": "x"})) is None


def test_should_refresh_when_expired():
    now = time.time()
    token = make_jwt({"exp": now - 10})
    assert should_refresh(token, None, now) is True


def test_should_refresh_false_for_fresh_token():
    now = time.time()
    token = make_jwt({"exp": now + 3600})
    last_refresh = "1970-01-01T00:00:00+00:00"
    # Fresh exp wins even with an old last_refresh epoch base... use recent stamp.
    from datetime import datetime, timezone

    last_refresh = datetime.fromtimestamp(now - 60, tz=timezone.utc).isoformat()
    assert should_refresh(token, last_refresh, now) is False


def test_should_refresh_when_no_token():
    assert should_refresh(None, None, time.time()) is True
