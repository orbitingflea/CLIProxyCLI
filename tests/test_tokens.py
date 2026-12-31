"""Unit tests for HMAC-signed lease tokens and proxy credentials."""

from __future__ import annotations

import base64
import stat
from pathlib import Path

import pytest
from _http_helpers import proxy_auth_header

from cliproxycli.tokens import (
    load_signing_key,
    parse_proxy_authorization,
    sign_lease_token,
    sign_proxy_credential,
    validate_lease_id,
    verify_lease_token,
    verify_proxy_credential,
)

KEY_A = b"0123456789abcdef0123456789abcdef"
KEY_B = b"fedcba9876543210fedcba9876543210"

# Signed with KEY_A by a version whose tokens had ten fields.
OLD_LEASE_TOKEN = (
    "v1."
    "eyJhY2NvdW50X2lkIjoiY2wtMSIsImFsbG93X2FneV9yZWZyZXNoX3Rva2VuIjpmYWxzZSwi"
    "Y2xpZW50X25hbWUiOiJzYW5kYm94LWEiLCJpc3N1ZWRfYXQiOjE3MDAwMDAwMDAuNSwibGFu"
    "ZSI6ImxvbmciLCJsZWFzZV9lcG9jaCI6MywibGVhc2VfaWQiOiJsZWFzZS0xIiwicHJvdmlk"
    "ZXIiOiJjbGF1ZGUiLCJwcm94eV9tb2RlIjp0cnVlLCJyZXF1ZXN0X3NlcSI6N30."
    "8a407c509b749eb6f0e4f194b8ef17dc"
)


def test_load_signing_key_creates_0600_and_reloads(tmp_path: Path) -> None:
    key1 = load_signing_key(tmp_path)
    assert len(key1) == 32
    key_file = tmp_path / "signing.key"
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert load_signing_key(tmp_path) == key1

    key_file.write_text("not-hex\n", encoding="ascii")
    with pytest.raises(ValueError, match="invalid hex"):
        load_signing_key(tmp_path)

    key_file.write_text("00112233\n", encoding="ascii")
    with pytest.raises(ValueError, match="at least 16 bytes"):
        load_signing_key(tmp_path)


def test_lease_token_of_an_older_version_still_works() -> None:
    assert verify_lease_token(KEY_A, OLD_LEASE_TOKEN) == ("sandbox-a", "lease-1", 3)


def test_validate_lease_id() -> None:
    assert validate_lease_id("lease_01.a-b") == "lease_01.a-b"
    for bad in ("", "..", "a..b", "../escape", "a/b", ".hidden", "a" * 129, "bad id"):
        with pytest.raises(ValueError):
            validate_lease_id(bad)


def test_lease_token_roundtrip_and_tamper_rejection() -> None:
    tok = sign_lease_token(KEY_A, "sandbox-a", "lease-1", 3)
    assert verify_lease_token(KEY_A, tok) == ("sandbox-a", "lease-1", 3)

    with pytest.raises(ValueError, match="signature"):
        verify_lease_token(KEY_B, tok)
    with pytest.raises(ValueError):
        verify_lease_token(KEY_A, tok[:-1] + ("0" if tok[-1] != "0" else "1"))
    with pytest.raises(ValueError):
        verify_lease_token(KEY_A, "v2.abc." + "0" * 32)


def test_proxy_credential_roundtrip_urls_and_domain_separation() -> None:
    cred = sign_proxy_credential(
        KEY_A, "sandbox-a", "lease-99.sub", 4, client_key="client-secret-key-a"
    )
    assert cred.password not in repr(cred)
    keys = {"sandbox-a": "client-secret-key-a"}.get
    assert verify_proxy_credential(
        KEY_A, cred.username, cred.password, client_key=keys
    ) == ("sandbox-a", "lease-99.sub", 4)
    assert cred.proxy_url("127.0.0.1", 8732) == (
        f"http://{cred.username}:{cred.password}@127.0.0.1:8732"
    )
    assert cred.proxy_url("::1", 8732) == (
        f"http://{cred.username}:{cred.password}@[::1]:8732"
    )

    hdr = proxy_auth_header(cred)
    parsed = parse_proxy_authorization(hdr)
    assert parsed == (cred.username, cred.password)

    with pytest.raises(ValueError, match="signature"):
        verify_proxy_credential(KEY_B, cred.username, cred.password, client_key=keys)
    with pytest.raises(ValueError, match="signature"):
        verify_proxy_credential(
            KEY_A, cred.username, cred.password, client_key=lambda _: "rotated"
        )
    with pytest.raises(ValueError):
        verify_proxy_credential(KEY_A, cred.username, "0" * 32, client_key=keys)
    with pytest.raises(ValueError):
        bad_epoch = cred.username.replace(".4", ".04")
        verify_proxy_credential(KEY_A, bad_epoch, cred.password, client_key=keys)
    with pytest.raises(ValueError):
        sign_proxy_credential(b"short", "c1", "l1", 0, client_key="k")
    with pytest.raises(ValueError):
        sign_proxy_credential(KEY_A, "bad:client", "l1", 0, client_key="k")
    with pytest.raises(ValueError):
        sign_proxy_credential(KEY_A, "c1", "l1", -1, client_key="k")
    with pytest.raises(ValueError):
        sign_proxy_credential(KEY_A, "c1", "l1", 0, client_key="")


def test_parse_proxy_authorization_rejects_malformed() -> None:
    valid = base64.b64encode(b"user:pass").decode("ascii")
    assert parse_proxy_authorization(f"basic {valid}") == ("user", "pass")
    assert parse_proxy_authorization(None) is None
    assert parse_proxy_authorization("") is None
    assert parse_proxy_authorization(f"Bearer {valid}") is None
    assert parse_proxy_authorization("Basic !!!not-b64!!!") is None
    no_colon = base64.b64encode(b"nocolon").decode("ascii")
    assert parse_proxy_authorization(f"Basic {no_colon}") is None
    empty_pass = base64.b64encode(b"user:").decode("ascii")
    assert parse_proxy_authorization(f"Basic {empty_pass}") is None


@pytest.mark.parametrize("epoch", [10**18, 10**19 - 1])
def test_signed_credentials_allow_19_digit_epochs(epoch: int) -> None:
    args = ("runner", "lease.test", epoch)
    cred = sign_proxy_credential(KEY_A, *args, client_key="key")
    verified = verify_proxy_credential(
        KEY_A, cred.username, cred.password, client_key=lambda _: "key"
    )
    assert verified == args


def test_oversized_epochs_are_rejected_before_signing() -> None:
    with pytest.raises(ValueError):
        sign_proxy_credential(KEY_A, "runner", "lease", 10**19, client_key="key")
