"""Tests for private root CA lifecycle and per-host leaf TLS contexts."""

from __future__ import annotations

import asyncio
import os
import ssl
import stat
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from _proxy_helpers import HOST, dialer_to
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from cliproxycli.proxy.ca import CertificateAuthority, generate_ca


async def _check_tls(server_ctx: ssl.SSLContext, ca: CertificateAuthority) -> None:
    """Send bytes both ways between a TLS server and a client that trusts `ca`."""

    async def echo(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        writer.write((await reader.readexactly(4)).upper())
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(echo, "127.0.0.1", 0, ssl=server_ctx)
    port = server.sockets[0].getsockname()[1]
    async with server:
        reader, writer = await dialer_to(ca, {HOST: port})(HOST, 443)
        writer.write(b"ping")
        assert await reader.readexactly(4) == b"PING"
        writer.close()


def test_ca_ensure_creates_and_reloads(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    ca = CertificateAuthority.ensure(state_dir)
    cert_path = Path(ca.cert_path)
    key_path = state_dir / "proxy-ca.key"
    assert cert_path.is_file()
    assert key_path.is_file()
    key_pem = key_path.read_bytes()
    assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(cert_path.stat().st_mode) == 0o644

    reloaded = CertificateAuthority.ensure(state_dir)
    assert reloaded.cert_path == ca.cert_path
    assert key_path.read_bytes() == key_pem

    # Loading existing CA files must not require a writable lock file.
    lock_file = state_dir / ".proxy-ca.lock"
    if lock_file.exists():
        lock_file.unlink()
    os.chmod(state_dir, 0o555)
    try:
        ro_loaded = CertificateAuthority.ensure(state_dir)
        assert ro_loaded.cert_path == ca.cert_path
        assert not lock_file.exists()
    finally:
        os.chmod(state_dir, 0o755)


def test_ca_ensure_fails_closed_on_incomplete_or_mismatched(tmp_path: Path) -> None:
    ca_a_cert = tmp_path / "a.crt"
    ca_a_key = tmp_path / "a.key"
    ca_b_cert = tmp_path / "b.crt"
    ca_b_key = tmp_path / "b.key"
    generate_ca(ca_a_cert, ca_a_key)
    generate_ca(ca_b_cert, ca_b_key)

    with pytest.raises(ValueError, match="both be set"):
        CertificateAuthority.ensure(tmp_path, cert_path=ca_a_cert)
    with pytest.raises(FileNotFoundError):
        CertificateAuthority.ensure(
            tmp_path, cert_path=tmp_path / "missing.crt", key_path=ca_a_key
        )
    with pytest.raises(ValueError, match="invalid proxy CA"):
        CertificateAuthority.ensure(tmp_path, cert_path=ca_a_cert, key_path=ca_b_key)

    half_dir = tmp_path / "half"
    half_dir.mkdir()
    (half_dir / "proxy-ca.crt").write_bytes(ca_a_cert.read_bytes())
    with pytest.raises(FileNotFoundError, match="incomplete proxy CA"):
        CertificateAuthority.ensure(half_dir)


def test_ca_leaf_cert_handshake_cache_renewal_and_readonly_dir(tmp_path: Path) -> None:
    now = [1000.0]
    ca_dir = tmp_path / "ro-ca"
    ca_dir.mkdir()
    ca_cert = ca_dir / "ca.crt"
    ca_key = ca_dir / "ca.key"
    generate_ca(ca_cert, ca_key)
    os.chmod(ca_dir, 0o555)
    try:
        ca = CertificateAuthority(ca_cert, ca_key, clock=lambda: now[0])
        ctx1 = ca.ssl_context_for_host("API.Anthropic.COM")
        ctx2 = ca.ssl_context_for_host("api.anthropic.com")
        assert ctx1 is ctx2

        now[0] += 36 * 3600.0
        ctx3 = ca.ssl_context_for_host("api.anthropic.com")
        assert ctx3 is not ctx1

        for bad in ("127.0.0.1", "localhost", "*.anthropic.com", "127.0.0.0x1"):
            with pytest.raises(ValueError):
                ca.ssl_context_for_host(bad)

        asyncio.run(_check_tls(ctx3, ca))
    finally:
        os.chmod(ca_dir, 0o755)


def test_ca_external_custom_ski_verifies_leaf_tls_chain(tmp_path: Path) -> None:
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Custom SKI CA")])
    custom_ski = b"custom-non-sha1-ca-key-id-012345"
    now = datetime.now(UTC)
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=30))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier(custom_ski), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_path = tmp_path / "custom-ca.crt"
    key_path = tmp_path / "custom-ca.key"
    cert_path.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    ca = CertificateAuthority(cert_path, key_path)
    asyncio.run(_check_tls(ca.ssl_context_for_host(HOST), ca))
