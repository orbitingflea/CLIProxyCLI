"""Tests for private root CA lifecycle and per-host leaf TLS contexts."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
import ssl
import stat
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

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


def test_ca_coalesces_concurrent_async_cold_and_renewal_mints(tmp_path: Path) -> None:
    cert_path, key_path = tmp_path / "ca.crt", tmp_path / "ca.key"
    generate_ca(cert_path, key_path)
    now = [1000.0]
    ca = CertificateAuthority(cert_path, key_path, clock=lambda: now[0])
    orig_mint = ca._mint_host_context
    entered = threading.Event()
    release = threading.Event()
    mint_count = 0

    def slow_mint(host: str) -> ssl.SSLContext:
        nonlocal mint_count
        mint_count += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_mint(host)

    async def exercise() -> None:
        nonlocal mint_count
        with patch.object(ca, "_mint_host_context", side_effect=slow_mint):
            tasks = [
                asyncio.create_task(ca.get_ssl_context("API.Anthropic.COM")),
                *[
                    asyncio.create_task(ca.get_ssl_context("api.anthropic.com"))
                    for _ in range(15)
                ],
            ]
            assert await asyncio.to_thread(entered.wait, 5.0)
            await asyncio.sleep(0)
            release.set()
            ctxs = await asyncio.gather(*tasks)
        assert mint_count == 1
        assert len({id(ctx) for ctx in ctxs}) == 1
        await _check_tls(ctxs[0], ca)

        mint_count = 0
        entered.clear()
        release.clear()
        now[0] += 25 * 3600.0
        with patch.object(ca, "_mint_host_context", side_effect=slow_mint):
            tasks = [
                asyncio.create_task(ca.get_ssl_context("api.anthropic.com"))
                for _ in range(8)
            ]
            assert await asyncio.to_thread(entered.wait, 5.0)
            await asyncio.sleep(0)
            release.set()
            renewed = await asyncio.gather(*tasks)
        assert mint_count == 1
        assert len({id(ctx) for ctx in renewed}) == 1
        assert renewed[0] is not ctxs[0]

    asyncio.run(exercise())


def test_ca_coalesces_concurrent_sync_mints_and_parallelizes_hosts(
    tmp_path: Path,
) -> None:
    cert_path, key_path = tmp_path / "ca.crt", tmp_path / "ca.key"
    generate_ca(cert_path, key_path)
    ca = CertificateAuthority(cert_path, key_path)
    orig_mint = ca._mint_host_context
    entered = threading.Event()
    release = threading.Event()
    mint_count = 0

    def slow_mint(host: str) -> ssl.SSLContext:
        nonlocal mint_count
        mint_count += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_mint(host)

    start = threading.Barrier(8)

    def fetch(_: int) -> ssl.SSLContext:
        start.wait(timeout=5.0)
        return ca.ssl_context_for_host("api.anthropic.com")

    with (
        patch.object(ca, "_mint_host_context", side_effect=slow_mint),
        concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool,
    ):
        futs = [pool.submit(fetch, i) for i in range(8)]
        assert entered.wait(timeout=5.0)
        release.set()
        ctxs = [f.result(timeout=5.0) for f in futs]
    assert mint_count == 1
    assert len({id(ctx) for ctx in ctxs}) == 1

    both_in_mint = threading.Barrier(2)

    def parallel_mint(host: str) -> ssl.SSLContext:
        both_in_mint.wait(timeout=5.0)
        return orig_mint(host)

    with (
        patch.object(ca, "_mint_host_context", side_effect=parallel_mint),
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
    ):
        f1 = pool.submit(ca.ssl_context_for_host, "alpha.example.com")
        f2 = pool.submit(ca.ssl_context_for_host, "beta.example.com")
        assert f1.result(timeout=5.0) is not f2.result(timeout=5.0)


def test_ca_singleflight_propagates_errors_and_survives_leader_cancel(
    tmp_path: Path,
) -> None:
    cert_path, key_path = tmp_path / "ca.crt", tmp_path / "ca.key"
    generate_ca(cert_path, key_path)
    ca = CertificateAuthority(cert_path, key_path)
    orig_mint = ca._mint_host_context

    async def exercise() -> None:
        entered = threading.Event()
        release = threading.Event()

        def failing_mint(host: str) -> ssl.SSLContext:
            del host
            entered.set()
            assert release.wait(timeout=5.0)
            raise OSError("disk full")

        with patch.object(ca, "_mint_host_context", side_effect=failing_mint):
            t1 = asyncio.create_task(ca.get_ssl_context("fail.example.com"))
            t2 = asyncio.create_task(ca.get_ssl_context("fail.example.com"))
            assert await asyncio.to_thread(entered.wait, 5.0)
            await asyncio.sleep(0)
            release.set()
            results = await asyncio.gather(t1, t2, return_exceptions=True)
        assert all(
            isinstance(err, OSError) and "disk full" in str(err) for err in results
        )
        recovered = await ca.get_ssl_context("fail.example.com")
        assert isinstance(recovered, ssl.SSLContext)

        entered.clear()
        release.clear()

        def slow_mint(host: str) -> ssl.SSLContext:
            entered.set()
            assert release.wait(timeout=5.0)
            return orig_mint(host)

        with patch.object(ca, "_mint_host_context", side_effect=slow_mint):
            leader = asyncio.create_task(ca.get_ssl_context("cancel.example.com"))
            waiter = asyncio.create_task(ca.get_ssl_context("cancel.example.com"))
            cancelled_waiter = asyncio.create_task(
                ca.get_ssl_context("cancel.example.com")
            )
            assert await asyncio.to_thread(entered.wait, 5.0)
            await asyncio.sleep(0)
            leader.cancel()
            cancelled_waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await leader
            with pytest.raises(asyncio.CancelledError):
                await cancelled_waiter
            release.set()
            ctx = await waiter
        assert await ca.get_ssl_context("cancel.example.com") is ctx

        with pytest.raises(ValueError, match="invalid host"):
            await ca.get_ssl_context("127.0.0.1")

    asyncio.run(exercise())


def test_ca_coalesces_sync_leader_with_async_waiter(tmp_path: Path) -> None:
    cert_path, key_path = tmp_path / "ca.crt", tmp_path / "ca.key"
    generate_ca(cert_path, key_path)
    ca = CertificateAuthority(cert_path, key_path)
    orig_mint = ca._mint_host_context
    entered = threading.Event()
    release = threading.Event()
    mint_count = 0

    def slow_mint(host: str) -> ssl.SSLContext:
        nonlocal mint_count
        mint_count += 1
        entered.set()
        assert release.wait(timeout=5.0)
        return orig_mint(host)

    async def exercise() -> None:
        with (
            patch.object(ca, "_mint_host_context", side_effect=slow_mint),
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool,
        ):
            sync_fut = pool.submit(ca.ssl_context_for_host, "mixed.example.com")
            assert await asyncio.to_thread(entered.wait, 5.0)
            async_task = asyncio.create_task(ca.get_ssl_context("MIXED.Example.COM"))
            await asyncio.sleep(0)
            release.set()
            async_ctx = await async_task
            sync_ctx = sync_fut.result(timeout=5.0)
        assert mint_count == 1
        assert async_ctx is sync_ctx

    asyncio.run(exercise())
