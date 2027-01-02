"""Private root CA and on-demand per-host leaf TLS contexts for CLIProxyCLI."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import os
import ssl
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed448, ed25519, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from cliproxycli._validate import is_domain
from cliproxycli.files import atomic_write_bytes

DEFAULT_CA_CERT_NAME = "proxy-ca.crt"
DEFAULT_CA_KEY_NAME = "proxy-ca.key"
DEFAULT_LEAF_DAYS = 2
_LEAF_TTL_S = DEFAULT_LEAF_DAYS * 86400.0
_LEAF_RENEW_MARGIN_S = 24 * 3600.0
_MAX_CACHED_HOSTS = 256
_CLOCK_SKEW = timedelta(minutes=5)
_INCOMPLETE_CA = "incomplete proxy CA files in state_dir: both cert and key must exist"

_IssuerKey = (
    ec.EllipticCurvePrivateKey
    | rsa.RSAPrivateKey
    | ed25519.Ed25519PrivateKey
    | ed448.Ed448PrivateKey
)
_PEM = serialization.Encoding.PEM


def _sign_cert(
    subject: x509.Name,
    issuer: x509.Name,
    pub_key: ec.EllipticCurvePublicKey,
    issuer_key: _IssuerKey,
    spec: tuple[int, list[tuple[x509.ExtensionType, bool]]],
) -> x509.Certificate:
    days, extensions = spec
    now = datetime.now(UTC)
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(pub_key)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - _CLOCK_SKEW)
        .not_valid_after(now + timedelta(days=days))
    )
    for ext, critical in extensions:
        builder = builder.add_extension(ext, critical=critical)
    alg = (
        None
        if isinstance(issuer_key, (ed25519.Ed25519PrivateKey, ed448.Ed448PrivateKey))
        else hashes.SHA256()
    )
    return builder.sign(issuer_key, alg)


def _key_usage(*, ca: bool) -> x509.KeyUsage:
    return x509.KeyUsage(
        digital_signature=not ca,
        content_commitment=False,
        key_encipherment=not ca,
        data_encipherment=False,
        key_agreement=False,
        key_cert_sign=ca,
        crl_sign=ca,
        encipher_only=False,
        decipher_only=False,
    )


def _key_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        _PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


def _issuer_aki(
    ca_cert: x509.Certificate, ca_key: _IssuerKey
) -> x509.AuthorityKeyIdentifier:
    try:
        ski = ca_cert.extensions.get_extension_for_class(
            x509.SubjectKeyIdentifier
        ).value
    except x509.ExtensionNotFound:
        return x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key())
    return x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ski)


def _load_and_verify_ca(
    cert_path: str, key_path: str
) -> tuple[x509.Certificate, _IssuerKey]:
    if not os.path.isfile(cert_path):
        raise FileNotFoundError(f"proxy CA certificate not found: {cert_path}")
    if not os.path.isfile(key_path):
        raise FileNotFoundError(f"proxy CA key not found: {key_path}")
    try:
        with open(cert_path, "rb") as f:
            cert = x509.load_pem_x509_certificate(f.read())
        with open(key_path, "rb") as f:
            key = serialization.load_pem_private_key(f.read(), password=None)
    except (OSError, TypeError, ValueError) as err:
        raise ValueError(f"invalid proxy CA certificate/key pair: {err}") from err
    if not isinstance(key, _IssuerKey):
        raise ValueError("invalid proxy CA certificate/key pair: unsupported key type")
    der = serialization.Encoding.DER
    spki = serialization.PublicFormat.SubjectPublicKeyInfo
    if cert.public_key().public_bytes(der, spki) != key.public_key().public_bytes(
        der, spki
    ):
        raise ValueError("invalid proxy CA certificate/key pair: key mismatch")
    return cert, key


def generate_ca(
    cert_path: str | os.PathLike[str],
    key_path: str | os.PathLike[str],
) -> None:
    """Atomically generate an ECDSA P-256 self-signed root CA cert and key."""
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "CLIProxyCLI Local Proxy CA"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "CLIProxyCLI"),
        ]
    )
    cert = _sign_cert(
        subject,
        subject,
        key.public_key(),
        key,
        (
            3650,
            [
                (x509.BasicConstraints(ca=True, path_length=None), True),
                (_key_usage(ca=True), True),
                (x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False),
            ],
        ),
    )
    atomic_write_bytes(key_path, _key_pem(key))
    atomic_write_bytes(cert_path, cert.public_bytes(_PEM), mode=0o644)


class _HostFlight:
    __slots__ = ("ctx", "error", "event", "waiters")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.ctx: ssl.SSLContext | None = None
        self.error: BaseException | None = None
        self.waiters: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Future[ssl.SSLContext]]
        ] = []


def _resolve_waiter(
    fut: asyncio.Future[ssl.SSLContext],
    ctx: ssl.SSLContext | None,
    error: BaseException | None,
) -> None:
    if fut.done():
        return
    if error is not None:
        fut.set_exception(error)
    elif ctx is not None:
        fut.set_result(ctx)


def _consume_future_exception(fut: asyncio.Future[ssl.SSLContext]) -> None:
    if not fut.cancelled():
        fut.exception()


class CertificateAuthority:
    """Private CA that signs and caches short-lived per-host server TLS contexts."""

    def __init__(
        self,
        cert_path: str | os.PathLike[str],
        key_path: str | os.PathLike[str],
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._cert_path = os.path.expanduser(os.fspath(cert_path))
        self._key_path = os.path.expanduser(os.fspath(key_path))
        self._clock = clock
        self._ca_cert, self._ca_key = _load_and_verify_ca(
            self._cert_path, self._key_path
        )
        self._ca_aki = _issuer_aki(self._ca_cert, self._ca_key)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[ssl.SSLContext, float]] = OrderedDict()
        self._inflight: dict[str, _HostFlight] = {}

    @classmethod
    def ensure(
        cls,
        state_dir: str | os.PathLike[str],
        *,
        cert_path: str | os.PathLike[str] | None = None,
        key_path: str | os.PathLike[str] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> CertificateAuthority:
        """Load explicit CA paths or create/load `<state_dir>/proxy-ca.{crt,key}`."""
        if (cert_path is None) != (key_path is None):
            raise ValueError("cert_path and key_path must both be set or both omitted")
        if cert_path is not None and key_path is not None:
            return cls(cert_path, key_path, clock=clock)
        base = os.path.expanduser(os.fspath(state_dir))
        auto_cert = os.path.join(base, DEFAULT_CA_CERT_NAME)
        auto_key = os.path.join(base, DEFAULT_CA_KEY_NAME)
        if os.path.exists(auto_cert) and os.path.exists(auto_key):
            return cls(auto_cert, auto_key, clock=clock)
        os.makedirs(base, mode=0o700, exist_ok=True)
        lock_fd = os.open(
            os.path.join(base, ".proxy-ca.lock"), os.O_CREAT | os.O_RDWR, 0o600
        )
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            has_cert, has_key = os.path.exists(auto_cert), os.path.exists(auto_key)
            if has_cert != has_key:
                raise FileNotFoundError(_INCOMPLETE_CA)
            if not has_cert:
                generate_ca(auto_cert, auto_key)
        finally:
            os.close(lock_fd)
        return cls(auto_cert, auto_key, clock=clock)

    @property
    def cert_path(self) -> str:
        """Filesystem path to the root CA certificate PEM file."""
        return self._cert_path

    def _lookup_cached_locked(self, host: str, now: float) -> ssl.SSLContext | None:
        entry = self._cache.get(host)
        if entry is not None and entry[1] - now > _LEAF_RENEW_MARGIN_S:
            self._cache.move_to_end(host)
            return entry[0]
        return None

    def _validate_host(self, hostname: str) -> str:
        host = hostname.lower()
        if not is_domain(host):
            raise ValueError(f"cannot sign TLS certificate for invalid host {host!r}")
        return host

    def _finish_flight(
        self,
        host: str,
        flight: _HostFlight,
        ctx: ssl.SSLContext | None,
        expires_at: float,
        error: BaseException | None,
    ) -> None:
        with self._lock:
            if ctx is not None:
                self._cache[host] = (ctx, expires_at)
                self._cache.move_to_end(host)
                while len(self._cache) > _MAX_CACHED_HOSTS:
                    self._cache.popitem(last=False)
            if self._inflight.get(host) is flight:
                del self._inflight[host]
            flight.ctx = ctx
            flight.error = error
            waiters = flight.waiters
            flight.waiters = []
            flight.event.set()
        for loop, fut in waiters:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_resolve_waiter, fut, ctx, error)

    def _complete_flight(self, host: str, flight: _HostFlight) -> ssl.SSLContext:
        try:
            ctx = self._mint_host_context(host)
            expires_at = self._clock() + _LEAF_TTL_S
        except BaseException as err:
            self._finish_flight(host, flight, None, 0.0, err)
            raise
        self._finish_flight(host, flight, ctx, expires_at, None)
        return ctx

    def ssl_context_for_host(self, hostname: str) -> ssl.SSLContext:
        """Return a cached or newly signed TLS server context for `hostname`."""
        host = self._validate_host(hostname)
        now = self._clock()
        with self._lock:
            cached = self._lookup_cached_locked(host, now)
            if cached is not None:
                return cached
            flight = self._inflight.get(host)
            leader = flight is None
            if flight is None:
                flight = _HostFlight()
                self._inflight[host] = flight
        if leader:
            return self._complete_flight(host, flight)
        flight.event.wait()
        if flight.error is not None:
            raise flight.error
        assert flight.ctx is not None
        return flight.ctx

    async def get_ssl_context(self, hostname: str) -> ssl.SSLContext:
        """Async wrapper that hits cache inline and coalesces concurrent signing."""
        host = self._validate_host(hostname)
        now = self._clock()
        waiter: asyncio.Future[ssl.SSLContext] | None = None
        with self._lock:
            cached = self._lookup_cached_locked(host, now)
            if cached is not None:
                return cached
            loop = asyncio.get_running_loop()
            flight = self._inflight.get(host)
            if flight is None:
                flight = _HostFlight()
                self._inflight[host] = flight
            else:
                waiter = loop.create_future()
                flight.waiters.append((loop, waiter))
        if waiter is not None:
            return await waiter
        try:
            task = loop.run_in_executor(None, self._complete_flight, host, flight)
        except BaseException as err:
            self._finish_flight(host, flight, None, 0.0, err)
            raise
        task.add_done_callback(_consume_future_exception)
        return await asyncio.shield(task)

    def _mint_host_context(self, host: str) -> ssl.SSLContext:
        leaf_key = ec.generate_private_key(ec.SECP256R1())
        cn = host if len(host) <= 64 else "cliproxycli-leaf"
        leaf_cert = _sign_cert(
            x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)]),
            self._ca_cert.subject,
            leaf_key.public_key(),
            self._ca_key,
            (
                DEFAULT_LEAF_DAYS,
                [
                    (x509.BasicConstraints(ca=False, path_length=None), True),
                    (_key_usage(ca=False), True),
                    (x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), False),
                    (x509.SubjectAlternativeName([x509.DNSName(host)]), False),
                    (self._ca_aki, False),
                ],
            ),
        )
        bundle = leaf_cert.public_bytes(_PEM) + _key_pem(leaf_key)
        with tempfile.TemporaryDirectory(prefix="cliproxycli-leaf-") as tmpdir:
            path = os.path.join(tmpdir, "leaf.pem")
            with open(path, "wb") as stream:
                stream.write(bundle)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ctx.load_cert_chain(certfile=path)
            ctx.set_alpn_protocols(["http/1.1"])
            return ctx
