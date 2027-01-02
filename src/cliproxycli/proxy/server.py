"""Async transparent header-only HTTPS/WSS credential-injecting proxy server."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from cliproxycli.config import Config
from cliproxycli.proxy import http_wire as wire
from cliproxycli.proxy import rules
from cliproxycli.proxy._tunnel import (
    AuthState,
    TunnelDeps,
    TunnelRuntime,
    run_tls_tunnel,
    send_error,
)
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamDialer, make_safe_tls_dialer
from cliproxycli.proxy.limits import (
    ActiveConnection,
    ConnectionRegistry,
    SlidingWindowRateLimiter,
    UpstreamObservation,
)
from cliproxycli.proxy.types import (
    LeaseResolver,
    ProxyError,
    ProxyLeaseContext,
    ProxyLeaseRecovering,
    format_transport_error,
)
from cliproxycli.tokens import (
    client_with_key,
    parse_proxy_authorization,
    verify_proxy_credential,
)

_logger = logging.getLogger(__name__)
_ALLOWED_CONNECT_PORT = 443
_GATEWAY_ERROR_STATUSES = frozenset({500, 502, 503, 504})
_PROXY_AUTH_HEADER = (b"Proxy-Authenticate", b'Basic realm="CLIProxyCLI"')
_RECOVERY_WAIT_S = 10.0
_RECOVERY_POLL_S = 0.05


@dataclass(frozen=True, slots=True)
class ProxyServerOptions:
    """Optional hooks and overrides for `CredentialProxyServer`."""

    on_upstream_status: Callable[[UpstreamObservation], None] | None = None
    upstream_dialer: UpstreamDialer | None = None
    rate_limiter: SlidingWindowRateLimiter | None = None
    clock: Callable[[], float] = time.time
    bind_host: str | None = None
    bind_port: int | None = None
    take_ticket: Callable[[], str] = str


class CredentialProxyServer:
    """Header-only transparent HTTP `CONNECT` + WSS credential-injecting proxy.

    Because standard HTTP `CONNECT` carries `Proxy-Authorization` before TLS
    starts, expose this listener only behind a protected transport boundary
    (localhost, container port forward, WireGuard, or SSH tunnel).
    """

    def __init__(
        self,
        config: Config,
        signing_key: bytes,
        lease_resolver: LeaseResolver,
        ca: CertificateAuthority,
        *,
        options: ProxyServerOptions | None = None,
    ) -> None:
        opts = options or ProxyServerOptions()
        self._config = config
        self._signing_key = signing_key
        self._lease_resolver = lease_resolver
        self._registry = ConnectionRegistry()
        self._bind_host = opts.bind_host
        self._bind_port = opts.bind_port
        self._deps = TunnelDeps(
            ca=ca,
            authorize_tunnel=self._authorize_tunnel,
            rate_limiter=opts.rate_limiter or SlidingWindowRateLimiter(),
            dialer=opts.upstream_dialer
            or make_safe_tls_dialer(
                timeout_s=lambda: self._config.proxy.upstream_connect_timeout_s
            ),
            clock=opts.clock,
            on_upstream_status=opts.on_upstream_status,
            take_ticket=opts.take_ticket,
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.Server | None = None
        self._address: tuple[str, int] | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    @property
    def config(self) -> Config:
        """The `Config` in effect."""
        return self._config

    @property
    def registry(self) -> ConnectionRegistry:
        """Active tunnel registry for inspection and revocation."""
        return self._registry

    @property
    def bound_address(self) -> tuple[str, int] | None:
        """Bound `(host, port)` tuple while running, else `None`."""
        return self._address

    async def bind(self) -> None:
        """Take the configured address, but accept no connections until `start`.

        The sockets listen already, so that `start` cannot find the address in
        use. A connection waits in their queue until `start`, or ends at `stop`.
        """
        cfg = self.config.proxy
        self._loop = asyncio.get_running_loop()
        self._server = await asyncio.start_server(
            self._handle_connection,
            cfg.listen if self._bind_host is None else self._bind_host,
            cfg.port if self._bind_port is None else self._bind_port,
            start_serving=False,
        )
        try:
            for sock in self._server.sockets:
                with sock.dup() as handle:
                    handle.listen()
        except BaseException:
            await self.stop()
            raise

    async def start(self) -> tuple[str, int]:
        """Accept proxy `CONNECT` connections; bind first if `bind` has not run."""
        if self._server is None:
            await self.bind()
        assert self._server is not None
        await self._server.start_serving()
        if self._server is None:
            raise RuntimeError("proxy is stopped")
        host, port, *_ = self._server.sockets[0].getsockname()
        self._address = str(host), int(port)
        return self._address

    async def stop(self) -> None:
        """Stop accepting connections and end every tunnel.

        This does not wait for clients to answer the TLS close: a silent one
        would hold it for the whole TLS shutdown timeout.
        """
        server, self._server, self._address = self._server, None, None
        if server is None:
            return
        server.close()
        self._registry.close_all()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    def apply_config(self, new_cfg: Config) -> None:
        """Enforce `new_cfg` from now on and drop tunnels that it does not allow."""
        self._config = new_cfg
        self._registry.wake_all()

    def _run_on_loop(self, callback: Callable[[], None]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            callback()
        else:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(callback)

    def _make_close_fn(self, runtime: TunnelRuntime) -> Callable[[], None]:
        def _close() -> None:
            runtime.revoked = True
            self._run_on_loop(runtime.close_all)

        return _close

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        if self._server is None:
            writer.close()
            return
        task = asyncio.current_task()
        assert task is not None
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        conn: ActiveConnection | None = None
        runtime: TunnelRuntime | None = None
        host: str | None = None
        try:
            connect_conn = wire.make_server_connection()
            req = await asyncio.wait_for(
                wire.read_request_event(connect_conn, reader),
                timeout=self._config.client_timeout_s,
            )
            if req is None:
                return
            if req.method != b"CONNECT":
                await send_error(
                    writer,
                    405,
                    "method_not_allowed",
                    "only HTTPS CONNECT tunneling is supported",
                )
                return
            host, port = rules.parse_connect_authority(req.target.decode("ascii"))
            if port != _ALLOWED_CONNECT_PORT:
                await send_error(
                    writer, 403, "port_not_allowed", "only port 443 is allowed"
                )
                return
            headers = tuple(req.headers.raw_items())
            auth, client_key = await self._authenticate_connect(
                headers, host, lambda: reader.at_eof() or writer.is_closing()
            )
            runtime = TunnelRuntime(host, port, reader, writer, client_key)
            conn = ActiveConnection(
                client_name=auth.client.name,
                lease_id=auth.lease.lease_id,
                lease_epoch=auth.lease.lease_epoch,
                account_id=auth.account.id,
                host=host,
                close_fn=self._make_close_fn(runtime),
                wake_fn=partial(self._run_on_loop, runtime.recheck.set),
            )
            reason = self._registry.try_acquire(
                conn,
                client_limit=auth.client.max_concurrent_connections,
                account_limit=auth.account.max_concurrent_connections,
            )
            if reason is not None:
                await send_error(
                    writer, 429, reason, "concurrent connection limit reached"
                )
                return
            await run_tls_tunnel(
                self._deps, runtime, conn, handshake_timeout_s=auth.cfg.client_timeout_s
            )
        except ProxyError as err:
            _log_proxy_error(conn, runtime, host, err)
            await _send_error_if_unstarted(
                runtime, writer, err.status_code, err.code, err.message
            )
        except (TimeoutError, OSError, asyncio.CancelledError) as err:
            _log_transport_error(conn, runtime, err)
        except Exception:
            _logger.exception("unhandled proxy connection error")
            await _send_error_if_unstarted(
                runtime, writer, 500, "internal_error", "internal proxy error"
            )
        finally:
            if conn is not None:
                self._registry.release(conn)
            _close_connection(runtime, writer)

    async def _authenticate_connect(
        self,
        headers: tuple[tuple[bytes, bytes], ...],
        host: str,
        closed: Callable[[], bool],
    ) -> tuple[AuthState, str]:
        cfg = self.config
        raw_auth = _single_header_text(headers, b"proxy-authorization")
        parsed = parse_proxy_authorization(raw_auth)
        if parsed is None:
            raise rules.PolicyError(
                407, "proxy_auth_required", "valid Proxy-Authorization is required"
            )
        clients = {c.name: c for c in cfg.clients}
        try:
            lease_key = verify_proxy_credential(
                self._signing_key,
                parsed[0],
                parsed[1],
                client_key=lambda name: (c.key if (c := clients.get(name)) else None),
            )
        except ValueError as err:
            raise rules.PolicyError(
                407, "invalid_proxy_credential", "invalid proxy credential"
            ) from err
        client_cfg = clients[lease_key[0]]
        result = self._authorize_lease(lease_key, host, client_cfg.key)
        if isinstance(result, AuthState):
            return result, client_cfg.key
        with self._registry.reserve_client(
            lease_key[0], client_limit=client_cfg.spec.max_concurrent_connections
        ) as reserved:
            if not reserved:
                raise rules.PolicyError(
                    429,
                    "client_concurrency_limited",
                    "concurrent connection limit reached",
                )
            auth = await _poll_recovery(
                lambda: self._authorize_lease(lease_key, host, client_cfg.key),
                result,
                closed,
            )
        return auth, client_cfg.key

    def _authorize_tunnel(self, conn: ActiveConnection, client_key: str) -> AuthState:
        result = self._authorize_lease(
            (conn.client_name, conn.lease_id, conn.lease_epoch),
            conn.host,
            client_key,
            bound=conn,
        )
        assert isinstance(result, AuthState)
        return result

    def _authorize_lease(
        self,
        lease_key: tuple[str, str, int],
        host: str,
        client_key: str,
        *,
        bound: ActiveConnection | None = None,
    ) -> AuthState | ProxyLeaseRecovering:
        cfg = self.config
        denied = 407 if bound is None else 403
        client = client_with_key(cfg.clients, lease_key[0], client_key)
        if client is None:
            raise rules.PolicyError(
                denied, "unknown_client", "client is not authorized"
            )
        lease = self._lease_resolver.resolve_proxy_lease(*lease_key)
        if bound is None and isinstance(lease, ProxyLeaseRecovering):
            if not rules.is_host_allowed(lease.provider, host, cfg.proxy):
                raise rules.PolicyError(
                    403, "domain_not_allowed", "upstream domain is not allowlisted"
                )
            return lease
        account = (
            next((a.spec for a in cfg.accounts if a.spec.id == lease.account_id), None)
            if isinstance(lease, ProxyLeaseContext)
            else None
        )
        if (
            not isinstance(lease, ProxyLeaseContext)
            or account is None
            or (bound is not None and lease.account_id != bound.account_id)
        ):
            raise rules.PolicyError(
                denied, "lease_invalid", "lease is expired or revoked"
            )
        if not rules.is_host_allowed(lease.provider, host, cfg.proxy):
            raise rules.PolicyError(
                403, "domain_not_allowed", "upstream domain is not allowlisted"
            )
        return AuthState(cfg=cfg, client=client.spec, account=account, lease=lease)


async def _poll_recovery(
    poll: Callable[[], AuthState | ProxyLeaseRecovering],
    initial: ProxyLeaseRecovering,
    closed: Callable[[], bool],
) -> AuthState:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _RECOVERY_WAIT_S
    result: AuthState | ProxyLeaseRecovering = initial
    while isinstance(result, ProxyLeaseRecovering):
        if closed():
            raise ConnectionResetError
        left = min(result.remaining_s, deadline - loop.time())
        if left <= 0.0:
            raise rules.PolicyError(
                503,
                "lease_recovering",
                "lease sync pending after daemon restart",
            )
        await asyncio.sleep(min(_RECOVERY_POLL_S, left))
        if closed():
            raise ConnectionResetError
        result = poll()
    return result


async def _send_error_if_unstarted(
    runtime: TunnelRuntime | None,
    writer: asyncio.StreamWriter,
    status_code: int,
    code: str,
    message: str,
) -> None:
    if runtime is None or (not runtime.response_started and not runtime.revoked):
        extra = (_PROXY_AUTH_HEADER,) if status_code == 407 else ()
        await send_error(writer, status_code, code, message, extra_headers=extra)


def _log_proxy_error(
    conn: ActiveConnection | None,
    runtime: TunnelRuntime | None,
    host: str | None,
    err: ProxyError,
) -> None:
    if runtime is not None and runtime.revoked:
        return
    mid_stream = runtime is not None and runtime.response_started
    is_gateway_err = (
        err.status_code in _GATEWAY_ERROR_STATUSES
        or err.code == "non_public_upstream_ip"
    )
    level = logging.WARNING if (is_gateway_err or mid_stream) else logging.DEBUG
    label = "mid-stream error" if mid_stream else "error"
    client = conn.client_name if conn is not None else "-"
    account = conn.account_id if conn is not None else "-"
    target_host = runtime.host if runtime is not None else (host or "-")
    if is_gateway_err:
        _logger.log(
            level,
            "proxy %s client=%s account=%s host=%s status=%d code=%s: %s",
            label,
            client,
            account,
            target_host,
            err.status_code,
            err.code,
            format_transport_error(err),
        )
        return
    _logger.log(
        level,
        "proxy %s client=%s account=%s host=%s status=%d code=%s",
        label,
        client,
        account,
        target_host,
        err.status_code,
        err.code,
    )


def _log_transport_error(
    conn: ActiveConnection | None,
    runtime: TunnelRuntime | None,
    err: BaseException,
) -> None:
    if runtime is None or runtime.revoked:
        return
    if isinstance(err, ssl.SSLError):
        kind, detail = "client TLS error", format_transport_error(err)
    elif isinstance(err, TimeoutError):
        if not runtime.tls_established:
            kind, detail = "client TLS error", "handshake timed out"
        else:
            kind, detail = "timeout", "connection timed out"
    else:
        return
    _logger.warning(
        "proxy %s client=%s account=%s host=%s: %s",
        kind,
        conn.client_name if conn is not None else "-",
        conn.account_id if conn is not None else "-",
        runtime.host,
        detail,
    )


def _close_connection(
    runtime: TunnelRuntime | None, writer: asyncio.StreamWriter
) -> None:
    if runtime is not None:
        runtime.close_all()
    else:
        with contextlib.suppress(Exception):
            writer.close()


def _single_header_text(
    headers: tuple[tuple[bytes, bytes], ...], target_lower: bytes
) -> str | None:
    found = [v for k, v in headers if k.lower() == target_lower]
    if len(found) != 1:
        return None
    try:
        return found[0].decode("ascii")
    except UnicodeDecodeError:
        return None
