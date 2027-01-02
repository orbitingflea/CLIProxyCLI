"""Per-tunnel TLS, HTTP/1.1 streaming, refresh-stub, and WebSocket session runner."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import ssl
from collections.abc import Callable
from dataclasses import dataclass, field

import h11

from cliproxycli.config import Config
from cliproxycli.model import AccountSpec, ClientSpec
from cliproxycli.proxy import http_relay as relay
from cliproxycli.proxy import http_wire as wire
from cliproxycli.proxy import rules
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamDialer
from cliproxycli.proxy.limits import (
    ActiveConnection,
    SlidingWindowRateLimiter,
    UpstreamObservation,
    parse_retry_after,
    should_trigger_cooldown,
)
from cliproxycli.proxy.types import ProxyLeaseContext, format_transport_error

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AuthState:
    """Validated client, account, config, and lease snapshot for one request."""

    cfg: Config
    client: ClientSpec
    account: AccountSpec
    lease: ProxyLeaseContext


@dataclass(frozen=True, slots=True)
class _ForwardPlan:
    req: h11.Request
    raw_headers: tuple[tuple[bytes, bytes], ...]
    target: str
    headers: list[tuple[bytes, bytes]]
    expect_continue: bool
    content_len: int | None


@dataclass(slots=True)
class TunnelRuntime:
    """Mutable client and lazy upstream stream handles for one CONNECT tunnel."""

    host: str
    port: int
    client_r: asyncio.StreamReader
    client_w: asyncio.StreamWriter
    client_key: str = field(repr=False)
    client_h11: h11.Connection = field(default_factory=wire.make_server_connection)
    upstream_r: asyncio.StreamReader | None = None
    upstream_w: asyncio.StreamWriter | None = None
    upstream_h11: wire.UpstreamConnection | None = None
    revoked: bool = False
    tls_established: bool = False
    response_started: bool = False
    upgraded: bool = False
    dial_task: (
        asyncio.Task[tuple[asyncio.StreamReader, asyncio.StreamWriter]] | None
    ) = None
    handshake_task: asyncio.Task[None] | None = None
    recheck: asyncio.Event = field(default_factory=asyncio.Event)

    def close_upstream(self, *, abort: bool = False) -> None:
        """Close the active upstream stream and cancel any pending dial."""
        if self.dial_task is not None and not self.dial_task.done():
            self.dial_task.cancel()
        if self.upstream_w is not None:
            with contextlib.suppress(Exception):
                if abort and self.upstream_w.transport is not None:
                    self.upstream_w.transport.abort()
                else:
                    self.upstream_w.close()
        self.upstream_r = None
        self.upstream_w = None
        self.upstream_h11 = None

    def close_all(self) -> None:
        """Immediately mark revoked and close both client and upstream streams."""
        self.revoked = True
        self.close_upstream()
        if self.handshake_task is not None and not self.handshake_task.done():
            self.handshake_task.cancel()
            return
        with contextlib.suppress(Exception):
            self.client_w.close()


@dataclass(frozen=True, slots=True)
class TunnelDeps:
    """Shared server dependencies injected into one tunnel session."""

    ca: CertificateAuthority
    authorize_tunnel: Callable[[ActiveConnection, str], AuthState]
    rate_limiter: SlidingWindowRateLimiter
    dialer: UpstreamDialer
    clock: Callable[[], float]
    on_upstream_status: Callable[[UpstreamObservation], None] | None
    take_ticket: Callable[[], str]


async def _complete_tls_handshake(
    runtime: TunnelRuntime, ssl_ctx: ssl.SSLContext, timeout_s: float
) -> None:
    if runtime.revoked:
        raise asyncio.CancelledError
    handshake_task = asyncio.create_task(
        runtime.client_w.start_tls(ssl_ctx, ssl_handshake_timeout=timeout_s)
    )
    runtime.handshake_task = handshake_task
    try:
        await asyncio.wait_for(handshake_task, timeout=timeout_s)
    except AttributeError:
        if runtime.revoked:
            raise asyncio.CancelledError from None
        raise
    finally:
        runtime.handshake_task = None


async def run_tls_tunnel(
    deps: TunnelDeps,
    runtime: TunnelRuntime,
    conn: ActiveConnection,
    *,
    handshake_timeout_s: float,
) -> None:
    """Upgrade client socket to TLS and serve HTTP/1.1 + WSS until close or revoke."""
    watchdog = asyncio.create_task(_watch_authorization(deps, runtime, conn))
    client_watcher: asyncio.Task[None] | None = None
    try:
        ssl_ctx = await deps.ca.get_ssl_context(runtime.host)
        if runtime.revoked:
            raise asyncio.CancelledError
        runtime.response_started = True
        runtime.client_w.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await runtime.client_w.drain()
        await _complete_tls_handshake(runtime, ssl_ctx, handshake_timeout_s)
        runtime.tls_established = True
        if runtime.revoked:
            raise asyncio.CancelledError
        client_watcher = asyncio.create_task(_watch_client_close(runtime))
        while True:
            runtime.response_started = False
            req = await wire.read_request_event(runtime.client_h11, runtime.client_r)
            if req is None:
                return
            if not await _handle_request(deps, runtime, conn, req):
                return
            runtime.client_h11.start_next_cycle()
    finally:
        for task in (watchdog, client_watcher):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task


async def _watch_client_close(runtime: TunnelRuntime) -> None:
    with contextlib.suppress(OSError):
        await runtime.client_w.wait_closed()
    if runtime.upgraded:
        return
    runtime.revoked = True
    runtime.close_upstream(abort=True)


async def _watch_authorization(
    deps: TunnelDeps, runtime: TunnelRuntime, conn: ActiveConnection
) -> None:
    """Close the tunnel once its lease or the config no longer allows it."""
    try:
        while True:
            runtime.recheck.clear()
            lease = deps.authorize_tunnel(conn, runtime.client_key).lease
            delay = lease.expires_at - deps.clock()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(runtime.recheck.wait(), timeout=delay)
    except rules.PolicyError:
        conn.close()
    except Exception:
        _logger.exception("tunnel authorization check failed; closing tunnel")
        conn.close()


def _parse_expect_header(headers: tuple[tuple[bytes, bytes], ...]) -> bool:
    vals = [v.strip().lower() for k, v in headers if k.lower() == b"expect"]
    if any(val != b"100-continue" for val in vals):
        raise rules.PolicyError(
            417, "expectation_failed", "unsupported Expect header value"
        )
    return bool(vals)


async def _send_100_continue(runtime: TunnelRuntime) -> None:
    runtime.client_w.write(
        runtime.client_h11.send(
            h11.InformationalResponse(status_code=100, reason=b"Continue", headers=[])
        )
    )
    await runtime.client_w.drain()


def _build_upstream_headers(
    raw_headers: tuple[tuple[bytes, bytes], ...],
    lease: ProxyLeaseContext,
    *,
    strip_expect: bool,
) -> list[tuple[bytes, bytes]]:
    headers = rules.rewrite_request_headers(
        raw_headers,
        provider=lease.provider,
        real_access_token=lease.access_token,
        expected_chatgpt_account_id=lease.chatgpt_account_id,
    )
    if strip_expect:
        return [(k, v) for k, v in headers if k.lower() != b"expect"]
    return headers


async def _handle_request(
    deps: TunnelDeps, runtime: TunnelRuntime, conn: ActiveConnection, req: h11.Request
) -> bool:
    auth = deps.authorize_tunnel(conn, runtime.client_key)
    allowed, retry_after = deps.rate_limiter.allow(
        auth.client.name, auth.client.max_requests_per_minute
    )
    if not allowed:
        retry_hdr = (b"Retry-After", str(math.ceil(retry_after)).encode("ascii"))
        runtime.response_started = True
        await send_error(
            runtime.client_w,
            429,
            "rate_limited",
            "client request rate limit exceeded",
            extra_headers=(retry_hdr,),
        )
        return False
    method = req.method.decode("ascii")
    raw_headers = tuple(req.headers.raw_items())
    if method.upper() in ("TRACE", "CONNECT"):
        raise rules.PolicyError(
            405, "method_not_allowed", f"{method.upper()} is not allowed"
        )
    target = rules.validate_tunnel_target_and_host(
        runtime.host, runtime.port, req.target.decode("ascii"), raw_headers
    )
    content_len = wire.validate_request_framing(raw_headers)
    expect_continue = _parse_expect_header(raw_headers)
    max_body = auth.cfg.proxy.max_request_body_bytes
    if content_len is not None and content_len > max_body:
        raise wire.PayloadTooLargeError(max_body)
    if rules.is_path_denied(auth.lease.provider, target, auth.cfg.proxy):
        raise rules.PolicyError(
            403, "path_denied", "request URL path is blocked by proxy policy"
        )
    if rules.is_refresh_endpoint(auth.lease.provider, runtime.host, method, target):
        return await _handle_refresh_stub(deps, runtime, auth, req, expect_continue)
    rewritten = _build_upstream_headers(
        raw_headers, auth.lease, strip_expect=expect_continue
    )
    plan = _ForwardPlan(
        req, raw_headers, target, rewritten, expect_continue, content_len
    )
    return await _forward_upstream(deps, runtime, conn, auth, plan)


async def _handle_refresh_stub(
    deps: TunnelDeps,
    runtime: TunnelRuntime,
    auth: AuthState,
    req: h11.Request,
    expect_continue: bool,
) -> bool:
    raw_headers = tuple(req.headers.raw_items())
    max_body = min(auth.cfg.proxy.max_request_body_bytes, rules.MAX_REFRESH_BODY_BYTES)
    content_len = wire.validate_request_framing(raw_headers)
    if content_len is not None and content_len > max_body:
        raise wire.PayloadTooLargeError(max_body)
    client_conn = runtime.client_h11
    if expect_continue and req.http_version == b"1.1":
        await _send_100_continue(runtime)
    raw_body = bytearray()
    await relay.relay_request_body(
        client_conn,
        runtime.client_r,
        None,
        max_body,
        collect=raw_body,
    )
    if not rules.is_placeholder_refresh_request(
        auth.lease.provider, raw_headers, bytes(raw_body)
    ):
        raise rules.PolicyError(
            403,
            "refresh_token_not_allowed",
            "refresh endpoint only accepts proxy placeholder refresh tokens",
        )
    body = rules.build_refresh_stub_body(
        auth.lease.provider,
        chatgpt_account_id=auth.lease.chatgpt_account_id,
        account_email=auth.lease.account_email,
        now=deps.clock(),
    )
    headers = [
        (b"Content-Type", b"application/json"),
        (b"Cache-Control", b"no-store"),
        (b"Content-Length", str(len(body)).encode("ascii")),
    ]
    runtime.response_started = True
    runtime.client_w.write(
        client_conn.send(h11.Response(status_code=200, reason=b"OK", headers=headers))
        + client_conn.send(h11.Data(data=body))
        + client_conn.send(h11.EndOfMessage())
    )
    await runtime.client_w.drain()
    return client_conn.our_state is h11.DONE and client_conn.their_state is h11.DONE


def _recheck_after_dial(
    deps: TunnelDeps,
    runtime: TunnelRuntime,
    conn: ActiveConnection,
    auth: AuthState,
    plan: _ForwardPlan,
) -> tuple[AuthState, list[tuple[bytes, bytes]]]:
    try:
        refreshed = deps.authorize_tunnel(conn, runtime.client_key)
    except rules.PolicyError:
        raise asyncio.CancelledError from None
    if rules.is_path_denied(refreshed.lease.provider, plan.target, refreshed.cfg.proxy):
        raise asyncio.CancelledError
    max_body = refreshed.cfg.proxy.max_request_body_bytes
    if plan.content_len is not None and plan.content_len > max_body:
        raise wire.PayloadTooLargeError(max_body)
    if (
        refreshed.lease.access_token == auth.lease.access_token
        and refreshed.lease.chatgpt_account_id == auth.lease.chatgpt_account_id
    ):
        return refreshed, plan.headers
    headers = _build_upstream_headers(
        plan.raw_headers, refreshed.lease, strip_expect=plan.expect_continue
    )
    return refreshed, headers


def _send_request_head(
    up_conn: wire.UpstreamConnection,
    up_w: asyncio.StreamWriter,
    plan: _ForwardPlan,
    headers: list[tuple[bytes, bytes]],
) -> None:
    target = plan.target.encode("ascii")
    try:
        up_conn.send(
            h11.Request(method=plan.req.method, target=target, headers=headers)
        )
    except h11.LocalProtocolError as err:
        raise wire.WireError(502, "bad_gateway", "upstream write failed") from err
    up_w.write(wire.serialize_request_head(plan.req.method, target, headers))


async def _forward_upstream(
    deps: TunnelDeps,
    runtime: TunnelRuntime,
    conn: ActiveConnection,
    auth: AuthState,
    plan: _ForwardPlan,
) -> bool:
    _, up_w, up_conn, dialed = await _ensure_upstream(deps, runtime)
    headers = plan.headers
    if dialed:
        auth, headers = _recheck_after_dial(deps, runtime, conn, auth, plan)
    ticket = deps.take_ticket()
    _send_request_head(up_conn, up_w, plan, headers)
    if plan.expect_continue and plan.req.http_version == b"1.1":
        await _send_100_continue(runtime)
    proxy_cfg = auth.cfg.proxy
    timeout_s = proxy_cfg.upstream_response_timeout_s
    upload = asyncio.create_task(
        relay.relay_request_body(
            runtime.client_h11,
            runtime.client_r,
            relay.RequestSink(up_conn, up_w, timeout_s),
            proxy_cfg.max_request_body_bytes,
        )
    )
    try:
        resp = await _read_upstream_response(timeout_s, runtime, plan.req, upload)
        _observe_status(deps, auth, runtime.host, resp, ticket)
        return await _relay_reply(runtime, plan, resp, upload)
    finally:
        upload.cancel()
        await asyncio.gather(upload, return_exceptions=True)


async def _relay_reply(
    runtime: TunnelRuntime,
    plan: _ForwardPlan,
    resp: wire.UpstreamResponseHead,
    upload: asyncio.Task[int],
) -> bool:
    """Relay the reply, which may end before `upload` has sent the whole body."""
    client_conn = runtime.client_h11
    up_r, up_w, up_conn = runtime.upstream_r, runtime.upstream_w, runtime.upstream_h11
    if runtime.revoked or up_r is None or up_w is None or up_conn is None:
        raise asyncio.CancelledError
    resp_ev, resp_headers = resp.event, resp.raw_headers
    if isinstance(resp_ev, h11.InformationalResponse):
        if not wire.is_websocket_upgrade(plan.raw_headers, resp_headers):
            raise wire.WireError(
                502, "unsupported_upgrade", "unsupported 101 upgrade protocol"
            )
        await upload
        if runtime.revoked:
            raise asyncio.CancelledError
        runtime.upgraded = True
        await relay.send_client_response_head(
            client_conn, runtime.client_w, plan.req, resp
        )
        runtime.response_started = True
        await relay.relay_bidirectional_raw(
            (runtime.client_r, runtime.client_w),
            (up_r, up_w),
            initial=(client_conn.trailing_data[0], up_conn.trailing_data[0]),
        )
        return False

    await relay.send_client_response_head(client_conn, runtime.client_w, plan.req, resp)
    runtime.response_started = True
    await relay.while_uploading(
        relay.relay_response_body(
            up_conn, up_r, None if resp.raw_eof_body else client_conn, runtime.client_w
        ),
        upload,
    )
    replied_early = not upload.done()
    if replied_early:
        up_w.transport.abort()
    else:
        upload.result()
    upstream_close = (
        replied_early
        or resp.raw_eof_body
        or up_conn.our_state is h11.MUST_CLOSE
        or up_conn.their_state is h11.MUST_CLOSE
        or any(up_conn.trailing_data)
    )
    if upstream_close:
        runtime.close_upstream()
    else:
        up_conn.start_next_cycle()
    await upload
    return (
        not upstream_close
        and client_conn.our_state is h11.DONE
        and client_conn.their_state is h11.DONE
    )


def _can_reuse_upstream(reader: asyncio.StreamReader) -> bool:
    """Reuse only a live stream whose receive buffer is known to be empty."""
    return (
        reader.exception() is None
        and not reader.at_eof()
        and getattr(reader, "_buffer", None) == b""
    )


async def _ensure_upstream(
    deps: TunnelDeps, runtime: TunnelRuntime
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, wire.UpstreamConnection, bool]:
    if runtime.revoked:
        raise asyncio.CancelledError
    if (
        runtime.upstream_r is not None
        and runtime.upstream_w is not None
        and runtime.upstream_h11 is not None
        and not runtime.upstream_w.is_closing()
        and _can_reuse_upstream(runtime.upstream_r)
    ):
        return runtime.upstream_r, runtime.upstream_w, runtime.upstream_h11, False
    runtime.close_upstream()
    dial_task = asyncio.create_task(deps.dialer(runtime.host, runtime.port))
    runtime.dial_task = dial_task
    try:
        up_r, up_w = await dial_task
    finally:
        runtime.dial_task = None
    if runtime.revoked:
        with contextlib.suppress(Exception):
            up_w.close()
        raise asyncio.CancelledError
    up_conn = wire.make_client_connection()
    runtime.upstream_r, runtime.upstream_w, runtime.upstream_h11 = up_r, up_w, up_conn
    return up_r, up_w, up_conn, True


async def _read_upstream_response(
    timeout_s: float,
    runtime: TunnelRuntime,
    req: h11.Request,
    upload: asyncio.Task[int],
) -> wire.UpstreamResponseHead:
    """Read the reply head."""
    up_conn, up_r = runtime.upstream_h11, runtime.upstream_r
    if runtime.revoked or up_conn is None or up_r is None:
        raise asyncio.CancelledError
    while True:
        try:
            resp = await relay.while_uploading(
                wire.read_response_event(up_conn, up_r, request_method=req.method),
                upload,
                timeout_s,
            )
        except TimeoutError as err:
            raise wire.WireError(
                504, "upstream_timeout", "timed out waiting for upstream response"
            ) from err
        except OSError as err:
            raise wire.WireError(
                502,
                "bad_gateway",
                f"upstream connection failed: {format_transport_error(err)}",
            ) from err
        if isinstance(resp.event, h11.InformationalResponse):
            if resp.event.status_code == 101:
                return resp
            await relay.send_client_response_head(
                runtime.client_h11, runtime.client_w, req, resp
            )
            continue
        return resp


def _observe_status(
    deps: TunnelDeps,
    auth: AuthState,
    host: str,
    resp: wire.UpstreamResponseHead,
    ticket: str,
) -> None:
    status_code = resp.event.status_code
    if deps.on_upstream_status is None or not should_trigger_cooldown(status_code):
        return
    try:
        now = deps.clock()
        deps.on_upstream_status(
            UpstreamObservation(
                account_id=auth.account.id,
                provider=auth.lease.provider,
                client_name=auth.client.name,
                lease_id=auth.lease.lease_id,
                status_code=status_code,
                retry_after_s=parse_retry_after(resp.raw_headers, now=now),
                host=host,
                observed_at=now,
                ticket=ticket,
            )
        )
    except Exception:
        _logger.exception("upstream status observer failed")


async def send_error(
    writer: asyncio.StreamWriter,
    status_code: int,
    code: str,
    message: str,
    *,
    extra_headers: tuple[tuple[bytes, bytes], ...] = (),
) -> None:
    """Best-effort write of a JSON proxy error response on `writer`."""
    if writer.transport is None or writer.is_closing():
        return
    with contextlib.suppress(OSError, RuntimeError, AttributeError):
        writer.write(
            wire.build_error_response(
                status_code, code, message, extra_headers=extra_headers
            )
        )
        await writer.drain()
