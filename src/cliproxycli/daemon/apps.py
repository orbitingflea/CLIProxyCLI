"""Client-facing control-plane Starlette ASGI application and HTTP helpers."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable, Coroutine, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

from starlette.applications import Starlette
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from cliproxycli.config import ClientConfig
from cliproxycli.daemon.codec import (
    UsageResponseMeta,
    bearer_key,
    format_acquire,
    format_consume_result,
    format_history_response,
    format_switch,
    format_sync_entry,
    format_usage_statuses,
    json_obj,
    parse_acquire,
    parse_consume_credit,
    parse_history_query,
    parse_report,
    parse_sync_items,
    req_epoch,
)
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_state import build_scoped_account_statuses
from cliproxycli.daemon.quota_history import scoped_history_accounts
from cliproxycli.daemon.sse import EventHub, SseSubscription, connected_frame
from cliproxycli.model import VisibilityScope
from cliproxycli.tokens import client_with_key, validate_lease_id

_LOG = logging.getLogger("cliproxycli.daemon.http")

ProxyInfoProvider = Callable[[], tuple[tuple[str, int] | None, str | None, str | None]]
_AsyncEndpoint = Callable[[Request], Coroutine[Any, Any, Response]]


@dataclass(frozen=True, slots=True)
class HttpServerLimits:
    """Connection, body-size, and timeout limits for one HTTP listener."""

    max_connections: int = 256
    request_timeout_s: float = 10.0
    sse_heartbeat_s: float = 15.0
    max_body: int = 256 * 1024


def json_response(status: int, payload: dict[str, Any]) -> Response:
    """Encode `payload` as compact strict UTF-8 JSON with `status`."""
    body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return Response(content=body, status_code=status, media_type="application/json")


def _http_exc(_request: Request, exc: Exception) -> Response:
    status = exc.status_code if isinstance(exc, StarletteHTTPException) else 500
    err = {404: "not_found", 405: "method_not_allowed"}.get(status, "http_error")
    return json_response(status, {"error": err})


def _server_err(request: Request, exc: Exception) -> Response:
    _LOG.exception(
        "daemon: %s %s failed", request.method, request.url.path, exc_info=exc
    )
    return json_response(500, {"error": "internal_error"})


EXCEPTION_HANDLERS: dict[Any, Any] = {
    StarletteHTTPException: _http_exc,
    Exception: _server_err,
}


def valid_lease_id(raw_id: str) -> str | None:
    """Validate a URL path `lease_id`, returning `None` if malformed."""
    try:
        return validate_lease_id(raw_id)
    except ValueError:
        return None


def client_host(request: Request) -> str:
    """Return remote client host string for audit logging."""
    return request.client.host if request.client is not None else "-"


def authenticate_bearer[T](
    request: Request,
    verify: Callable[[str | None], T | None],
    logger: logging.Logger,
    label: str,
) -> T | Response:
    """Verify an `Authorization: Bearer` header or return a logged 401 response."""
    result = verify(bearer_key(request.headers.get("authorization")))
    if result is not None:
        return result
    logger.warning(
        "%s: 401 %s %s from %s",
        label,
        request.method,
        request.url.path,
        client_host(request),
    )
    return json_response(401, {"error": "unauthorized"})


def history_response(
    engine: PoolEngine,
    request: Request,
    client: ClientConfig | None = None,
) -> Response:
    """Serve a secret-free quota history query, optionally scoped to `client`."""
    now = engine.now()
    try:
        query = parse_history_query(request.query_params, now)
    except ValueError as err:
        return json_response(400, {"error": str(err)})
    allowed: set[tuple[str, str, str]] | None = None
    visibility_scope: VisibilityScope = "full"
    if client is not None:
        scoped = scoped_history_accounts(engine, client.name, client.key)
        if scoped is None:
            return json_response(401, {"error": "unauthorized"})
        allowed, visibility_scope = scoped
    result = engine.quota_history.query(
        query,
        allowed_accounts=allowed,
    )
    meta = UsageResponseMeta(engine.pool_id, visibility_scope)
    return json_response(
        200,
        format_history_response(now, query, engine.config.history, result, meta=meta),
    )


async def read_request_body(
    request: Request, limits: HttpServerLimits, timeout_s: float
) -> bytes | Response:
    """Read and bound an HTTP request body under `limits` and `timeout_s`."""
    cl = request.headers.get("content-length")
    if cl is not None:
        raw = cl.strip()
        if not raw or not raw.isascii() or not raw.isdigit():
            return json_response(400, {"error": "bad_content_length"})
        if int(raw) > limits.max_body:
            return json_response(413, {"error": "payload_too_large"})

    async def _collect() -> bytes | Response:
        chunks, total = [], 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > limits.max_body:
                return json_response(413, {"error": "payload_too_large"})
            chunks.append(chunk)
        return b"".join(chunks)

    try:
        return await asyncio.wait_for(_collect(), timeout=timeout_s)
    except TimeoutError:
        return json_response(408, {"error": "request_timeout"})


async def consume_response(
    engine: PoolEngine,
    request: Request,
    limits: HttpServerLimits,
    client: ClientConfig | None = None,
) -> Response:
    """Use one reset credit. The reply ends after its delivery is on record.

    When the caller is gone before that, the result stays on record for the next click.
    """
    body = await read_request_body(request, limits, engine.config.client_timeout_s)
    if isinstance(body, Response):
        return body
    try:
        credit_id = parse_consume_credit(body)
    except ValueError as err:
        return json_response(400, {"error": str(err)})
    aid = request.path_params["account_id"]
    res = await asyncio.to_thread(
        engine.consume_reset_credit, aid, credit_id=credit_id, client=client
    )
    reply = json_response(*format_consume_result(res))
    request_id = res.request_id
    if request_id is None:
        return reply

    async def deliver() -> AsyncIterator[bytes]:
        yield bytes(reply.body)
        if not await request.is_disconnected():
            await asyncio.to_thread(engine.reset_credits.heard, request_id)

    return StreamingResponse(deliver(), media_type=reply.media_type)


class _SseResponse(StreamingResponse):
    """Streaming response that always closes its SSE subscription when done."""

    def __init__(
        self,
        sub: SseSubscription,
        content: AsyncIterator[bytes],
        *,
        media_type: str,
        headers: Mapping[str, str],
    ) -> None:
        super().__init__(content, media_type=media_type, headers=headers)
        self._sub = sub

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._sub.close()


class _Control:
    def __init__(
        self,
        engine: PoolEngine,
        hub: EventHub,
        limits: HttpServerLimits,
        proxy_info: ProxyInfoProvider,
    ) -> None:
        self._engine = engine
        self._hub = hub
        self._limits = limits
        self._proxy_info = proxy_info

    async def _read_body(self, request: Request) -> bytes | Response:
        return await read_request_body(
            request, self._limits, self._engine.config.client_timeout_s
        )

    def authed(
        self,
        fn: Callable[[Request, ClientConfig], Coroutine[Any, Any, Response]],
        *,
        runner: bool = False,
    ) -> _AsyncEndpoint:
        async def _ep(request: Request) -> Response:
            client = authenticate_bearer(
                request, self._engine.authenticate, _LOG, "cliproxyclid"
            )
            if isinstance(client, Response):
                return client
            if runner and client.role not in ("runner", "admin"):
                return json_response(403, {"error": "forbidden"})
            return await fn(request, client)

        return _ep

    async def usage(self, _req: Request, client: ClientConfig) -> Response:
        scoped = await asyncio.to_thread(
            build_scoped_account_statuses, self._engine, client.name, client.key
        )
        if scoped is None:
            return json_response(401, {"error": "unauthorized"})
        statuses, visibility_scope = scoped
        meta = UsageResponseMeta(self._engine.pool_id, visibility_scope)
        return json_response(
            200, format_usage_statuses(statuses, self._engine.now(), meta=meta)
        )

    async def usage_history(self, request: Request, client: ClientConfig) -> Response:
        return await asyncio.to_thread(history_response, self._engine, request, client)

    async def consume_reset_credit(
        self, request: Request, client: ClientConfig
    ) -> Response:
        if client.role != "admin":
            return json_response(403, {"error": "forbidden"})
        return await consume_response(self._engine, request, self._limits, client)

    async def ca_pem(self, _req: Request, _cli: ClientConfig) -> Response:
        _, _, pem = self._proxy_info()
        if not pem:
            return json_response(503, {"error": "proxy_unavailable"})
        return Response(
            content=pem,
            status_code=200,
            media_type="application/x-pem-file",
            headers={"Cache-Control": "no-store"},
        )

    def _recheck_runner(self, client: ClientConfig) -> Response | None:
        live = client_with_key(self._engine.config.clients, client.name, client.key)
        if live is None:
            return json_response(401, {"error": "unauthorized"})
        if live.role not in ("runner", "admin"):
            return json_response(403, {"error": "forbidden"})
        return None

    async def events(self, _req: Request, client: ClientConfig) -> Response:
        sub = self._hub.register(client.name, asyncio.get_running_loop(), client.key)
        if sub is None:
            if (denied := self._recheck_runner(client)) is not None:
                return denied
            return json_response(503, {"error": "too_many_streams"})
        hb = self._limits.sse_heartbeat_s

        async def _stream() -> AsyncIterator[bytes]:
            yield connected_frame(client.name)
            while True:
                try:
                    frame = await asyncio.wait_for(sub.get(), timeout=hb)
                except TimeoutError:
                    yield b": keepalive\n\n"
                    continue
                if frame is None:
                    break
                yield frame

        return _SseResponse(
            sub,
            _stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def acquire(self, request: Request, client: ClientConfig) -> Response:
        body = await self._read_body(request)
        if isinstance(body, Response):
            return body
        try:
            lease_id, req = parse_acquire(client.name, body)
        except ValueError as err:
            return json_response(400, {"error": str(err)})
        out = await asyncio.to_thread(
            self._engine.acquire,
            client.name,
            lease_id,
            req,
            client_key=client.key,
        )
        if not out.ok and out.error == "unauthorized":
            return json_response(401, {"error": "unauthorized"})
        addr, ca_path, ca_pem = self._proxy_info()
        if out.ok and out.lease is not None and (addr is None or not ca_pem):
            await asyncio.to_thread(
                self._engine.release,
                client.name,
                out.lease.lease_id,
                out.lease.lease_epoch,
            )
            return json_response(503, {"error": "proxy_unavailable"})
        try:
            status, payload = format_acquire(
                out,
                proxy_address=addr,
                request_host=request.url.hostname,
                ca_cert_path=ca_path,
                ca_pem=ca_pem,
            )
        except ValueError:
            if out.ok and out.lease is not None:
                await asyncio.to_thread(
                    self._engine.release,
                    client.name,
                    out.lease.lease_id,
                    out.lease.lease_epoch,
                )
            raise
        return json_response(status, payload)

    async def sync(self, request: Request, client: ClientConfig) -> Response:
        body = await self._read_body(request)
        if isinstance(body, Response):
            return body
        try:
            items = parse_sync_items(body)
        except ValueError as err:
            return json_response(400, {"error": str(err)})
        entries = await asyncio.to_thread(self._engine.sync, client.name, items)
        if (denied := self._recheck_runner(client)) is not None:
            return denied
        return json_response(200, {"results": [format_sync_entry(e) for e in entries]})

    async def lease_op(
        self, request: Request, client: ClientConfig, *, is_release: bool
    ) -> Response:
        lease_id = valid_lease_id(request.path_params["lease_id"])
        if lease_id is None:
            return json_response(404, {"error": "not_found"})
        body = await self._read_body(request)
        if isinstance(body, Response):
            return body
        if (denied := self._recheck_runner(client)) is not None:
            return denied
        try:
            doc = json_obj(body)
            epoch = req_epoch(doc)
            raw_rep = doc.get("report") if is_release or "report" in doc else doc
            rep = (
                parse_report(raw_rep)
                if (not is_release or raw_rep is not None)
                else None
            )
        except ValueError as err:
            return json_response(400, {"error": str(err)})
        if is_release:
            res = await asyncio.to_thread(
                self._engine.release, client.name, lease_id, epoch, report=rep
            )
        else:
            assert rep is not None
            res = await asyncio.to_thread(
                self._engine.report, client.name, lease_id, epoch, rep
            )
        return json_response(
            200,
            {
                "status": res.status,
                "account_id": res.account_id,
                "current_epoch": res.current_epoch,
                "forced_switches": [
                    format_switch(s)
                    for s in res.forced_switches
                    if s.client_name == client.name
                ],
            },
        )


def build_control_app(
    engine: PoolEngine,
    hub: EventHub,
    *,
    limits: HttpServerLimits,
    proxy_info: ProxyInfoProvider,
) -> Starlette:
    """Build the client-facing control-plane Starlette ASGI application.

    Management endpoints are omitted and live strictly on the localhost
    management server.
    """
    ep = _Control(engine, hub, limits, proxy_info)
    routes = [
        Route("/v1/usage", ep.authed(ep.usage), methods=["GET"]),
        Route("/v1/usage/history", ep.authed(ep.usage_history), methods=["GET"]),
        Route(
            "/v1/accounts/{account_id}/reset-credits/consume",
            ep.authed(ep.consume_reset_credit),
            methods=["POST"],
        ),
        Route("/v1/ca.pem", ep.authed(ep.ca_pem), methods=["GET"]),
        Route("/v1/leases/events", ep.authed(ep.events, runner=True), methods=["GET"]),
        Route(
            "/v1/leases/acquire", ep.authed(ep.acquire, runner=True), methods=["POST"]
        ),
        Route("/v1/leases/sync", ep.authed(ep.sync, runner=True), methods=["POST"]),
        Route(
            "/v1/leases/{lease_id}/release",
            ep.authed(partial(ep.lease_op, is_release=True), runner=True),
            methods=["POST"],
        ),
        Route(
            "/v1/leases/{lease_id}/report",
            ep.authed(partial(ep.lease_op, is_release=False), runner=True),
            methods=["POST"],
        ),
    ]
    return Starlette(routes=routes, exception_handlers=EXCEPTION_HANDLERS)
