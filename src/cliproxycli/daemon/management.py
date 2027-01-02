"""Isolated localhost-only management Starlette ASGI application."""

from __future__ import annotations

import hmac
import logging
from collections.abc import Callable, Coroutine
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from cliproxycli.daemon.apps import (
    EXCEPTION_HANDLERS,
    HttpServerLimits,
    authenticate_bearer,
    consume_response,
    history_response,
    json_response,
    valid_lease_id,
)
from cliproxycli.daemon.codec import (
    UsageResponseMeta,
    format_client_status,
    format_lease,
    format_switch,
    format_usage_statuses,
)
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.files import format_os_error
from cliproxycli.policy import lease_usage

_LOG = logging.getLogger("cliproxycli.daemon.management")

StatusProvider = Callable[[], dict[str, Any]]
ConnectionCountsProvider = Callable[[], tuple[dict[str, int], dict[str, int]]]


class _Management:
    def __init__(
        self,
        engine: PoolEngine,
        status_provider: StatusProvider,
        connection_counts: ConnectionCountsProvider,
        limits: HttpServerLimits,
    ) -> None:
        self._engine = engine
        self._status_provider = status_provider
        self._connection_counts = connection_counts
        self._limits = limits

    def _check_auth(self, request: Request) -> Response | None:
        mgmt = self._engine.config.management
        if not mgmt.enabled:
            return json_response(503, {"error": "management_disabled"})
        res = authenticate_bearer(
            request,
            lambda key: (
                True
                if key
                and key.isascii()
                and hmac.compare_digest(key.encode("ascii"), mgmt.key.encode("ascii"))
                else None
            ),
            _LOG,
            "cliproxyclid-mgmt",
        )
        return res if isinstance(res, Response) else None

    def wrap(self, fn: Callable[[Request], Response]) -> Callable[[Request], Response]:
        def _ep(request: Request) -> Response:
            if (denied := self._check_auth(request)) is not None:
                return denied
            return fn(request)

        return _ep

    def wrap_async(
        self, fn: Callable[[Request], Coroutine[Any, Any, Response]]
    ) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        async def _ep(request: Request) -> Response:
            if (denied := self._check_auth(request)) is not None:
                return denied
            return await fn(request)

        return _ep

    def status(self, _request: Request) -> Response:
        now, cfg = self._engine.now(), self._engine.config
        return json_response(
            200,
            {
                "status": "ok",
                "now": now,
                "uptime_s": max(0.0, now - self._engine.started_at),
                "accounts": len(cfg.accounts),
                "clients": len(cfg.clients),
                "active_leases": len(self._engine.active_leases()),
                **self._status_provider(),
            },
        )

    def usage(self, _request: Request) -> Response:
        meta = UsageResponseMeta(self._engine.pool_id, "full")
        return json_response(
            200,
            format_usage_statuses(
                self._engine.account_statuses(), self._engine.now(), meta=meta
            ),
        )

    def usage_history(self, request: Request) -> Response:
        return history_response(self._engine, request)

    async def consume_reset_credit(self, request: Request) -> Response:
        return await consume_response(self._engine, request, self._limits)

    def leases(self, _request: Request) -> Response:
        return json_response(
            200,
            {
                "now": self._engine.now(),
                "leases": [format_lease(ls) for ls in self._engine.active_leases()],
            },
        )

    def clients(self, _request: Request) -> Response:
        now = self._engine.now()
        by_cli = lease_usage(self._engine.active_leases(), now).by_client
        conns = self._connection_counts()[0]
        items = [
            format_client_status(
                c.spec,
                active_leases=by_cli.get(c.name, 0),
                active_connections=conns.get(c.name, 0),
            )
            for c in self._engine.config.clients
        ]
        return json_response(200, {"now": now, "clients": items})

    def reload_cfg(self, _request: Request) -> Response:
        try:
            res = self._engine.reload()
        except ValueError as exc:
            return json_response(400, {"error": str(exc)})
        except (OSError, RuntimeError) as exc:
            _LOG.warning("reload failed: %s", exc)
            return json_response(500, {"error": str(exc)})
        return json_response(
            200,
            {
                "status": "ok",
                "added": list(res.added),
                "removed": list(res.removed),
                "updated": list(res.updated),
                "forced_switches": [format_switch(s) for s in res.forced_switches],
            },
        )

    def refresh_account(self, request: Request) -> Response:
        aid = request.path_params["account_id"]
        try:
            snap = self._engine.refresh_account(aid)
        except KeyError:
            return json_response(404, {"error": "unknown_account"})
        except (OSError, ValueError, RuntimeError) as exc:
            _LOG.warning("refresh failed for account %s: %s", aid, format_os_error(exc))
            return json_response(502, {"error": "refresh_failed"})
        return json_response(
            200,
            {
                "status": "ok",
                "account_id": snap.account_id,
                "provider": snap.provider,
                "health": snap.health,
                "read_at": snap.read_at,
            },
        )

    def revoke(self, request: Request, target: str) -> Response:
        if target == "client":
            cname = request.path_params["client_name"]
            leases, conns = self._engine.revoke_client(cname)
            extra = {"client_name": cname}
        elif target == "account":
            aid = request.path_params["account_id"]
            leases, conns = self._engine.revoke_account(aid)
            extra = {"account_id": aid}
        else:
            cname = request.path_params["client_name"]
            lid = request.path_params["lease_id"]
            if valid_lease_id(lid) is None:
                return json_response(400, {"error": "invalid lease_id"})
            leases, conns = self._engine.revoke_lease(cname, lid)
            extra = {"client_name": cname, "lease_id": lid}
        return json_response(
            200,
            {
                "status": "ok",
                **extra,
                "revoked_leases": leases,
                "closed_connections": conns,
            },
        )


def build_management_app(
    engine: PoolEngine,
    *,
    limits: HttpServerLimits,
    status_provider: StatusProvider,
    connection_counts: ConnectionCountsProvider,
) -> Starlette:
    """Build the isolated localhost-only management Starlette ASGI application."""
    ep = _Management(engine, status_provider, connection_counts, limits)
    routes = [
        Route("/v1/management/status", ep.wrap(ep.status), methods=["GET"]),
        Route("/v1/management/usage", ep.wrap(ep.usage), methods=["GET"]),
        Route(
            "/v1/management/usage/history",
            ep.wrap(ep.usage_history),
            methods=["GET"],
        ),
        Route("/v1/management/leases", ep.wrap(ep.leases), methods=["GET"]),
        Route("/v1/management/clients", ep.wrap(ep.clients), methods=["GET"]),
        Route("/v1/management/reload", ep.wrap(ep.reload_cfg), methods=["POST"]),
        Route(
            "/v1/management/accounts/{account_id}/refresh",
            ep.wrap(ep.refresh_account),
            methods=["POST"],
        ),
        Route(
            "/v1/management/accounts/{account_id}/reset-credits/consume",
            ep.wrap_async(ep.consume_reset_credit),
            methods=["POST"],
        ),
        Route(
            "/v1/management/revoke/client/{client_name}",
            ep.wrap(lambda req: ep.revoke(req, "client")),
            methods=["POST"],
        ),
        Route(
            "/v1/management/revoke/account/{account_id}",
            ep.wrap(lambda req: ep.revoke(req, "account")),
            methods=["POST"],
        ),
        Route(
            "/v1/management/revoke/lease/{client_name}/{lease_id}",
            ep.wrap(lambda req: ep.revoke(req, "lease")),
            methods=["POST"],
        ),
    ]
    return Starlette(routes=routes, exception_handlers=EXCEPTION_HANDLERS)
