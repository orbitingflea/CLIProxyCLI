"""Multi-listener `cliproxyclid` daemon powered by Starlette, Uvicorn, and asyncio."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import logging
import socket
import threading
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, replace
from ipaddress import ip_address
from pathlib import Path
from typing import Any

import uvicorn
from starlette.applications import Starlette

from cliproxycli.config import Config, format_base_url
from cliproxycli.daemon.apps import (
    HttpServerLimits,
    build_control_app,
)
from cliproxycli.daemon.management import build_management_app
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.sse import EventHub
from cliproxycli.programs import ProgramError
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.server import CredentialProxyServer, ProxyServerOptions

_LOG = logging.getLogger("cliproxycli.daemon")


@dataclass(frozen=True, slots=True)
class DaemonOptions:
    """Runtime overrides and test hooks for `CLIProxyDaemon`."""

    listen: str | None = None
    port: int | None = None
    proxy_listen: str | None = None
    proxy_port: int | None = None
    management_port: int | None = None
    http_limits: HttpServerLimits | None = None
    proxy_options: ProxyServerOptions | None = None
    proxy_ca: CertificateAuthority | None = None
    start_pool: bool = True


def _bind_uvicorn(
    app: Starlette, host: str, port: int, limits: HttpServerLimits
) -> tuple[uvicorn.Server, socket.socket, tuple[str, int]]:
    family = socket.AF_INET6 if ip_address(host).version == 6 else socket.AF_INET
    sock = socket.socket(family=family, type=socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.bind((host, port))
        sock.setblocking(False)
    except BaseException:
        sock.close()
        raise
    sn = sock.getsockname()
    addr = (str(sn[0]), int(sn[1]))
    srv = uvicorn.Server(
        uvicorn.Config(
            app,
            host=addr[0],
            port=addr[1],
            http="h11",
            loop="asyncio",
            lifespan="off",
            access_log=False,
            log_config=None,
            server_header=False,
            proxy_headers=False,
            limit_concurrency=max(1, limits.max_connections),
            timeout_keep_alive=max(1, int(limits.request_timeout_s)),
            timeout_graceful_shutdown=3,
        )
    )
    return srv, sock, addr


def _read_public_ca_pem(cert_path: str) -> str:
    pem = Path(cert_path).read_text(encoding="utf-8")
    if "-----BEGIN CERTIFICATE-----" not in pem or "PRIVATE KEY" in pem:
        raise ValueError(f"invalid public CA certificate PEM at {cert_path!r}")
    return pem


async def _start_uvicorn(
    server: uvicorn.Server, sock: socket.socket
) -> asyncio.Task[None]:
    task = asyncio.create_task(server.serve(sockets=[sock]))
    while not server.started:
        if task.done():
            task.result()
            raise RuntimeError("uvicorn server exited before starting")
        await asyncio.sleep(0.005)
    return task


async def _shutdown_all(
    servers: list[tuple[uvicorn.Server, asyncio.Task[None]]],
    proxy: CredentialProxyServer | None,
    timeout: float,
) -> None:
    for srv, _ in servers:
        srv.should_exit = True
    tasks: set[asyncio.Task[Any]] = {task for _, task in servers}
    if proxy is not None:
        tasks.add(asyncio.create_task(proxy.stop()))
    if not tasks:
        return
    _, still = await asyncio.wait(tasks, timeout=max(0.2, timeout))
    if still:
        for srv, _ in servers:
            srv.force_exit = True
        for task in still:
            task.cancel()
        await asyncio.wait(still, timeout=0.5)


def _start_loop_thread() -> tuple[asyncio.AbstractEventLoop, threading.Thread]:
    loop = asyncio.new_event_loop()
    ready = threading.Event()
    ok = False

    def _run() -> None:
        nonlocal ok
        try:
            try:
                asyncio.set_event_loop(loop)
                ok = True
            finally:
                ready.set()
            loop.run_forever()
        finally:
            loop.close()

    thread = threading.Thread(target=_run, name="cliproxycli-daemon", daemon=True)
    try:
        thread.start()
        ready.wait()
        if not ok:
            thread.join(timeout=2.0)
            raise RuntimeError("daemon event loop thread failed to start")
    except BaseException:
        if thread.is_alive():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2.0)
        if not loop.is_closed():
            loop.close()
        raise
    return loop, thread


class CLIProxyDaemon:
    """Runs control-plane HTTP/SSE, transparent proxy, and localhost management API."""

    def __init__(
        self, engine: PoolEngine, *, options: DaemonOptions | None = None
    ) -> None:
        opts = options or DaemonOptions()
        self.engine = engine
        self.options = opts
        self._http_limits = opts.http_limits or HttpServerLimits()
        self.hub = EventHub(engine)
        self.control_app = build_control_app(
            engine,
            self.hub,
            limits=self._http_limits,
            proxy_info=self._proxy_info,
        )
        self.management_app = build_management_app(
            engine,
            limits=self._http_limits,
            status_provider=self._status_summary,
            connection_counts=self._proxy_counts,
        )
        self._lifecycle = threading.Lock()
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._servers: list[tuple[uvicorn.Server, asyncio.Task[None]]] = []
        self._proxy: CredentialProxyServer | None = None
        self._ca_cert_path: str | None = None
        self._ca_cert_pem: str | None = None
        self._leave_store: Callable[[], None] | None = None
        self.control_address: tuple[str, int] | None = None
        self.management_address: tuple[str, int] | None = None

    def _proxy_snapshot(self) -> CredentialProxyServer | None:
        with self._lock:
            return self._proxy

    @property
    def proxy_address(self) -> tuple[str, int] | None:
        """Bound `(host, port)` of the transparent proxy, or `None` if disabled."""
        proxy = self._proxy_snapshot()
        return proxy.bound_address if proxy is not None else None

    @property
    def ca_cert_pem(self) -> str | None:
        """Public PEM text of the proxy CA certificate while running, else `None`."""
        with self._lock:
            return self._ca_cert_pem

    @property
    def base_url(self) -> str:
        """Bound `http://<host>:<port>` URL of the control-plane server."""
        if self.control_address is None:
            raise RuntimeError("CLIProxyDaemon is not running")
        return format_base_url(*self.control_address)

    @property
    def management_url(self) -> str | None:
        """Bound `http://<host>:<port>` URL of the localhost management API."""
        return (
            format_base_url(*self.management_address)
            if self.management_address
            else None
        )

    def start(self) -> CLIProxyDaemon:
        """Bind control, optional proxy, and optional management listeners."""
        with self._lifecycle, self.engine.reload_lock:
            if self._loop is not None:
                return self
            self.hub.open()
            pending: list[tuple[uvicorn.Server, socket.socket]] = []
            mgmt_addr: tuple[str, int] | None = None
            try:
                cfg, opts = self.engine.config, self.options
                ctrl_srv, ctrl_sock, ctrl_addr = _bind_uvicorn(
                    self.control_app,
                    cfg.listen if opts.listen is None else opts.listen,
                    cfg.port if opts.port is None else opts.port,
                    self._http_limits,
                )
                pending.append((ctrl_srv, ctrl_sock))
                if cfg.management.enabled:
                    m_srv, m_sock, mgmt_addr = _bind_uvicorn(
                        self.management_app,
                        cfg.management.listen,
                        (
                            cfg.management.port
                            if opts.management_port is None
                            else opts.management_port
                        ),
                        self._http_limits,
                    )
                    pending.append((m_srv, m_sock))
            except BaseException:
                for _, sock in pending:
                    sock.close()
                self.hub.close()
                raise
            self._boot_loop(pending, ctrl_addr, mgmt_addr)
        _LOG.info(
            "cliproxyclid control=%s:%d proxy=%s management=%s",
            ctrl_addr[0],
            ctrl_addr[1],
            self.proxy_address,
            self.management_address,
        )
        return self

    def stop(self, timeout: float = 5.0) -> None:
        """Gracefully stop SSE streams, HTTP servers, proxy tunnels, and pool loop."""
        with self._lifecycle:
            with self.engine.reload_lock:
                self.hub.close()
                state = (self._loop, self._thread, self._servers, self._proxy)
                self._clear_state_locked()
            self._teardown(state, timeout)

    def _clear_state_locked(self) -> None:
        if self._leave_store is not None:
            leave, self._leave_store = self._leave_store, None
            try:
                leave()
            except ProgramError as err:
                _LOG.warning("failed to unregister proxy on shutdown: %s", err)
        with self._lock:
            self._proxy = None
            self._ca_cert_path = self._ca_cert_pem = None
        self._loop = self._thread = None
        self._servers = []
        self.control_address = self.management_address = None

    def _teardown(
        self,
        state: tuple[
            asyncio.AbstractEventLoop | None,
            threading.Thread | None,
            list[tuple[uvicorn.Server, asyncio.Task[None]]],
            CredentialProxyServer | None,
        ],
        timeout: float,
    ) -> None:
        loop, thread, servers, proxy = state
        deadline = time.monotonic() + max(0.5, timeout)

        def _left() -> float:
            return max(0.05, deadline - time.monotonic())

        self.engine.set_tunnel_waker(None)
        if loop is not None and not loop.is_closed():
            fut = asyncio.run_coroutine_threadsafe(
                _shutdown_all(servers, proxy, max(0.2, _left() - 0.5)), loop
            )
            try:
                fut.result(timeout=_left())
            except (
                TimeoutError,
                concurrent.futures.CancelledError,
                RuntimeError,
            ) as err:
                _LOG.warning("daemon shutdown wait did not finish cleanly: %r", err)
            finally:
                fut.cancel()
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join(timeout=_left())
        if self.options.start_pool:
            self.engine.stop(timeout=_left())

    def _build_proxy(self, cfg: Config) -> tuple[CredentialProxyServer, str, str]:
        ca = self.options.proxy_ca or CertificateAuthority.ensure(
            cfg.state_dir,
            cert_path=cfg.proxy.ca_cert_path,
            key_path=cfg.proxy.ca_key_path,
            clock=self.engine.clock,
        )
        ca_pem = _read_public_ca_pem(ca.cert_path)
        base = self.options.proxy_options or ProxyServerOptions()
        hook, engine = base.on_upstream_status, self.engine

        def _observe(obs: Any) -> None:
            engine.observe_upstream_status(obs)
            if hook is not None:
                hook(obs)

        px_opts = replace(
            base,
            clock=engine.clock,
            on_upstream_status=_observe,
            take_ticket=engine.snapshots.ticket,
            bind_host=(
                base.bind_host
                if self.options.proxy_listen is None
                else self.options.proxy_listen
            ),
            bind_port=(
                base.bind_port
                if self.options.proxy_port is None
                else self.options.proxy_port
            ),
        )
        return (
            CredentialProxyServer(cfg, engine.signing_key, engine, ca, options=px_opts),
            ca.cert_path,
            ca_pem,
        )

    def _boot_loop(
        self,
        pending: list[tuple[uvicorn.Server, socket.socket]],
        ctrl_addr: tuple[str, int],
        mgmt_addr: tuple[str, int] | None,
    ) -> None:
        loop: asyncio.AbstractEventLoop | None = None
        thread: threading.Thread | None = None
        started: list[tuple[uvicorn.Server, asyncio.Task[None]]] = []
        unowned = [sock for _, sock in pending]
        try:
            loop, thread = _start_loop_thread()
            self._loop, self._thread, self._servers = loop, thread, started
            self.control_address, self.management_address = ctrl_addr, mgmt_addr

            async def _boot() -> None:
                for srv, sock in pending:
                    task = await _start_uvicorn(srv, sock)
                    started.append((srv, task))
                    unowned.remove(sock)

            cfg = self.engine.config
            self.bind_proxy(cfg)
            self._leave_store = self.engine.config_store.add_proxy(self)
            self.activate_proxy()
            self._run(_boot())
            if self.options.start_pool:
                self.engine.start()
        except BaseException:
            self.hub.close()
            proxy = self._proxy_snapshot()
            self._clear_state_locked()
            try:
                active_loop = loop if thread is not None and thread.is_alive() else None
                self._teardown((active_loop, thread, started, proxy), timeout=2.0)
                if active_loop is None and loop is not None and not loop.is_closed():
                    loop.close()
            finally:
                for sock in unowned:
                    with contextlib.suppress(OSError):
                        sock.close()
            raise

    def _run(self, action: Coroutine[Any, Any, object]) -> None:
        try:
            assert self._loop is not None
            task = asyncio.run_coroutine_threadsafe(action, self._loop)
        except BaseException:
            action.close()
            raise
        try:
            task.result(timeout=15.0)
        except TimeoutError:
            task.cancel()
            raise

    def bind_proxy(self, cfg: Config) -> None:
        """Take the proxy address of `cfg` without accepting connections."""
        proxy, path, pem = self._build_proxy(cfg)
        self._run(proxy.bind())
        with self._lock:
            self._proxy, self._ca_cert_path, self._ca_cert_pem = proxy, path, pem

    def activate_proxy(self) -> None:
        """Accept proxy connections under the config that was bound."""
        assert self._proxy is not None
        self.engine.set_tunnel_waker(self._proxy.registry)
        self._run(self._proxy.start())

    def apply_proxy(self, cfg: Config) -> None:
        """Keep the proxy listener and enforce `cfg` from now on."""
        assert self._proxy is not None
        self._proxy.apply_config(cfg)

    def close_proxy(self) -> None:
        """Give up the proxy address and end every tunnel."""
        with self._lock:
            proxy, self._proxy = self._proxy, None
            self._ca_cert_path = self._ca_cert_pem = None
        try:
            if proxy is not None:
                self._run(proxy.stop())
        finally:
            self.engine.set_tunnel_waker(None)

    def _proxy_info(self) -> tuple[tuple[str, int] | None, str | None, str | None]:
        with self._lock:
            proxy, ca_path, ca_pem = self._proxy, self._ca_cert_path, self._ca_cert_pem
        if proxy is None:
            return None, None, None
        return proxy.bound_address, ca_path, ca_pem

    def _proxy_counts(self) -> tuple[dict[str, int], dict[str, int]]:
        proxy = self._proxy_snapshot()
        return ({}, {}) if proxy is None else proxy.registry.active_counts()

    def _status_summary(self) -> dict[str, Any]:
        proxy = self._proxy_snapshot()
        proxy_addr = proxy.bound_address if proxy is not None else None
        return {
            "config_version": self.engine.config_store.version,
            "control_address": (
                list(self.control_address) if self.control_address else None
            ),
            "proxy_address": list(proxy_addr) if proxy_addr else None,
            "management_address": (
                list(self.management_address) if self.management_address else None
            ),
            "active_proxy_connections": (
                proxy.registry.total_active() if proxy is not None else 0
            ),
            "active_sse_streams": self.hub.stream_count(),
        }
