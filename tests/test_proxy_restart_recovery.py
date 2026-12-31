"""End-to-end proxy recovery tests across daemon restarts."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import threading
import time
from collections.abc import Generator
from contextlib import AsyncExitStack, ExitStack, contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
from _proxy_helpers import dialer_to
from test_daemon_server import (
    PROXY_KEY,
    RUNNER_KEY,
    SIGN_KEY,
    _FakeClock,
    _http_json,
    _install_fake_adapters,
    _proxy_https_request,
    _start_fake_upstream,
)
from test_hook_forwarder import _LOCAL, start_forwarder

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.hook import forwarder as forwarder_mod
from cliproxycli.proxy import server as proxy_server
from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.dialer import UpstreamDialer
from cliproxycli.proxy.server import ProxyServerOptions
from cliproxycli.tokens import sign_proxy_credential


def _cfg(
    state_dir: Path,
    *,
    max_concurrent_connections: int | None = None,
    allowed_providers: list[str] | None = None,
    extra_accounts: list[dict[str, Any]] | None = None,
) -> Config:
    box: dict[str, Any] = {
        "name": "box-1",
        "key": PROXY_KEY,
        "role": "runner",
    }
    if max_concurrent_connections is not None:
        box["max_concurrent_connections"] = max_concurrent_connections
    if allowed_providers is not None:
        box["allowed_providers"] = allowed_providers
    accounts: list[dict[str, Any]] = [{"id": "cl-1", "provider": "claude"}]
    if extra_accounts:
        accounts.extend(extra_accounts)
    return parse_config(
        {
            "state_dir": str(state_dir),
            "clients": [
                box,
                {"name": "direct-1", "key": RUNNER_KEY, "role": "runner"},
            ],
            "accounts": accounts,
        }
    )


@contextmanager
def _upstream(
    tmp_path: Path,
) -> Generator[tuple[UpstreamDialer, list[dict[str, str]]]]:
    up_ca = CertificateAuthority.ensure(tmp_path / "upstream-ca")
    seen: list[dict[str, str]] = []
    loop, thread, port = _start_fake_upstream(up_ca, seen, [200])
    try:
        yield dialer_to(up_ca, {"api.anthropic.com": port}), seen
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5.0)


@contextmanager
def _daemon(
    cfg: Config,
    clock: _FakeClock,
    dial: UpstreamDialer,
    *,
    proxy_port: int = 0,
    polled: bool = True,
) -> Generator[CLIProxyDaemon]:
    engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    _install_fake_adapters(engine, clock)
    if polled:
        engine.tick()
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            listen=_LOCAL,
            port=0,
            proxy_listen=_LOCAL,
            proxy_port=proxy_port,
            start_pool=False,
            proxy_options=ProxyServerOptions(upstream_dialer=dial, clock=clock),
        ),
    )
    daemon.start()
    try:
        yield daemon
    finally:
        daemon.stop()


@contextmanager
def _forwarder_for(upstream_port: int) -> Generator[int]:
    with asyncio.Runner() as runner:
        stack = AsyncExitStack()
        loop = runner.get_loop()

        base = runner.run(start_forwarder(stack, (_LOCAL, upstream_port)))
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        try:
            yield base
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=5.0)
            runner.run(stack.aclose())


def _replace_port(proxy_url: str, port: int) -> str:
    parsed = urlsplit(proxy_url)
    return f"http://{parsed.username}:{parsed.password}@{parsed.hostname}:{port}"


def _acquire_claude(daemon: CLIProxyDaemon, lease_id: str) -> dict[str, Any]:
    code, body = _http_json(
        daemon.base_url,
        "POST",
        "/v1/leases/acquire",
        key=PROXY_KEY,
        body={"lease_id": lease_id, "provider": "claude", "lane": "long"},
    )
    assert code == 200 and "proxy" in body
    return body


def _sync_lease(daemon: CLIProxyDaemon, lease_token: str) -> None:
    sc, sb = _http_json(
        daemon.base_url,
        "POST",
        "/v1/leases/sync",
        key=PROXY_KEY,
        body={"leases": [{"lease_token": lease_token}]},
    )
    assert sc == 200 and sb["results"][0]["status"] == "ok"


def _write_ca(tmp_path: Path, acq: dict[str, Any]) -> str:
    ca_file = tmp_path / "remote-ca.pem"
    ca_file.write_text(acq["proxy"]["ca_pem"], encoding="utf-8")
    return str(ca_file)


def test_proxy_serves_a_live_lease_after_restart_without_a_sync(tmp_path: Path) -> None:
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state")
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg, clock, dial) as d1:
            acq = _acquire_claude(d1, "l-restart")
            ca_path = _write_ca(tmp_path, acq)

        clock.t += 2.0
        with _daemon(cfg, clock, dial) as d2:
            assert d2.proxy_address is not None
            code, body = _proxy_https_request(
                _replace_port(acq["proxy"]["url"], d2.proxy_address[1]),
                ca_path,
                "api.anthropic.com",
                "/v1/messages",
            )
            assert code == 200 and json.loads(body)["auth"] == "Bearer real-cl-1-v1"


def test_proxy_connect_waits_for_sync_after_restart(tmp_path: Path) -> None:
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state")
    with _upstream(tmp_path) as (dial, seen):
        with _daemon(cfg, clock, dial) as d1:
            acq = _acquire_claude(d1, "l-restart")
            ca_path = _write_ca(tmp_path, acq)
            code, body = _proxy_https_request(
                acq["proxy"]["url"], ca_path, "api.anthropic.com", "/v1/messages"
            )
            assert code == 200 and json.loads(body)["auth"] == "Bearer real-cl-1-v1"

        clock.t += 2.0
        with _daemon(cfg, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None
            restarted_url = _replace_port(acq["proxy"]["url"], d2.proxy_address[1])

            def _delayed_sync() -> None:
                time.sleep(0.15)
                _sync_lease(d2, acq["lease_token"])

            syncer = threading.Thread(target=_delayed_sync)
            syncer.start()
            try:
                code, body = _proxy_https_request(
                    restarted_url, ca_path, "api.anthropic.com", "/v1/messages"
                )
            finally:
                syncer.join(timeout=5.0)
            assert code == 200 and json.loads(body)["auth"] == "Bearer real-cl-1-v1"
            assert seen[-1]["authorization"] == "Bearer real-cl-1-v1"


def test_proxy_returns_503_during_recovery_window_then_407_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 0.12)
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state")
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg, clock, dial) as d1:
            acq = _acquire_claude(d1, "l-timeout")
            ca_path = _write_ca(tmp_path, acq)

        clock.t += 1.0
        with _daemon(cfg, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None
            restarted_url = _replace_port(acq["proxy"]["url"], d2.proxy_address[1])
            code, body = _proxy_https_request(
                restarted_url, ca_path, "api.anthropic.com", "/v1/messages"
            )
            assert code == 503 and json.loads(body)["error"] == "lease_recovering"

            clock.t += 31.0
            code, body = _proxy_https_request(
                restarted_url, ca_path, "api.anthropic.com", "/v1/messages"
            )
            assert code == 407 and json.loads(body)["error"] == "lease_invalid"


def test_revoked_and_forbidden_requests_fail_immediately_during_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 2.0)
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state")
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg, clock, dial) as d1:
            acq_revoked = _acquire_claude(d1, "l-revoked")
            acq_live = _acquire_claude(d1, "l-live")
            ca_path = _write_ca(tmp_path, acq_revoked)
            d1.engine.revoke_lease("box-1", "l-revoked")

        clock.t += 1.0
        with _daemon(cfg, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None
            port = d2.proxy_address[1]
            direct_cred = sign_proxy_credential(
                SIGN_KEY, "direct-1", "l-direct", 1, client_key=RUNNER_KEY
            )
            cases = [
                (
                    _replace_port(acq_revoked["proxy"]["url"], port),
                    "api.anthropic.com",
                    407,
                ),
                (_replace_port(acq_live["proxy"]["url"], port), "ab.chatgpt.com", 403),
                (
                    f"http://{direct_cred.username}:{direct_cred.password}"
                    f"@{_LOCAL}:{port}",
                    "api.anthropic.com",
                    407,
                ),
            ]
            for url, host, want in cases:
                t0 = time.monotonic()
                code, _ = _proxy_https_request(url, ca_path, host, "/v1/messages")
                assert code == want and time.monotonic() - t0 < 1.0

            live_url = _replace_port(acq_live["proxy"]["url"], port)
            revoker = threading.Thread(
                target=lambda: (time.sleep(0.1), _acquire_claude(d2, "l-live"))
            )
            revoker.start()
            t0 = time.monotonic()
            try:
                code, _ = _proxy_https_request(
                    live_url, ca_path, "api.anthropic.com", "/v1/messages"
                )
            finally:
                revoker.join(timeout=5.0)
            assert code == 407 and time.monotonic() - t0 < 1.0


def test_proxy_connect_waits_while_sync_warms_token_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state")
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg, clock, dial) as d1:
            acq = _acquire_claude(d1, "l-warm")
            ca_path = _write_ca(tmp_path, acq)

        clock.t += 1.0
        with _daemon(cfg, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None
            restarted_url = _replace_port(acq["proxy"]["url"], d2.proxy_address[1])
            adapter = d2.engine.adapters["cl-1"]
            real_issue = adapter.issue_credential
            warming, release = threading.Event(), threading.Event()

            def _slow_issue(ctx: Any = None) -> Any:
                warming.set()
                release.wait(timeout=5.0)
                return real_issue(ctx)

            monkeypatch.setattr(adapter, "issue_credential", _slow_issue)
            syncer = threading.Thread(target=_sync_lease, args=(d2, acq["lease_token"]))
            syncer.start()
            assert warming.wait(timeout=5.0)
            releaser = threading.Thread(
                target=lambda: (time.sleep(0.15), release.set())
            )
            releaser.start()
            try:
                code, body = _proxy_https_request(
                    restarted_url, ca_path, "api.anthropic.com", "/v1/messages"
                )
            finally:
                releaser.join(timeout=5.0)
                syncer.join(timeout=5.0)
            assert code == 200 and json.loads(body)["auth"] == "Bearer real-cl-1-v1"


def test_e2e_forwarder_survives_full_daemon_restart_and_delayed_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_WINDOW", 3.0)
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_DELAY", 0.05)
    monkeypatch.setattr(forwarder_mod, "_UPSTREAM_RETRY_MAX_DELAY", 0.1)
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state")
    with _upstream(tmp_path) as (dial, seen), ExitStack() as stack:
        with _daemon(cfg, clock, dial) as d1:
            assert d1.proxy_address is not None
            proxy_port = d1.proxy_address[1]
            acq = _acquire_claude(d1, "l-e2e")
            ca_path = _write_ca(tmp_path, acq)
            fwd_base = stack.enter_context(_forwarder_for(proxy_port))
            fwd_url = _replace_port(acq["proxy"]["url"], fwd_base)
            code, body = _proxy_https_request(
                fwd_url, ca_path, "api.anthropic.com", "/v1/messages"
            )
            assert code == 200 and json.loads(body)["auth"] == "Bearer real-cl-1-v1"

        clock.t += 1.0

        def _restart_and_sync() -> None:
            time.sleep(0.15)
            d2 = stack.enter_context(_daemon(cfg, clock, dial, proxy_port=proxy_port))
            time.sleep(0.15)
            _sync_lease(d2, acq["lease_token"])

        restarter = threading.Thread(target=_restart_and_sync)
        restarter.start()
        try:
            code, body = _proxy_https_request(
                fwd_url, ca_path, "api.anthropic.com", "/v1/messages"
            )
        finally:
            restarter.join(timeout=5.0)
        assert code == 200 and json.loads(body)["auth"] == "Bearer real-cl-1-v1"
        assert seen[-1]["authorization"] == "Bearer real-cl-1-v1"


@contextmanager
def _occupy_recovery_slot(daemon: CLIProxyDaemon, proxy_url: str) -> Generator[str]:
    assert daemon.proxy_address is not None and daemon._proxy is not None
    registry = daemon._proxy.registry
    port = daemon.proxy_address[1]
    restarted_url = _replace_port(proxy_url, port)
    parsed = urlsplit(proxy_url)
    cred = base64.b64encode(f"{parsed.username}:{parsed.password}".encode()).decode()
    sock = socket.create_connection((_LOCAL, port), timeout=5.0)
    try:
        sock.sendall(
            f"CONNECT api.anthropic.com:443 HTTP/1.1\r\n"
            f"Host: api.anthropic.com:443\r\n"
            f"Proxy-Authorization: Basic {cred}\r\n\r\n".encode()
        )
        deadline = time.monotonic() + 2.0
        while (
            registry.active_counts()[0].get("box-1", 0) < 1
            and time.monotonic() < deadline
        ):
            time.sleep(0.02)
        assert registry.active_counts()[0].get("box-1") == 1
        yield restarted_url
    finally:
        sock.close()


def test_recovery_wait_enforces_client_limit_and_stops_on_disconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 5.0)
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state", max_concurrent_connections=1)
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg, clock, dial) as d1:
            acq = _acquire_claude(d1, "l-limit")
            ca_path = _write_ca(tmp_path, acq)

        clock.t += 1.0
        with _daemon(cfg, clock, dial, polled=False) as d2:
            assert d2._proxy is not None
            registry = d2._proxy.registry
            with _occupy_recovery_slot(d2, acq["proxy"]["url"]) as restarted_url:
                t0 = time.monotonic()
                code, body = _proxy_https_request(
                    restarted_url, ca_path, "api.anthropic.com", "/v1/messages"
                )
                assert code == 429 and time.monotonic() - t0 < 1.0
                assert json.loads(body)["error"] == "client_concurrency_limited"

            deadline = time.monotonic() + 2.0
            while (
                registry.active_counts()[0].get("box-1", 0) > 0
                and time.monotonic() < deadline
            ):
                time.sleep(0.02)
            assert registry.active_counts()[0].get("box-1", 0) == 0

            _sync_lease(d2, acq["lease_token"])
            code, body = _proxy_https_request(
                restarted_url, ca_path, "api.anthropic.com", "/v1/messages"
            )
            assert code == 200 and json.loads(body)["auth"] == "Bearer real-cl-1-v1"


def test_disallowed_hosts_fast_fail_during_recovery_without_holding_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 5.0)
    clock = _FakeClock()
    cfg = _cfg(tmp_path / "state", max_concurrent_connections=1)
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg, clock, dial) as d1:
            acq = _acquire_claude(d1, "l-host-check")
            ca_path = _write_ca(tmp_path, acq)

        clock.t += 1.0
        with (
            _daemon(cfg, clock, dial, polled=False) as d2,
            _occupy_recovery_slot(d2, acq["proxy"]["url"]) as restarted_url,
        ):
            for host in ("evil.example", "api.openai.com", "ab.chatgpt.com"):
                t0 = time.monotonic()
                code, body = _proxy_https_request(
                    restarted_url, ca_path, host, "/v1/messages"
                )
                assert code == 403 and time.monotonic() - t0 < 1.0
                assert json.loads(body)["error"] == "domain_not_allowed"


def test_grace_period_lease_recovers_after_client_provider_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(proxy_server, "_RECOVERY_WAIT_S", 5.0)
    clock = _FakeClock()
    state_dir = tmp_path / "state"
    extra = [{"id": "cx-1", "provider": "codex"}]
    cfg_before = _cfg(state_dir, extra_accounts=extra)
    cfg_after = _cfg(state_dir, allowed_providers=["codex"], extra_accounts=extra)
    with _upstream(tmp_path) as (dial, _):
        with _daemon(cfg_before, clock, dial) as d1:
            acq = _acquire_claude(d1, "l-grace")
            ca_path = _write_ca(tmp_path, acq)

        clock.t += 1.0
        with _daemon(cfg_after, clock, dial, polled=False) as d2:
            assert d2.proxy_address is not None
            restarted_url = _replace_port(acq["proxy"]["url"], d2.proxy_address[1])
            warmer = threading.Thread(
                target=lambda: (time.sleep(0.15), d2.engine.tick())
            )
            warmer.start()
            try:
                code, body = _proxy_https_request(
                    restarted_url, ca_path, "api.anthropic.com", "/v1/messages"
                )
            finally:
                warmer.join(timeout=5.0)
            assert code == 200 and json.loads(body)["auth"] == "Bearer real-cl-1-v1"
