"""Tests for configurable client-to-dispatcher timeouts across CLIProxyCLI."""

from __future__ import annotations

import asyncio
import io
import json
import socket
import threading
import time
from contextlib import AsyncExitStack
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from _proxy_helpers import (
    CLIENT_KEY,
    HOST,
    connect_request,
    credential,
    new_lease,
    proxy_config,
    running_proxy,
    send,
    serve_leases,
)
from test_hook_forwarder import start_forwarder

from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon.apps import HttpServerLimits
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
from cliproxycli.hook.cli import main as hook_main
from cliproxycli.hook.http_client import HttpClient, HttpError
from cliproxycli.hook.state import (
    EXIT_USAGE,
    HookError,
    resolve_hook_config,
)
from cliproxycli.proxy.ca import CertificateAuthority


def test_proxy_client_handshake_timeout_follows_config_and_hot_reloads(
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-ca")
        cfg = proxy_config()
        async with running_proxy(
            replace(cfg, client_timeout_s=0.08), serve_leases(new_lease("l-1")), ca
        ) as (proxy, addr):
            reader, writer = await asyncio.open_connection(*addr)
            assert await asyncio.wait_for(reader.read(16), timeout=1.0) == b""
            writer.close()

            proxy.apply_config(replace(cfg, client_timeout_s=1.0))
            reader, writer = await asyncio.open_connection(*addr)
            await asyncio.sleep(0.15)
            request = connect_request(f"{HOST}:443", credential("l-1"))
            assert (await send(reader, writer, request)).status_code == 200
            writer.close()

    asyncio.run(_run())


def test_daemon_unrelated_http_limit_keeps_client_timeout_s_and_hot_reload(
    tmp_path: Path,
) -> None:
    mgmt_key = "management-secret-0123456789"
    toml_path = tmp_path / "config.toml"

    def _write(timeout_s: float) -> None:
        toml_path.write_text(
            f"""
state_dir = "{tmp_path / 'state'}"
client_timeout_s = {timeout_s}

[management]
listen = "127.0.0.1"
key = "{mgmt_key}"

[[clients]]
name = "c1"
key = "{CLIENT_KEY}"
role = "runner"
""",
            encoding="utf-8",
        )

    _write(0.1)
    toml_path.chmod(0o600)
    store = ConfigStore.load(toml_path)
    engine = PoolEngine(store)
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            listen="127.0.0.1",
            port=0,
            proxy_port=0,
            management_port=0,
            http_limits=HttpServerLimits(max_body=1024),
            start_pool=False,
        ),
    )
    daemon.start()
    try:
        assert daemon.control_address is not None
        assert daemon.management_address is not None

        def _send_partial(
            addr: tuple[str, int], path: str, key: str, delay_s: float
        ) -> bytes:
            host, port = addr
            with socket.create_connection((host, port), timeout=2.0) as sock:
                sock.settimeout(2.0)
                body = b'{"leases":[]}'
                sock.sendall(
                    (
                        f"POST {path} HTTP/1.1\r\n"
                        f"Host: {host}:{port}\r\n"
                        f"Authorization: Bearer {key}\r\n"
                        f"Content-Length: {len(body)}\r\n"
                        f"Connection: close\r\n\r\n"
                    ).encode("ascii")
                    + body[:4]
                )
                if delay_s > 0:
                    time.sleep(delay_s)
                    sock.sendall(body[4:])
                resp = b""
                while chunk := sock.recv(4096):
                    resp += chunk
                return resp

        ctrl_tmo = _send_partial(
            daemon.control_address, "/v1/leases/sync", CLIENT_KEY, 0.0
        )
        assert b"408 Request Timeout" in ctrl_tmo
        assert b"request_timeout" in ctrl_tmo
        mgmt_tmo = _send_partial(
            daemon.management_address,
            "/v1/management/accounts/a1/reset-credits/consume",
            mgmt_key,
            0.0,
        )
        assert b"408 Request Timeout" in mgmt_tmo

        _write(1.0)
        engine.reload()
        ctrl_ok = _send_partial(
            daemon.control_address, "/v1/leases/sync", CLIENT_KEY, 0.2
        )
        assert b"200 OK" in ctrl_ok
    finally:
        daemon.stop()
        engine.close()


def test_hook_config_timeout_precedence_and_validation(tmp_path: Path) -> None:
    cfg_dir = tmp_path / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    hook_json = cfg_dir / "hook.json"
    hook_json.write_text(json.dumps({"key": CLIENT_KEY}), encoding="utf-8")
    hook_json.chmod(0o600)

    default_cfg = resolve_hook_config({"home": str(tmp_path)}, env={})
    assert default_cfg.timeout_s == pytest.approx(30.0)

    hook_json.write_text(
        json.dumps({"key": CLIENT_KEY, "timeout_s": 12.5}), encoding="utf-8"
    )
    file_cfg = resolve_hook_config({"home": str(tmp_path)}, env={})
    assert file_cfg.timeout_s == pytest.approx(12.5)

    env_cfg = resolve_hook_config(
        {"home": str(tmp_path)}, env={"CLIPROXYCLI_TIMEOUT_S": "22"}
    )
    assert env_cfg.timeout_s == pytest.approx(22.0)

    cli_cfg = resolve_hook_config(
        {"home": str(tmp_path), "timeout_s": "7.5"},
        env={"CLIPROXYCLI_TIMEOUT_S": "22"},
    )
    assert cli_cfg.timeout_s == pytest.approx(7.5)

    for bad in (0, -5, 86401, 10**400, True, "abc", None):
        hook_json.write_text(
            json.dumps({"key": CLIENT_KEY, "timeout_s": bad}), encoding="utf-8"
        )
        with pytest.raises(HookError) as exc_info:
            resolve_hook_config({"home": str(tmp_path)}, env={})
        assert exc_info.value.exit_code == EXIT_USAGE
        assert exc_info.value.error == "invalid_timeout_s"


def test_hook_cli_accepts_timeout_flag_and_http_client_enforces_it(
    tmp_path: Path,
) -> None:
    out, err = io.StringIO(), io.StringIO()
    code = hook_main(
        ["--timeout-s", "0", "gc"],
        in_stream=io.StringIO(),
        out_stream=out,
        err_stream=err,
        env={"HOME": str(tmp_path)},
    )
    assert code == EXIT_USAGE
    assert json.loads(err.getvalue())["error"] == "invalid_timeout_s"

    class _SlowHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            time.sleep(0.25)
            body = b'{"ok":true}'
            self.send_response(200 if self.path == "/base/v1/usage" else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

    srv = HTTPServer(("127.0.0.1", 0), _SlowHandler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        fast_client = HttpClient(f"http://127.0.0.1:{port}", timeout_s=0.05)
        with pytest.raises(HttpError):
            fast_client.request_json("GET", "/v1/usage")

        patient_client = HttpClient(f"http://127.0.0.1:{port}/base", timeout_s=1.0)
        status, data = patient_client.request_json("GET", "/v1/usage")
        assert status == 200
        assert data == {"ok": True}
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_forwarder_respects_custom_connect_timeout() -> None:
    async def _run() -> None:
        async def _stall_proxy(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                await reader.read(4096)
                await asyncio.sleep(2.0)
            except asyncio.CancelledError:
                pass
            finally:
                writer.close()

        stall_srv = await asyncio.start_server(_stall_proxy, "127.0.0.1", 0)
        stall_port = stall_srv.sockets[0].getsockname()[1]

        try:
            async with AsyncExitStack() as stack:
                base_port = await start_forwarder(
                    stack, ("127.0.0.1", stall_port), connect_timeout_s=0.1
                )
                r, w = await asyncio.open_connection("127.0.0.1", base_port)
                try:
                    w.write(
                        b"CONNECT api.anthropic.com:443 HTTP/1.1\r\n"
                        b"Host: api.anthropic.com:443\r\n\r\n"
                    )
                    await w.drain()
                    data = await asyncio.wait_for(r.read(256), timeout=1.0)
                    assert data.startswith(b"HTTP/1.1 502 Bad Gateway")
                finally:
                    w.close()
        finally:
            stall_srv.close()
            await stall_srv.wait_closed()

    asyncio.run(_run())
