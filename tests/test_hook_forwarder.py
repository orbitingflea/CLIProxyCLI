"""Exercise all three hook listeners with loopback peers and synthetic credentials."""

from __future__ import annotations

import asyncio
import errno
import math
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Generator, Iterator
from contextlib import AsyncExitStack, closing, contextmanager
from pathlib import Path
from typing import NoReturn

import pytest

from cliproxycli import _forwarder_shared as forwarder_shared
from cliproxycli import config as config_mod
from cliproxycli.config import DEFAULT_ALLOWED_DOMAINS, FORBIDDEN_TELEMETRY_DOMAINS
from cliproxycli.hook import container as hook_container
from cliproxycli.hook import forwarder as hook_forwarder
from cliproxycli.hook import http_client as hook_http_client
from cliproxycli.hook import launch as hook_launch
from cliproxycli.hook import lease_record as hook_lease_record
from cliproxycli.hook.forwarder import DEFAULT_CONNECT_TIMEOUT_S, listeners
from cliproxycli.hook.launch import resolve_proxy_host_port
from cliproxycli.hook.state import HookConfig, HookError
from cliproxycli.model import PROVIDERS, Provider

_LOCAL = "127.0.0.1"
_AUTH = b"Proxy-Authorization: Basic dTpw\r\n"
_END = b"\r\n\r\n"
_HANG_LIMIT_S = 20


@contextmanager
def _listener() -> Generator[socket.socket]:
    with socket.create_server((_LOCAL, 0)) as listener:
        listener.settimeout(_HANG_LIMIT_S)
        yield listener


async def start_forwarder(
    stack: AsyncExitStack,
    upstream: tuple[str, int] | None,
    *,
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S,
) -> int:
    """Start on free ports; without `upstream`, forward to itself by an alias."""
    for base in range(27000, 28000, 3):
        forwarder = listeners(
            upstream or ("127.1", base), base, connect_timeout_s=connect_timeout_s
        )
        try:
            await stack.enter_async_context(forwarder)
            return base
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    pytest.fail("no free listener ports")


@contextmanager
def _running_forwarder(
    setup_loop: Callable[[asyncio.AbstractEventLoop], None] | None = None,
) -> Generator[tuple[HookConfig, socket.socket]]:
    with _listener() as host, asyncio.Runner() as runner:
        stack = AsyncExitStack()
        loop = runner.get_loop()
        if setup_loop is not None:
            setup_loop(loop)
        base = runner.run(start_forwarder(stack, host.getsockname()))
        thread = threading.Thread(target=loop.run_forever)
        thread.start()
        try:
            yield HookConfig("", "", "", "", proxy_url=f"local:{base}"), host
        finally:
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
            runner.run(stack.aclose())


@pytest.fixture(scope="module")
def forwarder() -> Iterator[tuple[HookConfig, socket.socket]]:
    with _running_forwarder() as running:
        yield running


def _client(cfg: HookConfig, provider: Provider) -> socket.socket:
    address = resolve_proxy_host_port(cfg, {}, provider)
    return socket.create_connection(address, timeout=_HANG_LIMIT_S)


def _read(sock: socket.socket, end: bytes) -> bytes:
    sock.settimeout(_HANG_LIMIT_S)
    data = b""
    while end not in data:
        chunk = sock.recv(8192)
        assert chunk
        data += chunk
    return data


@pytest.mark.parametrize("provider", DEFAULT_ALLOWED_DOMAINS)
def test_host_receives_exact_request(
    forwarder: tuple[HookConfig, socket.socket], provider: Provider
) -> None:
    cfg, host = forwarder
    for name in (*DEFAULT_ALLOWED_DOMAINS[provider], *FORBIDDEN_TELEMETRY_DOMAINS):
        target = name.upper().encode() + b":443"
        req = (
            b"CONNECT "
            + target
            + b" HTTP/1.1\r\nHost: "
            + target
            + b"\r\n"
            + _AUTH
            + b"\r\n"
        )
        with _client(cfg, provider) as client:
            client.sendall(req)
            with host.accept()[0] as remote:
                assert _read(remote, _END) == req
                denied = b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n"
                remote.sendall(denied)
                assert _read(client, _END) == denied


def test_direct_tunnel_preserves_both_streams(
    forwarder: tuple[HookConfig, socket.socket],
) -> None:
    cfg, _ = forwarder
    with _listener() as origin, _client(cfg, "codex") as client:
        target = f"{_LOCAL}:{origin.getsockname()[1]}".encode()
        payload = bytes(range(256)) * 512 + b"tail"
        client.sendall(
            b"CONNECT " + target + b" HTTP/1.1\r\n" + _AUTH + b"\r\n" + payload
        )
        assert _read(client, _END).split()[1] == b"200"
        with origin.accept()[0] as remote:
            assert _read(remote, b"tail") == payload
            remote.sendall(payload)
            assert _read(client, b"tail") == payload


def test_other_domains_are_direct_for_codex(
    forwarder: tuple[HookConfig, socket.socket], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, _ = forwarder
    dialed: list[tuple[str, int]] = []

    async def refuse(host: str, port: int, **_kwargs: object) -> NoReturn:
        dialed.append((host, port))
        raise ConnectionRefusedError

    monkeypatch.setattr(asyncio, "open_connection", refuse)
    names = ("openai.com", "docs.openai.com", "chatgpt.com.example")
    for name in (*names, "api.anthropic.com"):
        with _client(cfg, "codex") as client:
            client.sendall(f"CONNECT {name}:443 HTTP/1.1".encode() + _END)
            assert _read(client, _END).split()[1] == b"502"
        assert dialed.pop() == (name, 443)
    assert not dialed


@pytest.mark.parametrize(
    "line",
    [
        "GET http://example.org/ HTTP/1.1",
        "POST http://chatgpt.com/path HTTP/1.1",
        "CONNECT example.org HTTP/1.1",
        "CONNECT example.org:0 HTTP/1.1",
        "CONNECT example.org:65536 HTTP/1.1",
        "CONNECT :443 HTTP/1.1",
        "CONNECT user@example.org:443 HTTP/1.1",
        "CONNECT example.org:443/ HTTP/1.1",
        "CONNECT example.org:443 HTTP/2",
        "CONNECT  example.org:443 HTTP/1.1",
        "CONNECT",
    ],
)
def test_rejects_all_but_connect(
    forwarder: tuple[HookConfig, socket.socket], line: str
) -> None:
    cfg, _ = forwarder
    with _client(cfg, "codex") as client:
        client.sendall(line.encode() + _END)
        assert _read(client, _END).split()[1] == b"400"


@pytest.mark.parametrize("url", ["local:", "local:0", "local:foo", "local:65534"])
def test_invalid_listener_ports_fail_before_launch(url: str) -> None:
    cfg = HookConfig("", "", "", "", proxy_url=url)
    with pytest.raises(HookError, match="invalid_proxy_url"):
        resolve_proxy_host_port(cfg, {}, "claude")


@pytest.mark.parametrize(
    "bad_host",
    [
        "",
        "[]",
        "[::1",
        "::1]",
        "127.0.0.1 ",
        " 127.0.0.1",
        "proxy host",
        "proxy\thost",
        "proxy\nhost",
        "proxy\rhost",
        "proxy\x00host",
        "proxy\x1fhost",
        "proxy\x7fhost",
        "user@evil.test",
        "evil.test/path",
        "evil.test?q=1",
        "evil.test#frag",
        "evil.test\\path",
    ],
)
def test_daemon_proxy_host_rejects_invalid_characters(bad_host: str) -> None:
    cfg = HookConfig("", "", "", "")
    with pytest.raises(HookError, match="invalid_proxy_response"):
        resolve_proxy_host_port(cfg, {"host": bad_host, "port": 8732}, "claude")


@pytest.mark.parametrize(
    ("raw_host", "expected"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("proxy.internal", "proxy.internal"),
        ("::1", "::1"),
        ("[::1]", "::1"),
    ],
)
def test_daemon_proxy_host_accepts_valid_hosts(raw_host: str, expected: str) -> None:
    cfg = HookConfig("", "", "", "")
    assert resolve_proxy_host_port(cfg, {"host": raw_host, "port": 8732}, "claude") == (
        expected,
        8732,
    )


def test_rejects_upstream_loop() -> None:
    async def attempt() -> None:
        async with listeners(("localhost", 8736), 8734):
            pytest.fail("accepted a listener as its own upstream")

    with pytest.raises(ValueError, match="collides"):
        asyncio.run(attempt())


def test_disconnect_releases_silent_origin(
    forwarder: tuple[HookConfig, socket.socket],
) -> None:
    cfg, _ = forwarder
    with _listener() as origin, _client(cfg, "agy") as client:
        client.sendall(
            f"CONNECT {_LOCAL}:{origin.getsockname()[1]} HTTP/1.1".encode()
            + _END
            + b"data"
        )
        assert _read(client, _END).split()[1] == b"200"
        with origin.accept()[0] as remote:
            _read(remote, b"data")
            client.close()
            assert remote.recv(1) == b""


def test_shutdown_closes_idle_tunnel() -> None:
    async def exercise(host: socket.socket) -> None:
        async with asyncio.timeout(_HANG_LIMIT_S), AsyncExitStack() as stack:
            base = await start_forwarder(stack, host.getsockname())
            reader, writer = await asyncio.open_connection(_LOCAL, base + 2)
            with closing(writer):
                target = f"{_LOCAL}:{host.getsockname()[1]}"
                writer.write(f"CONNECT {target} HTTP/1.1\r\n\r\n".encode())
                assert (await reader.readuntil(_END)).split()[1] == b"200"
                await stack.aclose()
                assert await reader.read() == b""

    with _listener() as host:
        asyncio.run(exercise(host))


@pytest.mark.parametrize("host", ["api.anthropic.com", _LOCAL])
def test_forwarder_refuses_to_forward_to_itself_without_a_retry(
    monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.setattr(hook_forwarder, "_UPSTREAM_RETRY_WINDOW", math.inf)

    async def run() -> None:
        async with AsyncExitStack() as stack:
            base = await start_forwarder(stack, None)
            reader, writer = await asyncio.open_connection(_LOCAL, base)
            with closing(writer):
                writer.write(f"CONNECT {host}:{base} HTTP/1.1".encode() + _END)
                assert (await reader.read()).split()[1] == b"400"

    asyncio.run(asyncio.wait_for(run(), timeout=_HANG_LIMIT_S))


def test_forwarder_import_stays_lightweight() -> None:
    src_root = Path(hook_forwarder.__file__).resolve().parents[2]
    probe = (
        "import sys; "
        "sys.path.insert(0, sys.argv[1]); "
        "import cliproxycli.hook.forwarder; "
        "print('\\n'.join(sorted(sys.modules)))"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe, str(src_root)],
        capture_output=True,
        text=True,
        check=True,
        timeout=_HANG_LIMIT_S,
    )
    loaded = set(proc.stdout.splitlines())
    forbidden = {
        "cliproxycli.config",
        "cliproxycli.model",
        "cliproxycli.tokens",
        "http.client",
        "dataclasses",
    }
    assert loaded.isdisjoint(forbidden), sorted(loaded & forbidden)
    loaded_pkg = {
        m for m in loaded if m == "cliproxycli" or m.startswith("cliproxycli.")
    }
    assert loaded_pkg == {
        "cliproxycli",
        "cliproxycli._forwarder_shared",
        "cliproxycli.hook",
        "cliproxycli.hook.forwarder",
    }


def test_forwarder_shared_reexports_and_provider_order() -> None:
    assert (
        config_mod.DEFAULT_ALLOWED_DOMAINS is forwarder_shared.DEFAULT_ALLOWED_DOMAINS
    )
    assert (
        config_mod.FORBIDDEN_TELEMETRY_DOMAINS
        is forwarder_shared.FORBIDDEN_TELEMETRY_DOMAINS
    )
    assert hook_http_client.parse_base_url is forwarder_shared.parse_base_url
    assert hook_launch.forwarder_port is forwarder_shared.forwarder_port
    assert hook_launch.parse_base_url is forwarder_shared.parse_base_url
    assert (
        hook_lease_record.opt_positive_timeout is forwarder_shared.opt_positive_timeout
    )
    assert hook_lease_record.MAX_TIMEOUT_S == forwarder_shared.MAX_TIMEOUT_S
    assert (
        hook_forwarder.DEFAULT_ALLOWED_DOMAINS
        is forwarder_shared.DEFAULT_ALLOWED_DOMAINS
    )
    assert (
        hook_forwarder.FORBIDDEN_TELEMETRY_DOMAINS
        is forwarder_shared.FORBIDDEN_TELEMETRY_DOMAINS
    )
    assert hook_forwarder.parse_base_url is forwarder_shared.parse_base_url
    assert hook_forwarder.forwarder_port is forwarder_shared.forwarder_port
    assert hook_forwarder.opt_positive_timeout is forwarder_shared.opt_positive_timeout
    assert (
        tuple(forwarder_shared.DEFAULT_ALLOWED_DOMAINS)
        == PROVIDERS
        == hook_container.PROVIDERS
        == ("claude", "codex", "agy")
    )
    assert [forwarder_shared.forwarder_port(8734, p) for p in PROVIDERS] == [
        8734,
        8735,
        8736,
    ]
