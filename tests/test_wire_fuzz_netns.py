"""Tests for `netns_helper` port isolation and credential-proxy bridging."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from e2e import wire_fuzz_daemon as daemon
from e2e import wire_fuzz_netns as fuzz_netns
from e2e import wire_fuzz_proxy as fuzz_proxy
from e2e.wire_fuzz_pki import FuzzCA, init_ca_dir

from cliproxycli.hook.forwarder import DEFAULT_FORWARDER_PORT

_SITECUSTOMIZE = """
import errno
import os
import socket

_ORIG_SOCKET = socket.socket


class _CollisionSocket(_ORIG_SOCKET):
    def bind(self, address):
        forced = int(os.environ.get("NETNS_TEST_FORCE_EPHEMERAL_PORT", "0"))
        if (
            forced > 0
            and isinstance(address, tuple)
            and len(address) == 2
            and address[0] == "127.0.0.1"
            and address[1] == 0
        ):
            try:
                return super().bind(("127.0.0.1", forced))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
        return super().bind(address)


socket.socket = _CollisionSocket
"""

_PROBE_CHILD = r"""
import json
import os
import socket
import sys
from urllib.parse import urlparse

daemon_port = int(sys.argv[1])
proxy_url = os.environ["HTTPS_PROXY"]
proxy_port = urlparse(proxy_url).port
assert proxy_port is not None and proxy_port > 0, proxy_url


def read_reply(port: int) -> str:
    with socket.create_connection(("127.0.0.1", port), timeout=5.0) as conn:
        if port == proxy_port and urlparse(proxy_url).username:
            conn.sendall(b"CONNECT api.anthropic.com:443 HTTP/1.1\r\n\r\n")
        return conn.recv(64).decode("utf-8")


out = {
    "proxy_port": proxy_port,
    "proxy_reply": read_reply(proxy_port),
    "daemon_port": daemon_port,
    "daemon_reply": read_reply(daemon_port) if daemon_port > 0 else "",
    "ssl_cert_file": os.environ.get("SSL_CERT_FILE", ""),
    "node_extra_ca": os.environ.get("NODE_EXTRA_CA_CERTS", ""),
}
print(json.dumps(out))
"""


class _UnixTagServer:
    """Minimal Unix socket server that sends one fixed tag byte string."""

    def __init__(self, sock_path: Path, tag: bytes) -> None:
        self._sock_path = sock_path
        self._tag = tag
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(sock_path))
        self._sock.listen(16)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                break
            try:
                conn.sendall(self._tag)
            except OSError:
                pass
            finally:
                conn.close()

    def close(self) -> None:
        self._sock.shutdown(socket.SHUT_RDWR)
        self._sock.close()
        self._thread.join(timeout=2.0)
        with contextlib.suppress(OSError):
            if self._sock_path.exists():
                self._sock_path.unlink()


def _write_collision_hook(site_dir: Path) -> None:
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "sitecustomize.py").write_text(_SITECUSTOMIZE, encoding="utf-8")


def _probe_cmd(daemon_port: int) -> list[str]:
    return [sys.executable, "-c", _PROBE_CHILD, str(daemon_port)]


def _collision_env(site_dir: Path, daemon_port: int) -> dict[str, str]:
    existing = os.environ.get("PYTHONPATH", "")
    pypath = f"{site_dir}:{existing}" if existing else str(site_dir)
    return {
        "PYTHONPATH": pypath,
        "NETNS_TEST_FORCE_EPHEMERAL_PORT": str(daemon_port),
    }


@functools.lru_cache(maxsize=1)
def _bwrap_unshare_net_error() -> str | None:
    bwrap = shutil.which("bwrap")
    if bwrap is None:
        return "bwrap is not installed"
    try:
        res = subprocess.run(
            [
                bwrap,
                "--die-with-parent",
                "--unshare-net",
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--",
                sys.executable,
                "-c",
                "pass",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as err:
        return f"bwrap --unshare-net unavailable: {err}"
    if res.returncode != 0:
        lines = (res.stderr or res.stdout).strip().splitlines()
        msg = lines[-1] if lines else f"rc={res.returncode}"
        return f"bwrap --unshare-net unavailable: {msg}"
    return None


def _require_bwrap() -> None:
    err = _bwrap_unshare_net_error()
    if err is not None:
        pytest.skip(err)


@contextlib.contextmanager
def _netns_env(
    tags: dict[str, bytes],
    *,
    daemon_port: int = 0,
    forwarder_port: int = DEFAULT_FORWARDER_PORT,
) -> Generator[tuple[Path, fuzz_netns.NetnsLauncher], None, None]:
    with tempfile.TemporaryDirectory(prefix="cpxnetns-", dir="/tmp") as raw_dir:
        scratch = Path(raw_dir)
        ipc = scratch / "ipc"
        ipc.mkdir(parents=True, exist_ok=True)
        ca_crt = scratch / "ca.crt"
        ca_crt.write_text("dummy-ca", encoding="utf-8")
        with contextlib.ExitStack() as stack:
            for name, tag in tags.items():
                srv = _UnixTagServer(ipc / name, tag)
                stack.callback(srv.close)
            cfg = fuzz_netns.NetnsConfig(
                scratch=scratch,
                ca_crt=str(ca_crt),
                proxy_sock=str(ipc / "proxy.sock"),
                daemon_sock=str(ipc / "daemon.sock") if "daemon.sock" in tags else "",
                daemon_port=daemon_port,
                cred_proxy_sock=(
                    str(ipc / "cred-proxy.sock") if "cred-proxy.sock" in tags else ""
                ),
                forwarder_port=forwarder_port,
            )
            launcher = fuzz_netns.NetnsLauncher(cfg)
            launcher.home.mkdir(parents=True, exist_ok=True)
            launcher.work.mkdir(parents=True, exist_ok=True)
            yield scratch, launcher


def _run_probe(
    launcher: fuzz_netns.NetnsLauncher,
    daemon_port: int,
    opts: fuzz_netns.LaunchOpts,
) -> dict[str, Any]:
    argv, env = launcher.build_bwrap(_probe_cmd(daemon_port), opts)
    res = subprocess.run(
        argv,
        cwd=str(launcher.work),
        env=env,
        capture_output=True,
        text=True,
        timeout=20.0,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    return dict(json.loads(res.stdout))


def test_fuzz_netns_helper_avoids_daemon_port_collision() -> None:
    _require_bwrap()
    daemon_port = 45123
    tags = {"proxy.sock": b"PROXY_OK", "daemon.sock": b"DAEMON_OK"}
    with _netns_env(tags, daemon_port=daemon_port) as (scratch, launcher):
        site_dir = scratch / "tmp" / "site"
        _write_collision_hook(site_dir)
        payload = _run_probe(
            launcher,
            daemon_port,
            fuzz_netns.LaunchOpts(
                mode="host",
                extra_env=_collision_env(site_dir, daemon_port),
                use_daemon_bridge=True,
            ),
        )
        assert payload["proxy_port"] != daemon_port
        assert payload["proxy_reply"] == "PROXY_OK"
        assert payload["daemon_reply"] == "DAEMON_OK"


def test_fuzz_netns_helper_without_daemon_bridge() -> None:
    _require_bwrap()
    with _netns_env({"proxy.sock": b"PROXY_OK"}) as (_, launcher):
        payload = _run_probe(
            launcher, 0, fuzz_netns.LaunchOpts(mode="host", use_daemon_bridge=False)
        )
        assert payload["proxy_port"] > 0
        assert payload["proxy_reply"] == "PROXY_OK"
        assert payload["daemon_reply"] == ""


def test_fuzz_netns_helper_proxy_mode_preserves_hook_env() -> None:
    _require_bwrap()
    daemon_port, forwarder_port = 45124, 45125
    tags = {
        "proxy.sock": b"MITM_RAW",
        "daemon.sock": b"DAEMON_OK",
        "cred-proxy.sock": b"CRED_PROXY_OK",
    }
    with _netns_env(tags, daemon_port=daemon_port, forwarder_port=forwarder_port) as (
        scratch,
        launcher,
    ):
        hook_ca = scratch / "hook-ca.pem"
        hook_ca.write_text("hook-ca", encoding="utf-8")
        site_dir = scratch / "tmp" / "site"
        _write_collision_hook(site_dir)
        for forced in (forwarder_port, forwarder_port + 1, forwarder_port + 2):
            payload = _run_probe(
                launcher,
                daemon_port,
                fuzz_netns.LaunchOpts(
                    mode="host",
                    extra_env={
                        **_collision_env(site_dir, forced),
                        "HTTPS_PROXY": f"http://u:p@127.0.0.1:{forwarder_port}",
                        "SSL_CERT_FILE": str(hook_ca),
                    },
                    use_daemon_bridge=True,
                    use_cred_proxy_bridge=True,
                ),
            )
            assert payload["proxy_port"] == forwarder_port
            assert payload["proxy_reply"] == "CRED_PROXY_OK"
            assert payload["daemon_reply"] == "DAEMON_OK"
            assert payload["ssl_cert_file"] == str(hook_ca)
            assert payload["node_extra_ca"] == ""


def test_daemon_invariants_bind_under_long_tmpdir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    long_dir = tmp_path / ("d" * 110)
    long_dir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(long_dir))
    init_ca_dir(tmp_path)
    seen: list[Path] = []

    def _capture(state_dir: Path, *_args: Any) -> None:
        seen.append(state_dir)
        raise RuntimeError("bound")

    with (
        mock.patch.object(daemon, "_seed_daemon_state", side_effect=_capture),
        pytest.raises(RuntimeError, match="bound"),
    ):
        daemon.run_daemon_invariants(tmp_path)
    assert seen and seen[0].is_relative_to(long_dir)


def test_long_unix_socket_paths_bind_and_connect(tmp_path: Path) -> None:
    root = tmp_path / ("a" * 55) / ("b" * 55)
    ipc = root / "ipc"
    ipc.mkdir(parents=True)
    ca_dir = root / "ca"
    init_ca_dir(ca_dir)
    ca = FuzzCA(ca_dir, root / "pki")
    proxy_sock = str(ipc / "proxy.sock")
    refresh_sock = str(ipc / "case1-refresh.sock")
    assert len(os.fsencode(refresh_sock)) > 107

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv_port = srv.getsockname()[1]

    def _echo() -> None:
        conn, _ = srv.accept()
        with conn:
            conn.recv(256)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")

    echo_t = threading.Thread(target=_echo, daemon=True)
    echo_t.start()
    proxy = fuzz_proxy.MitmCaptureProxy(proxy_sock, ca, int(time.time()))
    bridge = fuzz_proxy.CapturingDaemonBridge(refresh_sock, srv_port)
    proxy.start()
    bridge.start()
    try:
        launcher = fuzz_netns.NetnsLauncher(
            fuzz_netns.NetnsConfig(root, str(ca.ca_crt_path), refresh_sock)
        )
        probe = (
            "import os, urllib.request; "
            "u = os.environ['HTTP_PROXY']; "
            "print(urllib.request.urlopen(u + '/ping', timeout=5).read().decode())"
        )
        res = subprocess.run(
            [
                sys.executable,
                str(launcher.helper),
                refresh_sock,
                "",
                "0",
                "",
                "0",
                str(ca.ca_crt_path),
                sys.executable,
                "-c",
                probe,
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        assert res.stdout.strip() == "ok"
    finally:
        bridge.stop()
        proxy.stop()
        srv.close()
        echo_t.join(timeout=2)
