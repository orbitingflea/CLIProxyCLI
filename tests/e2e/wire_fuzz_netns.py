"""Offline `bwrap --unshare-net` launcher for Layer 2 real-CLI fuzzing."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cliproxycli.hook.forwarder import DEFAULT_FORWARDER_PORT
from cliproxycli.providers.agy import agy_command
from cliproxycli.providers.base import ProviderCommands
from cliproxycli.providers.claude import claude_command
from cliproxycli.providers.codex import codex_command

_NETNS_HELPER = r"""
import os, socket, subprocess, sys, threading
(
    proxy_sock,
    daemon_sock,
    daemon_port_s,
    cred_proxy_sock,
    forwarder_port_s,
    ca_crt,
) = sys.argv[1:7]
cmd = sys.argv[7:]
daemon_port = int(daemon_port_s)
forwarder_port = int(forwarder_port_s)

def relay(a, b):
    try:
        while True:
            d = a.recv(16384)
            if not d:
                break
            b.sendall(d)
    except OSError:
        pass
    try:
        b.shutdown(socket.SHUT_WR)
    except OSError:
        pass

def connect_unix(path):
    u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        if len(os.fsencode(path)) <= 107:
            u.connect(path)
            return u
        parent, name = os.path.split(os.path.abspath(path))
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            u.connect(f"/proc/self/fd/{fd}/{name}")
        finally:
            os.close(fd)
        return u
    except BaseException:
        u.close()
        raise

def serve(tcp_port, unix_path):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", tcp_port))
    s.listen(64)
    port = s.getsockname()[1]
    def loop():
        while True:
            try:
                c, _ = s.accept()
            except OSError:
                break
            def handle(c=c):
                try:
                    u = connect_unix(unix_path)
                except OSError:
                    c.close()
                    return
                t1 = threading.Thread(target=relay, args=(c, u), daemon=True)
                t2 = threading.Thread(target=relay, args=(u, c), daemon=True)
                t1.start()
                t2.start()
                t1.join()
                t2.join()
                c.close()
                u.close()
            threading.Thread(target=handle, daemon=True).start()
    threading.Thread(target=loop, daemon=True).start()
    return port

if daemon_port > 0 and daemon_sock:
    serve(daemon_port, daemon_sock)
env = dict(os.environ)
if cred_proxy_sock:
    import asyncio
    sys.path.insert(0, env.pop("WIRE_FUZZ_SRC"))
    from cliproxycli.config import DEFAULT_ALLOWED_DOMAINS
    from cliproxycli.hook.forwarder import listeners
    from cliproxycli.hook.launch import forwarder_port as provider_port

    async def run_forwarded():
        reserved = []
        try:
            for prov in DEFAULT_ALLOWED_DOMAINS:
                r = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                r.bind(("127.0.0.1", provider_port(forwarder_port, prov)))
                reserved.append(r)
            upstream = ("127.0.0.1", serve(0, cred_proxy_sock))
        finally:
            for r in reserved:
                r.close()
        async with listeners(upstream, forwarder_port):
            child = await asyncio.create_subprocess_exec(*cmd, env=env)
            return await child.wait()

    sys.exit(asyncio.run(run_forwarded()))
else:
    proxy_port = serve(0, proxy_sock)
    url = f"http://127.0.0.1:{proxy_port}"
    for k in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
        env[k] = url
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["SSL_CERT_FILE"] = ca_crt
    env["CODEX_CA_CERTIFICATE"] = ca_crt
    env["REQUESTS_CA_BUNDLE"] = ca_crt
    env["CURL_CA_BUNDLE"] = ca_crt
sys.exit(subprocess.run(cmd, env=env, check=False).returncode)
"""

BWRAP_BASE: list[str] = [
    "bwrap",
    "--die-with-parent",
    "--unshare-net",
    "--ro-bind",
    "/",
    "/",
    "--dev",
    "/dev",
    "--proc",
    "/proc",
]

_STRIP_PREFIXES = (
    "CLAUDE",
    "ANTHROPIC_",
    "CODEX_",
    "OPENAI_",
    "AGY_",
    "GEMINI_",
    "CLIPROXYCLI_",
    "ANTIGRAVITY_",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "DBUS_SESSION_BUS_ADDRESS",
    "XDG_CONFIG_HOME",
    "DISABLE_TELEMETRY",
    "HTTPS_PROXY",
    "HTTP_PROXY",
    "https_proxy",
    "http_proxy",
    "SSL_CERT_FILE",
    "NODE_EXTRA_CA_CERTS",
    "CODEX_CA_CERTIFICATE",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)
_DAEMON_STRIP_PREFIXES = (
    "ANTIGRAVITY_",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "DBUS_SESSION_BUS_ADDRESS",
    "XDG_CONFIG_HOME",
)


def resolve_cli_bin(name: str, bin_dir: str | None = None) -> str:
    """Locate real CLI binary (`claude`, `codex`, `agy`) preferring `bin_dir`."""
    if bin_dir:
        cand = os.path.abspath(os.path.join(bin_dir, name))
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which(name)
    if found:
        return os.path.abspath(found)
    raise FileNotFoundError(f"CLI binary not found: {name}")


@dataclass
class NetnsConfig:
    """Static paths and bridge endpoints for a `NetnsLauncher` instance."""

    scratch: Path
    ca_crt: str
    proxy_sock: str
    daemon_proxy_sock: str = ""
    daemon_sock: str = ""
    daemon_port: int = 0
    cred_proxy_sock: str = ""
    forwarder_port: int = DEFAULT_FORWARDER_PORT
    bin_dir: str | None = None


@dataclass
class LaunchOpts:
    """Per-launch mount, env, and sandbox isolation options."""

    mode: str = "host"
    mounts: Sequence[Mapping[str, Any]] = ()
    extra_args: Sequence[str] = ()
    extra_env: Mapping[str, str] | None = None
    target_home: Path | None = None
    hide_ext_root: Path | None = None
    use_daemon_bridge: bool = True
    use_cred_proxy_bridge: bool = False


class NetnsLauncher:
    """Builds and runs offline `bwrap --unshare-net` commands for CLIs."""

    def __init__(self, cfg: NetnsConfig) -> None:
        self.scratch = cfg.scratch
        self.home = cfg.scratch / "user-home"
        self.work = cfg.scratch / "work"
        self.ipc_dir = cfg.scratch / "ipc"
        self.ca_crt = cfg.ca_crt
        self.proxy_sock = cfg.proxy_sock
        self.daemon_proxy_sock = cfg.daemon_proxy_sock or cfg.proxy_sock
        self.daemon_sock = cfg.daemon_sock
        self.daemon_port = cfg.daemon_port
        self.cred_proxy_sock = cfg.cred_proxy_sock
        self.forwarder_port = cfg.forwarder_port
        self.bin_dir = os.path.abspath(cfg.bin_dir) if cfg.bin_dir else None
        self.helper = cfg.scratch / "netns_helper.py"
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.ipc_dir.mkdir(parents=True, exist_ok=True)
        (self.scratch / "tmp").mkdir(parents=True, exist_ok=True)
        self.helper.write_text(_NETNS_HELPER, encoding="utf-8")

    def cli_cmd(self, name: str, *args: str) -> list[str]:
        """Build command argv starting with the resolved CLI binary path."""
        return [resolve_cli_bin(name, self.bin_dir), *args]

    def clean_env(self, home_dir: Path) -> dict[str, str]:
        """Return clean subprocess env stripped of provider and proxy vars."""
        env = {k: v for k, v in os.environ.items() if not k.startswith(_STRIP_PREFIXES)}
        if self.bin_dir:
            env["PATH"] = f"{self.bin_dir}:{env.get('PATH', '')}"
        env["HOME"] = str(home_dir)
        env["TMPDIR"] = str(self.scratch / "tmp")
        return env

    def build_bwrap(
        self, cmd: Sequence[str], opts: LaunchOpts
    ) -> tuple[list[str], dict[str, str]]:
        """Assemble offline `bwrap --unshare-net` argv and clean env."""
        argv = [
            *BWRAP_BASE,
            "--bind",
            str(self.ipc_dir),
            str(self.ipc_dir),
            "--bind",
            str(self.scratch / "tmp"),
            str(self.scratch / "tmp"),
        ]
        if opts.mode == "sandbox":
            if opts.hide_ext_root is not None and opts.hide_ext_root.exists():
                argv.extend(("--tmpfs", str(opts.hide_ext_root)))
            if opts.target_home is not None:
                opts.target_home.mkdir(parents=True, exist_ok=True)
                argv.extend(("--tmpfs", str(opts.target_home)))
            argv.extend(("--bind", str(self.work), str(self.work)))
        else:
            argv.extend(("--bind", str(self.home), str(self.home)))
            argv.extend(("--bind", str(self.work), str(self.work)))
        for mount in opts.mounts:
            flag = "--bind" if mount.get("rw", False) else "--ro-bind"
            argv.extend((flag, str(mount["src"]), str(mount["dst"])))
        d_port = self.daemon_port if opts.use_daemon_bridge else 0
        d_sock = self.daemon_sock if opts.use_daemon_bridge else ""
        cp_sock = self.cred_proxy_sock if opts.use_cred_proxy_bridge else ""
        argv.extend(
            [
                "--",
                sys.executable,
                str(self.helper),
                self.proxy_sock,
                d_sock,
                str(d_port),
                cp_sock,
                str(self.forwarder_port),
                self.ca_crt,
                *cmd,
                *opts.extra_args,
            ]
        )
        home_for_cli = (
            opts.target_home
            if opts.mode == "sandbox" and opts.target_home is not None
            else self.home
        )
        env = self.clean_env(home_for_cli)
        if opts.extra_env:
            env.update(opts.extra_env)
        if cp_sock:
            env["WIRE_FUZZ_SRC"] = str(Path(__file__).resolve().parents[2] / "src")
        return argv, env

    def _ensure_private_wrapper(self, bin_name: str, state_dir: Path) -> Path:
        base = os.path.basename(bin_name)
        real_bin = resolve_cli_bin(bin_name, self.bin_dir)
        key = hashlib.sha256(str(state_dir).encode("utf-8")).hexdigest()[:12]
        wrappers_dir = self.scratch / "wrappers" / key
        wrappers_dir.mkdir(parents=True, exist_ok=True)
        wrapper = wrappers_dir / base
        if wrapper.exists():
            return wrapper
        tmp_dir = str(self.scratch / "tmp")
        prefix = [
            *BWRAP_BASE,
            "--bind",
            str(state_dir),
            str(state_dir),
            "--bind",
            str(self.ipc_dir),
            str(self.ipc_dir),
            "--bind",
            tmp_dir,
            tmp_dir,
            "--",
            sys.executable,
            str(self.helper),
            self.daemon_proxy_sock,
            "",
            "0",
            "",
            "0",
            self.ca_crt,
            real_bin,
        ]
        ver_cmd = [*BWRAP_BASE, "--", real_bin, "--version"]
        script = (
            f"#!{sys.executable}\n"
            "import os, sys\n"
            "if sys.argv[1:] == ['--version']:\n"
            f"    os.execvp('bwrap', {ver_cmd!r})\n"
            f"os.execvp('bwrap', {prefix!r} + sys.argv[1:])\n"
        )
        wrapper.write_text(script, encoding="utf-8")
        os.chmod(wrapper, 0o755)
        return wrapper

    def wrap_private_cmd(
        self, cmd: list[str], env: dict[str, str], state_dir: Path
    ) -> tuple[list[str], dict[str, str]]:
        """Wrap a daemon provider command so it runs offline inside `bwrap`."""
        wrapper = self._ensure_private_wrapper(cmd[0], state_dir)
        out_env = {
            k: v for k, v in env.items() if not k.startswith(_DAEMON_STRIP_PREFIXES)
        }
        out_env["TMPDIR"] = str(self.scratch / "tmp")
        return [str(wrapper), *cmd[1:]], out_env

    def provider_commands(self, state_dir: Path) -> ProviderCommands:
        """Build offline `ProviderCommands` for `PoolEngine` and adapters."""
        return ProviderCommands(
            claude=lambda h: self.wrap_private_cmd(*claude_command(h), state_dir),
            codex=lambda h: self.wrap_private_cmd(*codex_command(h), state_dir),
            agy=lambda h: self.wrap_private_cmd(*agy_command(h), state_dir),
        )


def run_oneshot(
    launcher: NetnsLauncher,
    cmd: Sequence[str],
    opts: LaunchOpts,
) -> dict[str, Any]:
    """Run one offline CLI command to completion and return process result."""
    argv, env = launcher.build_bwrap(cmd, opts)
    res = subprocess.run(
        argv,
        cwd=str(launcher.work),
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=45.0,
        check=False,
    )
    time.sleep(0.15)
    return {
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": res.stderr,
    }
