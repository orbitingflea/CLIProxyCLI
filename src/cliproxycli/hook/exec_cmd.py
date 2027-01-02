"""Explicit single-launch command wrapper (`cliproxycli-hook exec`)."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any, TextIO

from cliproxycli.hook.container import PROVIDERS
from cliproxycli.hook.lease_store import LeaseOwner, leases_lock
from cliproxycli.hook.protocol import prepare, release_lease
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    EXIT_USAGE,
    HookConfig,
    HookError,
    ensure_linux,
    resolve_path,
)
from cliproxycli.hook.watch import WatchRunner

_EXEC_VAL_FLAGS = {
    "--provider": "provider",
    "--lane": "lane",
    "--model": "model",
    "--session-id": "session_id",
    "--resume": "resume",
    "--cwd": "cwd",
}
_DROPPED_ENV_PREFIXES: dict[str, tuple[str, ...]] = {
    "claude": ("ANTHROPIC_", "CLAUDE"),
    "codex": ("CODEX_", "OPENAI_"),
    "agy": (
        "GEMINI_API_KEY",
        "GEMINI_HOME",
        "AGY_ADC_AUTH",
        "ANTIGRAVITY_CLI_TOKEN_FILE",
        "GOOGLE_APPLICATION_CREDENTIALS",
    ),
}
_PROXY_ENV_KEYS = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "all_proxy",
        "SSL_CERT_FILE",
    }
)


def _parse_exec_args(rest: list[str]) -> tuple[dict[str, Any], list[str]]:
    opts: dict[str, Any] = {"lane": "call", "keep": False}
    idx = 0
    while idx < len(rest):
        arg = rest[idx]
        if arg == "--":
            return opts, rest[idx + 1 :]
        if arg == "--keep":
            opts["keep"] = True
            idx += 1
            continue
        key = _EXEC_VAL_FLAGS.get(arg)
        if key is not None:
            if idx + 1 >= len(rest):
                raise HookError(EXIT_USAGE, "missing_flag_value", {"flag": arg})
            opts[key] = rest[idx + 1]
            idx += 2
            continue
        if arg.startswith("-"):
            raise HookError(EXIT_USAGE, "unknown_flag")
        return opts, rest[idx:]
    return opts, []


def _build_bwrap_argv(
    bwrap: str,
    mounts: Sequence[Mapping[str, Any]],
    cmd: Sequence[str],
    host_home: str,
) -> list[str]:
    """Build a single-layer host `bwrap` argv overlaying `mounts` onto `/`."""
    prefix = host_home.rstrip(os.sep) + os.sep
    real_home = os.path.realpath(host_home)
    argv = [bwrap, "--die-with-parent", "--dev-bind", "/", "/"]
    for mount in mounts:
        flag = "--bind" if mount.get("rw", False) else "--ro-bind"
        dst = str(mount["dst"])
        if dst.startswith(prefix):
            dst = os.path.join(real_home, dst[len(prefix) :])
        argv.extend((flag, str(mount["src"]), dst))
    argv.append("--")
    argv.extend(cmd)
    return argv


_FORWARDED_SIGNALS: tuple[signal.Signals, ...] = (
    signal.SIGINT,
    signal.SIGTERM,
    signal.SIGHUP,
)


def _wait_forwarding_signals(proc: subprocess.Popen[bytes]) -> int:
    def _forward(signum: int, frame: object) -> None:
        del frame
        if proc.poll() is None:
            proc.send_signal(signum)

    with contextlib.ExitStack() as stack:
        for sig in _FORWARDED_SIGNALS:
            prev = signal.getsignal(sig)
            if prev == signal.SIG_IGN:
                continue
            signal.signal(sig, _forward)
            stack.callback(signal.signal, sig, prev)
        rc = proc.wait()
        return 128 - rc if rc < 0 else rc


_PROVIDER_BIN_PREFIXES: dict[str, tuple[str, ...]] = {
    "claude": ("claude",),
    "codex": ("codex",),
    "agy": ("agy", "antigravity"),
}
_WRAPPER_HINT = (
    "place wrappers outside `cliproxycli-hook exec` or use `cliproxycli-hook prepare`"
)


def _is_provider_bin(executable: str, provider: str) -> bool:
    """Return whether `executable` names a direct or renamed `provider` binary."""
    base = os.path.basename(executable).lower()
    return any(
        base == prefix
        or (base.startswith(prefix) and base[len(prefix)] in "-_.0123456789")
        for prefix in _PROVIDER_BIN_PREFIXES[provider]
    )


def _resolve_exec_target(cmd: Sequence[str], explicit_provider: str | None) -> str:
    """Validate `cmd[0]` and return its provider, failing closed on wrappers."""
    if not cmd:
        raise HookError(EXIT_USAGE, "missing_exec_command")
    if explicit_provider is None:
        base = os.path.basename(cmd[0])
        if base in PROVIDERS:
            return base
        raise HookError(
            EXIT_USAGE,
            "unknown_provider",
            {"detail": f"pass `--provider` for renamed binaries, or {_WRAPPER_HINT}"},
        )
    if explicit_provider not in PROVIDERS:
        raise HookError(EXIT_USAGE, "unknown_provider", {"supported": list(PROVIDERS)})
    if not _is_provider_bin(cmd[0], explicit_provider):
        raise HookError(
            EXIT_USAGE,
            "unsupported_exec_command",
            {"provider": explicit_provider, "detail": _WRAPPER_HINT},
        )
    return explicit_provider


def _command_kind(cmd: Sequence[str], provider: str) -> str:
    if provider == "agy" and len(cmd) >= 2 and cmd[1] == "acp":
        return "acp"
    return "cli"


def _merge_extra_args(cmd: Sequence[str], extra_args: Sequence[str]) -> list[str]:
    cmd_list = list(cmd)
    if "--" in cmd_list[1:]:
        idx = cmd_list.index("--", 1)
        return [*cmd_list[:idx], *extra_args, *cmd_list[idx:]]
    return [*cmd_list, *extra_args]


def provider_env(
    provider: str, env: Mapping[str, str] | None, *, drop_proxy: bool = False
) -> dict[str, str]:
    dropped = (*_DROPPED_ENV_PREFIXES[provider], "CLIPROXYCLI_")
    return {
        k: v
        for k, v in (os.environ if env is None else env).items()
        if not k.startswith(dropped) and (not drop_proxy or k not in _PROXY_ENV_KEYS)
    }


def run_exec(
    cfg: HookConfig,
    rest: list[str],
    env: Mapping[str, str] | None,
    *,
    err_stream: TextIO = sys.stderr,
    require_import: bool = False,
) -> int:
    """Prepare a container, run `<cmd>` directly or in `bwrap`, and release."""
    ensure_linux()
    opts, cmd = _parse_exec_args(rest)
    provider = _resolve_exec_target(cmd, opts.get("provider"))
    command_kind = _command_kind(cmd, provider)
    session_id = opts.get("session_id") or f"borrow-{os.urandom(6).hex()}"
    ephemeral = not bool(opts["keep"] or opts.get("session_id"))
    cwd = resolve_path(opts["cwd"]) if opts.get("cwd") else os.getcwd()
    child_env = dict(os.environ if env is None else env)
    bwrap = None
    if provider == "agy" and command_kind == "cli":
        bwrap = shutil.which("bwrap", path=child_env.get("PATH"))
        if not bwrap:
            raise HookError(EXIT_USAGE, "bwrap_not_found")
    prep = prepare(
        cfg,
        {
            "v": 1,
            "session_id": session_id,
            "provider": provider,
            "lane": opts["lane"],
            "model": opts.get("model"),
            "cwd": cwd,
            "mode": "host",
            "command_kind": command_kind,
            "ephemeral": ephemeral,
            "resume_id": opts.get("resume"),
            "require_import": require_import,
        },
    )
    proc: subprocess.Popen[bytes] | None = None
    watcher = WatchRunner(cfg, out_stream=err_stream)
    owner = None
    try:
        child_env = provider_env(provider, child_env, drop_proxy=True)
        child_env["HOME"] = cfg.host_home
        child_env.update(prep["env"])
        launch_cmd = _merge_extra_args(cmd, prep["extra_args"])
        argv = (
            _build_bwrap_argv(bwrap, prep["mounts"], launch_cmd, cfg.host_home)
            if bwrap
            else launch_cmd
        )
        owner, restarts = watcher.track(prep)
        if owner is None or restarts:
            raise HookError(EXIT_DAEMON_ERROR, "restart_required")
        with leases_lock(cfg.containers_root) as directory:
            owner.record(directory, provider=provider)
            proc = subprocess.Popen(argv, env=child_env, cwd=cwd)
        watcher.start()
        return _wait_forwarding_signals(proc)
    finally:
        watcher.stop(timeout=2.0)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        with contextlib.suppress(HookError, OSError):
            release_lease(
                cfg, owner or LeaseOwner(prep["lease_id"], prep["lease_epoch"], None)
            )
