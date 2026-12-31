"""Optional standalone interactive terminal launcher for `cliproxycli-hook`."""

from __future__ import annotations

import contextlib
import fcntl
import os
import shlex
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from cliproxycli.files import atomic_write_bytes
from cliproxycli.hook.container import PROVIDERS, mark_ephemeral
from cliproxycli.hook.exec_cmd import provider_env, run_exec
from cliproxycli.hook.resume import write_file_nofollow
from cliproxycli.hook.state import (
    EXIT_USAGE,
    HookConfig,
    HookError,
    resolve_hook_config,
    write_json_line,
)
from cliproxycli.hook.terminal_sessions import (
    TERMINAL_ACTIVE_ENV,
    Invocation,
    Session,
    TerminalError,
    choose,
    history,
    legacy_cwd,
    parse,
    seed_preferences,
)

SNIPPET_REL = Path(".config/cliproxycli/terminal.bashrc")
BASHRC_SOURCE_LINE = (
    b'if [[ $- == *i* ]]; then source "$HOME/.config/cliproxycli/terminal.bashrc"; fi'
)
_USAGE = (
    "usage: cliproxycli-hook [GLOBAL FLAGS] terminal "
    "{codex|claude|agy} [CLI ARGS...]\n"
    "       cliproxycli-hook [GLOBAL FLAGS] terminal "
    "{init [--hook-bin CMD]|install [--bashrc PATH] [--hook-bin CMD]"
    "|uninstall [--bashrc PATH]}\n"
)


def _write_if_changed(path: Path, data: bytes, *, mode: int | None = None) -> None:
    if path.exists():
        st_mode = path.stat().st_mode & 0o777
        if path.read_bytes() == data:
            if mode is not None and st_mode != mode:
                path.chmod(mode)
            return
        mode = st_mode if mode is None else mode
    atomic_write_bytes(str(path), data, mode=0o600 if mode is None else mode)


def _render_bashrc(hook_bin: str = "cliproxycli-hook") -> str:
    if not hook_bin or "\n" in hook_bin or "\r" in hook_bin:
        raise HookError(EXIT_USAGE, "invalid_field", {"field": "hook_bin"})
    cmd = shlex.quote(hook_bin)
    return (
        f"if [[ $- == *i* && -z ${{{TERMINAL_ACTIVE_ENV}:-}} ]]; then\n"
        f'  codex()  {{ {cmd} terminal codex "$@"; }}\n'
        f'  claude() {{ {cmd} terminal claude "$@"; }}\n'
        f'  agy()    {{ {cmd} terminal agy "$@"; }}\n'
        f"fi\n"
    )


def _configure_terminal(
    home: Path,
    *,
    install: bool,
    bashrc: Path | None = None,
    hook_bin: str = "cliproxycli-hook",
) -> dict[str, Any]:
    snippet = home / SNIPPET_REL
    if install:
        snippet.parent.parent.mkdir(parents=True, exist_ok=True)
        snippet.parent.mkdir(mode=0o700, exist_ok=True)
        _write_if_changed(snippet, _render_bashrc(hook_bin).encode("utf-8"), mode=0o600)
    else:
        snippet.unlink(missing_ok=True)
    rc = (bashrc.expanduser() if bashrc is not None else home / ".bashrc").resolve()
    if install or rc.exists():
        if install:
            rc.parent.mkdir(parents=True, exist_ok=True)
        original = rc.read_bytes() if rc.exists() else b""
        updated, kept = bytearray(), False
        for row in original.splitlines(keepends=True):
            if row.rstrip(b"\r\n") == BASHRC_SOURCE_LINE:
                if not install or kept:
                    continue
                kept = True
            updated.extend(row)
        if install and not kept:
            if updated and not updated.endswith(b"\n"):
                updated.extend(b"\n")
            updated.extend(BASHRC_SOURCE_LINE + b"\n")
        if bytes(updated) != original:
            _write_if_changed(rc, bytes(updated))
    return {"v": 1, "installed": install, "bashrc": str(rc), "snippet": str(snippet)}


def _parse_setup_flags(
    rest: list[str], *, allow_bashrc: bool, allow_hook_bin: bool
) -> tuple[Path | None, str]:
    bashrc: Path | None = None
    hook_bin = "cliproxycli-hook"
    idx = 0
    while idx < len(rest):
        arg = rest[idx]
        if (arg == "--bashrc" and allow_bashrc) or (
            arg == "--hook-bin" and allow_hook_bin
        ):
            if idx + 1 >= len(rest):
                raise HookError(EXIT_USAGE, "missing_flag_value", {"flag": arg})
            if arg == "--bashrc":
                bashrc = Path(rest[idx + 1])
            else:
                hook_bin = rest[idx + 1]
            idx += 2
        else:
            raise HookError(EXIT_USAGE, "unknown_flag")
    return bashrc, hook_bin


def _acquire_dir_lock(directory: Path) -> int:
    lock = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as err:
        os.close(lock)
        raise TerminalError(
            "This session is still running. Close it before resuming."
        ) from err
    except BaseException:
        os.close(lock)
        raise
    return lock


def _prepare_persistent_dir(
    root: Path, provider: str, request: Invocation, row: Session | None
) -> tuple[Path, int, bool]:
    if row is not None:
        return row.directory, _acquire_dir_lock(row.directory), False
    if request.resume:
        directory = root / f"term-{provider}-import-{request.resume}"
    else:
        prefix = "call-" if request.lane == "call" else ""
        directory = root / f"term-{provider}-{prefix}{uuid.uuid4().hex}"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.mkdir(directory, 0o700)
        created = True
    except FileExistsError:
        if not request.resume:
            raise
        created = False
    return directory, _acquire_dir_lock(directory), created


def _sync_import_lane(directory: Path, lock: int, lane: str) -> None:
    if lane == "call":
        write_file_nofollow(directory, ".terminal-call", b"")
    else:
        with contextlib.suppress(FileNotFoundError, IsADirectoryError):
            os.unlink(".terminal-call", dir_fd=lock)


@dataclass(frozen=True)
class _Launcher:
    opts: Mapping[str, str]
    provider: str
    home: Path
    root: Path
    env: Mapping[str, str] | None
    streams: tuple[TextIO, TextIO, TextIO]

    def _run(
        self, cfg: HookConfig, exec_args: list[str], child_env: Mapping[str, str]
    ) -> int:
        return run_exec(
            cfg, exec_args, child_env, err_stream=self.streams[2], require_import=True
        )

    def launch(self, args: Sequence[str]) -> int:
        stdin, stdout, _ = self.streams
        if list(args) in (["--help"], ["-h"], ["--version"], ["-V"]) or (
            self.provider == "claude" and list(args) == ["-v"]
        ):
            os.execvpe(
                self.provider,
                [self.provider, *args],
                provider_env(self.provider, self.env),
            )
        request = parse(self.provider, args)
        if request.ephemeral and request.resume:
            raise TerminalError("Cannot resume a terminal session in temporary mode")
        row = (
            choose(
                self.root, self.provider, request, in_stream=stdin, out_stream=stdout
            )
            if request.resume
            else None
        )
        original = (
            row.cwd
            if row
            else (
                legacy_cwd(self.home, self.root, self.provider, request.resume)
                if request.resume
                else Path.cwd()
            )
        )
        cwd = request.cwd or original
        if not cwd.is_dir():
            raise TerminalError(f"Working directory unavailable: {str(cwd)!r}")
        child_env = {
            **(os.environ if self.env is None else self.env),
            TERMINAL_ACTIVE_ENV: "1",
        }
        exec_args = ["--lane", request.lane, "--cwd", str(cwd)]
        if request.model:
            exec_args.extend(["--model", request.model])
        cfg = resolve_hook_config(
            {**self.opts, "containers_dir": str(self.root)},
            env=self.env,
            require_key=True,
        )
        if request.ephemeral:
            return self._run(
                cfg, [*exec_args, "--", self.provider, *request.args], child_env
            )
        if row is None and request.resume:
            exec_args.extend(["--resume", request.resume])
        directory, lock, created = _prepare_persistent_dir(
            self.root, self.provider, request, row
        )
        try:
            if request.resume:
                native = row.native if row else request.resume
                resume = [native] if self.provider == "codex" else ["-r", native]
                request.args[request.insert_at : request.insert_at] = resume
            marker = directory / ".terminal-cwd"
            if (
                not row
                and request.resume
                and os.path.lexists(marker)
                and request.resume in history(directory, self.provider)
            ):
                raise TerminalError(
                    "This session was just imported. Retry to resume it."
                )
            if not row and request.resume:
                _sync_import_lane(directory, lock, request.lane)
            if not row and not os.path.lexists(marker):
                if created:
                    mark_ephemeral(str(directory))
                seed_preferences(self.home, self.root, self.provider, directory, cwd)
                write_file_nofollow(
                    directory,
                    ".terminal-cwd",
                    os.fsencode(original if request.resume else cwd),
                )
            exec_args.extend(
                ["--session-id", directory.name, "--", self.provider, *request.args]
            )
            return self._run(cfg, exec_args, child_env)
        finally:
            os.close(lock)


def _run_setup_action(
    opts: Mapping[str, str],
    action: str,
    tail: list[str],
    out_stream: TextIO,
    env: Mapping[str, str] | None,
) -> int:
    if action in ("--help", "-h"):
        out_stream.write(_USAGE)
    elif action == "init":
        _, hook_bin = _parse_setup_flags(tail, allow_bashrc=False, allow_hook_bin=True)
        out_stream.write(_render_bashrc(hook_bin))
    else:
        bashrc, hook_bin = _parse_setup_flags(
            tail, allow_bashrc=True, allow_hook_bin=action == "install"
        )
        cfg = resolve_hook_config(opts, env=env, require_key=False)
        res = _configure_terminal(
            Path(cfg.host_home),
            install=action == "install",
            bashrc=bashrc,
            hook_bin=hook_bin,
        )
        write_json_line(out_stream, res)
        return 0
    out_stream.flush()
    return 0


def run_terminal(
    opts: Mapping[str, str],
    rest: list[str],
    streams: tuple[TextIO, TextIO, TextIO],
    env: Mapping[str, str] | None,
) -> int:
    """Dispatch `cliproxycli-hook terminal` sub-actions."""
    _, stdout, stderr = streams
    action, tail = (rest[0] if rest else ""), rest[1:]
    if action in ("--help", "-h", "init", "install", "uninstall"):
        return _run_setup_action(opts, action, tail, stdout, env)
    if action not in PROVIDERS:
        raise HookError(
            EXIT_USAGE,
            "invalid_terminal_action",
            {"expected": [*PROVIDERS, "init", "install", "uninstall"]},
        )
    base_cfg = resolve_hook_config(opts, env=env, require_key=False)
    launcher = _Launcher(
        opts=opts,
        provider=action,
        home=Path(base_cfg.host_home),
        root=Path(base_cfg.containers_root).resolve(),
        env=env,
        streams=streams,
    )
    try:
        return launcher.launch(tail)
    except TerminalError as exc:
        if exc.message:
            stderr.write(exc.message + "\n")
            stderr.flush()
        return exc.code
    except (KeyboardInterrupt, EOFError):
        return 130
