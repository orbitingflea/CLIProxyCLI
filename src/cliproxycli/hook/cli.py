#!/usr/bin/env python3
"""Stdlib-only Linux CLI for `cliproxycli-hook`.

Defers `watch` (`threading`), `exec` (`subprocess`/`shutil`), `gc` (`shutil`),
`templates` (`shutil`/`fcntl`), `terminal` (`fcntl`/`sqlite3`), and `doctor`
(`shutil`/`socket`/`sqlite3`) imports so `prepare` stays fast and `watch` RSS
stays small.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any, TextIO

if not __package__:
    _SRC_ROOT = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    if _SRC_ROOT not in sys.path:
        sys.path.insert(0, _SRC_ROOT)

from cliproxycli.hook.container import PROVIDERS
from cliproxycli.hook.container_links import DEFAULT_GC_MAX_AGE_S
from cliproxycli.hook.protocol import prepare, release, run_gc
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    EXIT_USAGE,
    HookConfig,
    HookError,
    ensure_linux,
    resolve_hook_config,
    write_json_line,
)

_GLOBAL_VAL_FLAGS = {
    "--url": "url",
    "--proxy-url": "proxy_url",
    "--key-file": "key_file",
    "--containers-dir": "containers_dir",
    "--home": "home",
    "--timeout-s": "timeout_s",
}


def _read_stdin_json(in_stream: TextIO) -> dict[str, Any]:
    raw = in_stream.read()
    try:
        obj = json.loads(raw)
    except ValueError as err:
        raise HookError(EXIT_USAGE, "invalid_json_stdin") from err
    if not isinstance(obj, dict):
        raise HookError(EXIT_USAGE, "stdin_must_be_json_object")
    return obj


def _parse_global(argv: Sequence[str]) -> tuple[dict[str, str], str, list[str]]:
    opts: dict[str, str] = {}
    idx = 0
    n = len(argv)
    while idx < n and argv[idx].startswith("-"):
        flag = argv[idx]
        if flag in ("--help", "-h"):
            return opts, "help", []
        key = _GLOBAL_VAL_FLAGS.get(flag)
        if key is None or idx + 1 >= n:
            raise HookError(EXIT_USAGE, "unknown_flag", {"flag": flag.split("=", 1)[0]})
        opts[key] = argv[idx + 1]
        idx += 2
    if idx >= n:
        raise HookError(EXIT_USAGE, "missing_subcommand")
    return opts, argv[idx], list(argv[idx + 1 :])


def _cmd_gc(cfg: HookConfig, rest: list[str], out_stream: TextIO) -> int:
    max_age_s = DEFAULT_GC_MAX_AGE_S
    dry_run = False
    idx = 0
    while idx < len(rest):
        arg = rest[idx]
        if arg == "--dry-run":
            dry_run = True
            idx += 1
        elif arg == "--max-age-s" and idx + 1 < len(rest):
            try:
                max_age_s = float(rest[idx + 1])
            except ValueError as err:
                raise HookError(EXIT_USAGE, "invalid_max_age") from err
            if not math.isfinite(max_age_s) or max_age_s < 0:
                raise HookError(EXIT_USAGE, "invalid_max_age")
            idx += 2
        else:
            raise HookError(EXIT_USAGE, "unknown_flag")
    write_json_line(out_stream, run_gc(cfg, max_age_s=max_age_s, dry_run=dry_run))
    return 0


def _cmd_templates(cfg: HookConfig, rest: list[str], out_stream: TextIO) -> int:
    if not rest or rest[0] not in ("sync", "check"):
        raise HookError(
            EXIT_USAGE,
            "invalid_templates_action",
            {"expected": ["check", "sync"]},
        )
    action = rest[0]
    dry_run = False
    providers: list[str] = []
    idx = 1
    while idx < len(rest):
        arg = rest[idx]
        if arg == "--dry-run" and action == "sync":
            dry_run = True
            idx += 1
        elif arg == "--provider":
            if idx + 1 >= len(rest):
                raise HookError(EXIT_USAGE, "missing_flag_value", {"flag": arg})
            prov = rest[idx + 1]
            if prov not in PROVIDERS:
                raise HookError(
                    EXIT_USAGE, "invalid_provider", {"supported": list(PROVIDERS)}
                )
            providers.append(prov)
            idx += 2
        else:
            raise HookError(EXIT_USAGE, "unknown_flag")
    tpl_mod = importlib.import_module("cliproxycli.hook.template_sync")
    prov_arg = providers or None
    if action == "sync":
        res = tpl_mod.sync_templates(
            cfg.host_home,
            cfg.containers_root,
            providers=prov_arg,
            dry_run=dry_run,
        )
    else:
        res = tpl_mod.check_templates(
            cfg.host_home,
            cfg.containers_root,
            providers=prov_arg,
        )
    write_json_line(out_stream, res)
    return 0 if res["ok"] else 1


def _cmd_doctor(
    opts: dict[str, str],
    rest: list[str],
    out_stream: TextIO,
    env: Mapping[str, str] | None,
) -> int:
    human = False
    offline = False
    providers: list[str] = []
    idx = 0
    while idx < len(rest):
        arg = rest[idx]
        if arg in ("--help", "-h"):
            out_stream.write(
                "usage: cliproxycli-hook [GLOBAL FLAGS] doctor"
                " [--provider {claude|codex|agy}] [--offline] [--human]\n"
            )
            out_stream.flush()
            return 0
        if arg == "--human":
            human = True
            idx += 1
        elif arg == "--offline":
            offline = True
            idx += 1
        elif arg == "--provider":
            if idx + 1 >= len(rest):
                raise HookError(EXIT_USAGE, "missing_flag_value", {"flag": arg})
            prov = rest[idx + 1]
            if prov not in PROVIDERS:
                raise HookError(
                    EXIT_USAGE, "invalid_provider", {"supported": list(PROVIDERS)}
                )
            providers.append(prov)
            idx += 2
        else:
            raise HookError(EXIT_USAGE, "unknown_flag")
    doctor_mod = importlib.import_module("cliproxycli.hook.doctor")
    report = doctor_mod.run_doctor(
        opts,
        env=env,
        providers=providers or None,
        offline=offline,
    )
    if human:
        out_stream.write(doctor_mod.format_doctor_human(report))
        out_stream.flush()
    else:
        write_json_line(out_stream, report)
    return 0 if report["ok"] else 1


def _dispatch_keyed(
    cfg: HookConfig,
    sub: str,
    rest: list[str],
    streams: tuple[TextIO, TextIO, TextIO],
    env: Mapping[str, str] | None,
) -> int:
    stdin, stdout, stderr = streams
    if sub in ("prepare", "release"):
        command = prepare if sub == "prepare" else release
        write_json_line(stdout, command(cfg, _read_stdin_json(stdin)))
        return 0
    if sub == "watch":
        watch_mod = importlib.import_module("cliproxycli.hook.watch")
        return int(watch_mod.WatchRunner(cfg, out_stream=stdout).run(stdin))
    exec_mod = importlib.import_module("cliproxycli.hook.exec_cmd")
    return int(exec_mod.run_exec(cfg, rest, env, err_stream=stderr))


def _dispatch(
    opts: dict[str, str],
    sub: str,
    rest: list[str],
    streams: tuple[TextIO, TextIO, TextIO],
    env: Mapping[str, str] | None,
) -> int:
    _, stdout, _ = streams
    if sub == "help":
        stdout.write(
            "usage: cliproxycli-hook [--url URL] [--proxy-url URL|local:PORT]"
            " [--key-file FILE] [--containers-dir DIR] [--home HOME]"
            " [--timeout-s SECONDS]"
            " {prepare|watch|release|exec|gc|templates|terminal|doctor}\n"
        )
        return 0
    if sub == "doctor":
        return _cmd_doctor(opts, rest, stdout, env)
    if sub == "terminal":
        term_mod = importlib.import_module("cliproxycli.hook.terminal")
        return int(term_mod.run_terminal(opts, rest, streams, env))
    if sub in ("gc", "templates"):
        cfg = resolve_hook_config(opts, env=env, require_key=False)
        return (
            _cmd_gc(cfg, rest, stdout)
            if sub == "gc"
            else _cmd_templates(cfg, rest, stdout)
        )
    if sub not in ("prepare", "release", "watch", "exec"):
        raise HookError(EXIT_USAGE, "unknown_subcommand")
    if sub in ("prepare", "release", "watch") and rest:
        raise HookError(EXIT_USAGE, "unexpected_argument", {"subcommand": sub})
    cfg = resolve_hook_config(opts, env=env, require_key=True)
    return _dispatch_keyed(cfg, sub, rest, streams, env)


def main(
    argv: Sequence[str] | None = None,
    *,
    in_stream: TextIO | None = None,
    out_stream: TextIO | None = None,
    err_stream: TextIO | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """CLI entrypoint for `cliproxycli-hook` (Linux only)."""
    args = list(sys.argv[1:] if argv is None else argv)
    stdin = sys.stdin if in_stream is None else in_stream
    stdout = sys.stdout if out_stream is None else out_stream
    stderr = sys.stderr if err_stream is None else err_stream
    try:
        ensure_linux()
        opts, sub, rest = _parse_global(args)
        return _dispatch(opts, sub, rest, (stdin, stdout, stderr), env)
    except HookError as err:
        write_json_line(stderr, err.to_payload())
        return err.exit_code
    except (OSError, ValueError) as err:
        write_json_line(stderr, {"v": 1, "error": "hook_io_error", "detail": str(err)})
        return EXIT_DAEMON_ERROR


if __name__ == "__main__":
    sys.exit(main())
