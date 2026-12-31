"""Invocation parsing, persistent session discovery, and preference seeding."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import stat
import time
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Any, TextIO
from urllib.parse import unquote, urlparse

from cliproxycli.files import read_regular_bytes
from cliproxycli.hook.container_links import BY_NATIVE_DIR, LEASES_DIR
from cliproxycli.hook.link_check import (
    TEMPLATES_DIR,
    PrivatePaths,
    provider_homes,
    trace_safe_target,
)
from cliproxycli.hook.resume import find_codex_session, write_file_nofollow

TERMINAL_ACTIVE_ENV = "CLI_PROXY_TERMINAL_ACTIVE"

_HISTORY: dict[str, tuple[str, ...]] = {
    "codex": ("codex/sessions/**/*.jsonl", "codex/archived_sessions/**/*.jsonl"),
    "claude": ("claude/projects/*/*.jsonl",),
    "agy": ("gemini/antigravity-cli/conversations/*",),
}
_NATIVE_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$")
_RESUME_FLAGS = frozenset({"-r", "--resume", "--conversation", "-c", "--continue"})
_HISTORY_SUFFIXES: dict[str, tuple[str, ...]] = {
    "codex": (".jsonl",),
    "claude": (".jsonl",),
    "agy": (".db", ".pb"),
}
_ONBOARDING_FIELDS = (
    "consumerOnboardingComplete",
    "enterpriseOnboardingComplete",
    "onboardingComplete",
)


@dataclass(frozen=True)
class _CliSpec:
    value_flags: frozenset[str]
    unsupported_flags: frozenset[str]
    unsupported_commands: frozenset[str]
    isolation_flag: str = ""


def _flag_set(spec: str) -> frozenset[str]:
    return frozenset(spec.split())


_UNSUPPORTED_FLAGS = _flag_set(
    "--remote --remote-agent --server --fork-session --cloud"
    " --bg --background --hub --worktree --remote-control"
)
_COMMON_UNSUPPORTED_CMDS = frozenset({"agents", "remote-control", "mcp serve"})
_COMMON_VALUE_FLAGS = _flag_set(
    "--model --output-format --input-format --effort --settings"
)
_CLI_SPECS: dict[str, _CliSpec] = {
    "codex": _CliSpec(
        value_flags=_flag_set(
            "-c --config -m --model -p --profile -C --cd -s --sandbox"
            " -a --ask-for-approval -i --image --add-dir --enable --disable"
            " --color --output-schema -o --output-last-message"
        ),
        unsupported_flags=_UNSUPPORTED_FLAGS,
        unsupported_commands=_COMMON_UNSUPPORTED_CMDS
        | _flag_set("login logout fork cloud app-server"),
        isolation_flag="--no-daemon",
    ),
    "claude": _CliSpec(
        value_flags=_COMMON_VALUE_FLAGS
        | _flag_set(
            "--permission-mode --agent --system-prompt"
            " --append-system-prompt --add-dir --name -n"
        ),
        unsupported_flags=_UNSUPPORTED_FLAGS | _flag_set("-w --session-id --rc"),
        unsupported_commands=_COMMON_UNSUPPORTED_CMDS
        | _flag_set("auth setup-token daemon"),
    ),
    "agy": _CliSpec(
        value_flags=_COMMON_VALUE_FLAGS
        | _flag_set("-p --print --prompt --prompt-interactive -i --mode --project"),
        unsupported_flags=_UNSUPPORTED_FLAGS,
        unsupported_commands=_COMMON_UNSUPPORTED_CMDS
        | _flag_set("login logout server agentview"),
        isolation_flag="--no-server",
    ),
}


class TerminalError(Exception):
    """Controlled exit from the interactive terminal launcher."""

    def __init__(self, message: str = "", *, code: int = 1) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass
class Invocation:
    """Normalized provider CLI invocation parsed for terminal session routing."""

    args: list[str] = field(default_factory=list)
    cwd: Path | None = None
    lane: str = "long"
    model: str = ""
    resume: str = ""
    ephemeral: bool = False
    everywhere: bool = False
    include_non_interactive: bool = False
    insert_at: int = 0


@dataclass(frozen=True)
class Session:
    """One discoverable persistent conversation inside a terminal container."""

    directory: Path
    cwd: Path
    native: str
    modified: int


class _ArgParser:
    def __init__(self, provider: str, args: Sequence[str]) -> None:
        self.provider = provider
        self.codex = provider == "codex"
        self.spec = _CLI_SPECS[provider]
        self.args = args
        self.request = Invocation()
        self.words: list[str] = []
        self.idx = 0
        self.has_isolation_flag = False

    def _consume_value(self, key: str, sep: str, value: str) -> None:
        start = self.idx - 1
        if not sep:
            if self.idx == len(self.args):
                raise TerminalError(f"{key} needs a value")
            value = self.args[self.idx]
            self.idx += 1
        if key in ("-C", "--cd"):
            try:
                path = Path(value).expanduser().resolve()
                if path.is_dir():
                    self.request.cwd = path
                    return
            except OSError:
                path = Path(value)
            raise TerminalError(f"Working directory unavailable: {str(path)!r}")
        if key in ("-m", "--model"):
            self.request.model = value
        self.request.args.extend(self.args[start : self.idx])

    def _consume_resume(self, key: str, sep: str, value: str) -> None:
        if self.request.resume:
            raise TerminalError("Choose one conversation to resume")
        if key in ("-c", "--continue"):
            self.request.resume = "last"
            return
        if (
            not sep
            and self.idx < len(self.args)
            and not self.args[self.idx].startswith("-")
        ):
            value = self.args[self.idx]
            self.idx += 1
        self.request.resume = value or "pick"

    def _handle_flag(self, arg: str) -> bool:
        key, sep, value = arg.partition("=")
        if self.codex and arg[:2] in ("-C", "-m") and len(arg) > 2:
            key, sep, value = arg[:2], "=", arg[2:].removeprefix("=")
        req = self.request
        if not self.codex and key in ("-p", "--print", "--prompt"):
            req.lane = "call"
        if key in self.spec.value_flags:
            self._consume_value(key, sep, value)
            return True
        if key in self.spec.unsupported_flags:
            raise TerminalError(f"{key} is unsupported for local terminal sessions")
        if (self.provider, arg) in (
            ("codex", "--ephemeral"),
            ("claude", "--no-session-persistence"),
        ):
            req.ephemeral = True
        elif self.codex and arg == "--include-non-interactive":
            req.include_non_interactive = True
        if arg == "--all" and (req.resume or self.words == ["conversations", "list"]):
            req.everywhere = True
            return True
        if self.codex and arg == "--last" and req.resume:
            if req.resume != "pick":
                raise TerminalError("Choose one conversation to resume")
            req.resume, req.insert_at = "last", len(req.args)
            return True
        if not self.codex and key in _RESUME_FLAGS:
            self._consume_resume(key, sep, value)
            return True
        return False

    def run(self) -> Invocation:
        req = self.request
        while self.idx < len(self.args):
            arg = self.args[self.idx]
            self.idx += 1
            if arg == "--":
                if self.codex and req.resume == "pick" and self.idx < len(self.args):
                    req.resume, req.insert_at = self.args[self.idx], len(req.args)
                    self.idx += 1
                req.args.extend(["--", *self.args[self.idx :]])
                break
            if self._handle_flag(arg):
                continue
            if self.spec.isolation_flag and arg == self.spec.isolation_flag:
                self.has_isolation_flag = True
            if not arg.startswith("-"):
                if (
                    self.codex
                    and self.words in ([], ["exec"], ["e"])
                    and arg == "resume"
                ):
                    req.resume = "pick"
                elif self.codex and req.resume == "pick":
                    req.resume, req.insert_at = arg, len(req.args)
                    continue
                elif (
                    not (self.provider == "claude" and req.lane == "call")
                    and (cmd := " ".join([*self.words, arg]))
                    in self.spec.unsupported_commands
                ):
                    raise TerminalError(
                        f"{cmd} is unsupported for local terminal sessions"
                    )
                elif self.codex and not self.words and arg in ("exec", "e", "review"):
                    req.lane = "call"
                self.words.append(arg)
            req.args.append(arg)
        return self._finalize()

    def _finalize(self) -> Invocation:
        req = self.request
        if self.codex and req.resume == "pick":
            req.insert_at = req.args.index("--") if "--" in req.args else len(req.args)
        if self.provider == "agy" and self.words == ["conversations", "list"]:
            req.resume = "list"
        if (
            self.spec.isolation_flag
            and not self.has_isolation_flag
            and not (self.provider == "agy" and self.words[:1] == ["acp"])
        ):
            req.args.insert(0, self.spec.isolation_flag)
            if self.codex:
                req.insert_at += 1
        return req


def parse(provider: str, args: Sequence[str]) -> Invocation:
    """Parse provider CLI arguments into a terminal session routing request."""
    return _ArgParser(provider, args).run()


def _read_settings(path: Path, *, follow_symlinks: bool = False) -> dict[str, Any]:
    raw = read_regular_bytes(str(path), follow_symlinks=follow_symlinks)
    with contextlib.suppress(ValueError):
        if raw is not None and isinstance(value := json.loads(raw), dict):
            return value
    return {}


def _jsonl_dicts(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as stream:
        for line in stream:
            with contextlib.suppress(ValueError):
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row


def _is_codex_subagent(path: Path) -> bool:
    with path.open("rb") as stream:
        header = stream.readline()
    try:
        source = json.loads(header)["payload"]["source"]
    except (ValueError, TypeError, KeyError):
        return False
    return isinstance(source, dict) and "subagent" in source


def _transcript_mtime(path: Path, provider: str) -> int | None:
    if path.suffix not in _HISTORY_SUFFIXES[provider]:
        return None
    try:
        if path.resolve() != path:
            return None
        info = path.stat()
        if (
            not stat.S_ISREG(info.st_mode)
            or not info.st_size
            or (provider == "codex" and _is_codex_subagent(path))
        ):
            return None
        return info.st_mtime_ns
    except (OSError, RuntimeError, ValueError):
        return None


def history(
    directory: Path, provider: str, native_id: str | None = None
) -> dict[str, int]:
    """Map native conversation IDs under `directory` to latest mtime_ns."""
    if native_id is not None and not _NATIVE_ID.fullmatch(native_id):
        return {}
    found: dict[str, int] = {}
    for path in chain.from_iterable(directory.glob(p) for p in _HISTORY[provider]):
        native = path.stem[-36:] if provider == "codex" else path.stem
        if (
            native == native_id
            if native_id is not None
            else _NATIVE_ID.fullmatch(native)
        ) and (mtime := _transcript_mtime(path, provider)) is not None:
            found[native] = max(mtime, found.get(native, 0))
    return found


def _sessions(
    root: Path,
    provider: str,
    only: Path | None = None,
    *,
    native_id: str | None = None,
) -> list[Session]:
    """List the conversations of `provider`, or those that ran in folder `only`."""
    if native_id is not None and not _NATIVE_ID.fullmatch(native_id):
        return []
    rows: list[Session] = []
    for directory in root.glob(f"term-{provider}-*"):
        marker = directory / ".terminal-cwd"
        if directory.is_symlink() or marker.is_symlink() or not marker.is_file():
            continue
        cwd = Path(os.fsdecode(marker.read_bytes()))
        if cwd.is_absolute() and only in (None, cwd):
            rows += (
                Session(directory, cwd, native, modified)
                for native, modified in history(directory, provider, native_id).items()
            )
    return sorted(rows, key=lambda row: (row.modified, row.native), reverse=True)


def _query_agy_summary(db: Path, native: str, column: str) -> str:
    if db.resolve() != db or not db.is_file():
        return ""
    with (
        contextlib.suppress(OSError, sqlite3.Error),
        closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0)) as con,
    ):
        item = con.execute(
            f"select {column} from conversation_summaries where conversation_id=?",
            (native,),
        ).fetchone()
        if item and isinstance(item[0], str):
            return item[0]
    return ""


def _title(row: Session, provider: str) -> str:
    if provider == "agy":
        return _query_agy_summary(
            row.directory / "gemini/antigravity-cli/conversation_summaries.db",
            row.native,
            "title",
        )
    name, key, label = (
        ("codex/session_index.jsonl", "id", "thread_name")
        if provider == "codex"
        else ("claude/history.jsonl", "sessionId", "display")
    )
    path = row.directory / name
    with contextlib.suppress(OSError):
        if path.resolve() == path:
            titles = [
                data[label]
                for data in _jsonl_dicts(path)
                if data.get(key) == row.native and isinstance(data.get(label), str)
            ]
            if titles:
                return titles[-1 if provider == "codex" else 0]
    return ""


def choose(
    root: Path,
    provider: str,
    request: Invocation,
    *,
    in_stream: TextIO,
    out_stream: TextIO,
) -> Session | None:
    """Resolve the target session for resume/list/pick requests."""
    if request.resume not in ("last", "pick", "list"):
        matches = _sessions(root, provider, native_id=request.resume)
        if len(matches) > 1:
            raise TerminalError("Ambiguous terminal session ID")
        return matches[0] if matches else None
    rows = _sessions(
        root, provider, None if request.everywhere else request.cwd or Path.cwd()
    )
    if (
        request.resume == "last"
        and request.lane == "long"
        and not request.include_non_interactive
    ):
        rows = [
            row
            for row in rows
            if not row.directory.name.startswith(f"term-{provider}-call-")
            and not os.path.lexists(row.directory / ".terminal-call")
        ]
    if not rows:
        raise TerminalError(
            "" if request.resume == "list" else "No matching terminal sessions",
            code=0 if request.resume == "list" else 1,
        )
    if request.resume == "last":
        return rows[0]
    show_title = out_stream.isatty()
    for index, row in enumerate(rows, 1):
        date = time.strftime("%Y-%m-%d %H:%M", time.localtime(row.modified / 1e9))
        raw_label = _title(row, provider)[:72] if show_title else ""
        label = "".join(ch if ch.isprintable() else " " for ch in raw_label)
        line = f"{index:3}  {date}  {row.native}  {str(row.cwd)!r}  {label}"
        out_stream.write(line.rstrip() + "\n")
    out_stream.flush()
    if request.resume == "list" or not in_stream.isatty():
        raise TerminalError(code=0)
    out_stream.write("Session number (Enter to cancel): ")
    out_stream.flush()
    raw = in_stream.readline()
    if raw == "":
        raise EOFError
    choice = raw.strip()
    if not choice:
        raise TerminalError(code=0)
    if not choice.isdecimal() or not 1 <= int(choice) <= len(rows):
        raise TerminalError("Invalid session number")
    return rows[int(choice) - 1]


def _agy_workspace_cwd(source: Path, native: str) -> Path:
    raw = _query_agy_summary(
        source / "antigravity-cli/conversation_summaries.db", native, "workspace_uris"
    )
    with contextlib.suppress(ValueError):
        uris = json.loads(raw) if raw else []
        for uri in uris if isinstance(uris, list) else ():
            if not isinstance(uri, str):
                continue
            parsed = urlparse(uri)
            if parsed.scheme == "file" and parsed.netloc in ("", "localhost"):
                candidate = unquote(parsed.path)
                if os.path.isabs(candidate) and os.path.isdir(candidate):
                    return Path(candidate)
    return Path.cwd()


def legacy_cwd(home: Path, root: Path, provider: str, native: str) -> Path:
    """Find one unclaimed transcript and recover its recorded working directory."""
    if not _NATIVE_ID.fullmatch(native) or os.path.lexists(
        root / BY_NATIVE_DIR / provider / native
    ):
        raise TerminalError("Unknown terminal session ID")
    folder, pattern = _HISTORY[provider][0].split("/", 1)
    source = home.resolve() / ("." + folder)
    if provider == "codex":
        relative = find_codex_session(str(source), native)
        candidates = [source / relative] if relative else []
    else:
        candidates = sorted(source.glob(f"{pattern.rsplit('/', 1)[0]}/{native}.*"))
    path = next(
        (p for p in candidates if _transcript_mtime(p, provider) is not None),
        None,
    )
    if path is None:
        raise TerminalError("Unknown terminal session ID")
    if provider == "agy":
        return _agy_workspace_cwd(source, native)
    for row in _jsonl_dicts(path):
        item = row.get("payload") if provider == "codex" else row
        cwd = item.get("cwd") if isinstance(item, dict) else None
        if isinstance(cwd, str) and os.path.isabs(cwd):
            return Path(cwd)
    return Path.cwd()


def seed_preferences(
    home: Path, root: Path, provider: str, directory: Path, cwd: Path
) -> None:
    """Seed minimal confirmed first-run preferences into a new terminal session."""
    if provider == "codex":
        return
    if provider == "claude":
        previous = _sessions(root, provider, cwd)
        doc = (
            _read_settings(previous[0].directory / "claude/.claude.json")
            if previous
            else _read_settings(home / ".claude.json", follow_symlinks=True)
        )
        projects = doc.get("projects")
        project = projects.get(str(cwd)) if isinstance(projects, dict) else None
        if isinstance(project, dict) and project.get("hasTrustDialogAccepted") is True:
            payload = json.dumps(
                {"projects": {str(cwd): {"hasTrustDialogAccepted": True}}}
            ).encode()
            write_file_nofollow(directory, "claude/.claude.json", payload)
        return
    cli = "gemini/antigravity-cli"
    forbidden = PrivatePaths.covering(
        {str(root / LEASES_DIR), *provider_homes(str(home))}, str(root)
    )
    trace = trace_safe_target(
        str(root / TEMPLATES_DIR / cli / "settings.json"), forbidden
    )
    if trace is not None and (data := read_regular_bytes(trace[0])) is not None:
        write_file_nofollow(directory, f"{cli}/settings.json", data)
    sources = [
        *((r.directory / cli, False) for r in _sessions(root, provider)),
        (home / f".{cli}", True),
    ]
    for source, follow in sources:
        state = _read_settings(source / "cache/onboarding.json", follow_symlinks=follow)
        if state.get("onboardingComplete") is True:
            prefs = {
                k: state[k]
                for k in _ONBOARDING_FIELDS
                if isinstance(state.get(k), bool)
            }
            write_file_nofollow(
                directory, f"{cli}/cache/onboarding.json", json.dumps(prefs).encode()
            )
            break
