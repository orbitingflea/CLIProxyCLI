"""Invocation parsing, persistent session discovery, and preference seeding."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import stat
import time
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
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
from cliproxycli.hook.terminal_args import Invocation, TerminalError, parse

__all__ = ["TERMINAL_ACTIVE_ENV", "Invocation", "Session", "TerminalError", "parse"]

TERMINAL_ACTIVE_ENV = "CLI_PROXY_TERMINAL_ACTIVE"

_HISTORY: dict[str, tuple[str, ...]] = {
    "codex": ("codex/sessions/**/*.jsonl", "codex/archived_sessions/**/*.jsonl"),
    "claude": ("claude/projects/*/*.jsonl",),
    "agy": ("gemini/antigravity-cli/conversations/*",),
}
_NATIVE_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$")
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
class Session:
    """One discoverable persistent conversation inside a terminal container."""

    directory: Path
    cwd: Path
    native: str
    modified: int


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
        if directory.is_symlink():
            continue
        raw_cwd = read_regular_bytes(str(directory / ".terminal-cwd"))
        if raw_cwd is None:
            continue
        cwd = Path(os.fsdecode(raw_cwd))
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
