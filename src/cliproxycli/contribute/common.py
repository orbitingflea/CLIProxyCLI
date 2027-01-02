"""Shared domain types, file helpers, and TOML/process utilities."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
import tomllib
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal
from urllib.parse import parse_qs

from cliproxycli.contribute.settings import Settings
from cliproxycli.model import Provider

LOG = logging.getLogger("cliproxycli.contribute")

ANSI_RE = re.compile(rb"\x1b\[[0-9;]*[A-Za-z]")
_STATE_RE = re.compile(r"[A-Za-z0-9_-]{8,512}")

ContributionPhase = Literal[
    "saved",
    "configured",
    "active",
    "restart-failed",
    "relogin-adopting",
    "relogin-pending",
    "refresh-failed",
    "relogin",
    "failed",
]


@dataclass(frozen=True, slots=True)
class AccountIdentity:
    """Validated non-secret identity extracted from a completed provider login.

    `older_uuid` is the wider name that older audit rows of this login have.
    """

    provider: Provider
    account_uuid: str
    account_email: str
    name_seed: str
    plan_tier: str
    older_uuid: str | None = None

    def recorded_uuid(self, uuid: str, email: str) -> str:
        """Return who an audit row means; only its email proves an older name."""
        if email and (uuid, email) == (self.older_uuid, self.account_email):
            return self.account_uuid
        return uuid


@dataclass(frozen=True, slots=True, repr=False)
class LoginFiles:
    credentials: tuple[Path, bytes]
    metadata: tuple[Path, bytes] | None = None


def error_text(err: BaseException) -> str:
    """Format an exception safely without quoting undecodable secret bytes."""
    if isinstance(err, UnicodeError):
        return type(err).__name__
    return f"{type(err).__name__}: {err}"


def private_dir(path: Path) -> None:
    """Ensure `path` is a non-symlink directory with mode 0700."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.is_symlink():
        raise ValueError("symlink directory")
    path.chmod(0o700)


def remove_except(folder: Path, *keep: str) -> None:
    """Delete all entries of `folder` not named in `keep`; follow no symlinks."""
    for entry in list(folder.iterdir()):
        if entry.name in keep:
            continue
        if entry.is_symlink() or not entry.is_dir():
            entry.unlink()
        else:
            shutil.rmtree(entry)


def oauth_state(query: dict[str, list[str]]) -> str | None:
    """Return the state of an authorization `query` that uses a code with S256."""
    state = query.get("state", [])
    challenge = query.get("code_challenge", [])
    if (
        query.get("response_type") != ["code"]
        or query.get("code_challenge_method") != ["S256"]
        or len(challenge) != 1
        or not challenge[0]
        or len(state) != 1
        or not _STATE_RE.fullmatch(state[0])
    ):
        return None
    return state[0]


def callback_code(query: str, state: str) -> str | None:
    """Return the code of a successful callback `query` for this `state`."""
    fields = parse_qs(query, keep_blank_values=True)
    states, codes = fields.get("state", []), fields.get("code", [])
    if "error" in fields or len(states) != 1 or len(codes) != 1:
        return None
    if not secrets.compare_digest(states[0].encode(), state.encode()):
        return None
    return codes[0]


class LoginProcess(ABC):
    """One provider login subprocess in its own disposable private home."""

    provider: ClassVar[Provider]
    failure: ClassVar[str]

    stdin: ClassVar[int] = subprocess.PIPE
    stderr: ClassVar[int] = subprocess.STDOUT

    def __init__(self, settings: Settings, home: Path) -> None:
        private_dir(home)
        self.url = ""
        self.error = "login unavailable"
        self.home = home
        self.ready = threading.Event()
        self._stop_lock = threading.RLock()
        argv, env = self._command(settings, home)
        try:
            self.process = subprocess.Popen(
                argv,
                cwd=home,
                env=env,
                stdin=self.stdin,
                stdout=subprocess.PIPE,
                stderr=self.stderr,
                start_new_session=True,
            )
        except BaseException:
            self._cleanup_command()
            raise
        self.reader = threading.Thread(target=self.drain, daemon=True)
        self.reader.start()

    def _cleanup_command(self) -> None:
        return None

    @abstractmethod
    def _command(
        self, settings: Settings, home: Path
    ) -> tuple[list[str], dict[str, str]]:
        """Prepare the private `home` and return the login argv and environment."""

    @abstractmethod
    def _scan(self, clean: bytes, at_eof: bool) -> bool: ...

    def drain(self) -> None:
        buffer = b""
        assert self.process.stdout is not None
        while chunk := os.read(self.process.stdout.fileno(), 4096):
            if self.ready.is_set():
                continue
            buffer = (buffer + chunk)[-65536:]
            if self._scan(ANSI_RE.sub(b"", buffer), at_eof=False):
                self.ready.set()
                buffer = b""
        if buffer:
            self._scan(ANSI_RE.sub(b"", buffer), at_eof=True)
        self.ready.set()

    def authorize(self) -> str:
        """Return the authorization URL once the process has printed it."""
        if not self.ready.wait(25) or not self.url:
            self.stop()
            raise RuntimeError(self.error)
        return self.url

    def _kill_group_and_reap(self) -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()

    def exited(self, timeout: int = 0) -> bool:
        end = time.monotonic() + timeout
        flags = os.WEXITED | os.WNOHANG | os.WNOWAIT
        while True:
            with self._stop_lock:
                if self.process.returncode is not None:
                    return True
                if os.waitid(os.P_PID, self.process.pid, flags) is not None:
                    self._kill_group_and_reap()
                    return True
            if time.monotonic() >= end:
                return False
            time.sleep(0.05)

    def stop(self) -> None:
        with self._stop_lock:
            proc = self.process
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                if not self.exited(3):
                    self._kill_group_and_reap()
            self.reader.join(timeout=2)
            for stream in (proc.stdout, proc.stdin):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()

    def finish(self) -> None:
        """Stop the process and require that it had ended with exit code 0."""
        self.stop()
        if self.process.returncode != 0:
            raise RuntimeError("login failed")


class CodeLogin(LoginProcess):
    """A login that ends when the user brings back a code or callback URL."""

    failure = "Code expired or wrong. Start again."
    link: ClassVar[re.Pattern[bytes]]
    state = ""

    @abstractmethod
    def _use_link(self, link: bytes) -> bool:
        """Set `url` and `state` from a complete `link`, or return False to skip it."""

    @abstractmethod
    def accepts(self, value: str) -> bool:
        """Return whether `value` is a well-formed answer to this login's link."""

    def _scan(self, clean: bytes, at_eof: bool) -> bool:
        return any(
            self._use_link(match.group())
            for match in self.link.finditer(clean)
            if at_eof or match.end() < len(clean)
        )

    def _send(self, value: str) -> None:
        assert self.process.stdin is not None
        with self.process.stdin as stream:
            stream.write((value + "\n").encode())
        if not self.exited(120):
            raise RuntimeError("login failed")

    def submit(self, value: str) -> None:
        """Give `value` to the login process and wait for exit 0."""
        try:
            if not self.accepts(value):
                raise ValueError("invalid code or state")
            self._send(value)
        except OSError:
            raise RuntimeError("login failed") from None
        finally:
            self.stop()
        self.finish()


def account_id(name_seed: str, used_ids: Iterable[str], accounts_dir: Path) -> str:
    """Derive a unique slug account ID from `name_seed`, skipping collisions."""
    base = re.sub(r"[^a-z0-9-]+", "-", name_seed.split("@", 1)[0].lower()).strip("-")
    base = base or "account"
    used = set(used_ids)
    chosen, suffix = base, 2
    while chosen in used or os.path.lexists(accounts_dir / chosen):
        chosen = f"{base}-{suffix}"
        suffix += 1
    return chosen


_TOML_TOKENS = re.compile(
    r"#[^\n]*|"
    r'"""(?:[^"\\]|\\.|"(?!""))*"{3,5}|'
    r"'''.*?'{3,5}|"
    r'"(?:[^"\\]|\\.)*"|'
    r"'[^']*'|"
    r"[\[\]{}\n]",
    re.DOTALL,
)


def _root_assignments(text: str) -> Iterable[tuple[int, int]]:
    start = depth = 0
    for token in _TOML_TOKENS.finditer(text + "\n"):
        char = token[0][0]
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "\n" and depth == 0:
            if text[start : token.start()].lstrip().startswith("["):
                return
            yield start, token.end()
            start = token.end()


def expandable_accounts(original: bytes) -> bytes:
    """Convert an inline `accounts = [...]` declaration to `[[accounts]]` tables."""
    text = original.decode("utf-8")
    for start, end in _root_assignments(text):
        declaration = text[start:end]
        raw = tomllib.loads(declaration)
        if "accounts" not in raw:
            continue
        archived = "".join(
            "# " + line for line in declaration.splitlines(keepends=True)
        )
        tables = ""
        for account in raw["accounts"]:
            tables += "\n[[accounts]]\n"
            for key, value in account.items():
                rendered = json.dumps(value, ensure_ascii=False)
                tables += f"{key} = {rendered}\n"
        return (text[:start] + archived + text[end:] + tables).encode()
    return original


def account_stanza(pool_id: str, provider: Provider, home: Path) -> bytes:
    """Render one native CLIProxyCLI `[[accounts]]` TOML stanza."""
    return (
        f"\n[[accounts]]\n"
        f"id = {json.dumps(pool_id)}\n"
        f"provider = {json.dumps(provider)}\n"
        f"home = {json.dumps(str(home), ensure_ascii=False)}\n"
    ).encode()
