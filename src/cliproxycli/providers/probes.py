"""Fixed-interval hello probe scheduler and ephemeral probe workspaces."""

from __future__ import annotations

import contextlib
import logging
import os
import random
import tempfile
import threading
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass

from cliproxycli.files import (
    atomic_write_bytes,
    format_os_error,
    read_regular_bytes,
)
from cliproxycli.providers.base import Outcome
from cliproxycli.providers.login_files import parse_agy_token

_LOG = logging.getLogger("cliproxycli.probes")
_AGY_TOKEN_NAME = "antigravity-oauth-token"
_AGY_INIT_FILES = ("installation_id", "jetski_state.pbtxt")
_AGY_CACHE_FILES = (
    ("cache", "default_project_id.txt"),
    ("cache", "onboarding.json"),
)


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """One finished probe result for target `key`."""

    key: str
    at: float
    outcome: Outcome
    why: str | None = None
    model: str | None = None


@dataclass(frozen=True, slots=True)
class ProbeTarget:
    """One schedulable hello-probe target."""

    key: str
    run: Callable[[], ProbeResult]


@dataclass(slots=True)
class ProbeSetup:
    """Fixed-interval probe timing with bounded random jitter."""

    interval_s: float = 1800.0
    jitter_s: float = 120.0


class ProbeScheduler:
    """Runs at most one background hello probe at a time across pool targets."""

    def __init__(
        self, setup: ProbeSetup, logger: logging.Logger, label: str = "account"
    ) -> None:
        self.setup = setup
        self.log = logger
        self.label = label
        self.started_at: dict[str, float] = {}
        self.jitter: dict[str, float] = {}
        self.base: dict[str, float] = {}
        self.done: list[ProbeResult] = []
        self.thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def due(self, key: str, now: float) -> float:
        """Return Unix timestamp when `key` is next due for a probe."""
        seen = self.started_at.get(key, self.base.get(key))
        if seen is None:
            return now
        return seen + self.setup.interval_s + self.jitter.get(key, 0.0)

    def next_due(self, targets: Sequence[ProbeTarget], now: float) -> float | None:
        """Return when `step` has something to do next, or None if it never has."""
        thread = self.thread
        if thread is not None and thread.is_alive():
            return now + 1.0
        with self._lock:
            has_done = bool(self.done)
        if has_done:
            return now
        return min((self.due(tgt.key, now) for tgt in targets), default=None)

    def step(self, targets: Sequence[ProbeTarget], now: float) -> None:
        """Collect finished probe results and launch the earliest due target."""
        cfg = self.setup
        active = {tgt.key for tgt in targets}
        running = self.thread is not None and self.thread.is_alive()
        with self._lock:
            done, self.done = self.done, []
        span = min(cfg.jitter_s, cfg.interval_s / 2.0)
        for res in done:
            if res.key in active:
                self.started_at.setdefault(res.key, res.at)
                self.jitter[res.key] = random.uniform(-span, span)
            self.log.info(
                "%s %s: probe %s (model=%s, %.0fs ago, %s)",
                self.label,
                res.key,
                res.outcome,
                res.model,
                now - res.at,
                res.why,
            )
        for store in (self.base, self.started_at, self.jitter):
            for stale in [key for key in store if key not in active]:
                del store[stale]
        if targets and not self.base:
            count = len(targets)
            for idx, tgt in enumerate(targets):
                self.base[tgt.key] = now - cfg.interval_s + idx * cfg.interval_s / count
        else:
            for tgt in targets:
                self.base.setdefault(tgt.key, now - cfg.interval_s)
        if running:
            return
        due_list = [
            (self.due(tgt.key, now), idx, tgt) for idx, tgt in enumerate(targets)
        ]
        due_list = [item for item in due_list if item[0] <= now]
        if not due_list:
            return
        chosen = min(due_list, key=lambda d: (d[0], d[1]))[2]
        self.started_at[chosen.key] = now
        self.thread = threading.Thread(
            target=self._run,
            args=(chosen,),
            name=f"cliproxycli-probe-{chosen.key}",
            daemon=True,
        )
        self.thread.start()

    def _run(self, target: ProbeTarget) -> None:
        try:
            result = target.run()
        except Exception as err:
            self.log.warning(
                "%s %s: probe raised %s",
                self.label,
                target.key,
                type(err).__name__,
                exc_info=True,
            )
            return
        with self._lock:
            self.done.append(result)


@dataclass(frozen=True, slots=True)
class _AgyStage:
    src_gemini: str
    src_cli: str
    dst_cli: str
    orig_token: bytes | None
    had_init: dict[str, bool]


def _write_private_file(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def _has_agy_login(data: bytes) -> bool:
    try:
        return bool(parse_agy_token(data).refresh)
    except ValueError:
        return False


def _stage_agy_home(agy_home: str, alias: str) -> _AgyStage:
    src_gemini = os.path.join(agy_home, ".gemini")
    src_cli = os.path.join(src_gemini, "antigravity-cli")
    dst_gemini = os.path.join(alias, ".gemini")
    dst_cli = os.path.join(dst_gemini, "antigravity-cli")
    os.mkdir(dst_gemini, 0o700)
    os.mkdir(dst_cli, 0o700)
    orig_token: bytes | None = None
    had_init: dict[str, bool] = {}
    if not os.path.islink(src_gemini) and not os.path.islink(src_cli):
        orig_token = read_regular_bytes(
            os.path.join(src_cli, _AGY_TOKEN_NAME), follow_symlinks=True
        )
        if orig_token is not None:
            _write_private_file(os.path.join(dst_cli, _AGY_TOKEN_NAME), orig_token)
        for name in _AGY_INIT_FILES:
            data = read_regular_bytes(os.path.join(src_cli, name))
            had_init[name] = data is not None
            if data is not None:
                _write_private_file(os.path.join(dst_cli, name), data)
        if not os.path.islink(os.path.join(src_cli, "cache")):
            for rel in _AGY_CACHE_FILES:
                data = read_regular_bytes(os.path.join(src_cli, *rel))
                if data is not None:
                    _write_private_file(os.path.join(dst_cli, *rel), data)
        builtin_src = os.path.join(src_cli, "builtin")
        if os.path.isdir(builtin_src) and not os.path.islink(builtin_src):
            os.symlink(builtin_src, os.path.join(dst_cli, "builtin"))
    return _AgyStage(src_gemini, src_cli, dst_cli, orig_token, had_init)


def _read_stage_bytes(dst_cli: str, name: str) -> bytes | None:
    try:
        return read_regular_bytes(os.path.join(dst_cli, name))
    except OSError as err:
        _LOG.warning("agy probe sync failed for %s: %s", name, format_os_error(err))
        return None


def _sync_agy_home(stage: _AgyStage) -> None:
    if os.path.islink(stage.src_gemini) or os.path.islink(stage.src_cli):
        return
    new_tok = _read_stage_bytes(stage.dst_cli, _AGY_TOKEN_NAME)
    if (
        stage.orig_token is not None
        and new_tok is not None
        and new_tok != stage.orig_token
        and _has_agy_login(new_tok)
    ):
        _sync_file(stage.src_cli, _AGY_TOKEN_NAME, new_tok)
    for name, existed in stage.had_init.items():
        if existed:
            continue
        created = _read_stage_bytes(stage.dst_cli, name)
        if created:
            _sync_file(stage.src_cli, name, created)


def _sync_file(src_cli: str, name: str, data: bytes) -> None:
    dst = os.path.join(src_cli, name)
    if os.path.islink(dst):
        return
    try:
        os.makedirs(src_cli, mode=0o700, exist_ok=True)
        atomic_write_bytes(dst, data, fsync=True)
    except OSError as err:
        _LOG.warning("agy probe sync failed for %s: %s", name, format_os_error(err))


@contextlib.contextmanager
def probe_workspace(
    *, agy_home: str | None = None
) -> Generator[tuple[str, str | None], None, None]:
    """Create an isolated temporary `(cwd, alias_home)` directory for one probe."""
    with tempfile.TemporaryDirectory(prefix="cliproxycli-probe-") as root:
        os.chmod(root, 0o700)
        cwd = os.path.join(root, "work")
        os.mkdir(cwd, 0o700)
        alias: str | None = None
        stage: _AgyStage | None = None
        if agy_home is not None:
            alias = os.path.join(root, "home")
            os.mkdir(alias, 0o700)
            stage = _stage_agy_home(agy_home, alias)
        try:
            yield cwd, alias
        finally:
            if stage is not None:
                _sync_agy_home(stage)
