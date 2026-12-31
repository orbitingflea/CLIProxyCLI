"""Claude Code's `proper-lockfile` locks around its account files."""

from __future__ import annotations

import contextlib
import os
import stat
import time
from collections.abc import Callable

CREDENTIALS_STALENESS_S = 60.0
CONFIG_STALENESS_S = 10.0
DEFAULT_LOCK_TIMEOUT_S = 9.0

_HeldLock = tuple[str, int, os.stat_result, float, float]


def claude_lock_dirs(real_config_dir: str) -> tuple[tuple[str, float], ...]:
    """Return Claude Code's three `(lock_dir, staleness_s)` tuples in order.

    The caller resolves links in `real_config_dir`, as Claude Code does.
    """
    return (
        (os.path.join(real_config_dir, ".oauth_refresh.lock"), CREDENTIALS_STALENESS_S),
        (real_config_dir + ".lock", CREDENTIALS_STALENESS_S),
        (os.path.join(real_config_dir, ".claude.json.lock"), CONFIG_STALENESS_S),
    )


def _is_ours(lock_dir: str, ours: os.stat_result) -> bool:
    try:
        st = os.lstat(lock_dir)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and os.path.samestat(st, ours)


def _try_reclaim_stale(lock_dir: str, staleness_s: float) -> bool:
    try:
        st = os.lstat(lock_dir)
    except OSError:
        return False
    if not stat.S_ISDIR(st.st_mode) or time.time() - st.st_mtime < staleness_s:
        return False
    try:
        os.rmdir(lock_dir)
    except OSError:
        return False
    return True


def _acquire_one(lock_dir: str, timeout_s: float, staleness_s: float) -> _HeldLock:
    start = time.monotonic()
    while True:
        try:
            os.mkdir(lock_dir)
            break
        except FileExistsError:
            if _try_reclaim_stale(lock_dir, staleness_s):
                continue
        if time.monotonic() - start > timeout_s:
            raise TimeoutError(f"timed out waiting for Claude lock: {lock_dir}")
        time.sleep(0.05 + (os.urandom(1)[0] / 255.0) * 0.05)
    try:
        fd = os.open(lock_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as err:
        raise OSError(f"Claude lock lost during acquire: {lock_dir}") from err
    return (lock_dir, fd, os.fstat(fd), time.monotonic(), staleness_s)


class ClaudeCredLocks:
    """Context manager holding Claude Code's three `proper-lockfile` dirs."""

    def __init__(
        self,
        real_config_dir: str,
        *,
        timeout_s: float = DEFAULT_LOCK_TIMEOUT_S,
    ) -> None:
        self._specs = claude_lock_dirs(real_config_dir)
        self._timeout_s = timeout_s
        self._held: list[_HeldLock] = []

    def check(self) -> None:
        """Verify all locks are still owned by this process and not near stale."""
        now = time.monotonic()
        for lock_dir, _fd, ours, acquired, staleness_s in self._held:
            if now - acquired >= staleness_s / 2.0:
                raise OSError(f"Claude lock expired: {lock_dir}")
            if not _is_ours(lock_dir, ours):
                raise OSError(f"Claude lock lost: {lock_dir}")

    def close(self) -> None:
        """Release held locks in reverse order only if still owned by us."""
        held, self._held = self._held, []
        for lock_dir, fd, ours, _acquired, _staleness in reversed(held):
            with contextlib.suppress(OSError):
                if _is_ours(lock_dir, ours):
                    os.rmdir(lock_dir)
            with contextlib.suppress(OSError):
                os.close(fd)

    def __enter__(self) -> Callable[[], None]:
        try:
            for lock_dir, staleness_s in self._specs:
                self._held.append(_acquire_one(lock_dir, self._timeout_s, staleness_s))
            self.check()
        except BaseException:
            self.close()
            raise
        return self.check

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()
