"""Secret-free daily JSONL quota history recorder and range-query reader."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import stat
from collections import deque
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cliproxycli._validate import DAY_S
from cliproxycli.config import AccountConfig, HistoryConfig
from cliproxycli.daemon.pool_state import visible_accounts_locked
from cliproxycli.model import (
    Provider,
    QuotaWindows,
    UsageSnapshot,
    VisibilityScope,
    WindowUsage,
)
from cliproxycli.providers.base import token_hash

if TYPE_CHECKING:
    from cliproxycli.daemon.pool import PoolEngine

_LOG = logging.getLogger("cliproxycli.daemon.quota_history")

QUOTA_HISTORY_DIR = "quota-history"
_MAX_DAY_BYTES = 64 * 1024 * 1024
DEFAULT_HISTORY_WINDOW_S = float(DAY_S)
DEFAULT_HISTORY_LIMIT = 2000
MAX_HISTORY_LIMIT = 10000
_TS_RESOLUTION_S = 0.1
_ROW_TS = re.compile(rb'\{"ts": ?(\d+\.\d+),')
_KNOWN_AGY_FAMILIES = frozenset({"gemini", "3p", "agy"})
_SAFE_FAMILY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")


@dataclass(frozen=True, slots=True)
class HistoryQuery:
    """Validated query parameters for secret-free quota history reads."""

    since: float
    until: float
    provider: Provider | None = None
    account_id: str | None = None
    step_s: float = 0.0
    limit: int = DEFAULT_HISTORY_LIMIT


def _pack_win(win: WindowUsage | None) -> list[float | None] | None:
    if win is None:
        return None
    reset = round(win.reset_at, 1) if win.reset_at is not None else None
    return [round(win.used_fraction, 6), reset]


def _finite_float(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise TypeError("value must be a finite number")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError("value must be finite")
    return val


def _unpack_win(raw: Any) -> dict[str, float | None] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) != 2:
        raise TypeError("window must be a 2-element list")
    return {
        "used_fraction": _finite_float(raw[0]),
        "reset_at": None if raw[1] is None else _finite_float(raw[1]),
    }


def _parse_row_ts(line: bytes) -> tuple[float, Any]:
    if match := _ROW_TS.match(line):
        ts = float(match[1])
        if not math.isfinite(ts):
            raise ValueError("timestamp must be finite")
        return ts, None
    row = json.loads(line)
    return _finite_float(row["ts"]), row


def _pack_windows(qw: QuotaWindows) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if (w5 := _pack_win(qw.five_hour)) is not None:
        out["w5"] = w5
    if (w7 := _pack_win(qw.seven_day)) is not None:
        out["w7"] = w7
    return out


def _unpack_windows(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise TypeError("windows must be a mapping")
    return {
        "five_hour": _unpack_win(raw.get("w5")),
        "seven_day": _unpack_win(raw.get("w7")),
    }


def _allowed_family(provider: Provider, fam: str) -> bool:
    if provider == "agy":
        return fam in _KNOWN_AGY_FAMILIES
    return _SAFE_FAMILY_RE.fullmatch(fam) is not None


def _home_key(home: str) -> str:
    return token_hash(os.path.realpath(home))


def _pack_account(acct: AccountConfig, snap: UsageSnapshot) -> dict[str, Any]:
    spec = acct.spec
    rec: dict[str, Any] = {
        "id": spec.id,
        "p": spec.provider,
        "h": snap.health,
        "hk": _home_key(acct.home),
    }
    if spec.disabled:
        rec["d"] = True
    rec.update(_pack_windows(snap.windows))
    if snap.families:
        fams = {
            fam: packed
            for fam, qw in sorted(snap.families.items())
            if _allowed_family(spec.provider, fam) and (packed := _pack_windows(qw))
        }
        if fams:
            rec["f"] = fams
    return rec


def _unpack_account(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise TypeError("account must be a mapping")
    aid, provider, health = raw["id"], raw["p"], raw["h"]
    if not (
        isinstance(aid, str) and isinstance(provider, str) and isinstance(health, str)
    ):
        raise TypeError("account fields must be strings")
    fams = raw.get("f", {})
    if not isinstance(fams, Mapping):
        raise TypeError("families must be a mapping")
    return {
        "id": aid,
        "provider": provider,
        "health": health,
        "disabled": "d" in raw,
        "windows": _unpack_windows(raw),
        "families": {fam: _unpack_windows(w) for fam, w in fams.items()},
    }


class QuotaHistoryStore:
    """Daily JSONL quota history with one writer thread and any number of readers."""

    def __init__(self, state_dir: str | os.PathLike[str]) -> None:
        self._dir = Path(state_dir) / QUOTA_HISTORY_DIR
        self._last_recorded_at: float | None = None
        self._pruned: tuple[str, int] | None = None

    def next_due_at(self, now: float, cfg: HistoryConfig) -> float | None:
        """Return next timestamp when a history snapshot is due, or `None`."""
        if not cfg.enabled:
            return None
        if self._last_recorded_at is None or now < self._last_recorded_at:
            return now
        return self._last_recorded_at + cfg.interval_s

    def record(self, engine: PoolEngine, now: float) -> bool:
        """Append one secret-free row about every account of `engine` if one is due."""
        with engine.lock:
            cfg = engine.cfg.history
            due = self.next_due_at(now, cfg)
            if due is None or now < due or not engine.accounts:
                return False
            seen = [(a, engine.snapshots[aid]) for aid, a in engine.accounts.items()]
        ts = round(now, 1)
        row = {
            "ts": ts,
            "accounts": [_pack_account(acct, snap) for acct, snap in seen],
        }
        day = datetime.fromtimestamp(ts, tz=UTC).date().isoformat()
        retention = day, cfg.retention_days
        if retention != self._pruned:
            self._prune(ts - cfg.retention_days * DAY_S)
            self._pruned = retention
        try:
            line = json.dumps(row, separators=(",", ":"), allow_nan=False)
            if not self._append(day, line):
                return False
        except (OSError, ValueError) as err:
            _LOG.warning("quota history append failed: %s", err)
            return False
        self._last_recorded_at = now
        return True

    def query(
        self,
        spec: HistoryQuery,
        *,
        allowed_accounts: Collection[tuple[str, str, str]] | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return the newest `spec.limit` matching points, and whether more match."""
        if allowed_accounts is not None:
            allowed_accounts = {
                (aid, provider, home_key)
                for aid, provider, home_key in allowed_accounts
                if spec.provider in (None, provider) and spec.account_id in (None, aid)
            }
            if not allowed_accounts:
                return [], False
        needles = _query_needles(spec, allowed_accounts)
        points: list[dict[str, Any]] = []
        last_step: float | None = None
        for day_start, path in self._day_files():
            if day_start > spec.until or day_start + DAY_S < spec.since:
                continue
            for line in _newest_lines(path):
                # A long chart uses few of the rows, so read the time first and
                # parse only the rows that can become a point.
                try:
                    ts, row = _parse_row_ts(line)
                    if not spec.since <= ts <= spec.until:
                        continue
                    step = ts // spec.step_s if spec.step_s > _TS_RESOLUTION_S else ts
                    if step == last_step:
                        continue
                    raw_accounts = _row_accounts(line, row, needles)
                    if raw_accounts is None:
                        continue
                except (ValueError, LookupError, TypeError, OverflowError):
                    continue
                accounts = _matching_accounts(raw_accounts, spec, allowed_accounts)
                if not accounts:
                    continue
                if len(points) == spec.limit:
                    return points[::-1], True
                points.append({"ts": ts, "accounts": accounts})
                last_step = step
        return points[::-1], False

    def _day_files(self) -> list[tuple[float, Path]]:
        """Return each day's start time and file, newest first."""
        files: list[tuple[float, Path]] = []
        for path in sorted(self._dir.glob("????-??-??.jsonl"), reverse=True):
            try:
                day_start = datetime.fromisoformat(f"{path.stem}T00:00Z").timestamp()
            except ValueError:
                continue
            files.append((day_start, path))
        return files

    def _append(self, day: str, line: str) -> bool:
        self._dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self._dir / f"{day}.jsonl"
        with open(path, "a+b", buffering=0, opener=_open_day) as stream:
            size = stream.tell()
            data = f"{line}\n".encode()
            if size and os.pread(stream.fileno(), 1, size - 1) != b"\n":
                data = b"\n" + data
            if size + len(data) > _MAX_DAY_BYTES:
                return False
            os.fchmod(stream.fileno(), 0o600)
            return stream.write(data) == len(data)

    def _prune(self, keep_since: float) -> None:
        for day_start, path in self._day_files():
            if day_start + DAY_S <= keep_since:
                try:
                    path.unlink(missing_ok=True)
                except OSError as err:
                    _LOG.warning("quota history prune failed for %s: %s", path, err)


def _ascii_json_needle(val: str) -> bytes | None:
    if "/" in val:
        return None
    try:
        return json.dumps(val, ensure_ascii=False).encode("ascii")
    except UnicodeEncodeError:
        return None


def _query_needles(
    spec: HistoryQuery,
    allowed_accounts: Collection[tuple[str, str, str]] | None,
) -> tuple[bytes, ...]:
    vals: list[str] = []
    if allowed_accounts is not None:
        home_keys = {hk for _, _, hk in allowed_accounts}
        if len(home_keys) == 1:
            vals.append(next(iter(home_keys)))
    if spec.account_id is not None:
        vals.append(spec.account_id)
    if spec.provider is not None:
        vals.append(spec.provider)
    needles: list[bytes] = []
    for val in vals:
        needle = _ascii_json_needle(val)
        if needle is not None and needle not in needles:
            needles.append(needle)
    return tuple(needles)


def _line_may_match(line: bytes, needles: tuple[bytes, ...]) -> bool:
    for needle in needles:
        if needle not in line:
            return (b"\\" in line and b"\\u" in line) or b"\x00" in line
    return True


def _row_accounts(
    line: bytes, row: Any, needles: tuple[bytes, ...]
) -> list[Any] | None:
    if row is None:
        if needles and not _line_may_match(line, needles):
            return None
        row = json.loads(line)
    raw_accounts = row["accounts"]
    return raw_accounts if isinstance(raw_accounts, list) else None


def _matching_accounts(
    raw_accounts: list[Any],
    spec: HistoryQuery,
    allowed: Collection[tuple[str, str, str]] | None,
) -> list[dict[str, Any]]:
    accounts = []
    for raw in raw_accounts:
        try:
            aid, prov = raw["id"], raw["p"]
            if spec.provider not in (None, prov) or spec.account_id not in (None, aid):
                continue
            if allowed is not None and (aid, prov, raw.get("hk")) not in allowed:
                continue
            accounts.append(_unpack_account(raw))
        except (ValueError, LookupError, TypeError, OverflowError):
            continue
    return accounts


def _open_day(path: str, flags: int) -> int:
    fd = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise OSError("quota history must be a regular file")
    return fd


def _newest_lines(path: Path) -> Iterator[bytes]:
    try:
        with open(path, "rb", opener=_open_day) as stream:
            end = os.fstat(stream.fileno()).st_size
            if not 0 < end <= _MAX_DAY_BYTES:
                return
            tail: deque[bytes] = deque()
            while end:
                start = max(0, end - 65536)
                chunk = os.pread(stream.fileno(), end - start, start)
                if len(chunk) != end - start:
                    return
                lines = chunk.split(b"\n")
                tail.appendleft(lines.pop())
                if lines:
                    if line := b"".join(tail):
                        yield line
                    yield from reversed(lines[1:])
                    tail.clear()
                    tail.append(lines[0])
                end = start
            if line := b"".join(tail):
                yield line
    except OSError as err:
        _LOG.warning("quota history read failed for %s: %s", path, err)


def scoped_history_accounts(
    engine: PoolEngine, client_name: str, client_key: str
) -> tuple[set[tuple[str, str, str]], VisibilityScope] | None:
    """Verify `client_key` and return visible `(id, provider, home_key)` and scope."""
    with engine.lock:
        scoped = visible_accounts_locked(engine, client_name, client_key)
    if scoped is None:
        return None
    accts, scope = scoped
    return {(a.spec.id, a.spec.provider, _home_key(a.home)) for a in accts}, scope
