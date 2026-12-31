"""Rate limits, concurrency/revocation registry, and passive upstream cooldowns."""

from __future__ import annotations

import contextlib
import email.utils
import threading
import time
from collections import deque
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

from cliproxycli.model import Provider

_RATE_WINDOW_S = 60.0
_MAX_COOLDOWN_S = 86400.0


@dataclass(frozen=True, slots=True)
class UpstreamObservation:
    """One passive upstream HTTP status observation for account cooldown tracking."""

    account_id: str
    provider: Provider
    client_name: str
    lease_id: str
    status_code: int
    retry_after_s: float | None
    host: str
    observed_at: float
    ticket: str


def should_trigger_cooldown(status_code: int) -> bool:
    """Return whether upstream `status_code` should trigger passive cooldown."""
    return status_code in (403, 429) or 500 <= status_code <= 599


def parse_retry_after(
    headers: Sequence[tuple[bytes, bytes]], *, now: float
) -> float | None:
    """Parse RFC 9110 `Retry-After` header into positive delay seconds, if valid."""
    for name, value in headers:
        if name.lower() != b"retry-after":
            continue
        text = value.decode("latin-1").strip()
        if not text:
            return None
        if text.isascii() and text.isdigit():
            trimmed = text.lstrip("0")
            if not trimmed:
                return None
            return _MAX_COOLDOWN_S if len(trimmed) > 12 else float(int(trimmed))
        try:
            dt = email.utils.parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        delta = (dt - datetime.fromtimestamp(now, tz=UTC)).total_seconds()
        return delta if delta > 0.0 else None
    return None


class SlidingWindowRateLimiter:
    """Per-client 60-second sliding-window request rate limiter."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def allow(
        self, client_name: str, limit_per_minute: int | None
    ) -> tuple[bool, float]:
        """Consume one request slot if permitted; return `(allowed, retry_after_s)`."""
        if limit_per_minute is None:
            return True, 0.0
        if limit_per_minute <= 0:
            return False, _RATE_WINDOW_S
        with self._lock:
            now = self._clock()
            cutoff = now - _RATE_WINDOW_S
            bucket = self._buckets.setdefault(client_name, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit_per_minute:
                wait = max(1.0, bucket[0] + _RATE_WINDOW_S - now)
                return False, wait
            bucket.append(now)
            return True, 0.0


def cooldown_end(observation: UpstreamObservation, default_s: float) -> float | None:
    """Return when the cooldown that `observation` calls for ends, if it does."""
    if not should_trigger_cooldown(observation.status_code):
        return None
    wait_s = max(1.0, default_s, observation.retry_after_s or 0.0)
    return observation.observed_at + min(_MAX_COOLDOWN_S, wait_s)


@dataclass(eq=False, slots=True)
class ActiveConnection:
    """One live client/upstream tunnel, tracked for concurrency and lease changes."""

    client_name: str
    lease_id: str
    lease_epoch: int
    account_id: str
    host: str
    close_fn: Callable[[], None]
    wake_fn: Callable[[], None]
    _closed: bool = field(default=False, init=False, repr=False)

    def close(self) -> None:
        """Idempotently terminate this tunnel's underlying transports."""
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self.close_fn()

    def wake(self) -> None:
        """Make this tunnel recheck that it is still allowed, or close."""
        if not self._closed:
            with contextlib.suppress(Exception):
                self.wake_fn()


class ConnectionRegistry:
    """Tracks live proxy tunnels, enforces concurrency caps, and wakes tunnels."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._conns: set[ActiveConnection] = set()
        self._by_client: dict[str, int] = {}
        self._by_account: dict[str, int] = {}
        self._by_lease: dict[tuple[str, str, int], set[ActiveConnection]] = {}

    def try_acquire(
        self,
        conn: ActiveConnection,
        *,
        client_limit: int | None,
        account_limit: int | None,
    ) -> str | None:
        """Atomically register `conn` if within caps; return denial code or `None`."""
        with self._lock:
            if conn in self._conns:
                raise ValueError("connection is already registered")
            cli_cnt = self._by_client.get(conn.client_name, 0)
            if client_limit is not None and cli_cnt >= client_limit:
                return "client_concurrency_limited"
            acct_cnt = self._by_account.get(conn.account_id, 0)
            if account_limit is not None and acct_cnt >= account_limit:
                return "account_concurrency_limited"
            self._conns.add(conn)
            self._by_client[conn.client_name] = cli_cnt + 1
            self._by_account[conn.account_id] = acct_cnt + 1
            lease = (conn.client_name, conn.lease_id, conn.lease_epoch)
            bucket = self._by_lease.get(lease)
            if bucket is None:
                self._by_lease[lease] = {conn}
            else:
                bucket.add(conn)
            return None

    def release(self, conn: ActiveConnection) -> None:
        """Remove `conn` from active concurrency counts."""
        with self._lock:
            if conn not in self._conns:
                return
            self._conns.remove(conn)
            self._decrement(self._by_client, conn.client_name)
            self._decrement(self._by_account, conn.account_id)
            lease = (conn.client_name, conn.lease_id, conn.lease_epoch)
            bucket = self._by_lease.get(lease)
            if bucket is not None:
                bucket.discard(conn)
                if not bucket:
                    del self._by_lease[lease]

    @contextlib.contextmanager
    def reserve_client(
        self, client_name: str, *, client_limit: int | None
    ) -> Generator[bool]:
        """Hold one client concurrency slot while a connection awaits recovery."""
        with self._lock:
            cli_cnt = self._by_client.get(client_name, 0)
            acquired = client_limit is None or cli_cnt < client_limit
            if acquired:
                self._by_client[client_name] = cli_cnt + 1
        try:
            yield acquired
        finally:
            if acquired:
                with self._lock:
                    self._decrement(self._by_client, client_name)

    def active_counts(self) -> tuple[dict[str, int], dict[str, int]]:
        """Return snapshots of `(by_client, by_account)` active connection counts."""
        with self._lock:
            return dict(self._by_client), dict(self._by_account)

    def total_active(self) -> int:
        """Return total active and recovery-reserved proxy connections."""
        with self._lock:
            return sum(self._by_client.values())

    def wake_lease(self, client_name: str, lease_id: str, lease_epoch: int) -> int:
        """Make the tunnels of a lease recheck it, and return how many there are."""
        lease = (client_name, lease_id, lease_epoch)
        with self._lock:
            targets = list(self._by_lease.get(lease, ()))
        for conn in targets:
            conn.wake()
        return len(targets)

    def wake_all(self) -> int:
        """Make every active tunnel recheck its lease and the config."""
        with self._lock:
            targets = list(self._conns)
        for conn in targets:
            conn.wake()
        return len(targets)

    def close_all(self) -> None:
        """Close every active tunnel."""
        with self._lock:
            conns = list(self._conns)
        for conn in conns:
            conn.close()

    @staticmethod
    def _decrement(counts: dict[str, int], key: str) -> None:
        rem = counts.get(key, 0) - 1
        if rem > 0:
            counts[key] = rem
        else:
            counts.pop(key, None)
