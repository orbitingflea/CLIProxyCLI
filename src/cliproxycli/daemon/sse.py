"""Per-client async Server-Sent Events fan-out hub subscribed to `PoolEngine`."""

from __future__ import annotations

import asyncio
import hmac
import json
import threading
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from cliproxycli.config import Config
from cliproxycli.daemon.types import PoolEvent
from cliproxycli.tokens import client_with_key

if TYPE_CHECKING:
    from cliproxycli.daemon.pool import PoolEngine

_MAX_SSE_STREAMS = 64


class SseSubscription:
    """One connected async SSE stream bound to a single `client_name`."""

    def __init__(
        self,
        hub: EventHub,
        client_name: str,
        loop: asyncio.AbstractEventLoop,
        queue_size: int,
        client_key: str,
    ) -> None:
        self._hub = hub
        self.client_name = client_name
        self.client_key = client_key
        self._loop = loop
        self._lock = threading.Lock()
        self._queue: deque[bytes] | None = deque(maxlen=queue_size)
        self._ready = asyncio.Event()

    def enqueue(self, frame: bytes | None) -> bool:
        """Queue a frame synchronously, closing on overflow or explicit shutdown."""
        with self._lock:
            if self._queue is None:
                return False
            if frame is None or len(self._queue) == self._queue.maxlen:
                self._queue = None
            else:
                self._queue.append(frame)
            try:
                self._loop.call_soon_threadsafe(self._ready.set)
            except RuntimeError:
                self._queue = None
            return self._queue is not None

    async def get(self) -> bytes | None:
        """Await the next SSE frame, or `None` once the stream is closed."""
        while True:
            with self._lock:
                if self._queue is None:
                    return None
                if self._queue:
                    return self._queue.popleft()
                self._ready.clear()
            await self._ready.wait()

    def close(self) -> None:
        """Unregister this stream from its hub and wake any awaiting reader."""
        self.enqueue(None)
        self._hub.unregister(self)


class EventHub:
    """Fan-out broker isolating `PoolEvent` streams per authenticated client."""

    def __init__(self, engine: PoolEngine, *, queue_size: int = 256) -> None:
        self._engine = engine
        self._queue_size = max(1, queue_size)
        self._lock = threading.Lock()
        self._subs: list[SseSubscription] = []
        self._seq = 0
        self._closed = True
        self._unsub_cfg: Callable[[], None] | None = None
        self.open()

    def open(self) -> None:
        """Reopen this hub and re-subscribe to `PoolEngine` after `close()`."""
        with self._lock:
            if not self._closed:
                return
            self._engine.subscribe(self.publish)
            self._unsub_cfg = self._engine.subscribe_config(self.reconcile_config)
            self._closed = False

    def register(
        self,
        client_name: str,
        loop: asyncio.AbstractEventLoop,
        client_key: str,
    ) -> SseSubscription | None:
        """Register a new SSE stream for `client_name`, or `None` if rejected/full."""
        with self._lock:
            if self._closed or len(self._subs) >= _MAX_SSE_STREAMS:
                return None
            client = client_with_key(
                self._engine.config.clients, client_name, client_key
            )
            if client is None or client.role == "usage":
                return None
            sub = SseSubscription(self, client_name, loop, self._queue_size, client_key)
            self._subs.append(sub)
            return sub

    def reconcile_config(self, _old_cfg: Config, _new_cfg: Config) -> None:
        """Close open SSE streams whose client was removed, downgraded, or rotated."""
        with self._lock:
            runners = [c for c in self._engine.config.clients if c.role != "usage"]
            evict = [
                sub
                for sub in self._subs
                if client_with_key(runners, sub.client_name, sub.client_key) is None
            ]
            self._subs = [sub for sub in self._subs if sub not in evict]
        for sub in evict:
            sub.enqueue(None)

    def unregister(self, sub: SseSubscription) -> None:
        """Remove `sub` from active subscriptions if still registered."""
        with self._lock:
            self._subs = [s for s in self._subs if s is not sub]

    def stream_count(self) -> int:
        """Return the number of currently open SSE subscriptions."""
        with self._lock:
            return len(self._subs)

    def publish(self, event: PoolEvent) -> bool:
        """Serialize `event` and deliver only to authorized matching client streams."""
        with self._lock:
            if self._closed:
                return False
            with self._engine.lock:
                client = self._engine.clients_by_name.get(event.client_name)
                floor = self._engine.client_epoch_floor.get(event.client_name, 0)
                if (
                    client is None
                    or client.role == "usage"
                    or event.lease_epoch <= floor
                ):
                    return False
                req_key = client.key
            targets = [
                s
                for s in self._subs
                if s.client_name == event.client_name
                and hmac.compare_digest(s.client_key, req_key)
            ]
            if not targets:
                return False
            self._seq += 1
            frame = format_sse_event(self._seq, event)
            dropped = {sub for sub in targets if not sub.enqueue(frame)}
            if dropped:
                self._subs = [s for s in self._subs if s not in dropped]
            return len(dropped) < len(targets)

    def close(self) -> None:
        """Unsubscribe from `PoolEngine` and wake all connected SSE streams."""
        with self._lock:
            self._engine.unsubscribe(self.publish)
            if self._unsub_cfg is not None:
                self._unsub_cfg()
                self._unsub_cfg = None
            self._closed = True
            subs, self._subs = list(self._subs), []
        for sub in subs:
            sub.enqueue(None)


def format_sse_event(seq: int, event: PoolEvent) -> bytes:
    """Encode a `PoolEvent` into a UTF-8 Server-Sent Events frame."""
    name = "restart_required"
    data: dict[str, Any] = {
        "event": name,
        "lease_id": event.lease_id,
        "lease_epoch": event.lease_epoch,
        "account_id": event.account_id,
        "reason": event.reason,
        "deadline_at": event.deadline_at,
    }
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False)
    return f"id: {seq:d}\nevent: {name}\ndata: {encoded}\n\n".encode()


def connected_frame(client_name: str) -> bytes:
    """Build the initial SSE handshake frame sent immediately after headers."""
    encoded = json.dumps(
        {"client": client_name}, separators=(",", ":"), allow_nan=False
    )
    return f"event: connected\ndata: {encoded}\n\n".encode()
