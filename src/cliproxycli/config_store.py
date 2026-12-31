"""Thread-safe atomic fail-closed hot-reload holder for CLIProxyCLI `Config`."""

from __future__ import annotations

import logging
import os
import threading
from collections import deque
from collections.abc import Callable, Generator, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from typing import Protocol

from cliproxycli.config import Config, load_config
from cliproxycli.programs import Program, ProgramError

_logger = logging.getLogger(__name__)
_PROGRAM = Program("cliproxycli-config-reload", "CLIPROXYCLI_CONFIG_RELOAD_BIN")


@dataclass(frozen=True, slots=True)
class _ProxySlot:
    index: int
    generation: int


class ProxyListener(Protocol):
    """A proxy listener that changes only when the reload state orders it."""

    def apply_proxy(self, cfg: Config) -> None:
        """Keep the listener and follow `cfg` from now on."""


def _flag(value: bool) -> str:
    return "yes" if value else "no"


def _obey(listener: ProxyListener, order: str, cfg: Config) -> None:
    match order:
        case "apply":
            listener.apply_proxy(cfg)
        case "keep" | "none":
            pass
        case _:
            raise ProgramError(f"no proxy order {order!r}")


class _ReloadCore:
    def __init__(self) -> None:
        self._program = _PROGRAM.start()

    def check(self) -> None:
        self._program.check()

    def _ask(self, *words: object) -> str:
        return self._program.ask("\t".join(map(str, words)))

    def register_pool(self) -> None:
        self._ask("register_pool")

    def add_proxy(self) -> _ProxySlot:
        index, generation = self._ask("add_proxy").split("\t")
        return _ProxySlot(int(index), int(generation))

    def boot_proxy(self, slot: _ProxySlot) -> None:
        self._ask("boot_proxy", slot.index, slot.generation)

    def remove_proxy(self, slot: _ProxySlot) -> None:
        self._ask("remove_proxy", slot.index, slot.generation)

    def begin(self, version: int, changed: bool) -> int:
        return int(self._ask("begin", version, _flag(changed)))

    def prepare_proxy(self, tx: int, slot: _ProxySlot, want: bool) -> str:
        return self._ask("prepare_proxy", tx, slot.index, slot.generation, _flag(want))

    def commit(self, tx: int) -> tuple[int, int, list[str]]:
        version, seq, *orders = self._ask("commit", tx).split("\t")
        return int(version), int(seq), orders

    def abort(self, tx: int) -> list[str]:
        return self._ask("abort", tx).split("\t")

    def publish_notice(self, seq: int) -> None:
        self._ask("publish_notice", seq)

    def take_notice(self) -> int | None:
        reply = self._ask("take_notice")
        return None if reply == "none" else int(reply)

    def finish_notice(self, seq: int) -> None:
        self._ask("finish_notice", seq)


ConfigListener = Callable[[Config, Config], None]
Notice = Callable[[], object]
type Commit[T] = Callable[[ExitStack, list[Notice]], T]
type Installer[T] = Callable[[Config], Commit[T]]


class ConfigStore:
    """Thread-safe holder for atomic fail-closed hot reloads of `Config`.

    Every pool and proxy listener that uses this configuration joins the store,
    and the store alone starts reloads. The reload program decides when a new
    configuration takes effect and what each proxy listener does.
    """

    def __init__(
        self,
        path: str | os.PathLike[str] | None,
        config: Config,
        *,
        listen: str | None = None,
        port: int | None = None,
    ) -> None:
        self._path = None if path is None else os.path.expanduser(os.fspath(path))
        self._listen_override = listen
        self._port_override = port
        self._config = config
        self._version = 1
        self._lock = threading.RLock()
        self.reload_lock = threading.RLock()
        self._core = _ReloadCore()
        self._installers: list[Installer[object]] = []
        self._proxies: dict[_ProxySlot, ProxyListener] = {}
        self._notice_lock = threading.Lock()
        self._pending_notices: dict[int, deque[Notice]] = {}
        self._interrupted_seq: int | None = None

    @classmethod
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        listen: str | None = None,
        port: int | None = None,
    ) -> ConfigStore:
        """Load and validate `path` into a new `ConfigStore`."""
        expanded = os.path.expanduser(os.fspath(path))
        cfg = load_config(expanded, listen=listen, port=port)
        return cls(expanded, cfg, listen=listen, port=port)

    @property
    def path(self) -> str:
        """Expanded filesystem path to the tracked `config.toml` file."""
        if self._path is None:
            raise ValueError("there is no config file to reload")
        return self._path

    @property
    def current(self) -> Config:
        """Current validated immutable `Config` snapshot."""
        with self._lock:
            return self._config

    @property
    def version(self) -> int:
        """Monotonic counter incremented each time a reload changes `current`."""
        with self._lock:
            return self._version

    def check(self) -> None:
        """Raise `ProgramError` if the resident reload helper has exited."""
        self._core.check()

    @contextmanager
    def joining(self, install: Installer[object]) -> Generator[Config]:
        """Build a pool from the current config, then reload it with the others.

        No reload can start before the pool has joined.
        """
        with self.reload_lock:
            self._core.register_pool()
            yield self.current
            self._installers.append(install)

    def leave(self, install: Installer[object]) -> None:
        """Stop reloading the pool that joined with `install`."""
        with self.reload_lock, suppress(ValueError):
            self._installers.remove(install)

    def add_proxy(self, listener: ProxyListener) -> Callable[[], None]:
        """Reload `listener` from now on; return a callback that removes it."""
        with self.reload_lock:
            slot = self._core.add_proxy()
            self._core.boot_proxy(slot)
            self._proxies[slot] = listener

        def remove() -> None:
            with self.reload_lock:
                try:
                    self._core.remove_proxy(slot)
                finally:
                    self._proxies.pop(slot, None)

        return remove

    def reload_with[T](self, prepare: Installer[T], config: Config | None = None) -> T:
        """Put `config`, or else the config file, into effect everywhere.

        Everything that can reject the config runs before the commit. A pool's
        commit adds the work that must finish before publication,
        and the notices that subscribers get in commit order.
        """
        with ExitStack() as delivery, self.reload_lock, ExitStack() as done:
            cfg = self._read() if config is None else config
            old = self.current
            changed = cfg != old
            if not changed:
                cfg = old
            tx = self._core.begin(self.version, changed)
            try:
                commits = [fn(cfg) for fn in self._installers if fn is not prepare]
                commit = prepare(cfg)
                for slot, listener in self._proxies.items():
                    _obey(listener, self._core.prepare_proxy(tx, slot, True), cfg)
                version, seq, orders = self._core.commit(tx)
            except BaseException:
                self._ordering(self._core.abort(tx), old).close()
                raise
            delivery.callback(self._notify)
            notices: list[Notice] = []
            done.callback(self._publish_notices, seq, notices)
            with self._ordering(orders, cfg):
                with self._lock:
                    self._config, self._version = cfg, version
                    for apply in commits:
                        apply(done, notices)
                    result = commit(done, notices)
                return result

    def _read(self) -> Config:
        return load_config(
            self.path, listen=self._listen_override, port=self._port_override
        )

    def _ordering(self, orders: Sequence[str], cfg: Config) -> ExitStack:
        """Give each listener its order on exit, even if another one fails."""
        stack = ExitStack()
        for slot, listener in self._proxies.items():
            stack.callback(_obey, listener, orders[slot.index], cfg)
        return stack

    def _publish_notices(self, seq: int, notices: list[Notice]) -> None:
        with self._notice_lock:
            self._pending_notices[seq] = deque(notices)
            self._core.publish_notice(seq)

    def _notify(self) -> None:
        """Deliver committed notices in order.

        When a finish was interrupted, taking the next batch proves it succeeded.
        If a published successor cannot be taken, the old batch still owns delivery.
        """
        while True:
            seq: int | None = None
            try:
                with self._notice_lock:
                    previous = self._interrupted_seq
                    seq = self._core.take_notice()
                    if previous is not None:
                        if seq is not None:
                            del self._pending_notices[previous]
                            self._interrupted_seq = None
                        elif (
                            self._pending_notices[previous]
                            or previous + 1 in self._pending_notices
                        ):
                            seq, self._interrupted_seq = previous, None
                    if seq is None:
                        return
                    batch = self._pending_notices[seq]
                self._deliver(batch)
            finally:
                if seq is not None:
                    self._release_notice(seq)

    @staticmethod
    def _deliver(batch: deque[Notice]) -> None:
        while batch:
            notice = batch[0]
            try:
                notice()
            except Exception:
                _logger.exception("config reload listener failed")
            finally:
                batch.popleft()

    def _release_notice(self, seq: int) -> None:
        with self._notice_lock:
            try:
                if self._pending_notices[seq]:
                    self._interrupted_seq = seq
                    return
                self._core.finish_notice(seq)
            except BaseException:
                self._interrupted_seq = seq
                raise
            del self._pending_notices[seq]
