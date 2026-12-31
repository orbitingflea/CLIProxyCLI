from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import FrameType, TracebackType
from typing import Any

import pytest

from cliproxycli import config_store
from cliproxycli.config import parse_config
from cliproxycli.config_store import ConfigStore


class _AbortDelivery(BaseException):
    pass


def _reload_with_notices(
    store: ConfigStore,
    raw: dict[str, object],
    usage_ttl_s: int,
    callbacks: list[config_store.Notice],
) -> None:
    store.reload_with(
        lambda _cfg: lambda _done, notices: notices.extend(callbacks),
        parse_config(raw | {"usage_ttl_s": usage_ttl_s}),
    )


def _interrupted_seq(store: ConfigStore) -> int | None:
    return store._interrupted_seq


@contextmanager
def _traced(
    hook: Callable[[FrameType, str, Any], Any],
) -> Generator[None]:
    prev = sys.gettrace()
    sys.settrace(hook)
    try:
        yield
    finally:
        sys.settrace(prev)


class _PausedLock:
    def __init__(self, inner: threading.Lock, on_enter: Callable[[], None]) -> None:
        self._inner = inner
        self._on_enter = on_enter

    def locked(self) -> bool:
        return self._inner.locked()

    def __enter__(self) -> bool:
        self._on_enter()
        return self._inner.__enter__()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._inner.__exit__(exc_type, exc, tb)


@pytest.mark.parametrize("after_lock_release", [False, True])
def test_interruption_after_clearing_interrupted_seq_preserves_delivery(
    tmp_path: Path, after_lock_release: bool
) -> None:
    raw: dict[str, object] = {"state_dir": str(tmp_path)}
    store = ConfigStore(None, parse_config(raw | {"usage_ttl_s": 100}))
    seen: list[str] = []

    def fail_first() -> None:
        raise _AbortDelivery("mid-batch")

    with pytest.raises(_AbortDelivery, match="mid-batch"):
        _reload_with_notices(
            store, raw, 200, [fail_first, lambda: seen.append("batch1-second")]
        )
    assert _interrupted_seq(store) == 1
    assert seen == []

    interrupted = False

    def trace(frame: FrameType, event: str, _arg: Any) -> Any:
        nonlocal interrupted
        if (
            not interrupted
            and frame.f_code.co_filename == config_store.__file__
            and event in {"line", "return"}
            and _interrupted_seq(store) is None
            and (not after_lock_release or not store._notice_lock.locked())
        ):
            interrupted = True
            raise _AbortDelivery("after-clear")
        return trace

    with _traced(trace), pytest.raises(_AbortDelivery, match="after-clear"):
        _reload_with_notices(store, raw, 300, [lambda: seen.append("batch2")])

    assert interrupted
    assert _interrupted_seq(store) == 1
    assert seen == []

    _reload_with_notices(store, raw, 400, [lambda: seen.append("batch3")])
    assert seen == ["batch1-second", "batch2", "batch3"]
    assert not store._pending_notices
    assert _interrupted_seq(store) is None


@pytest.mark.parametrize("empty_batch", [False, True])
@pytest.mark.parametrize("after_lock_release", [False, True])
def test_interruption_after_take_notice_preserves_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    empty_batch: bool,
    after_lock_release: bool,
) -> None:
    raw: dict[str, object] = {"state_dir": str(tmp_path)}
    store = ConfigStore(None, parse_config(raw | {"usage_ttl_s": 100}))
    seen: list[str] = []
    real_take = store._core.take_notice
    taken = False
    interrupted = False

    def spy_take() -> int | None:
        nonlocal taken
        seq = real_take()
        if seq is not None:
            taken = True
        return seq

    monkeypatch.setattr(store._core, "take_notice", spy_take)

    def trace(frame: FrameType, event: str, _arg: Any) -> Any:
        nonlocal interrupted
        if (
            taken
            and not interrupted
            and frame.f_code.co_filename == config_store.__file__
            and event in {"line", "return"}
            and (not after_lock_release or not store._notice_lock.locked())
        ):
            interrupted = True
            raise _AbortDelivery("after-take")
        return trace

    first_callbacks: list[config_store.Notice] = (
        [] if empty_batch else [lambda: seen.append("batch1")]
    )
    with _traced(trace), pytest.raises(_AbortDelivery, match="after-take"):
        _reload_with_notices(store, raw, 200, first_callbacks)

    assert interrupted
    assert seen == []

    _reload_with_notices(store, raw, 300, [lambda: seen.append("batch2")])
    expected = ["batch2"] if empty_batch else ["batch1", "batch2"]
    assert seen == expected
    assert not store._pending_notices
    assert _interrupted_seq(store) is None


def test_interruption_before_claim_does_not_duplicate_concurrent_delivery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw: dict[str, object] = {"state_dir": str(tmp_path)}
    store = ConfigStore(None, parse_config(raw | {"usage_ttl_s": 100}))
    seen: list[str] = []
    owner_thread = threading.current_thread()
    resume_other, other_entered, release_other = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def fail_first() -> None:
        raise _AbortDelivery("mid-batch")

    def slow_second() -> None:
        seen.append("batch1-second")
        if threading.current_thread() is not owner_thread:
            other_entered.set()
            assert release_other.wait(4)

    with pytest.raises(_AbortDelivery, match="mid-batch"):
        _reload_with_notices(store, raw, 200, [fail_first, slow_second])
    assert _interrupted_seq(store) == 1

    interrupted = False
    paused_before_finally = False

    def on_lock_enter() -> None:
        nonlocal paused_before_finally
        if (
            interrupted
            and not paused_before_finally
            and threading.current_thread() is owner_thread
        ):
            paused_before_finally = True
            resume_other.set()
            assert other_entered.wait(4)

    def trace(frame: FrameType, event: str, _arg: Any) -> Any:
        nonlocal interrupted
        if threading.current_thread() is not owner_thread:
            return None
        if (
            frame.f_code is ConfigStore._notify.__code__
            and event == "line"
            and not interrupted
            and store._notice_lock.locked()
            and _interrupted_seq(store) == 1
        ):
            interrupted = True
            raise _AbortDelivery("before-claim")
        return trace

    def other_caller() -> None:
        assert resume_other.wait(4)
        _reload_with_notices(store, raw, 300, [lambda: seen.append("batch3")])

    with ThreadPoolExecutor(1) as executor:
        pending = executor.submit(other_caller)
        with (
            monkeypatch.context() as mp,
            _traced(trace),
            pytest.raises(_AbortDelivery, match="before-claim"),
        ):
            mp.setattr(
                store, "_notice_lock", _PausedLock(store._notice_lock, on_lock_enter)
            )
            _reload_with_notices(store, raw, 250, [lambda: seen.append("batch2")])
        resume_other.set()
        assert other_entered.wait(4)
        try:
            _reload_with_notices(store, raw, 400, [lambda: seen.append("batch4")])
        finally:
            release_other.set()
        pending.result(timeout=5)

    assert interrupted and not paused_before_finally
    assert seen == ["batch1-second", "batch2", "batch3", "batch4"]
    assert not store._pending_notices and _interrupted_seq(store) is None


def test_interruption_after_finish_notice_does_not_repeat_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw: dict[str, object] = {"state_dir": str(tmp_path)}
    store = ConfigStore(None, parse_config(raw | {"usage_ttl_s": 100}))
    seen: list[str] = []
    real_finish = store._core.finish_notice
    finished = False
    interrupted = False

    def spy_finish(seq: int) -> None:
        nonlocal finished
        real_finish(seq)
        finished = True

    monkeypatch.setattr(store._core, "finish_notice", spy_finish)

    def trace(frame: FrameType, event: str, _arg: Any) -> Any:
        nonlocal interrupted
        if (
            finished
            and not interrupted
            and frame.f_code is ConfigStore._notify.__code__
            and event in {"line", "return"}
        ):
            interrupted = True
            raise _AbortDelivery("after-finish")
        return trace

    with _traced(trace), pytest.raises(_AbortDelivery, match="after-finish"):
        _reload_with_notices(store, raw, 200, [lambda: seen.append("batch1")])

    assert interrupted
    _reload_with_notices(store, raw, 300, [lambda: seen.append("batch2")])
    assert seen == ["batch1", "batch2"]
    assert _interrupted_seq(store) is None


@pytest.mark.parametrize("accepted", [False, True])
def test_interrupted_finish_resumes_without_redelivering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accepted: bool
) -> None:
    raw: dict[str, object] = {"state_dir": str(tmp_path)}
    store = ConfigStore(None, parse_config(raw))
    seen: list[int] = []

    finish = store._core.finish_notice

    def interrupt(seq: int) -> None:
        if accepted:
            finish(seq)
        raise _AbortDelivery

    with monkeypatch.context() as patch:
        patch.setattr(store._core, "finish_notice", interrupt)
        with pytest.raises(_AbortDelivery):
            _reload_with_notices(store, raw, 200, [lambda: seen.append(1)])
    _reload_with_notices(store, raw, 300, [lambda: seen.append(2)])
    assert seen == [1, 2]
    assert not store._pending_notices
