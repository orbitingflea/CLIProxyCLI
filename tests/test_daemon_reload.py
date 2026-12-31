from __future__ import annotations

import socket
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path

import pytest
from test_config import reload_store
from test_daemon_pool import KEY_A, SIGN_KEY, FakeClock, _install_fakes
from test_daemon_server import MGMT_KEY, _http_json

from cliproxycli.config import Config, parse_config
from cliproxycli.config_store import Commit, ConfigStore
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.types import PoolEvent
from cliproxycli.model import AcquireRequest
from cliproxycli.programs import ProgramError


def _join(store: ConfigStore, check: Callable[[Config], None]) -> None:
    """Join `store` as a pool that only checks each proposed config."""

    def install(cfg: Config) -> Commit[None]:
        check(cfg)
        return lambda *_: None

    with store.joining(install):
        pass


def test_nested_client_removal_revokes_lease_before_restore(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    base = (
        f'state_dir = "{tmp_path}"\n'
        f'[[accounts]]\nid = "a"\nprovider = "claude"\nhome = "{tmp_path / "a"}"\n'
    )
    client = f'[[clients]]\nname = "c"\nkey = "{KEY_A}"\nrole = "runner"\n'
    path.write_text(base + client)
    path.chmod(0o600)
    store = ConfigStore.load(path)
    seen: list[tuple[int, int]] = []

    def restore(_old: Config, new: Config) -> None:
        if new.usage_ttl_s == 200:
            path.write_text(base)
            reload_store(store)
            path.write_text(base + client)
            reload_store(store)

    clock = FakeClock()
    with closing(PoolEngine(store, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        eng.subscribe_config(restore)
        eng.subscribe_config(
            lambda old, new: seen.append((len(old.clients), len(new.clients)))
        )
        _install_fakes(eng, clock)
        assert eng.acquire("c", "lease", AcquireRequest("claude", "long", "c")).ok
        path.write_text("usage_ttl_s = 200\n" + base + client)
        assert reload_store(store) == 2
        assert not eng.active_leases()
        assert eng.authenticate(KEY_A) is not None
        assert eng.config is store.current
        assert seen == [(1, 1), (1, 0), (0, 1)]
        assert store.version == 4


def test_failing_config_listener_stops_no_other(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'state_dir = "{tmp_path}"\n')
    path.chmod(0o600)
    seen: list[float] = []

    def boom(_old: Config, _new: Config) -> None:
        raise RuntimeError("listener failure")

    with closing(
        PoolEngine(ConfigStore.load(path), options=PoolOptions(SIGN_KEY))
    ) as eng:
        eng.subscribe_config(boom)
        eng.subscribe_config(lambda _old, new: seen.append(new.usage_ttl_s))
        path.write_text(path.read_text() + "usage_ttl_s = 250\n")
        eng.reload()
    assert seen == [250.0]


def test_rejected_reload_keeps_version_and_retries_same_file(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'state_dir = "{tmp_path}"\n')
    path.chmod(0o600)
    store = ConfigStore.load(path)
    rejecting = True

    def reject(_cfg: Config) -> None:
        if rejecting:
            raise OSError("rejected")

    with closing(PoolEngine(store, options=PoolOptions(SIGN_KEY))) as eng:
        _join(store, reject)
        path.write_text(path.read_text() + "usage_ttl_s = 200\n")
        with pytest.raises(OSError, match="rejected"):
            eng.reload()
        assert store.version == 1 and store.current is eng.config
        rejecting = False
        assert reload_store(store) == 2
        assert store.version == 2 and store.current is eng.config


def test_nested_reload_reports_its_own_rejection(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    base = f'state_dir = "{tmp_path}"\n'
    path.write_text(base)
    path.chmod(0o600)
    store = ConfigStore.load(path)
    errors: list[str] = []

    def reject(cfg: Config) -> None:
        if cfg.usage_ttl_s == 300:
            raise OSError("rejected")

    def reload_again(_old: Config, new: Config) -> None:
        if new.usage_ttl_s == 200:
            path.write_text(base + "usage_ttl_s = 300\n")
            try:
                eng.reload()
            except OSError as exc:
                errors.append(str(exc))

    with closing(PoolEngine(store, options=PoolOptions(SIGN_KEY))) as eng:
        _join(store, reject)
        eng.subscribe_config(reload_again)
        path.write_text(base + "usage_ttl_s = 200\n")
        eng.reload()
        assert errors == ["rejected"]
        assert eng.config is store.current
        assert store.version == 2 and eng.config.usage_ttl_s == 200


def test_reload_during_validation_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    base = f'state_dir = "{tmp_path}"\n'
    path.write_text(base)
    path.chmod(0o600)
    store = ConfigStore.load(path)

    def reload_again(cfg: Config) -> None:
        if cfg.usage_ttl_s == 200:
            path.write_text(base + "usage_ttl_s = 400\n")
            reload_store(store)

    with closing(PoolEngine(store, options=PoolOptions(SIGN_KEY))) as eng:
        _join(store, reload_again)
        path.write_text(base + "usage_ttl_s = 200\n")
        with pytest.raises(ProgramError, match="another reload is in progress"):
            eng.reload()
        assert store.version == 1 and eng.config is store.current
        eng.reload()
        assert store.version == 2 and eng.config is store.current
        assert eng.config.usage_ttl_s == 400


def test_pool_built_during_reload_gets_the_new_config(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    base = f'state_dir = "{tmp_path}"\n'
    path.write_text(f'{base}[[clients]]\nname = "c"\nkey = "{KEY_A}"\n')
    path.chmod(0o600)
    store = ConfigStore.load(path)
    validating, go_on = threading.Event(), threading.Event()

    def wait(_cfg: Config) -> None:
        validating.set()
        assert go_on.wait(5)

    _join(store, wait)
    with ThreadPoolExecutor(max_workers=2) as workers:
        path.write_text(base)
        reload = workers.submit(reload_store, store)
        assert validating.wait(5)
        pool = workers.submit(PoolEngine, store, options=PoolOptions(SIGN_KEY))
        with pytest.raises(TimeoutError):
            pool.result(0.3)
        go_on.set()
        assert reload.result(5) == 2
        with closing(pool.result(5)) as eng:
            assert eng.config is store.current
            assert eng.authenticate(KEY_A) is None


def test_explicit_config_moves_the_store_and_every_pool(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text(f'state_dir = "{tmp_path}"\n')
    path.chmod(0o600)
    store = ConfigStore.load(path)
    opts = PoolOptions(SIGN_KEY)
    with (
        closing(PoolEngine(store, options=opts)) as first,
        closing(PoolEngine(store, options=opts)) as second,
    ):
        given = parse_config({"state_dir": str(tmp_path), "usage_ttl_s": 200})
        first.reload(given)
        assert first.config is second.config is store.current is given
        assert store.version == 2
        assert reload_store(store) == 3
        assert first.config is second.config is store.current
        assert first.config.usage_ttl_s != 200


def test_event_subscriber_can_wait_for_reload(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    base = (
        f'state_dir = "{tmp_path}"\n'
        f'[[accounts]]\nid = "a"\nprovider = "claude"\nhome = "{tmp_path / "a"}"\n'
    )
    path.write_text(f'{base}[[clients]]\nname = "c"\nkey = "{KEY_A}"\n')
    path.chmod(0o600)
    store = ConfigStore.load(path)
    clock = FakeClock()
    seen: list[int] = []
    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        closing(PoolEngine(store, options=PoolOptions(SIGN_KEY, clock=clock))) as eng,
    ):
        _install_fakes(eng, clock)

        def reload_again(_event: PoolEvent) -> None:
            result = worker.submit(reload_store, store).result(timeout=2)
            seen.append(result)

        assert eng.acquire("c", "lease", AcquireRequest("claude", "long", "c")).ok
        eng.subscribe(reload_again)
        path.write_text(base)
        eng.reload()
    assert seen == [2]


def test_shared_store_completes_other_pool_after_flush_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    base = f'state_dir = "{tmp_path}"\n'
    path.write_text(base)
    path.chmod(0o600)
    store = ConfigStore.load(path)
    seen: list[Config] = []

    def fail() -> None:
        raise OSError("flush failed")

    with ExitStack() as stack:
        opts = PoolOptions(SIGN_KEY)
        first = stack.enter_context(closing(PoolEngine(store, options=opts)))
        second = stack.enter_context(closing(PoolEngine(store, options=opts)))
        first.subscribe_config(lambda _, cfg: seen.append(cfg))
        patch = stack.enter_context(monkeypatch.context())
        patch.setattr(second, "save_leases", fail)
        path.write_text(base + "usage_ttl_s = 200\n")
        with pytest.raises(OSError, match="flush failed"):
            reload_store(store)
        assert first.config is second.config is store.current
        assert seen == [store.current]


@pytest.mark.parametrize("nested", [False, True])
def test_config_listener_can_wait_for_reload(tmp_path: Path, nested: bool) -> None:
    path = tmp_path / "config.toml"
    base = f'state_dir = "{tmp_path}"\n'
    path.write_text(base + "usage_ttl_s = 100\n")
    path.chmod(0o600)
    store = ConfigStore.load(path)
    seen: list[int] = []

    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        closing(PoolEngine(store, options=PoolOptions(SIGN_KEY))) as eng,
    ):

        def reload_again(old: Config, new: Config) -> None:
            if old is new:
                return
            result = worker.submit(reload_store, store).result(timeout=2)
            seen.append(result)

        def reload_file(_old: Config, new: Config) -> None:
            if new.usage_ttl_s == 100:
                reload_store(store)

        eng.subscribe_config(reload_again)
        path.write_text(base + "usage_ttl_s = 200\n")
        if nested:
            eng.subscribe_config(reload_file)
            eng.reload(eng.config)
        else:
            eng.reload()
    assert seen == [2]


def test_shared_engine_updates_each_running_proxy(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    base = f'state_dir = "{tmp_path}"\n[proxy]\n'
    path.write_text(base)
    path.chmod(0o600)
    store = ConfigStore.load(path)
    opts = DaemonOptions(port=0, proxy_port=0, start_pool=False)
    with (
        closing(PoolEngine(store, options=PoolOptions(SIGN_KEY))) as eng,
        ExitStack() as stack,
    ):
        first = CLIProxyDaemon(eng, options=opts).start()
        stack.callback(first.stop)
        second = CLIProxyDaemon(eng, options=opts).start()
        stack.callback(second.stop)
        policies: list[Config] = []

        def record_policies(_old: Config, _new: Config) -> None:
            for daemon in (first, second):
                if daemon._proxy:
                    policies.append(daemon._proxy.config)

        eng.subscribe_config(record_policies)
        path.write_text(base + 'allowed_domains.claude = ["one.example"]\n')
        eng.reload()
        assert policies == [store.current, store.current]
        second.stop()
        path.write_text(base + 'allowed_domains.claude = ["two.example"]\n')
        eng.reload()
        assert first._proxy and first._proxy.config is store.current


def test_slow_subscriber_keeps_order_of_pool_callbacks_and_events(
    tmp_path: Path,
) -> None:
    clock = FakeClock()
    raw = {
        "state_dir": str(tmp_path),
        "accounts": [{"id": "a", "provider": "claude", "home": str(tmp_path / "a")}],
    }
    client = {"clients": [{"name": "c", "key": KEY_A}]}
    seen: list[str] = []
    entered, release = threading.Event(), threading.Event()

    def on_config(_old: Config, new: Config) -> None:
        if not new.clients:
            entered.set()
            release.wait(timeout=5)
        seen.append(f"config with {len(new.clients)} clients")

    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        closing(
            PoolEngine(
                parse_config(raw | client), options=PoolOptions(SIGN_KEY, clock=clock)
            )
        ) as eng,
    ):
        _install_fakes(eng, clock)
        assert eng.acquire("c", "lease", AcquireRequest("claude", "long", "c")).ok
        eng.subscribe_config(on_config)
        eng.subscribe(lambda _event: seen.append("event"))
        removed = worker.submit(eng.reload, parse_config(raw))
        try:
            assert entered.wait(timeout=3)
            eng.reload(parse_config(raw | client))
            assert not seen
        finally:
            release.set()
        removed.result(timeout=3)
    assert seen == ["config with 0 clients", "event", "config with 1 clients"]


def test_rejected_reload_keeps_serving_address_key_and_lease(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    base = (
        f'state_dir = "{tmp_path}"\n[management]\nkey = "{MGMT_KEY}"\n'
        f'[[accounts]]\nid = "a"\nprovider = "claude"\nhome = "{tmp_path / "a"}"\n'
    )
    client = f'[[clients]]\nname = "c"\nkey = "{KEY_A}"\n'
    path.write_text(f"{base}{client}")
    path.chmod(0o600)
    store = ConfigStore.load(path)
    clock = FakeClock()
    opts = DaemonOptions(port=0, proxy_port=0, management_port=0, start_pool=False)
    with (
        closing(PoolEngine(store, options=PoolOptions(SIGN_KEY, clock=clock))) as eng,
        ExitStack() as stack,
        socket.create_server(("127.0.0.1", 0)) as occupied,
    ):
        _install_fakes(eng, clock)
        daemon = CLIProxyDaemon(eng, options=opts).start()
        stack.callback(daemon.stop)
        url, address = daemon.management_url, daemon.proxy_address
        assert url and address
        port = occupied.getsockname()[1]
        path.write_text(f"{base}[proxy]\nport = {port}\n{client}")
        eng.reload()
        assert eng.acquire("c", "lease", AcquireRequest("claude", "long", "c")).ok
        leases = eng.active_leases()

        def reject(_cfg: Config) -> None:
            raise OSError("rejected")

        _join(store, reject)
        path.write_text(base.replace(MGMT_KEY, MGMT_KEY + "-new"))
        status, body = _http_json(url, "POST", "/v1/management/reload", key=MGMT_KEY)
        assert status == 500 and body["error"] == "rejected"
        assert store.version == 2 and store.current is eng.config
        status, _ = _http_json(url, "GET", "/v1/management/status", key=MGMT_KEY)
        assert status == 200
        assert eng.active_leases() == leases
        assert daemon.proxy_address == address
        with socket.create_connection(address, timeout=2):
            pass


def test_aborted_reloads_skip_notices_and_queued_commits_deliver_in_order(
    tmp_path: Path,
) -> None:
    raw = {"state_dir": str(tmp_path)}
    seen: list[float] = []
    entered, release = threading.Event(), threading.Event()
    active = 0
    overlapped = False

    def on_config(_old: Config, new: Config) -> None:
        nonlocal active, overlapped
        active += 1
        if active > 1:
            overlapped = True
        try:
            if new.usage_ttl_s == 200:
                entered.set()
                assert release.wait(timeout=5)
            seen.append(new.usage_ttl_s)
        finally:
            active -= 1

    store = ConfigStore(None, parse_config(raw | {"usage_ttl_s": 100}))

    def reject_300(cfg: Config) -> None:
        if cfg.usage_ttl_s == 300:
            raise OSError("rejected")

    with (
        ThreadPoolExecutor(max_workers=1) as worker,
        closing(PoolEngine(store, options=PoolOptions(SIGN_KEY))) as eng,
    ):
        _join(store, reject_300)
        eng.subscribe_config(on_config)
        first = worker.submit(eng.reload, parse_config(raw | {"usage_ttl_s": 200}))
        try:
            assert entered.wait(timeout=3)
            eng.reload(parse_config(raw | {"usage_ttl_s": 250}))
            with pytest.raises(OSError, match="rejected"):
                eng.reload(parse_config(raw | {"usage_ttl_s": 300}))
            unchanged = store.current
            eng.reload(unchanged)
            eng.reload(parse_config(raw | {"usage_ttl_s": 400}))
            assert not seen
        finally:
            release.set()
        first.result(timeout=3)
    assert not overlapped
    assert seen == [200.0, 250.0, 250.0, 400.0]
    assert not store._pending_notices


def test_reentrant_validation_failure_does_not_invoke_notify_under_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.toml"
    base = f'state_dir = "{tmp_path}"\n'
    path.write_text(base)
    path.chmod(0o600)
    store = ConfigStore.load(path)
    notify_calls = 0
    real_notify = store._notify

    def spy_notify() -> None:
        nonlocal notify_calls
        notify_calls += 1
        real_notify()

    monkeypatch.setattr(store, "_notify", spy_notify)

    def nested(cfg: Config) -> None:
        if cfg.usage_ttl_s == 200:
            path.write_text(base + "usage_ttl_s = 300\n")
            reload_store(store)

    _join(store, nested)
    path.write_text(base + "usage_ttl_s = 200\n")
    with pytest.raises(ProgramError, match="another reload is in progress"):
        reload_store(store)
    assert notify_calls == 0


def test_stale_proxy_remove_is_generation_fenced_after_slot_reuse(
    tmp_path: Path,
) -> None:
    class _SpyProxy:
        def __init__(self) -> None:
            self.events: list[str] = []

        def apply_proxy(self, cfg: Config) -> None:
            _ = cfg
            self.events.append("apply")

    base = {"state_dir": str(tmp_path)}
    store = ConfigStore(None, parse_config(base))
    first, second = _SpyProxy(), _SpyProxy()
    remove_first = store.add_proxy(first)
    remove_first()
    remove_second = store.add_proxy(second)
    with pytest.raises(ProgramError):
        remove_first()
    store.reload_with(
        lambda _cfg: lambda *_: None,
        parse_config(base | {"usage_ttl_s": 200}),
    )
    assert second.events == ["apply"]
    remove_second()


def test_slow_proxy_commit_order_does_not_block_earlier_notice_delivery(
    tmp_path: Path,
) -> None:
    raw = {"state_dir": str(tmp_path)}
    in_first_notice, release_first_notice = threading.Event(), threading.Event()
    in_slow_apply, release_slow_apply = threading.Event(), threading.Event()
    second_notice_seen = threading.Event()
    seen: list[float] = []

    class _SlowApplyProxy:
        def apply_proxy(self, cfg: Config) -> None:
            if cfg.usage_ttl_s == 300:
                in_slow_apply.set()
                assert release_slow_apply.wait(timeout=5)

    def on_config(_old: Config, new: Config) -> None:
        if new.usage_ttl_s == 200:
            in_first_notice.set()
            assert release_first_notice.wait(timeout=5)
        seen.append(new.usage_ttl_s)
        if new.usage_ttl_s == 250:
            second_notice_seen.set()

    store = ConfigStore(None, parse_config(raw | {"usage_ttl_s": 100}))
    remove = store.add_proxy(_SlowApplyProxy())
    with (
        ThreadPoolExecutor(max_workers=2) as workers,
        closing(PoolEngine(store, options=PoolOptions(SIGN_KEY))) as eng,
    ):
        eng.subscribe_config(on_config)
        first = workers.submit(eng.reload, parse_config(raw | {"usage_ttl_s": 200}))
        try:
            assert in_first_notice.wait(timeout=3)
            eng.reload(parse_config(raw | {"usage_ttl_s": 250}))
            third = workers.submit(eng.reload, parse_config(raw | {"usage_ttl_s": 300}))
            assert in_slow_apply.wait(timeout=3)
            release_first_notice.set()
            assert second_notice_seen.wait(timeout=2)
            assert seen == [200.0, 250.0]
            release_slow_apply.set()
            first.result(timeout=3)
            third.result(timeout=3)
        finally:
            release_first_notice.set()
            release_slow_apply.set()
            remove()
    assert seen == [200.0, 250.0, 300.0]
    assert not store._pending_notices


def test_base_exception_in_notice_preserves_remaining_and_finishes_when_empty(
    tmp_path: Path,
) -> None:
    class _AbortDelivery(BaseException):
        pass

    raw = {"state_dir": str(tmp_path)}
    seen: list[tuple[str, float]] = []

    def first(_old: Config, new: Config) -> None:
        if new.usage_ttl_s == 200:
            raise _AbortDelivery("mid-batch")
        seen.append(("first", new.usage_ttl_s))

    def second(_old: Config, new: Config) -> None:
        seen.append(("second", new.usage_ttl_s))

    store = ConfigStore(None, parse_config(raw | {"usage_ttl_s": 100}))
    with closing(PoolEngine(store, options=PoolOptions(SIGN_KEY))) as eng:
        eng.subscribe_config(first)
        eng.subscribe_config(second)

        with pytest.raises(_AbortDelivery, match="mid-batch"):
            eng.reload(parse_config(raw | {"usage_ttl_s": 200}))
        assert seen == []
        assert store._pending_notices
        assert store._interrupted_seq is not None

        eng.reload(parse_config(raw | {"usage_ttl_s": 300}))
        assert seen == [("second", 200.0), ("first", 300.0), ("second", 300.0)]
        assert not store._pending_notices
        assert store._interrupted_seq is None

    final_seen: list[str] = []

    def fail_last() -> None:
        raise _AbortDelivery("end-of-batch")

    with pytest.raises(_AbortDelivery, match="end-of-batch"):
        store.reload_with(
            lambda _cfg: lambda _done, notices: notices.extend(
                [lambda: final_seen.append("before"), fail_last]
            ),
            parse_config(raw | {"usage_ttl_s": 400}),
        )
    assert final_seen == ["before"]
    assert not store._pending_notices
    assert store._interrupted_seq is None

    store.reload_with(
        lambda _cfg: lambda _done, notices: notices.append(
            lambda: final_seen.append("after")
        ),
        parse_config(raw | {"usage_ttl_s": 500}),
    )
    assert final_seen == ["before", "after"]
    assert not store._pending_notices
