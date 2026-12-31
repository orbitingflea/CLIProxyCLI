"""Lease rules at the public interface of `PoolEngine`, with and without a restart."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from test_daemon_pool import KEY_A, KEY_B, SIGN_KEY, FakeClock, _install_fakes
from test_daemon_server import _http_json

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import AcquireOutcome, PoolOptions, SyncItem
from cliproxycli.model import AcquireRequest, Lease, Provider

GRACE_S = 300.0


class Daemon:
    """One state directory whose engine can restart with the same clock."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self.clock = FakeClock()
        self.engine = self._start(self.config())

    def config(
        self, *, disabled: bool = False, grace: float = GRACE_S, room: int = 9
    ) -> Config:
        return parse_config(
            {
                "state_dir": str(self._path / "state"),
                "switch_grace_s": grace,
                "clients": [
                    {
                        "name": name,
                        "key": key,
                        "role": "runner",
                        "max_concurrent_leases": room,
                    }
                    for name, key in (("proxy", KEY_A), ("direct", KEY_B))
                ],
                "accounts": [
                    {"id": "cl", "provider": "claude", "disabled": disabled},
                    {"id": "cx", "provider": "codex"},
                ],
            }
        )

    def _start(self, cfg: Config) -> PoolEngine:
        engine = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=self.clock))
        _install_fakes(engine, self.clock)
        return engine

    def restart(self) -> None:
        self.engine.close()
        self.clock.advance(1)
        self.engine = self._start(self.config())

    def ask(
        self,
        seq: int,
        session: str = "s",
        *,
        client: str = "proxy",
        provider: Provider = "claude",
    ) -> AcquireOutcome:
        request = AcquireRequest(provider, "long", client, request_seq=seq)
        return self.engine.acquire(client, session, request)

    def acquire(self, seq: int, session: str = "s") -> tuple[Lease, str]:
        got = self.ask(seq, session)
        assert got.ok and got.lease is not None and got.lease_token is not None
        return got.lease, got.lease_token

    def sync(self, *tokens: str) -> list[str]:
        items = [SyncItem(token) for token in tokens]
        return [entry.status for entry in self.engine.sync("proxy", items)]

    def serves(self, lease: Lease) -> bool:
        got = self.engine.resolve_proxy_lease(*lease.key, lease.lease_epoch)
        return got is not None


@pytest.fixture
def daemon(tmp_path: Path) -> Iterator[Daemon]:
    made = Daemon(tmp_path)
    yield made
    made.engine.close()


def _go_on(daemon: Daemon) -> None:
    daemon.clock.advance(1)


@pytest.fixture(params=[_go_on, Daemon.restart], ids=["running", "restarted"])
def later(request: pytest.FixtureRequest) -> Callable[[Daemon], None]:
    return request.param


@pytest.mark.parametrize("how", ["released", "revoked", "expired"])
def test_ended_lease_never_serves_again(
    daemon: Daemon, later: Callable[[Daemon], None], how: str
) -> None:
    lease, token = daemon.acquire(1)
    if how == "released":
        daemon.engine.release(*lease.key, lease.lease_epoch)
    elif how == "revoked":
        daemon.engine.revoke_client(lease.client_name)
    else:
        daemon.clock.advance(lease.expires_at - daemon.clock() + 1)
        daemon.engine.tick()
    for _ in range(2):
        assert daemon.sync(token) == ["stale"]
        assert not daemon.serves(lease)
        later(daemon)


def test_only_the_last_lease_of_a_session_serves(
    daemon: Daemon, later: Callable[[Daemon], None]
) -> None:
    old, old_token = daemon.acquire(1)
    new, new_token = daemon.acquire(2)
    later(daemon)
    assert daemon.sync(old_token, new_token) == ["stale", "ok"]
    assert daemon.serves(new) and not daemon.serves(old)


def test_late_release_of_an_old_lease_keeps_the_new_one(
    daemon: Daemon, later: Callable[[Daemon], None]
) -> None:
    old, _ = daemon.acquire(1)
    new, token = daemon.acquire(2)
    later(daemon)
    assert daemon.sync(token) == ["ok"]
    result = daemon.engine.release(*old.key, old.lease_epoch)
    assert result.status == "stale_ignored"
    assert daemon.serves(new)


def test_only_a_newer_request_changes_a_live_session(
    daemon: Daemon, later: Callable[[Daemon], None]
) -> None:
    lease, token = daemon.acquire(5)
    later(daemon)
    assert daemon.sync(token) == ["ok"]
    for seq in (0, 4, 5):
        assert not daemon.ask(seq).ok
        assert daemon.serves(lease)
    newer, _ = daemon.acquire(6)
    assert newer.lease_epoch > lease.lease_epoch
    assert daemon.serves(newer) and not daemon.serves(lease)


def test_old_request_does_not_reopen_a_released_session(daemon: Daemon) -> None:
    lease, _ = daemon.acquire(5)
    daemon.engine.release(*lease.key, lease.lease_epoch)
    assert not daemon.ask(5).ok
    assert daemon.ask(6).ok


def test_acquire_over_http_checks_the_request_number(daemon: Daemon) -> None:
    server = CLIProxyDaemon(
        daemon.engine, options=DaemonOptions(port=0, proxy_port=0, start_pool=False)
    )
    server.start()
    try:
        for seq, status in ((2, 200), (1, 503), (1 << 64, 400)):
            body = {
                "lease_id": "s",
                "provider": "claude",
                "lane": "long",
                "request_seq": seq,
            }
            code, _ = _http_json(
                server.base_url, "POST", "/v1/leases/acquire", key=KEY_B, body=body
            )
            assert code == status
    finally:
        server.stop()


def test_switch_deadline_never_moves_later(daemon: Daemon) -> None:
    lease, token = daemon.acquire(1)
    switches = daemon.engine.reload(daemon.config(disabled=True)).forced_switches
    deadline = daemon.clock() + GRACE_S
    assert [sw.deadline_at for sw in switches] == [deadline]
    daemon.clock.advance(100)
    daemon.engine.reload(daemon.config(disabled=True, grace=9 * GRACE_S))
    daemon.engine.reload(daemon.config())
    entry = daemon.engine.sync("proxy", [SyncItem(token)])[0]
    assert entry.status == "restart_required"
    assert (
        entry.forced_switch is not None and entry.forced_switch.deadline_at == deadline
    )
    assert daemon.serves(lease)
    daemon.clock.advance(deadline - daemon.clock())
    assert not daemon.serves(lease)
    daemon.engine.tick()
    assert daemon.sync(token) != ["ok"]


def test_session_leaves_an_account_that_no_longer_fits(
    daemon: Daemon, later: Callable[[Daemon], None]
) -> None:
    _, token = daemon.acquire(1)
    later(daemon)
    daemon.engine.reload(daemon.config(disabled=True))
    assert daemon.sync(token) == ["restart_required"]
    assert daemon.ask(2).no_account_reason is not None


def test_ended_lease_uses_no_room(
    daemon: Daemon, later: Callable[[Daemon], None]
) -> None:
    daemon.engine.reload(daemon.config(room=1))
    lease, _ = daemon.acquire(1, "first")
    assert daemon.ask(1, "second").no_account_reason == "concurrency_limited"
    daemon.engine.release(*lease.key, lease.lease_epoch)
    later(daemon)
    daemon.engine.reload(daemon.config(room=1))
    assert daemon.ask(2, "second").ok


def test_live_lease_keeps_its_room(
    daemon: Daemon, later: Callable[[Daemon], None]
) -> None:
    daemon.engine.reload(daemon.config(room=1))
    _, token = daemon.acquire(1, "first")
    later(daemon)
    assert daemon.sync(token) == ["ok"]
    daemon.engine.reload(daemon.config(room=1))
    assert daemon.ask(1, "second").no_account_reason == "concurrency_limited"
    assert daemon.ask(2, "first").ok
