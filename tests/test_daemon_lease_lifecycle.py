from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from _contribute_helpers import write_agy_token, write_claude_login
from test_daemon_pool import KEY_A, FakeClock, RecordingWaker

from cliproxycli.config import Config, parse_config
from cliproxycli.daemon import (
    LeaseReport,
    PoolEngine,
    PoolEvent,
    PoolOptions,
    SyncItem,
)
from cliproxycli.model import (
    AcquireRequest,
    ForcedSwitch,
    ForcedSwitchReason,
    WindowUsage,
)
from cliproxycli.providers.agy import TOKEN_FILE
from cliproxycli.proxy.types import ProxyLeaseContext

OPUS = AcquireRequest(
    "claude", "call", "runner", model="claude-opus-4-6", alternate_providers=("agy",)
)


@pytest.fixture
def homes(tmp_path: Path) -> Path:
    write_claude_login(tmp_path / "primary")
    write_agy_token(tmp_path / "alternate")
    (tmp_path / "alternate" / TOKEN_FILE).chmod(0o600)
    return tmp_path


def _config(
    root: Path,
    *,
    disable_alternate: bool = False,
    primary_only: bool = False,
    leave_at_cutoff: bool = False,
    restrict_groups: bool = False,
) -> Config:
    return parse_config(
        {
            "state_dir": str(root / "state"),
            "clients": [
                {
                    "name": "runner",
                    "key": KEY_A,
                    "allowed_providers": (
                        ["claude"] if primary_only else ["claude", "agy"]
                    ),
                    "allowed_groups": (
                        ["main"] if restrict_groups else ["main", "extra"]
                    ),
                    "max_concurrent_leases": 1,
                }
            ],
            "accounts": [
                {
                    "id": "primary",
                    "provider": "claude",
                    "groups": ["main"],
                    "home": str(root / "primary"),
                    "leave_when_used_up": leave_at_cutoff,
                },
                {
                    "id": "alternate",
                    "provider": "agy",
                    "groups": ["extra"],
                    "home": str(root / "alternate"),
                    "disabled": disable_alternate,
                },
            ],
        }
    )


def test_cutoff_release_frees_slot_for_alternate_and_logs_both_decisions(
    homes: Path,
) -> None:
    clock = FakeClock()
    cfg = _config(homes, leave_at_cutoff=True)
    with closing(PoolEngine(cfg, options=PoolOptions(clock=clock))) as pool:
        waker = RecordingWaker(pool)
        pool.set_tunnel_waker(waker)
        request = replace(OPUS, current_account_id="primary")
        first = pool.acquire("runner", "turn", request, client_key=KEY_A)
        assert first.lease and first.lease.account_id == "primary"
        assert first.lease_token and first.proxy_credential
        epoch = first.lease.lease_epoch
        report = LeaseReport(five_hour=WindowUsage(1.0, clock() + 3600))
        (switch,) = pool.report("runner", "turn", epoch, report).forced_switches
        assert switch.reason == "cutoff_reached"
        assert switch.deadline_at == clock() + 300
        clock.advance(5)
        assert pool.resolve_proxy_lease("runner", "turn", epoch) is not None
        assert not waker.closed
        assert pool.release("runner", "turn", epoch).status == "released"
        assert waker.closed == [("runner", "turn", epoch)]
        assert pool.resolve_proxy_lease("runner", "turn", epoch) is None
        assert pool.sync("runner", [SyncItem(first.lease_token)])[0].status == "stale"

        next_turn = pool.acquire("runner", "next", request, client_key=KEY_A)
        assert next_turn.lease and next_turn.lease.provider == "agy"
        assert next_turn.credential and next_turn.credential.provider == "agy"
        assert next_turn.proxy_credential and next_turn.lease_token

    log = (homes / "state/events.jsonl").read_text(encoding="utf-8")
    for secret in (
        KEY_A,
        "FAKE-login",
        "FAKE-agy",
        first.lease_token,
        next_turn.lease_token,
        first.proxy_credential.password,
        next_turn.proxy_credential.password,
    ):
        assert secret not in log
    selected, switched, routed = map(json.loads, log.splitlines())
    assert selected["event"] == "select" and selected["selected_provider"] == "claude"
    assert switched["event"] == "forced_switch" and switched["lease_epoch"] == epoch
    assert switched["deadline_at"] == switch.deadline_at
    assert switched["reason"] == "cutoff_reached"
    assert routed["requested_provider"] == "claude"
    assert routed["alternate_providers"] == ["agy"]
    assert routed["routed"] and routed["selected_provider"] == "agy"
    primary, alternate = routed["attempts"]
    (candidate,) = primary["candidates"]
    assert candidate["id"] == "primary" and candidate["status"] == "exhausted"
    assert candidate["h5"] == 0 and candidate["active_leases"] == 0
    assert alternate["account_id"] == "alternate"


@pytest.mark.parametrize("reason", ["account_disabled", "scope_changed"])
def test_routed_lease_sync_cannot_extend_switch_deadline(
    homes: Path, reason: ForcedSwitchReason
) -> None:
    clock = FakeClock()
    options = PoolOptions(clock=clock)
    with closing(PoolEngine(_config(homes), options=options)) as pool:
        events: list[PoolEvent] = []
        pool.subscribe(events.append)
        first = pool.acquire("runner", "turn", OPUS)
        assert first.lease and first.lease.provider == "agy" and first.lease_token
        epoch = first.lease.lease_epoch
        clock.advance(20)
        deadline = clock() + 300
        pool.reload(
            _config(
                homes,
                disable_alternate=reason == "account_disabled",
                restrict_groups=reason == "scope_changed",
            )
        )
        assert events == [
            ForcedSwitch("runner", "turn", epoch, "alternate", reason, deadline)
        ]
        clock.advance(299)
        (synced,) = pool.sync("runner", [SyncItem(first.lease_token)])
        assert synced.status == "restart_required"
        assert synced.forced_switch and synced.forced_switch.deadline_at == deadline
        assert synced.lease and synced.lease.expires_at == first.lease.expires_at
        proxy = pool.resolve_proxy_lease("runner", "turn", epoch)
        assert isinstance(proxy, ProxyLeaseContext) and proxy.expires_at == deadline
        clock.advance(1)
        assert pool.resolve_proxy_lease("runner", "turn", epoch) is None


def test_replacement_survives_stale_release_and_restart_after_renewal(
    homes: Path,
) -> None:
    clock = FakeClock()
    options = PoolOptions(clock=clock)
    restricted = _config(homes, primary_only=True)
    with closing(PoolEngine(_config(homes), options=options)) as pool:
        waker = RecordingWaker(pool)
        pool.set_tunnel_waker(waker)
        first = pool.acquire("runner", "turn", OPUS)
        assert first.lease and first.lease.provider == "agy" and first.lease_token
        epoch = first.lease.lease_epoch
        pool.reload(restricted)
        clock.advance(5)
        blocked = pool.acquire("runner", "other", OPUS)
        assert blocked.no_account_reason == "concurrency_limited"
        replacement = pool.acquire("runner", "turn", OPUS)
        assert replacement.lease and replacement.lease.provider == "claude"
        assert replacement.lease_token
        new_epoch = replacement.lease.lease_epoch
        assert new_epoch > epoch
        assert waker.closed == [("runner", "turn", epoch)]
        assert pool.resolve_proxy_lease("runner", "turn", epoch) is None
        assert pool.release("runner", "turn", epoch).status == "stale_ignored"
        clock.advance(60)
        item = SyncItem(replacement.lease_token)
        old, renewed = pool.sync("runner", [SyncItem(first.lease_token), item])
        assert old.status == "stale"
        assert renewed.status == "ok" and renewed.lease_epoch == new_epoch
        assert renewed.lease and renewed.lease.expires_at > replacement.lease.expires_at
        assert pool.resolve_proxy_lease("runner", "turn", new_epoch) is not None
        assert waker.closed == [("runner", "turn", epoch)]

    clock.advance(replacement.lease.expires_at - clock() + 1)
    with closing(PoolEngine(restricted, options=options)) as restarted:
        kept = restarted.held["runner", "turn"].lease
        assert kept.expires_at == renewed.lease.expires_at
        (current,) = restarted.sync("runner", [item])
        assert current.status == "ok" and current.lease_epoch == new_epoch
        assert restarted.resolve_proxy_lease("runner", "turn", new_epoch) is not None


def test_explicit_revocation_during_grace_survives_restart(homes: Path) -> None:
    clock = FakeClock()
    options = PoolOptions(clock=clock)
    original = _config(homes)
    with closing(PoolEngine(original, options=options)) as pool:
        waker = RecordingWaker(pool)
        pool.set_tunnel_waker(waker)
        first = pool.acquire("runner", "turn", OPUS)
        assert first.lease and first.lease_token
        epoch = first.lease.lease_epoch
        pool.reload(_config(homes, disable_alternate=True))
        proxy = pool.resolve_proxy_lease("runner", "turn", epoch)
        assert (
            isinstance(proxy, ProxyLeaseContext) and proxy.expires_at == clock() + 300
        )
        assert pool.revoke_lease("runner", "turn") == (1, 1)
        assert waker.closed == [("runner", "turn", epoch)]
        assert pool.resolve_proxy_lease("runner", "turn", epoch) is None

    with closing(PoolEngine(original, options=options)) as restarted:
        (result,) = restarted.sync("runner", [SyncItem(first.lease_token)])
        assert result.status == "stale"
        assert restarted.resolve_proxy_lease("runner", "turn", epoch) is None
