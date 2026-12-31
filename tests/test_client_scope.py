"""Every view of the pool shows a client the same accounts."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_daemon_pool import FakeClock, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_state import build_scoped_account_statuses
from cliproxycli.daemon.quota_history import scoped_history_accounts
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.model import AcquireRequest

KEY = "k" * 32


@pytest.mark.parametrize(
    ("client", "visible", "expected_scope"),
    [
        ({}, {"open", "team", "agy"}, "scoped"),
        ({"name": "vip"}, {"open", "team", "agy", "vip"}, "full"),
        ({"allowed_groups": ["team"]}, {"team"}, "scoped"),
        ({"name": "vip", "allowed_groups": ["team"]}, {"team", "vip"}, "scoped"),
        ({"allowed_providers": ["agy"]}, {"agy"}, "scoped"),
        (
            {"allowed_providers": ["agy"], "allowed_groups": ["team"]},
            set[str](),
            "scoped",
        ),
    ],
)
def test_client_sees_the_same_accounts_everywhere(
    tmp_path: Path,
    client: dict[str, object],
    visible: set[str],
    expected_scope: str,
) -> None:
    accounts = [
        {"id": "open", "provider": "codex"},
        {"id": "team", "provider": "codex", "groups": ["team"]},
        {
            "id": "vip",
            "provider": "codex",
            "groups": ["team"],
            "allowed_clients": ["vip"],
        },
        {"id": "agy", "provider": "agy"},
    ]
    homes = [{**a, "home": str(tmp_path / str(a["id"]))} for a in accounts]
    config = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "probe_s": 0.0,
            "clients": [{"name": "c1", "key": KEY, "role": "admin", **client}],
            "accounts": homes,
        }
    )
    clock = FakeClock()
    engine = PoolEngine(config, options=PoolOptions(clock=clock))
    try:
        _install_fakes(engine, clock)
        engine.tick()
        me = config.clients[0]

        scoped_statuses = build_scoped_account_statuses(engine, me.name, me.key)
        assert scoped_statuses is not None
        statuses, status_scope = scoped_statuses
        assert {s.spec.id for s in statuses} == visible
        assert status_scope == expected_scope
        scoped_history = scoped_history_accounts(engine, me.name, me.key)
        assert scoped_history is not None
        history, history_scope = scoped_history
        assert {aid for aid, _, _ in history} == visible
        assert history_scope == expected_scope
        assert build_scoped_account_statuses(engine, me.name, "wrong") is None
        assert scoped_history_accounts(engine, me.name, "wrong") is None

        ids = {str(a["id"]) for a in accounts}
        for a in config.accounts:
            aid, provider = a.spec.id, a.spec.provider
            refused = engine.consume_reset_credit(aid, client=me).error == "forbidden"
            assert refused == (aid not in visible)
            only = AcquireRequest(
                provider, "long", me.name, exclude_account_ids=frozenset(ids - {aid})
            )
            assert engine.acquire(me.name, f"l-{aid}", only).ok == (aid in visible)
    finally:
        engine.close()
