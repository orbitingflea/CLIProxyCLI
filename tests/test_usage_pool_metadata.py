"""Tests for persisted pool identity and caller visibility scope on usage endpoints."""

from __future__ import annotations

import json
import stat
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from _http_helpers import http_json
from test_daemon_pool import FakeClock, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.config_store import ConfigStore
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.pool_state import POOL_ID_FILENAME, load_pool_id
from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.model import AccountSpec, ClientSpec

MGMT_KEY = "mgmt-secret-key-for-pool-meta-tests"
USAGE_KEY = "usage-secret-key-for-pool-meta-tests"
RUNNER_KEY = "runner-secret-key-for-pool-meta-tests"
ADMIN_KEY = "admin-secret-key-for-pool-meta-tests"
VIP_KEY = "vip-secret-key-for-pool-meta-tests"
PROV_KEY = "prov-secret-key-for-pool-meta-tests"
GROUP_KEY = "group-secret-key-for-pool-meta-tests"
SIGN_KEY = b"0123456789abcdef0123456789abcdef"


def _assert_uuid4(value: Any) -> str:
    assert isinstance(value, str)
    parsed = uuid.UUID(value)
    assert parsed.version == 4
    assert str(parsed) == value
    return value


def _start_daemon(
    config_source: Any, clock: FakeClock
) -> tuple[PoolEngine, CLIProxyDaemon]:
    engine = PoolEngine(
        config_source,
        options=PoolOptions(signing_key=SIGN_KEY, clock=clock),
    )
    _install_fakes(engine, clock)
    engine.tick()
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    )
    daemon.start()
    return engine, daemon


def test_load_pool_id_creates_0600_and_persists(tmp_path: Path) -> None:
    state_a = tmp_path / "pool-a"
    state_b = tmp_path / "pool-b"

    first = _assert_uuid4(load_pool_id(state_a))
    id_file = state_a / POOL_ID_FILENAME
    assert stat.S_IMODE(id_file.stat().st_mode) == 0o600
    assert id_file.read_text(encoding="ascii") == f"{first}\n"
    assert load_pool_id(state_a) == first
    assert _assert_uuid4(load_pool_id(state_b)) != first


def test_load_pool_id_concurrent_creation_agrees(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    barrier = threading.Barrier(8)

    def _worker() -> str:
        barrier.wait()
        return load_pool_id(state_dir)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: _worker(), range(8)))

    assert len(set(results)) == 1
    _assert_uuid4(results[0])
    assert [p.name for p in state_dir.iterdir()] == [POOL_ID_FILENAME]


def test_load_pool_id_rejects_corrupt_and_symlink_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    id_file = state_dir / POOL_ID_FILENAME

    for bad in ("", "not-a-uuid\n", str(uuid.uuid4()).upper() + "\n", "x" * 200):
        id_file.write_text(bad, encoding="ascii")
        with pytest.raises(ValueError):
            load_pool_id(state_dir)

    target = tmp_path / "real-id"
    target.write_text(f"{uuid.uuid4()}\n", encoding="ascii")
    id_file.unlink()
    id_file.symlink_to(target)
    with pytest.raises(OSError):
        load_pool_id(state_dir)

    id_file.unlink()
    id_file.symlink_to(tmp_path / "missing-target")
    with pytest.raises(OSError):
        load_pool_id(state_dir)


def test_client_spec_visibility_scope_semantics() -> None:
    open_claude = AccountSpec("cl-1", "claude", groups=frozenset({"team-a"}))
    cwd_codex = AccountSpec(
        "cx-1",
        "codex",
        groups=frozenset({"team-a"}),
        allowed_cwd_prefixes=("/workspace",),
    )
    vip_agy = AccountSpec(
        "ag-1",
        "agy",
        groups=frozenset({"team-b"}),
        allowed_clients=frozenset({"vip"}),
    )

    unrestricted_usage = ClientSpec("u", role="usage")
    unrestricted_runner = ClientSpec("r", role="runner")
    unrestricted_admin = ClientSpec("a", role="admin")
    vip = ClientSpec("vip", role="usage")
    all_provs = ClientSpec(
        "all-p",
        role="usage",
        allowed_providers=frozenset({"claude", "codex", "agy"}),
    )
    claude_only = ClientSpec(
        "cl-only", role="admin", allowed_providers=frozenset({"claude"})
    )
    team_a_only = ClientSpec(
        "team-a", role="admin", allowed_groups=frozenset({"team-a"})
    )

    assert unrestricted_usage.visibility_scope([]) == "full"
    assert unrestricted_usage.visibility_scope([open_claude, cwd_codex]) == "full"
    assert unrestricted_runner.visibility_scope([open_claude, cwd_codex]) == "full"
    assert unrestricted_admin.visibility_scope([open_claude, cwd_codex]) == "full"
    assert all_provs.visibility_scope([open_claude, cwd_codex]) == "full"

    assert unrestricted_admin.visibility_scope([open_claude, vip_agy]) == "scoped"
    assert unrestricted_usage.visibility_scope([open_claude, vip_agy]) == "scoped"
    assert vip.visibility_scope([open_claude, vip_agy]) == "full"

    assert claude_only.visibility_scope([]) == "scoped"
    assert claude_only.visibility_scope([open_claude]) == "scoped"
    assert team_a_only.visibility_scope([]) == "scoped"
    assert team_a_only.visibility_scope([open_claude, cwd_codex]) == "scoped"


def test_usage_and_history_pool_id_persists_across_restarts(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    clock = FakeClock()
    raw: dict[str, Any] = {
        "state_dir": str(state_dir),
        "probe_s": 0.0,
        "management": {"listen": "127.0.0.1", "port": 8733, "key": MGMT_KEY},
        "clients": [
            {"name": "observer", "key": USAGE_KEY, "role": "usage"},
            {"name": "runner", "key": RUNNER_KEY, "role": "runner"},
        ],
        "accounts": [
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
            {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")},
        ],
    }

    seen_ids: list[str] = []
    for _ in range(2):
        engine, daemon = _start_daemon(parse_config(raw), clock)
        try:
            assert daemon.management_url is not None
            qs = f"?since={clock() - 60}&until={clock() + 60}"
            endpoints = [
                (daemon.base_url, "/v1/usage", USAGE_KEY),
                (daemon.base_url, "/v1/usage", RUNNER_KEY),
                (daemon.base_url, f"/v1/usage/history{qs}", USAGE_KEY),
                (daemon.base_url, f"/v1/usage/history{qs}&provider=claude", USAGE_KEY),
                (daemon.management_url, "/v1/management/usage", MGMT_KEY),
                (daemon.management_url, f"/v1/management/usage/history{qs}", MGMT_KEY),
                (
                    daemon.management_url,
                    f"/v1/management/usage/history{qs}&account_id=cl-1",
                    MGMT_KEY,
                ),
            ]
            for base, path, key in endpoints:
                code, body = http_json(base, "GET", path, key)
                assert code == 200
                seen_ids.append(_assert_uuid4(body["pool_id"]))
                assert body["visibility_scope"] == "full"
            clock.advance(120.0)
        finally:
            daemon.stop()
            engine.close()

    assert len(set(seen_ids)) == 1
    assert (state_dir / POOL_ID_FILENAME).read_text(encoding="ascii").strip() == (
        seen_ids[0]
    )


def _assert_client_views(
    base_url: str,
    pool_id: str,
    history_qs: str,
    cases: list[tuple[str, str, set[str]]],
    *,
    check_no_leaks: bool = False,
) -> None:
    for key, expected_scope, expected_ids in cases:
        code, usage = http_json(base_url, "GET", "/v1/usage", key)
        assert code == 200
        assert usage["pool_id"] == pool_id
        assert usage["visibility_scope"] == expected_scope
        assert {a["id"] for a in usage["accounts"]} == expected_ids

        hcode, hist = http_json(base_url, "GET", f"/v1/usage/history{history_qs}", key)
        assert hcode == 200
        assert hist["pool_id"] == pool_id
        assert hist["visibility_scope"] == expected_scope
        assert {a["id"] for a in hist["points"][-1]["accounts"]} == expected_ids

        if check_no_leaks:
            dumped = json.dumps(usage) + json.dumps(hist)
            for secret_or_client in ("open-usage", "open-admin", USAGE_KEY, ADMIN_KEY):
                assert secret_or_client not in dumped


def test_usage_and_history_visibility_scope_across_clients_and_reload(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    clock = FakeClock()
    base_cfg: dict[str, Any] = {
        "state_dir": str(state_dir),
        "probe_s": 0.0,
        "management": {"listen": "127.0.0.1", "port": 8733, "key": MGMT_KEY},
        "clients": [
            {"name": "open-usage", "key": USAGE_KEY, "role": "usage"},
            {"name": "open-admin", "key": ADMIN_KEY, "role": "admin"},
            {"name": "vip", "key": VIP_KEY, "role": "usage"},
            {
                "name": "claude-only",
                "key": PROV_KEY,
                "role": "admin",
                "allowed_providers": ["claude"],
            },
            {
                "name": "group-only",
                "key": GROUP_KEY,
                "role": "usage",
                "allowed_groups": ["team-a"],
            },
        ],
        "accounts": [
            {
                "id": "cl-1",
                "provider": "claude",
                "home": str(tmp_path / "cl-1"),
                "groups": ["team-a"],
            },
            {
                "id": "cx-1",
                "provider": "codex",
                "home": str(tmp_path / "cx-1"),
                "groups": ["team-a"],
            },
        ],
    }
    store = ConfigStore(None, parse_config(base_cfg))
    engine, daemon = _start_daemon(store, clock)
    try:
        assert daemon.management_url is not None
        pool_id = _assert_uuid4(engine.pool_id)
        qs = f"?since={clock() - 60}&until={clock() + 60}"
        _assert_client_views(
            daemon.base_url,
            pool_id,
            qs,
            [
                (USAGE_KEY, "full", {"cl-1", "cx-1"}),
                (ADMIN_KEY, "full", {"cl-1", "cx-1"}),
                (VIP_KEY, "full", {"cl-1", "cx-1"}),
                (PROV_KEY, "scoped", {"cl-1"}),
                (GROUP_KEY, "scoped", {"cl-1", "cx-1"}),
            ],
        )

        with_vip_only = {
            **base_cfg,
            "accounts": [
                *base_cfg["accounts"],
                {
                    "id": "ag-vip",
                    "provider": "agy",
                    "home": str(tmp_path / "ag-vip"),
                    "groups": ["team-b"],
                    "allowed_clients": ["vip"],
                },
            ],
        }
        engine.reload(parse_config(with_vip_only))
        _install_fakes(engine, clock)
        clock.advance(120.0)
        engine.tick()
        qs_after = f"?since={clock() - 60}&until={clock() + 60}"
        _assert_client_views(
            daemon.base_url,
            pool_id,
            qs_after,
            [
                (USAGE_KEY, "scoped", {"cl-1", "cx-1"}),
                (ADMIN_KEY, "scoped", {"cl-1", "cx-1"}),
                (VIP_KEY, "full", {"cl-1", "cx-1", "ag-vip"}),
                (PROV_KEY, "scoped", {"cl-1"}),
                (GROUP_KEY, "scoped", {"cl-1", "cx-1"}),
            ],
            check_no_leaks=True,
        )

        mcode, musage = http_json(
            daemon.management_url, "GET", "/v1/management/usage", MGMT_KEY
        )
        assert mcode == 200
        assert musage["pool_id"] == pool_id
        assert musage["visibility_scope"] == "full"
        assert {a["id"] for a in musage["accounts"]} == {"cl-1", "cx-1", "ag-vip"}

        mhcode, mhist = http_json(
            daemon.management_url,
            "GET",
            f"/v1/management/usage/history{qs_after}",
            MGMT_KEY,
        )
        assert mhcode == 200
        assert mhist["pool_id"] == pool_id
        assert mhist["visibility_scope"] == "full"
        assert {a["id"] for a in mhist["points"][-1]["accounts"]} == {
            "cl-1",
            "cx-1",
            "ag-vip",
        }
    finally:
        daemon.stop()
        engine.close()
