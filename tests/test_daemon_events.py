"""Unit and integration tests for local secret-free JSONL event logging."""

from __future__ import annotations

import contextlib
import json
import os
import stat
from collections.abc import Generator
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from test_daemon_pool import (
    KEY_A,
    KEY_B,
    KEY_USAGE,
    SIGN_KEY,
    FakeAdapter,
    FakeClock,
    _install_fakes,
)

from cliproxycli.config import parse_config
from cliproxycli.daemon.events import EVENT_LOG_FILE, EventLogger
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.types import (
    LeaseReport,
    PoolEvent,
    PoolOptions,
    SyncItem,
)
from cliproxycli.model import (
    AcquireRequest,
    ForcedSwitch,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.proxy.limits import UpstreamObservation


def _read_events(state_dir: Path) -> list[dict[str, Any]]:
    path = state_dir / EVENT_LOG_FILE
    assert path.is_file()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


@contextlib.contextmanager
def _make_engine(
    state_dir: Path,
    clock: FakeClock,
    *,
    clients: list[dict[str, Any]] | None = None,
    accounts: list[dict[str, Any]] | None = None,
) -> Generator[tuple[PoolEngine, dict[str, FakeAdapter]]]:
    cfg = parse_config(
        {
            "state_dir": str(state_dir),
            "clients": clients
            or [
                {"name": "runner-a", "key": KEY_A, "role": "runner"},
                {"name": "runner-b", "key": KEY_B, "role": "runner"},
                {"name": "usage-only", "key": KEY_USAGE, "role": "usage"},
            ],
            "accounts": accounts
            or [
                {"id": "cl-1", "provider": "claude", "groups": ["main"]},
                {"id": "cl-2", "provider": "claude", "groups": ["alt"]},
                {"id": "ag-1", "provider": "agy"},
            ],
        }
    )
    engine = PoolEngine(cfg, options=PoolOptions(signing_key=SIGN_KEY, clock=clock))
    try:
        yield engine, _install_fakes(engine, clock)
    finally:
        engine.close()


def test_select_event_logs_r6_inputs_claude_family_scope_and_keep_current(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(
        state_dir,
        clock,
        clients=[
            {
                "name": "runner-a",
                "key": KEY_A,
                "role": "runner",
                "allowed_groups": ["main"],
                "max_concurrent_leases": 2,
            },
        ],
        accounts=[
            {
                "id": "cl-1",
                "provider": "claude",
                "groups": ["main"],
                "max_concurrent_leases": 1,
            },
            {"id": "cl-2", "provider": "claude", "groups": ["main"]},
            {"id": "cl-3", "provider": "claude", "groups": ["other"]},
            {"id": "cl-off", "provider": "claude", "disabled": True},
        ],
    ) as (engine, _):
        now = clock()
        with engine.lock:
            engine.snapshots["cl-1"] = UsageSnapshot(
                "cl-1",
                "claude",
                "healthy",
                now,
                QuotaWindows(
                    WindowUsage(0.15, now + 3600.0), WindowUsage(0.25, now + 86400.0)
                ),
                MappingProxyType(
                    {"sonnet": QuotaWindows(None, WindowUsage(0.45, now + 72000.0))}
                ),
            )
            engine.snapshots["cl-2"] = UsageSnapshot(
                "cl-2",
                "claude",
                "healthy",
                now,
                QuotaWindows(
                    WindowUsage(0.98, now + 1800.0), WindowUsage(0.10, now + 86400.0)
                ),
            )

        out1 = engine.acquire(
            "runner-a",
            "lease-1",
            AcquireRequest(
                "claude", "long", "runner-a", cwd="/srv/app", model="claude-sonnet-4-6"
            ),
            client_key=KEY_A,
        )
        assert out1.ok and out1.lease is not None and out1.lease.account_id == "cl-1"
        ev1 = _read_events(state_dir)[0]
        assert (ev1["event"], ev1["client"], ev1["lease_id"]) == (
            "select",
            "runner-a",
            "lease-1",
        )
        assert (ev1["provider"], ev1["lane"], ev1["model"]) == (
            "claude",
            "long",
            "claude-sonnet-4-6",
        )
        assert "proxy_mode" not in ev1 and ev1["account_id"] == "cl-1"
        assert ev1["lease_epoch"] == out1.lease.lease_epoch
        assert ev1["reason"] == "selected" and ev1["no_account_reason"] is None
        assert ev1["error"] is None
        att = ev1["attempts"][0]
        assert att["family"] == "sonnet"
        assert (att["client_active_leases"], att["client_max_concurrent_leases"]) == (
            0,
            2,
        )
        assert att["policy"]["alpha_long"] == 2.5 and att["policy"]["beta"] == 0.5
        by_id = {c["id"]: c for c in att["candidates"]}
        assert by_id["cl-1"]["status"] == "eligible"
        assert by_id["cl-1"]["max_concurrent_leases"] == 1
        assert by_id["cl-1"]["h5"] == pytest.approx(1.0 - 0.15 / 0.97, abs=1e-3)
        assert by_id["cl-1"]["h7_total"] == pytest.approx(1.0 - 0.25 / 0.99, abs=1e-3)
        assert by_id["cl-1"]["h7_sonnet"] == pytest.approx(1.0 - 0.45 / 0.99, abs=1e-3)
        assert by_id["cl-1"]["tau7_sonnet_h"] == 20.0
        assert by_id["cl-2"]["status"] == "exhausted"
        assert by_id["cl-3"]["status"] == "out_of_scope"
        assert by_id["cl-off"]["status"] == "disabled"

        out2 = engine.acquire(
            "runner-a",
            "lease-1",
            AcquireRequest("claude", "long", "runner-a", model="claude-sonnet-4-6"),
            client_key=KEY_A,
        )
        assert out2.ok and out2.selection_reason == "keep_current"
        ev2 = _read_events(state_dir)[-1]
        assert ev2["current_account_id"] == "cl-1" and ev2["reason"] == "keep_current"


def test_select_event_logs_caps_cooldowns_and_skips_unauthenticated(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(
        state_dir,
        clock,
        clients=[
            {
                "name": "runner-a",
                "key": KEY_A,
                "role": "runner",
                "max_concurrent_leases": 1,
            },
            {"name": "runner-b", "key": KEY_B, "role": "runner"},
        ],
        accounts=[
            {"id": "cl-1", "provider": "claude", "max_concurrent_leases": 1},
            {"id": "ag-1", "provider": "agy"},
        ],
    ) as (engine, _):
        engine.tick()
        assert engine.acquire(
            "runner-a",
            "lease-1",
            AcquireRequest("claude", "long", "runner-a"),
            client_key=KEY_A,
        ).ok

        out_cap = engine.acquire(
            "runner-a",
            "lease-2",
            AcquireRequest("claude", "call", "runner-a"),
            client_key=KEY_A,
        )
        assert not out_cap.ok and out_cap.no_account_reason == "concurrency_limited"
        ev_cap = _read_events(state_dir)[-1]
        att_cap = ev_cap["attempts"][0]
        assert ev_cap["no_account_reason"] == "concurrency_limited"
        assert (
            att_cap["client_active_leases"],
            att_cap["client_max_concurrent_leases"],
        ) == (1, 1)
        c1 = att_cap["candidates"][0]
        assert c1["status"] == "concurrency_limited" and c1["active_leases"] == 1
        assert c1["load"] == 1.0

        engine.observe_upstream_status(
            UpstreamObservation(
                account_id="ag-1",
                provider="agy",
                client_name="runner-b",
                lease_id="prior-lease",
                status_code=429,
                retry_after_s=120.0,
                host="cloudcode-pa.googleapis.com",
                observed_at=clock(),
                ticket=engine.snapshots.ticket(),
            )
        )
        out_cd = engine.acquire(
            "runner-b",
            "lease-ag",
            AcquireRequest("agy", "call", "runner-b", model="claude-opus-4-6"),
            client_key=KEY_B,
        )
        assert not out_cd.ok and out_cd.no_account_reason == "all_rate_limited"
        ev_cd = _read_events(state_dir)[-1]
        assert "proxy_mode" not in ev_cd and ev_cd["attempts"][0]["family"] == "3p"
        ag = ev_cd["attempts"][0]["candidates"][0]
        assert ag["status"] == "rate_limited"
        assert ag["limited_for_s"] == pytest.approx(120.0, abs=0.5)

        before = len(_read_events(state_dir))
        bad = engine.acquire(
            "runner-a",
            "bad-key",
            AcquireRequest("claude", "call", "runner-a"),
            client_key="wrong-key-" + "0" * 16,
        )
        assert not bad.ok and bad.error == "unauthorized"
        assert not engine.acquire(
            "ghost-client",
            "bad-client",
            AcquireRequest("claude", "call", "ghost-client"),
        ).ok
        assert len(_read_events(state_dir)) == before


def test_select_issue_failure_commit_race_and_all_unhealthy(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(
        state_dir,
        clock,
        accounts=[
            {"id": "cl-1", "provider": "claude", "backup": 0},
            {"id": "cl-2", "provider": "claude", "backup": 1},
        ],
    ) as (engine, fakes):
        engine.tick()

        fakes["cl-1"].fail_issue = True
        out_fb = engine.acquire(
            "runner-a",
            "fb-1",
            AcquireRequest("claude", "call", "runner-a"),
            client_key=KEY_A,
        )
        assert (
            out_fb.ok and out_fb.lease is not None and out_fb.lease.account_id == "cl-2"
        )
        ev_fb = _read_events(state_dir)[-1]
        assert len(ev_fb["attempts"]) == 2
        assert ev_fb["attempts"][0]["issue_failed"] is True
        att2 = {c["id"]: c for c in ev_fb["attempts"][1]["candidates"]}
        assert att2["cl-1"]["status"] == "issue_failed"

        class _RacyAdapter(FakeAdapter):
            def issue_credential(self, ctx: Any = None) -> Any:
                cred = super().issue_credential(ctx)
                with engine.lock:
                    engine.snapshots["cl-1"] = UsageSnapshot(
                        "cl-1", "claude", "error", clock()
                    )
                return cred

        healthy_snap = UsageSnapshot(
            "cl-1",
            "claude",
            "healthy",
            clock(),
            QuotaWindows(WindowUsage(0.05, clock() + 3600.0)),
        )
        with engine.lock:
            engine.snapshots["cl-1"] = healthy_snap
            engine.adapters["cl-1"] = _RacyAdapter(
                "cl-1", "claude", fakes["cl-1"].home, clock
            )
        out_race = engine.acquire(
            "runner-a",
            "race-1",
            AcquireRequest("claude", "call", "runner-a"),
            client_key=KEY_A,
        )
        assert out_race.ok and out_race.lease is not None
        assert out_race.lease.account_id == "cl-2"
        ev_race = _read_events(state_dir)[-1]
        assert len(ev_race["attempts"]) == 2
        assert ev_race["attempts"][0]["commit_failed"] is True

        fakes["cl-1"].fail_issue = fakes["cl-2"].fail_issue = True
        with engine.lock:
            engine.adapters["cl-1"] = fakes["cl-1"]
            for aid in ("cl-1", "cl-2"):
                engine.snapshots[aid] = UsageSnapshot(
                    aid,
                    "claude",
                    "healthy",
                    clock(),
                    QuotaWindows(WindowUsage(0.1, clock() + 3600.0)),
                )
        out_none = engine.acquire(
            "runner-a",
            "fb-none",
            AcquireRequest("claude", "call", "runner-a"),
            client_key=KEY_A,
        )
        assert not out_none.ok and out_none.no_account_reason == "all_unhealthy"
        ev_none = _read_events(state_dir)[-1]
        assert ev_none["no_account_reason"] == "all_unhealthy"
        assert ev_none["attempts"][-1]["no_account_reason"] == "all_unhealthy"


def test_forced_switches_sync_dedup_revocations_reload_and_zero_secrets(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(
        state_dir,
        clock,
        accounts=[
            {"id": "cl-1", "provider": "claude"},
            {"id": "ag-1", "provider": "agy"},
        ],
    ) as (engine, _):
        engine.tick()

        out_cl = engine.acquire(
            "runner-a",
            "l-cl",
            AcquireRequest("claude", "long", "runner-a", model="claude-sonnet-4-6"),
            client_key=KEY_A,
        )
        assert out_cl.ok and out_cl.lease is not None
        engine.report(
            "runner-a",
            "l-cl",
            out_cl.lease.lease_epoch,
            LeaseReport(error_kind="needs_login"),
        )
        engine.tick()
        sw_cl = [
            e
            for e in _read_events(state_dir)
            if e["event"] == "forced_switch" and e["lease_id"] == "l-cl"
        ]
        assert len(sw_cl) == 1
        assert (sw_cl[0]["provider"], sw_cl[0]["account_id"], sw_cl[0]["lane"]) == (
            "claude",
            "cl-1",
            "long",
        )
        assert sw_cl[0]["model"] == "claude-sonnet-4-6" and "proxy_mode" not in sw_cl[0]
        assert sw_cl[0]["reason"] == "needs_login"

        out_ag = engine.acquire(
            "runner-a",
            "l-ag",
            AcquireRequest("agy", "call", "runner-a"),
            client_key=KEY_A,
        )
        assert out_ag.ok and out_ag.lease is not None and out_ag.lease_token is not None
        with engine.lock:
            engine.snapshots["ag-1"] = UsageSnapshot(
                "ag-1", "agy", "needs_login", clock()
            )
        seen_sse: list[PoolEvent] = []
        engine.subscribe(seen_sse.append)
        assert engine.sync("runner-a", [SyncItem(out_ag.lease_token)])[0].status == (
            "restart_required"
        )
        engine.tick()
        assert any(
            isinstance(ev, ForcedSwitch) and ev.lease_id == "l-ag" for ev in seen_sse
        )
        sw_ag = [
            e
            for e in _read_events(state_dir)
            if e["event"] == "forced_switch" and e["lease_id"] == "l-ag"
        ]
        assert len(sw_ag) == 1 and sw_ag[0]["reason"] == "needs_login"

        with engine.lock:
            engine.snapshots["cl-1"] = UsageSnapshot(
                "cl-1",
                "claude",
                "healthy",
                clock(),
                QuotaWindows(WindowUsage(0.1, clock() + 3600.0)),
            )
        assert engine.acquire(
            "runner-b",
            "l-rev",
            AcquireRequest("claude", "short", "runner-b"),
            client_key=KEY_B,
        ).ok
        engine.revoke_lease("runner-b", "l-rev")
        sw_rev = [
            e
            for e in _read_events(state_dir)
            if e["event"] == "forced_switch" and e["lease_id"] == "l-rev"
        ]
        assert len(sw_rev) == 1 and sw_rev[0]["reason"] == "client_revoked"
        assert "proxy_mode" not in sw_rev[0]

        assert engine.acquire(
            "runner-b",
            "l-rel",
            AcquireRequest("claude", "short", "runner-b"),
            client_key=KEY_B,
        ).ok
        new_state = tmp_path / "state-reloaded"
        engine.reload(
            parse_config(
                {
                    "state_dir": str(new_state),
                    "clients": [{"name": "runner-a", "key": KEY_A, "role": "runner"}],
                    "accounts": [{"id": "cl-1", "provider": "claude"}],
                }
            )
        )
        assert not (new_state / EVENT_LOG_FILE).exists()
        sw_rel = [
            e
            for e in _read_events(state_dir)
            if e["event"] == "forced_switch" and e["lease_id"] == "l-rel"
        ]
        assert len(sw_rel) == 1 and sw_rel[0]["reason"] == "client_revoked"

        raw_all = (state_dir / EVENT_LOG_FILE).read_text(encoding="utf-8")
        for forbidden in (
            KEY_A,
            KEY_B,
            KEY_USAGE,
            "real-cl-1",
            "real-ag-1",
            "dummy-no-refresh",
            "@example.test",
            str(state_dir),
            str(new_state),
            out_ag.lease_token,
        ):
            assert forbidden not in raw_all


def test_event_logger_refuses_symlink_and_fifo(tmp_path: Path) -> None:
    sym_dir = tmp_path / "sym-state"
    sym_dir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    (sym_dir / EVENT_LOG_FILE).symlink_to(outside)
    EventLogger(sym_dir).write({"event": "select", "client": "c", "lease_id": "sym"})
    assert outside.read_text(encoding="utf-8") == "keep"

    fifo_dir = tmp_path / "fifo-state"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / EVENT_LOG_FILE)
    EventLogger(fifo_dir).write({"event": "select", "client": "c", "lease_id": "fifo"})
    assert stat.S_ISFIFO(os.lstat(fifo_dir / EVENT_LOG_FILE).st_mode)


def test_candidate_cap_precedes_quota_and_sync_logs_supplied_model(
    tmp_path: Path,
) -> None:
    clock, state_dir = FakeClock(), tmp_path / "state"
    with _make_engine(
        state_dir,
        clock,
        clients=[{"name": "runner-a", "key": KEY_A, "role": "runner"}],
        accounts=[
            {
                "id": "cl-1",
                "provider": "claude",
                "max_concurrent_leases": 1,
                "leave_when_used_up": True,
            }
        ],
    ) as (engine, _):
        now = clock()
        with engine.lock:
            engine.snapshots["cl-1"] = UsageSnapshot(
                "cl-1",
                "claude",
                "healthy",
                now,
                QuotaWindows(
                    WindowUsage(0.10, now + 3600.0), WindowUsage(0.10, now + 86400.0)
                ),
                MappingProxyType(
                    {"sonnet": QuotaWindows(None, WindowUsage(1.0, now + 72000.0))}
                ),
            )
        out = engine.acquire(
            "runner-a",
            "l-1",
            AcquireRequest("claude", "long", "runner-a"),
            client_key=KEY_A,
        )
        assert out.ok and out.lease_token is not None

        out2 = engine.acquire(
            "runner-a",
            "l-2",
            AcquireRequest("claude", "call", "runner-a", model="claude-sonnet-4-6"),
            client_key=KEY_A,
        )
        assert not out2.ok
        ev2 = _read_events(state_dir)[-1]
        assert ev2["attempts"][0]["candidates"][0]["status"] == "concurrency_limited"

        res = engine.sync(
            "runner-a", [SyncItem(out.lease_token, model="claude-sonnet-4-6")]
        )
        assert res[0].status == "restart_required"
        sw = [e for e in _read_events(state_dir) if e["event"] == "forced_switch"][-1]
        assert sw["lease_id"] == "l-1" and sw["model"] == "claude-sonnet-4-6"
