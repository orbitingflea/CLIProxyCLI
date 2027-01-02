"""Focused tests for the proven `failover` acquisition state machine."""

from __future__ import annotations

import random
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from test_daemon_server import RUNNER_KEY, SIGN_KEY, _FakeClock, _install_fake_adapters

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.daemon.pool_acquire import combine_failures, provider_order
from cliproxycli.model import (
    AcquireRequest,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
)
from cliproxycli.programs import ProgramError
from cliproxycli.providers.base import RefreshError


def _make_engine(
    tmp_path: Path, accounts: list[dict[str, Any]]
) -> tuple[_FakeClock, PoolEngine, dict[str, Any]]:
    clock = _FakeClock()
    cfg = parse_config(
        {
            "state_dir": str(tmp_path / "state"),
            "probe_s": 0,
            "policy": {"alternate_route_prob": 1.0},
            "clients": [{"name": "runner1", "key": RUNNER_KEY, "role": "runner"}],
            "accounts": accounts,
        }
    )
    eng = PoolEngine(
        cfg,
        options=PoolOptions(signing_key=SIGN_KEY, clock=clock, rng=random.Random(3)),
    )
    adapters = _install_fake_adapters(eng, clock)
    now = clock()
    with eng.lock:
        for acc in accounts:
            aid = acc["id"]
            prov = acc["provider"]
            if prov == "agy":
                eng.snapshots[aid] = UsageSnapshot(
                    aid,
                    prov,
                    "healthy",
                    now,
                    families=MappingProxyType(
                        {"3p": QuotaWindows(WindowUsage(0.10, now + 3600.0))}
                    ),
                )
            else:
                eng.snapshots[aid] = UsageSnapshot(
                    aid,
                    prov,
                    "healthy",
                    now,
                    QuotaWindows(WindowUsage(0.10, now + 3600.0)),
                )
    return clock, eng, adapters


def test_sticky_issue_failure_clears_sticky_and_reclassifies_no_scoped(
    tmp_path: Path,
) -> None:
    _clock, eng, adapters = _make_engine(
        tmp_path,
        [
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
            {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
        ],
    )
    try:

        def _fail_issue(*_args: Any, **_kwargs: Any) -> Any:
            raise RefreshError("token expired")

        adapters["cl-1"].issue_credential = _fail_issue
        adapters["ag-1"].issue_credential = _fail_issue

        out = eng.acquire(
            "runner1",
            "sticky-fail",
            AcquireRequest(
                "claude",
                "short",
                "runner1",
                model="claude-opus-4-6",
                current_account_id="cl-1",
                alternate_providers=("agy",),
            ),
            client_key=RUNNER_KEY,
        )
        assert not out.ok
        assert out.no_account_reason == "all_unhealthy"
        assert out.retry_after_s is None
    finally:
        eng.close()


def test_commit_denied_with_error_or_stale_seq_aborts_without_failover(
    tmp_path: Path,
) -> None:
    _clock, eng, adapters = _make_engine(
        tmp_path,
        [
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
            {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
        ],
    )
    try:
        issued: list[str] = []
        orig_agy = adapters["ag-1"].issue_credential
        orig_cl = adapters["cl-1"].issue_credential

        def _agy_with_overtake(ctx: Any) -> Any:
            issued.append("ag-1")
            eng.acquire(
                "runner1",
                "race-lease",
                AcquireRequest(
                    "claude",
                    "call",
                    "runner1",
                    model="claude-opus-4-6",
                    request_seq=20,
                ),
                client_key=RUNNER_KEY,
            )
            return orig_agy(ctx)

        def _cl_track(ctx: Any) -> Any:
            issued.append("cl-1")
            return orig_cl(ctx)

        adapters["ag-1"].issue_credential = _agy_with_overtake
        adapters["cl-1"].issue_credential = _cl_track

        stale = eng.acquire(
            "runner1",
            "race-lease",
            AcquireRequest(
                "claude",
                "call",
                "runner1",
                model="claude-opus-4-6",
                alternate_providers=("agy",),
                request_seq=10,
            ),
            client_key=RUNNER_KEY,
        )
        assert not stale.ok
        assert stale.no_account_reason is None
        assert stale.error is None
        assert issued == ["ag-1", "cl-1"]
    finally:
        eng.close()


def test_commit_failed_exhausts_retry_budget_and_falls_back(tmp_path: Path) -> None:
    _clock, eng, adapters = _make_engine(
        tmp_path,
        [
            {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
            {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
        ],
    )
    try:
        agy_calls = 0
        orig_agy = adapters["ag-1"].issue_credential

        def _always_stale_agy(ctx: Any) -> Any:
            nonlocal agy_calls
            agy_calls += 1
            with eng.lock:
                eng.login_versions["ag-1"] = eng.login_versions.get("ag-1", 0) + 1
            return orig_agy(ctx)

        adapters["ag-1"].issue_credential = _always_stale_agy
        out = eng.acquire(
            "runner1",
            "retry-fb",
            AcquireRequest(
                "claude",
                "call",
                "runner1",
                model="claude-opus-4-6",
                alternate_providers=("agy",),
            ),
            client_key=RUNNER_KEY,
        )
        assert out.ok and out.lease is not None
        assert out.lease.provider == "claude"
        assert agy_calls == len(eng.accounts) + 1
    finally:
        eng.close()


def test_combine_failures_primary_authority_and_session_refusal_after_terminal(
    tmp_path: Path,
) -> None:
    assert combine_failures("claude", []) == (None, None)
    assert combine_failures(
        "claude",
        [
            ("agy", "all_rate_limited", 15.0),
            ("codex", "all_exhausted", 5.0),
        ],
    ) == (None, 5.0)
    assert combine_failures(
        "claude",
        [
            ("agy", "all_rate_limited", 15.0),
            ("claude", None, 20.0),
            ("claude", "concurrency_limited", 40.0),
        ],
    ) == ("concurrency_limited", 15.0)

    req = AcquireRequest(
        "claude", "call", "r1", alternate_providers=("claude", "agy", "agy")
    )
    assert provider_order(req, None, alternate_route_prob=1.0) == ("agy", "claude")

    _clock, eng, _adapters = _make_engine(
        tmp_path,
        [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}],
    )
    try:
        prog = eng.snapshots.program
        sid, prov, sticky = prog.ask(
            "failover_start\t0.0\t0.0\tclaude\tagy\t\t0\t0\t1"
        ).split("\t")
        assert (prov, sticky) == ("claude", "0")
        assert prog.ask(f"failover_committed\t0.0\t0.0\t{sid}") == "win"
        assert prog.ask(f"failover_commit_failed\t0.0\t0.0\t{sid}") == "refused"
        assert prog.ask(f"failover_close\t0.0\t0.0\t{sid}") == ""
        with pytest.raises(ProgramError):
            prog.ask(f"failover_close\t0.0\t0.0\t{sid}")
    finally:
        eng.close()


def test_special_chars_in_account_id_and_exception_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clock, eng, adapters = _make_engine(
        tmp_path,
        [
            {"id": 'cl,"a\tb', "provider": "claude", "home": str(tmp_path / "cl-1")},
            {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "cl-2")},
        ],
    )
    try:

        def _fail_issue(*_args: Any, **_kwargs: Any) -> Any:
            raise RefreshError("bad token")

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise OSError("disk full")

        adapters['cl,"a\tb'].issue_credential = _fail_issue
        out = eng.acquire(
            "runner1",
            "special-id",
            AcquireRequest(
                "claude",
                "short",
                "runner1",
                model="claude-opus-4-6",
                current_account_id='cl,"a\tb',
            ),
            client_key=RUNNER_KEY,
        )
        assert out.ok and out.lease is not None
        assert out.lease.account_id == "cl-2"

        monkeypatch.setattr(eng.lease_core, "grant", _boom)
        with pytest.raises(OSError, match="disk full"):
            eng.acquire(
                "runner1",
                "crash-cleanup",
                AcquireRequest("claude", "call", "runner1", model="claude-opus-4-6"),
                client_key=RUNNER_KEY,
            )
        prog = eng.snapshots.program
        sid, _, _ = prog.ask("failover_start\t0.0\t0.0\tclaude\t\t\t0\t0\t1").split(
            "\t"
        )
        with pytest.raises(ProgramError):
            prog.ask(f"failover_close\t0.0\t0.0\t{int(sid) - 1}")
        assert prog.ask(f"failover_close\t0.0\t0.0\t{sid}") == ""
    finally:
        eng.close()
