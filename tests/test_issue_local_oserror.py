"""Regression tests for local OS resource errors during credential issuance."""

from __future__ import annotations

import errno
import json
import logging
import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from _contribute_helpers import MGMT_KEY
from _http_helpers import http_json
from test_daemon_pool import (
    KEY_A,
    SIGN_KEY,
    FakeClock,
    RecordingWaker,
    _cfg,
    _install_fakes,
)

from cliproxycli.config import AccountConfig, parse_config
from cliproxycli.daemon import CLIProxyDaemon, DaemonOptions, PoolEngine, PoolOptions
from cliproxycli.daemon.pool_ops import (
    apply_credential_refresh,
    issue_credential_refresh,
    refresh_due_credentials,
)
from cliproxycli.daemon.pool_state import next_wake_time
from cliproxycli.daemon.types import PoolEvent, SyncItem
from cliproxycli.files import (
    read_regular_bytes as _real_read_regular_bytes,
)
from cliproxycli.files import (
    read_regular_file as _real_read_regular_file,
)
from cliproxycli.model import AccountSpec, AcquireRequest, ForcedSwitch
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.agy import AgyAdapter
from cliproxycli.providers.base import LIMITED, IssuedCredential, LeaseContext
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.codex import CodexAdapter
from cliproxycli.proxy.types import ProxyLeaseContext

_LOCAL_ERRNOS = (errno.EMFILE, errno.ENFILE, errno.ENOMEM)


def _agy_pool_cfg(tmp_path: Path) -> dict[str, object]:
    return _cfg(
        tmp_path,
        accounts=[
            {"id": "ag-1", "provider": "agy", "home": str(tmp_path / "ag-1")},
            {
                "id": "ag-2",
                "provider": "agy",
                "home": str(tmp_path / "ag-2"),
                "backup": 1,
            },
        ],
        management={"key": MGMT_KEY},
    )


@pytest.mark.parametrize("err_no", _LOCAL_ERRNOS)
def test_acquire_local_oserror_does_not_mark_account_error_or_evict_leases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    err_no: int,
) -> None:
    clock = FakeClock()
    cfg = parse_config(_agy_pool_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        waker = RecordingWaker(eng)
        events: list[PoolEvent] = []
        eng.set_tunnel_waker(waker)
        eng.subscribe(lambda ev: (events.append(ev), True)[1])
        eng.tick()

        existing = [
            eng.acquire("px", f"live-{i}", AcquireRequest("agy", "long", "px"))
            for i in range(3)
        ]
        assert all(
            out.ok and out.lease is not None and out.lease.account_id == "ag-1"
            for out in existing
        )
        ag2_calls_before = fakes["ag-2"].issue_calls

        orig_issue = fakes["ag-1"].issue_credential

        def _fail_local(_ctx: LeaseContext | None = None) -> IssuedCredential:
            raise OSError(err_no, os.strerror(err_no), "/private/token-path")

        monkeypatch.setattr(fakes["ag-1"], "issue_credential", _fail_local)
        with (
            caplog.at_level(logging.WARNING, logger="cliproxycli.daemon.pool"),
            pytest.raises(OSError) as exc_info,
        ):
            eng.acquire("px", "new-lease", AcquireRequest("agy", "long", "px"))

        assert exc_info.value.errno == err_no
        assert exc_info.value.filename is None
        assert exc_info.value.__cause__ is None
        assert eng.snapshot().snapshots["ag-1"].health == "healthy"
        assert fakes["ag-2"].issue_calls == ag2_calls_before
        assert not [e for e in events if isinstance(e, ForcedSwitch)]
        assert waker.closed == []
        for out in existing:
            assert out.lease is not None
            live = eng.resolve_proxy_lease(
                "px", out.lease.lease_id, out.lease.lease_epoch
            )
            assert isinstance(live, ProxyLeaseContext)

        code = errno.errorcode[err_no]
        assert any(
            f"errno={err_no}" in rec.getMessage() and code in rec.getMessage()
            for rec in caplog.records
        )
        assert not any(
            "/private/token-path" in rec.getMessage() for rec in caplog.records
        )

        monkeypatch.setattr(fakes["ag-1"], "issue_credential", orig_issue)
        recovered = eng.acquire("px", "new-lease", AcquireRequest("agy", "long", "px"))
        assert recovered.ok and recovered.lease is not None
        assert recovered.lease.account_id == "ag-1"


def test_http_acquire_returns_500_on_emfile_and_keeps_active_leases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_agy_pool_cfg(tmp_path))
    eng = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    fakes = _install_fakes(eng, clock)
    eng.tick()
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    ).start()
    try:
        code, first = http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            KEY_A,
            {"lease_id": "live-1", "provider": "agy", "lane": "long"},
        )
        assert code == 200 and first["account_id"] == "ag-1"

        def _emfile(_ctx: LeaseContext | None = None) -> IssuedCredential:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

        monkeypatch.setattr(fakes["ag-1"], "issue_credential", _emfile)
        err_code, err_body = http_json(
            daemon.base_url,
            "POST",
            "/v1/leases/acquire",
            KEY_A,
            {"lease_id": "live-2", "provider": "agy", "lane": "long"},
        )
        assert err_code == 500 and err_body == {"error": "internal_error"}
        assert eng.snapshot().snapshots["ag-1"].health == "healthy"
        assert eng.resolve_proxy_lease("px", "live-1", first["lease_epoch"]) is not None

        assert daemon.management_url is not None
        ref_code, ref_body = http_json(
            daemon.management_url,
            "POST",
            "/v1/management/accounts/ag-1/refresh",
            MGMT_KEY,
            {},
        )
        assert ref_code == 502 and ref_body == {"error": "refresh_failed"}
        assert eng.snapshot().snapshots["ag-1"].health == "healthy"
        assert eng.resolve_proxy_lease("px", "live-1", first["lease_epoch"]) is not None
    finally:
        daemon.stop()
        eng.close()


def test_sync_and_background_refresh_preserve_account_and_leases_on_emfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_agy_pool_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        events: list[PoolEvent] = []
        eng.subscribe(lambda ev: (events.append(ev), True)[1])
        eng.tick()

        acq = eng.acquire("px", "live-1", AcquireRequest("agy", "long", "px"))
        assert acq.ok and acq.lease is not None and acq.lease_token is not None

        def _emfile(_ctx: LeaseContext | None = None) -> IssuedCredential:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

        monkeypatch.setattr(fakes["ag-1"], "issue_credential", _emfile)

        with eng.lock:
            eng.token_cache.pop("ag-1")
        with pytest.raises(OSError) as sync_exc:
            eng.sync("px", [SyncItem(acq.lease_token)])
        assert sync_exc.value.errno == errno.EMFILE
        assert eng.snapshot().snapshots["ag-1"].health == "healthy"
        assert not [e for e in events if isinstance(e, ForcedSwitch)]
        assert len(eng.active_leases()) == 1

        acq2 = eng.acquire(
            "px",
            "live-2",
            AcquireRequest(
                "agy", "long", "px", exclude_account_ids=frozenset({"ag-1"})
            ),
        )
        assert acq2.ok and acq2.lease is not None and acq2.lease.account_id == "ag-2"
        with eng.lock:
            eng.token_cache.pop("ag-2")
        ag2_before = fakes["ag-2"].issue_calls

        refresh_due_credentials(eng, clock())

        assert eng.snapshot().snapshots["ag-1"].health == "healthy"
        assert not [e for e in events if isinstance(e, ForcedSwitch)]
        assert fakes["ag-2"].issue_calls == ag2_before + 1
        assert "ag-2" in eng.token_cache
        with eng.lock:
            login_due = eng.snapshots.login_due("ag-1")
            eng.cfg = replace(eng.cfg, poll_interval_s=300.0)
        assert login_due > clock()
        wake = next_wake_time(eng, clock(), None)
        assert wake == login_due


def test_acquire_local_oserror_persists_request_seq_and_records_select_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_agy_pool_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()

        def _emfile(_ctx: LeaseContext | None = None) -> IssuedCredential:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), "/private/cred")

        monkeypatch.setattr(fakes["ag-1"], "issue_credential", _emfile)
        with pytest.raises(OSError) as exc_info:
            eng.acquire(
                "px", "seq-1", AcquireRequest("agy", "long", "px", request_seq=5)
            )
        assert exc_info.value.errno == errno.EMFILE
        assert exc_info.value.filename is None

        event_path = Path(cfg.state_dir) / "events.jsonl"
        select_events = [
            json.loads(line)
            for line in event_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert any(
            ev.get("event") == "select"
            and ev.get("lease_id") == "seq-1"
            and ev.get("error") == "internal_error"
            for ev in select_events
        )

        with closing(
            PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
        ) as eng2:
            _install_fakes(eng2, clock)
            eng2.tick()
            older = eng2.acquire(
                "px", "seq-1", AcquireRequest("agy", "long", "px", request_seq=4)
            )
            assert not older.ok


def test_agy_finish_probe_preserves_rate_limit_cooldown_on_usage_emfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_750_000_000.0
    agy_home = tmp_path / "agy-home"
    agy_home.mkdir(mode=0o700)
    agy = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(agy_home)),
        parse_config({}),
        clock=lambda: now,
    )
    monkeypatch.setattr(
        agy,
        "_run_usage_read",
        lambda **_kwargs: (_ for _ in ()).throw(
            OSError(errno.EMFILE, os.strerror(errno.EMFILE), "/private/agy")
        ),
    )
    outcome, snap, why = agy._finish_probe(
        (LIMITED, "rate limited"), now, ("gemini-3-pro", "gemini-pro"), "who-1"
    )
    assert outcome == LIMITED
    assert why == "rate limited"
    assert snap is not None
    assert snap.family_limited_until.get("gemini") is not None
    assert snap.family_limited_until["gemini"] > now


def test_non_resource_oserror_still_marks_account_error_and_logs_errno(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    cfg = parse_config(_agy_pool_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()

        def _eacces(_ctx: LeaseContext | None = None) -> IssuedCredential:
            raise PermissionError(
                errno.EACCES, os.strerror(errno.EACCES), "/secret/home/token"
            )

        monkeypatch.setattr(fakes["ag-1"], "issue_credential", _eacces)
        with caplog.at_level(logging.WARNING, logger="cliproxycli.daemon.pool"):
            out = eng.acquire("px", "l1", AcquireRequest("agy", "long", "px"))

        assert out.ok and out.lease is not None and out.lease.account_id == "ag-2"
        assert eng.snapshot().snapshots["ag-1"].health == "error"
        assert any(
            f"errno={errno.EACCES}" in rec.getMessage() and "EACCES" in rec.getMessage()
            for rec in caplog.records
        )
        assert not any(
            "/secret/home/token" in rec.getMessage() for rec in caplog.records
        )


def test_adapters_propagate_emfile_instead_of_turning_it_into_auth_or_refresh_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_750_000_000.0
    emfile = OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    agy_home = tmp_path / "agy-home"
    agy_tok = agy_home / AGY_TOKEN_FILE
    agy_tok.parent.mkdir(parents=True, mode=0o700)
    agy_tok.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "at",
                    "refresh_token": "rt",
                    "expiry": "2020-01-01T00:00:00Z",
                }
            }
        ),
        encoding="utf-8",
    )
    agy_tok.chmod(0o600)
    agy = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(agy_home)),
        parse_config({}),
        clock=lambda: now,
    )
    monkeypatch.setattr(
        "cliproxycli.providers.agy.subprocess.Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(emfile),
    )
    with pytest.raises(OSError) as agy_exc:
        agy.issue_credential()
    assert agy_exc.value.errno == errno.EMFILE

    claude_home = tmp_path / "claude-home"
    claude_home.mkdir(mode=0o700)
    (claude_home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "at-cl",
                    "refreshToken": "rt-cl",
                    "expiresAt": int((now + 7200) * 1000),
                }
            }
        ),
        encoding="utf-8",
    )
    claude = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(claude_home)),
        parse_config({}),
        clock=lambda: now,
    )
    monkeypatch.setattr(
        "cliproxycli.providers.claude.read_regular_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(emfile),
    )
    with pytest.raises(OSError) as cl_read_exc:
        claude.issue_credential()
    assert cl_read_exc.value.errno == errno.EMFILE
    monkeypatch.undo()

    (claude_home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "at-cl",
                    "refreshToken": "rt-cl",
                    "expiresAt": int((now + 10) * 1000),
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "cliproxycli.providers.claude.ClaudeStream",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(emfile),
    )
    with pytest.raises(OSError) as cl_stream_exc:
        claude.issue_credential()
    assert cl_stream_exc.value.errno == errno.EMFILE

    codex_home = tmp_path / "codex-home"
    codex_home.mkdir(mode=0o700)
    (codex_home / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": "at-cx", "refresh_token": "rt-cx"}}),
        encoding="utf-8",
    )
    codex = CodexAdapter(
        AccountConfig(AccountSpec("cx", "codex"), str(codex_home)),
        parse_config({}),
        clock=lambda: now,
    )
    monkeypatch.setattr(
        "cliproxycli.providers.codex.CodexServer",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(emfile),
    )
    with pytest.raises(OSError) as cx_exc:
        codex.issue_credential(LeaseContext(force_refresh=True))
    assert cx_exc.value.errno == errno.EMFILE


def test_claude_adapter_propagates_emfile_from_settings_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 1_750_000_000.0
    emfile = OSError(errno.EMFILE, os.strerror(errno.EMFILE))
    claude_home = tmp_path / "claude-home"
    claude_home.mkdir(mode=0o700)
    creds_path = claude_home / ".credentials.json"
    creds_path.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "at-cl",
                    "refreshToken": "rt-cl",
                    "expiresAt": int((now + 10) * 1000),
                }
            }
        ),
        encoding="utf-8",
    )
    claude = ClaudeAdapter(
        AccountConfig(AccountSpec("cl", "claude"), str(claude_home)),
        parse_config({}),
        clock=lambda: now,
    )

    settings_path = claude_home / "settings.json"
    settings_path.write_text("{}", encoding="utf-8")

    def _emfile_on(target: Path) -> object:
        def _reader(
            path: str | os.PathLike[str],
            *,
            follow_symlinks: bool = False,
            private: bool = False,
            max_bytes: int | None = None,
        ) -> tuple[bytes, int]:
            if os.fspath(path) == str(target):
                raise emfile
            return _real_read_regular_file(
                path,
                follow_symlinks=follow_symlinks,
                private=private,
                max_bytes=max_bytes,
            )

        return _reader

    monkeypatch.setattr(
        "cliproxycli.files.read_regular_file", _emfile_on(settings_path)
    )
    with pytest.raises(OSError) as cl_settings_exc:
        claude.issue_credential()
    assert cl_settings_exc.value.errno == errno.EMFILE
    monkeypatch.undo()

    creds_path.write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "at-cl",
                    "refreshToken": "rt-cl",
                    "expiresAt": int((now + 7200) * 1000),
                }
            }
        ),
        encoding="utf-8",
    )
    cfg_path = claude_home / ".claude.json"
    cfg_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        "cliproxycli.providers.base.read_regular_file", _emfile_on(cfg_path)
    )
    with pytest.raises(OSError) as cl_cfg_exc:
        claude.issue_credential()
    assert cl_cfg_exc.value.errno == errno.EMFILE


def test_usage_poll_logs_errno_on_emfile_and_keeps_account_healthy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    cfg = parse_config(_agy_pool_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()
        clock.advance(cfg.usage_ttl_s + 1.0)

        def _poll_emfile(*, force: bool = False) -> object:
            del force
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), "/private/poll")

        monkeypatch.setattr(fakes["ag-1"], "read_usage", _poll_emfile)
        with caplog.at_level(logging.WARNING, logger="cliproxycli.daemon.loop"):
            eng.tick()

        assert eng.snapshot().snapshots["ag-1"].health == "healthy"
        assert any(
            f"errno={errno.EMFILE}" in rec.getMessage() and "EMFILE" in rec.getMessage()
            for rec in caplog.records
        )
        assert not any("/private/poll" in rec.getMessage() for rec in caplog.records)


def test_management_refresh_logs_errno_when_usage_read_hits_emfile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    cfg = parse_config(_agy_pool_cfg(tmp_path))
    eng = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    fakes = _install_fakes(eng, clock)
    eng.tick()
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    ).start()
    try:

        def _usage_emfile(*, force: bool = False) -> object:
            del force
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), "/private/mgmt")

        monkeypatch.setattr(fakes["ag-1"], "read_usage", _usage_emfile)
        assert daemon.management_url is not None
        with caplog.at_level(logging.WARNING, logger="cliproxycli.daemon.management"):
            code, body = http_json(
                daemon.management_url,
                "POST",
                "/v1/management/accounts/ag-1/refresh",
                MGMT_KEY,
                {},
            )
        assert code == 502 and body == {"error": "refresh_failed"}
        assert eng.snapshot().snapshots["ag-1"].health == "healthy"
        assert any(
            f"errno={errno.EMFILE}" in rec.getMessage() and "EMFILE" in rec.getMessage()
            for rec in caplog.records
        )
        assert not any("/private/mgmt" in rec.getMessage() for rec in caplog.records)
    finally:
        daemon.stop()
        eng.close()


def test_failed_refresh_uses_turn_ticket_after_waiting_for_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    cfg = parse_config(_agy_pool_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as eng:
        fakes = _install_fakes(eng, clock)
        eng.tick()

        with eng.lock:
            waiting_read = eng.account_read_locked("ag-1")
            competing_read = eng.account_read_locked("ag-1")

        orig_issue = fakes["ag-1"].issue_credential
        ran_competing = False

        def _wait_then_emfile(ctx: LeaseContext | None = None) -> IssuedCredential:
            nonlocal ran_competing
            if not ran_competing:
                ran_competing = True
                monkeypatch.setattr(fakes["ag-1"], "issue_credential", orig_issue)
                competing = issue_credential_refresh(eng, competing_read)
                assert apply_credential_refresh(eng, competing) is not None
                if ctx is not None:
                    ctx.on_turn()
                raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))
            return orig_issue(ctx)

        monkeypatch.setattr(fakes["ag-1"], "issue_credential", _wait_then_emfile)
        outcome = issue_credential_refresh(eng, waiting_read)
        assert apply_credential_refresh(eng, outcome) is None
        with eng.lock:
            login_due = eng.snapshots.login_due("ag-1")
        assert login_due > clock()


def test_codex_reset_credit_consume_returns_502_retryable_on_emfile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    codex_home = tmp_path / "cx-1"
    codex_home.mkdir(mode=0o700)
    (codex_home / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": "at-cx", "refresh_token": "rt-cx"}}),
        encoding="utf-8",
    )
    cfg = parse_config(
        _cfg(
            tmp_path,
            accounts=[{"id": "cx-1", "provider": "codex", "home": str(codex_home)}],
            management={"key": MGMT_KEY},
        )
    )
    eng = PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))
    daemon = CLIProxyDaemon(
        eng,
        options=DaemonOptions(
            port=0, proxy_port=0, management_port=0, start_pool=False
        ),
    ).start()
    try:
        emfile = OSError(errno.EMFILE, os.strerror(errno.EMFILE))
        monkeypatch.setattr(
            "cliproxycli.providers.codex.CodexServer",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(emfile),
        )
        assert daemon.management_url is not None
        code, body = http_json(
            daemon.management_url,
            "POST",
            "/v1/management/accounts/cx-1/reset-credits/consume",
            MGMT_KEY,
            {},
        )
        assert code == 502
        assert body["error"] == "upstream_error"
        assert body["retryable"] is True
    finally:
        daemon.stop()
        eng.close()


def test_agy_probe_preserves_rate_limit_when_sync_agy_home_hits_emfile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    now = 1_750_000_000.0
    agy_home = tmp_path / "agy-home"
    agy_tok = agy_home / AGY_TOKEN_FILE
    agy_tok.parent.mkdir(parents=True, mode=0o700)
    agy_tok.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "at",
                    "refresh_token": "rt",
                    "expiry": "2030-01-01T00:00:00Z",
                }
            }
        ),
        encoding="utf-8",
    )
    agy_tok.chmod(0o600)
    agy = AgyAdapter(
        AccountConfig(AccountSpec("ag", "agy"), str(agy_home)),
        parse_config({}),
        clock=lambda: now,
    )

    probe_ran = False

    def _rate_limited_probe(*_args: object, **_kwargs: object) -> tuple[int, str]:
        nonlocal probe_ran
        probe_ran = True
        return 1, json.dumps({"error": "rate limit exceeded"})

    def _read_bytes_emfile_on_sync(
        path: str, *, follow_symlinks: bool = False
    ) -> bytes | None:
        if probe_ran:
            raise OSError(errno.EMFILE, os.strerror(errno.EMFILE), path)
        return _real_read_regular_bytes(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(agy, "_run_argv", _rate_limited_probe)
    monkeypatch.setattr(agy, "_run_usage_read", lambda **_kwargs: None)
    monkeypatch.setattr(
        "cliproxycli.providers.probes.read_regular_bytes", _read_bytes_emfile_on_sync
    )
    with caplog.at_level(logging.WARNING, logger="cliproxycli.probes"):
        outcome, snap, why = agy.probe("gemini-3-pro", "gemini-pro")

    assert outcome == LIMITED
    assert why is not None
    assert snap is not None
    assert snap.family_limited_until.get("gemini") is not None
    assert snap.family_limited_until["gemini"] > now
    assert any("EMFILE" in rec.getMessage() for rec in caplog.records)
