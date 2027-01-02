"""Regression tests for hook stateful invariants across protocol, watch, and GC."""

from __future__ import annotations

import errno
import fcntl
import io
import json
import os
import select
import socket
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _hook_helpers import (
    HookDaemonSpec,
    RenewLoopProbe,
    hook_cfg,
    live_hook_daemon,
    start_sync_stub,
    wait_until,
)
from test_daemon_server import _FakeClock

from cliproxycli.hook import (
    HookConfig,
    HookError,
    WatchRunner,
    prepare,
    release,
    run_gc,
)
from cliproxycli.hook import container_gc as cgc
from cliproxycli.hook import protocol as proto
from cliproxycli.hook import watch as hook_watch
from cliproxycli.hook.claude_creds import (
    sync_claude_transcript_identity,
    write_claude_files,
)
from cliproxycli.hook.claude_locks import ClaudeCredLocks
from cliproxycli.hook.container import (
    EXPIRE_IDLE_MARKER,
    load_or_create_machine_ids,
    mark_ephemeral,
)
from cliproxycli.hook.container_gc import gc_containers
from cliproxycli.hook.container_links import (
    BY_NATIVE_DIR,
    EPHEMERAL_MARKER,
    TEMPLATES_DIR,
    LinkOptions,
    link_templates_and_collect_mounts,
    templates_lock,
)
from cliproxycli.hook.http_client import HttpClient, HttpError
from cliproxycli.hook.lease_record import LeaseRecord
from cliproxycli.hook.lease_store import (
    leases_lock,
    load_lease_record,
    save_lease_record,
)
from cliproxycli.providers.normalize import build_claude_placeholder_payload


def _accounts(tmp_path: Path, *providers: str) -> list[dict[str, Any]]:
    return [
        {"id": f"{p}-1", "provider": p, "home": str(tmp_path / f"acct-{p}")}
        for p in providers
    ]


def test_ephemeral_and_expire_idle_failure_before_finalize_do_not_leak(
    tmp_path: Path,
) -> None:
    with live_hook_daemon(
        tmp_path, _accounts(tmp_path, "claude"), HookDaemonSpec(use_fake_clock=False)
    ) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        tpl = Path(cfg.containers_root) / TEMPLATES_DIR / "claude"
        tpl.mkdir(parents=True)
        (tpl / "settings.json").write_text("{not-json", encoding="utf-8")

        with pytest.raises(ValueError):
            prepare(
                cfg,
                {
                    "v": 1,
                    "session_id": "eph-fail",
                    "provider": "claude",
                    "ephemeral": True,
                },
            )
        assert not (Path(cfg.containers_root) / "eph-fail").exists()
        assert load_lease_record(cfg.containers_root, "eph-fail") is None

        with pytest.raises(ValueError):
            prepare(
                cfg,
                {
                    "v": 1,
                    "session_id": "idle-fail",
                    "provider": "claude",
                    "expire_idle": True,
                },
            )
        idle_dir = Path(cfg.containers_root) / "idle-fail"
        assert (idle_dir / EXPIRE_IDLE_MARKER).is_file()
        assert load_lease_record(cfg.containers_root, "idle-fail") is None
        assert run_gc(cfg, max_age_s=0.0)["removed_containers"] == ["idle-fail"]
        assert not idle_dir.exists()


def test_concurrent_ephemeral_prepares_never_demote_container_to_persistent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with live_hook_daemon(
        tmp_path, _accounts(tmp_path, "codex"), HookDaemonSpec(use_fake_clock=False)
    ) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        orig_acq = proto._acquire_from_daemon
        barrier = threading.Barrier(2, timeout=5.0)

        def _synced_acq(hcfg: HookConfig, body: dict[str, Any]) -> dict[str, Any]:
            res = orig_acq(hcfg, body)
            barrier.wait()
            return res

        monkeypatch.setattr(proto, "_acquire_from_daemon", _synced_acq)
        results: list[dict[str, Any]] = []
        errors: list[HookError] = []
        lock = threading.Lock()

        def _worker() -> None:
            try:
                res = prepare(
                    cfg,
                    {
                        "v": 1,
                        "session_id": "eph-race",
                        "provider": "codex",
                        "ephemeral": True,
                    },
                )
                with lock:
                    results.append(res)
            except HookError as err:
                with lock:
                    errors.append(err)

        threads = [threading.Thread(target=_worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        assert len(results) >= 1
        winner = max(results, key=lambda r: r["lease_epoch"])
        cdir = Path(winner["host_config_dir"]).parent
        assert (cdir / EPHEMERAL_MARKER).is_file()
        rec = load_lease_record(cfg.containers_root, "eph-race")
        assert rec is not None and rec["ephemeral"] is True
        rel = release(cfg, winner)
        assert rel["cleaned"] is True
        assert not cdir.exists()


def test_stale_prepare_cannot_overwrite_newer_codex_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with live_hook_daemon(
        tmp_path, _accounts(tmp_path, "codex"), HookDaemonSpec(use_fake_clock=False)
    ) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        host_hooks = os.path.normpath(
            os.path.join(cfg.host_home, ".codex", "hooks.json")
        )
        tpl = Path(cfg.containers_root) / TEMPLATES_DIR / "codex"
        tpl.mkdir(parents=True)
        (tpl / "config.toml").write_text(
            f'[hooks.state."{host_hooks}:check"]\nenabled = true\n',
            encoding="utf-8",
        )

        orig_acq = proto._acquire_available
        first_acquired = threading.Event()
        release_first = threading.Event()
        calls = 0

        def _gate_first(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            mine = calls
            res = orig_acq(*args, **kwargs)
            if mine == 1:
                first_acquired.set()
                release_first.wait(timeout=10.0)
            return res

        monkeypatch.setattr(proto, "_acquire_available", _gate_first)
        first_err: list[BaseException] = []

        def _run_first() -> None:
            try:
                prepare(
                    cfg,
                    {
                        "v": 1,
                        "session_id": "cfg-race",
                        "provider": "codex",
                        "mode": "host",
                    },
                )
            except BaseException as err:
                first_err.append(err)

        t1 = threading.Thread(target=_run_first)
        t1.start()
        assert first_acquired.wait(timeout=5.0)

        second = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "cfg-race",
                "provider": "codex",
                "mode": "sandbox",
                "target_home": "/sandbox-home",
            },
        )
        cfg_toml = Path(second["host_config_dir"]) / "config.toml"
        expected = cfg_toml.read_text(encoding="utf-8")
        assert "/sandbox-home/.codex/hooks.json:check" in expected

        release_first.set()
        t1.join(timeout=10.0)
        assert len(first_err) == 1 and isinstance(first_err[0], HookError)
        assert first_err[0].error == "lease_superseded"
        assert cfg_toml.read_text(encoding="utf-8") == expected
        release(cfg, second)


def test_release_during_materialize_does_not_resurrect_ephemeral_container(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with live_hook_daemon(
        tmp_path, _accounts(tmp_path, "codex"), HookDaemonSpec(use_fake_clock=False)
    ) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        orig_mat = proto._materialize_container
        in_mat = threading.Event()
        resume_mat = threading.Event()

        def _paused_mat(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            in_mat.set()
            resume_mat.wait(timeout=10.0)
            return orig_mat(*args, **kwargs)

        monkeypatch.setattr(proto, "_materialize_container", _paused_mat)
        prep_err: list[BaseException] = []

        def _run_prep() -> None:
            try:
                prepare(
                    cfg,
                    {
                        "v": 1,
                        "session_id": "eph-rel",
                        "provider": "codex",
                        "ephemeral": True,
                    },
                )
            except BaseException as err:
                prep_err.append(err)

        t_prep = threading.Thread(target=_run_prep)
        t_prep.start()
        assert in_mat.wait(timeout=5.0)
        rec = load_lease_record(cfg.containers_root, "eph-rel")
        assert rec is not None

        rel_done = threading.Event()
        t_rel = threading.Thread(
            target=lambda: (
                release(
                    cfg,
                    {
                        "v": 1,
                        "lease_id": "eph-rel",
                        "lease_epoch": rec["lease_epoch"],
                    },
                ),
                rel_done.set(),
            )
        )
        t_rel.start()
        assert wait_until(
            lambda: load_lease_record(cfg.containers_root, "eph-rel") is None,
            timeout_s=5.0,
        )
        assert not rel_done.is_set()

        resume_mat.set()
        t_prep.join(timeout=10.0)
        t_rel.join(timeout=10.0)
        assert rel_done.is_set()
        assert len(prep_err) == 1 and isinstance(prep_err[0], HookError)
        assert prep_err[0].error == "lease_superseded"
        assert not (Path(cfg.containers_root) / "eph-rel").exists()


def test_delayed_lower_epoch_and_same_epoch_replay_are_fenced(tmp_path: Path) -> None:
    root = str(tmp_path / "containers")
    cdir = str(tmp_path / "containers" / "sess")
    now = time.time()

    save_lease_record(
        root,
        "sess",
        {
            "lease_id": "sess",
            "lease_epoch": 2,
            "lease_token": "tok-2",
            "provider": "codex",
            "container_dir": cdir,
            "expires_at": now - 5.0,
            "local_expires_at": now - 5.0,
            "updated_at": now - 10.0,
        },
    )
    delayed = LeaseRecord(
        lease_id="sess",
        lease_epoch=1,
        lease_token="tok-1",
        provider="codex",
        container_dir=cdir,
        host_config_dir=os.path.join(cdir, "codex"),
        expires_at=now + 600.0,
        local_expires_at=now + 600.0,
        updated_at=now,
    )
    with (
        leases_lock(root) as directory,
        pytest.raises(HookError, match="lease_superseded"),
    ):
        proto._register_lease(root, directory, delayed, started_at=now - 20.0)
    cur = load_lease_record(root, "sess")
    assert cur is not None and cur["lease_epoch"] == 2

    save_lease_record(
        root,
        "sess",
        {
            "lease_id": "sess",
            "lease_epoch": 3,
            "lease_token": "tok-3",
            "provider": "codex",
            "container_dir": cdir,
            "expires_at": now + 300.0,
            "local_expires_at": now + 300.0,
            "updated_at": now,
        },
    )
    replay = LeaseRecord(
        lease_id="sess",
        lease_epoch=3,
        lease_token="tok-3",
        provider="codex",
        container_dir=cdir,
        host_config_dir=os.path.join(cdir, "codex"),
        expires_at=now + 300.0,
        local_expires_at=now + 300.0,
        updated_at=now,
    )
    with (
        leases_lock(root) as directory,
        pytest.raises(HookError, match="lease_superseded"),
    ):
        proto._register_lease(root, directory, replay, started_at=now)


def test_claude_split_write_failure_preserves_transcript_sync_on_retry(
    tmp_path: Path,
) -> None:
    cfg_dir = tmp_path / "c1" / "claude"
    proj = cfg_dir / "projects" / "-srv-app"
    proj.mkdir(parents=True)
    mids = load_or_create_machine_ids(str(tmp_path / "containers"))
    acct_a = {
        "accountUuid": "acc-a",
        "organizationUuid": "org-a",
        "emailAddress": "a@example.test",
    }
    acct_b = {
        "accountUuid": "acc-b",
        "organizationUuid": "org-b",
        "emailAddress": "b@example.test",
    }
    (cfg_dir / ".claude.json").write_text(
        json.dumps({"oauthAccount": acct_a}), encoding="utf-8"
    )
    (cfg_dir / ".credentials.json").write_text(
        json.dumps({"claudeAiOauth": {"accessToken": "tok-a"}}), encoding="utf-8"
    )
    transcript = proj / "s1.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "type": "session-owner",
                "accountUuid": "acc-a",
                "organizationUuid": "org-a",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    payload_b = {
        "credentials": {"accessToken": "tok-b", "refreshToken": ""},
        "oauth_account": acct_b,
    }
    calls = 0

    def _fail_second_check() -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("Claude lock expired")

    with pytest.raises(OSError, match="Claude lock expired"):
        write_claude_files(str(cfg_dir), payload_b, mids, _fail_second_check)

    assert (
        json.loads((cfg_dir / ".claude.json").read_text("utf-8"))["oauthAccount"]
        == acct_a
    )

    with ClaudeCredLocks(str(cfg_dir)) as check:
        identity = write_claude_files(str(cfg_dir), payload_b, mids, check)
    assert identity == ("acc-b", "org-b", "b@example.test")
    assert sync_claude_transcript_identity(str(cfg_dir), identity) == 1
    row = json.loads(transcript.read_text("utf-8").splitlines()[0])
    assert row["accountUuid"] == "acc-b" and row["organizationUuid"] == "org-b"


def test_claude_fork_import_syncs_transcript_even_when_account_unchanged(
    tmp_path: Path,
) -> None:
    with live_hook_daemon(
        tmp_path, _accounts(tmp_path, "claude"), HookDaemonSpec(use_fake_clock=False)
    ) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        first = prepare(cfg, {"v": 1, "session_id": "fork-dst", "provider": "claude"})
        acct_b = json.loads(
            (Path(first["host_config_dir"]) / ".claude.json").read_text("utf-8")
        )["oauthAccount"]
        release(cfg, first)

        src = tmp_path / "src-acct-a"
        src_proj = src / "projects" / "-srv-app"
        src_proj.mkdir(parents=True)
        (src_proj / "fork-1.jsonl").write_text(
            json.dumps(
                {
                    "type": "session-owner",
                    "accountUuid": "acc-old",
                    "organizationUuid": "org-old",
                }
            )
            + "\n",
            encoding="utf-8",
        )

        second = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "fork-dst",
                "provider": "claude",
                "resume_id": "fork-1",
                "fork_source_dir": str(src),
                "cwd": "/srv/app",
            },
        )
        imported = (
            Path(second["host_config_dir"]) / "projects" / "-srv-app" / "fork-1.jsonl"
        )
        row = json.loads(imported.read_text("utf-8").splitlines()[0])
        assert row["accountUuid"] == acct_b["accountUuid"]
        release(cfg, second)


def test_watch_renew_immune_to_backward_wall_clock_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    wall = _FakeClock(1000.0)
    mono = _FakeClock(500.0)
    stub = start_sync_stub(
        lambda _body: (
            200,
            {
                "results": [
                    {
                        "status": "ok",
                        "lease_id": "step-1",
                        "lease_epoch": 1,
                        "expires_at": wall() + 300.0,
                    }
                ]
            },
        ),
        emit_connected=False,
    )
    try:
        with monkeypatch.context() as mp:
            mp.setattr(time, "time", wall)
            mp.setattr(hook_watch, "_monotonic", mono)
            cfg = hook_cfg(tmp_path, stub.base_url)
            cdir = Path(cfg.containers_root) / "step-1" / "codex"
            cdir.mkdir(parents=True)
            record = {
                "lease_id": "step-1",
                "lease_epoch": 1,
                "lease_token": "tok-1",
                "provider": "codex",
                "container_dir": str(cdir.parent),
                "host_config_dir": str(cdir),
                "expires_at": wall() + 300.0,
                "local_expires_at": wall() + 300.0,
                "lease_ttl_s": 300.0,
                "updated_at": wall(),
            }
            save_lease_record(cfg.containers_root, "step-1", record)
            runner = WatchRunner(cfg, out_stream=io.StringIO(), renew_interval_s=300.0)
            probe = RenewLoopProbe(runner)
            runner.handle_command({"cmd": "track", **record})
            assert len(stub.calls) == 1
            runner.start()
            try:
                assert probe.wait_parked(1)
                wall.t -= 200.0
                mono.t += 155.0
                runner._renew_wake.set()
                assert stub.wait_sync_calls(2)
            finally:
                runner.stop()
    finally:
        stub.close()


def test_sse_close_racing_with_loopback_connect_ex_zero_unblocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    accepted_conn: list[socket.socket] = []

    def _accept_and_hold() -> None:
        try:
            conn, _ = srv.accept()
            accepted_conn.append(conn)
        except OSError:
            pass

    thr = threading.Thread(target=_accept_and_hold, daemon=True)
    thr.start()
    try:
        stream = HttpClient(
            f"http://127.0.0.1:{port}", key="k", timeout_s=10.0
        ).open_sse("/v1/leases/events", read_timeout=10.0)
        orig_connect_ex = socket.socket.connect_ex

        def _close_on_loopback_connect(sock: socket.socket, addr: Any) -> int:
            stream.close()
            rc = orig_connect_ex(sock, addr)
            if rc in (errno.EINPROGRESS, errno.EWOULDBLOCK):
                select.select([], [sock], [], 1.0)
                rc = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            assert rc == 0
            return 0

        monkeypatch.setattr(socket.socket, "connect_ex", _close_on_loopback_connect)
        t0 = time.monotonic()
        with pytest.raises(HttpError, match="SSE stream closed"):
            stream.connect()
        assert time.monotonic() - t0 < 1.5
    finally:
        srv.close()
        thr.join(timeout=2.0)
        for conn in accepted_conn:
            conn.close()


def test_gc_skips_flocked_terminal_dir_and_symlinked_by_native(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    term_dir = croot / "term-codex-active"
    term_dir.mkdir(parents=True)
    mark_ephemeral(str(term_dir))

    external = tmp_path / "external-links"
    external.mkdir()
    victim = external / "dangling"
    victim.symlink_to(tmp_path / "nonexistent")
    by_native = croot / BY_NATIVE_DIR
    by_native.mkdir(parents=True)
    (by_native / "codex").symlink_to(external)

    fd = os.open(term_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dry = gc_containers(str(croot), max_age_s=0.0, dry_run=True)
        assert dry["removed_containers"] == []
        real = gc_containers(str(croot), max_age_s=0.0, dry_run=False)
        assert real["removed_containers"] == []
        assert real["removed_links"] == []
        assert term_dir.is_dir()
        assert victim.is_symlink()
    finally:
        os.close(fd)

    after = gc_containers(str(croot), max_age_s=0.0, dry_run=False)
    assert after["removed_containers"] == ["term-codex-active"]
    assert not term_dir.exists()
    assert victim.is_symlink()


def test_link_templates_waits_for_exclusive_templates_lock(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    tpl_claude = croot / TEMPLATES_DIR / "claude"
    tpl_claude.mkdir(parents=True)
    ext = tmp_path / "ext"
    ext.mkdir()
    (ext / "CLAUDE.md").write_text("rules", encoding="utf-8")
    (tpl_claude / "CLAUDE.md").symlink_to(ext / "CLAUDE.md")

    cfg_dir = croot / "sess-tpl" / "claude"
    link_templates_and_collect_mounts(
        str(croot), "claude", str(cfg_dir), str(tmp_path / ".claude"), LinkOptions()
    )
    assert (cfg_dir / "CLAUDE.md").is_symlink()

    done = threading.Event()
    err: list[BaseException] = []

    def _run_link() -> None:
        try:
            link_templates_and_collect_mounts(
                str(croot),
                "claude",
                str(cfg_dir),
                str(tmp_path / ".claude"),
                LinkOptions(),
            )
        except BaseException as exc:
            err.append(exc)
        finally:
            done.set()

    with templates_lock(str(croot), exclusive=True):
        (tpl_claude / "CLAUDE.md").unlink()
        thr = threading.Thread(target=_run_link)
        thr.start()
        time.sleep(0.1)
        assert not done.is_set()
        (tpl_claude / "CLAUDE.md").symlink_to(ext / "CLAUDE.md")

    thr.join(timeout=5.0)
    assert done.is_set() and not err
    assert (cfg_dir / "CLAUDE.md").is_symlink()


def test_replay_preserves_live_lease_marker_cleanup_and_missing_import(
    tmp_path: Path,
) -> None:
    assert (
        hook_watch._compute_renew_delay(1300.0, 300.0, now=700.0, lease_ttl_s=300.0)
        == 150.0
    )

    with live_hook_daemon(
        tmp_path / "d1",
        _accounts(tmp_path / "d1", "claude"),
        HookDaemonSpec(use_fake_clock=False),
    ) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path / "d1", daemon.base_url)
        first = prepare(cfg, {"v": 1, "session_id": "rep-1", "provider": "claude"})
        saved = load_lease_record(cfg.containers_root, "rep-1")
        assert saved is not None

        replay_acq = {
            "lease_id": "rep-1",
            "lease_epoch": saved["lease_epoch"],
            "lease_token": saved["lease_token"],
            "provider": "claude",
            "issued_at": time.time(),
            "expires_at": time.time() + 300.0,
            "credential": {
                "provider": "claude",
                "payload": build_claude_placeholder_payload(
                    {"accountUuid": "u1"}, now=time.time()
                ),
            },
            "proxy": {
                "host": "127.0.0.1",
                "port": 8732,
                "username": "u",
                "password": "p",
                "ca_pem": (
                    "-----BEGIN CERTIFICATE-----\nFAKE\n-----END CERTIFICATE-----\n"
                ),
            },
        }
        with (
            patch.object(proto, "_acquire_from_daemon", return_value=replay_acq),
            pytest.raises(HookError, match="lease_superseded"),
        ):
            prepare(cfg, {"v": 1, "session_id": "rep-1", "provider": "claude"})
        assert len(eng.active_leases()) == 1
        assert load_lease_record(cfg.containers_root, "rep-1") is not None

        with (
            patch("cliproxycli.hook.container.mark_ephemeral", side_effect=OSError),
            pytest.raises(OSError),
        ):
            prepare(
                cfg,
                {
                    "v": 1,
                    "session_id": "mk-fail",
                    "provider": "claude",
                    "ephemeral": True,
                },
            )
        assert not (Path(cfg.containers_root) / "mk-fail").exists()

        proj = Path(first["host_config_dir"]) / "projects" / "-srv-app"
        proj.mkdir(parents=True)
        existing = proj / "keep.jsonl"
        orig_line = json.dumps(
            {
                "type": "session-owner",
                "accountUuid": "untouched-acc",
                "organizationUuid": "untouched-org",
            }
        )
        existing.write_text(orig_line + "\n", encoding="utf-8")
        release(cfg, first)
        second = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "rep-1",
                "provider": "claude",
                "resume_id": "missing-id",
                "fork_source_dir": str(tmp_path / "empty-src"),
            },
        )
        assert existing.read_text("utf-8").strip() == orig_line
        release(cfg, second)


def test_gc_holds_dir_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    croot = tmp_path / "gc-hold"
    tdir = croot / "term-codex-hold"
    tdir.mkdir(parents=True)
    mark_ephemeral(str(tdir))
    lock_held_during_remove: list[bool] = []
    orig_rm = cgc.remove_container

    def _spy_rm(root: str, cdir: str) -> bool:
        fd = os.open(cdir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock_held_during_remove.append(False)
            except BlockingIOError:
                lock_held_during_remove.append(True)
        finally:
            os.close(fd)
        return orig_rm(root, cdir)

    with monkeypatch.context() as mp:
        mp.setattr(cgc, "remove_container", _spy_rm)
        assert gc_containers(str(croot), max_age_s=0.0)["removed_containers"] == [
            "term-codex-hold"
        ]
    assert lock_held_during_remove == [True]
