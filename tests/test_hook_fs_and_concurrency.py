"""Regression tests for hook filesystem safety, concurrency, and GC."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from _hook_helpers import hook_cfg, live_hook_daemon

from cliproxycli.hook import HookError, prepare, release
from cliproxycli.hook import protocol as proto
from cliproxycli.hook.container import mark_ephemeral
from cliproxycli.hook.container_gc import gc_containers
from cliproxycli.hook.container_links import (
    EPHEMERAL_MARKER,
    LEASES_DIR,
    TEMPLATES_DIR,
    LinkOptions,
    link_templates_and_collect_mounts,
)
from cliproxycli.hook.lease_store import (
    LAST_ACCOUNT_FILE,
    LeaseOwner,
    leases_lock,
    load_lease_record,
    save_lease_record,
)
from cliproxycli.hook.resume import (
    import_single_session,
    register_native_link,
    resolve_native_container,
)
from cliproxycli.hook.state import EXIT_USAGE


def test_persistent_reuse_of_abandoned_ephemeral_clears_marker(tmp_path: Path) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, _, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        cdir = Path(cfg.containers_root) / "reuse-me"
        cdir.mkdir(parents=True)
        mark_ephemeral(str(cdir))
        old_ts = time.time() - 90000.0
        os.utime(cdir / EPHEMERAL_MARKER, (old_ts, old_ts))

        prep = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "reuse-me",
                "provider": "claude",
                "ephemeral": False,
            },
        )
        assert not (cdir / EPHEMERAL_MARKER).exists()
        assert (cdir / LAST_ACCOUNT_FILE).is_file()
        (cdir / "history.txt").write_text("keep", encoding="utf-8")

        release(cfg, prep)
        res = gc_containers(cfg.containers_root, max_age_s=0.0, dry_run=False)
        assert res["removed_containers"] == []
        assert (cdir / "history.txt").read_text(encoding="utf-8") == "keep"


def test_symlinked_template_dir_kernel_resolution_blocks_leases_escape(
    tmp_path: Path,
) -> None:
    croot = tmp_path / "containers"
    leases_dir = croot / LEASES_DIR
    leases_dir.mkdir(parents=True)
    (leases_dir / "secret.json").write_text(
        '{"lease_token":"secret"}', encoding="utf-8"
    )

    decoy_parent = croot / TEMPLATES_DIR
    decoy_parent.mkdir(parents=True)
    decoy = decoy_parent / LEASES_DIR
    decoy.mkdir()
    (decoy / "harmless.txt").write_text("decoy", encoding="utf-8")

    real_sub = croot / "sub-tpl"
    real_sub.mkdir()
    os.symlink(os.path.join("..", LEASES_DIR), real_sub / "evil_leases")

    shared = tmp_path / "real-shared"
    shared.mkdir()
    (shared / "ok.md").write_text("allowed", encoding="utf-8")
    rel_ok = os.path.relpath(shared / "ok.md", real_sub)
    os.symlink(rel_ok, real_sub / "good.md")

    tricky_target = tmp_path / "other" / "inner"
    tricky_target.mkdir(parents=True)
    os.symlink(str(real_sub), tricky_target / "hop")
    os.symlink(
        os.path.relpath(tricky_target / "hop", real_sub) + f"/../{LEASES_DIR}",
        real_sub / "tricky_escape",
    )

    os.symlink(str(real_sub), decoy_parent / "claude")

    cl_cfg = croot / "sess1" / "claude"
    sb_dst = tmp_path / "sb" / ".claude"
    ro = link_templates_and_collect_mounts(
        str(croot),
        "claude",
        str(cl_cfg),
        str(sb_dst),
        LinkOptions(mode="sandbox"),
    )

    assert (cl_cfg / "good.md").is_symlink()
    assert (cl_cfg / "good.md").read_text(encoding="utf-8") == "allowed"
    assert not (cl_cfg / "evil_leases").exists()
    assert not (cl_cfg / "evil_leases").is_symlink()
    assert not (cl_cfg / "tricky_escape").exists()
    assert not (cl_cfg / "tricky_escape").is_symlink()
    mounted = {m["src"] for m in ro}
    assert str(shared / "ok.md") in mounted
    assert all(LEASES_DIR not in p for p in mounted)


def test_concurrent_resume_prepare_serializes_registration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")},
        {"id": "cl-2", "provider": "claude", "home": str(tmp_path / "cl-2")},
    ]
    with live_hook_daemon(tmp_path, accounts) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        p0 = prepare(
            cfg,
            {"v": 1, "session_id": "base-s", "provider": "claude", "ephemeral": False},
        )
        release(cfg, {**p0, "native_session_id": "nat-race"})

        orig_acq = proto._acquire_from_daemon
        barrier = threading.Barrier(2, timeout=5.0)

        def _synced_acq(*args: Any, **kwargs: Any) -> dict[str, Any]:
            barrier.wait()
            return orig_acq(*args, **kwargs)

        monkeypatch.setattr(proto, "_acquire_from_daemon", _synced_acq)

        outcomes: list[tuple[str, Any]] = []
        out_lock = threading.Lock()

        def _worker(sid: str) -> None:
            try:
                res = prepare(
                    cfg,
                    {
                        "v": 1,
                        "session_id": sid,
                        "provider": "claude",
                        "resume_id": "nat-race",
                    },
                )
                with out_lock:
                    outcomes.append(("ok", res))
            except HookError as err:
                with out_lock:
                    outcomes.append(("err", err))

        t1 = threading.Thread(target=_worker, args=("res-1",))
        t2 = threading.Thread(target=_worker, args=("res-2",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)

        oks = [val for kind, val in outcomes if kind == "ok"]
        errs = [val for kind, val in outcomes if kind == "err"]
        assert len(oks) == 1 and len(errs) == 1
        assert errs[0].exit_code == EXIT_USAGE and errs[0].error == "container_in_use"
        winner = oks[0]
        cred_file = Path(winner["host_config_dir"]) / ".credentials.json"
        assert cred_file.is_file()
        rec = load_lease_record(cfg.containers_root, winner["lease_id"])
        assert rec is not None and rec["lease_epoch"] == winner["lease_epoch"]
        assert len(eng.active_leases()) == 1
        assert eng.active_leases()[0].lease_id == winner["lease_id"]


def test_touch_lease_expiry_synchronized_with_release_and_new_epoch(
    tmp_path: Path,
) -> None:
    croot = tmp_path / "containers"
    cdir = croot / "s1"
    cdir.mkdir(parents=True)
    now = time.time()
    save_lease_record(
        str(croot),
        "s1",
        {
            "lease_id": "s1",
            "lease_epoch": 1,
            "lease_token": "token",
            "provider": "claude",
            "container_dir": str(cdir),
            "ephemeral": False,
            "expires_at": now + 60.0,
            "local_expires_at": now + 60.0,
        },
    )

    locked = threading.Event()
    proceed = threading.Event()
    touch_result: list[str] = []

    def _hold_and_release() -> None:
        with leases_lock(str(croot)):
            locked.set()
            proceed.wait(timeout=3.0)
            os.unlink(croot / LEASES_DIR / "s1.json")

    holder = threading.Thread(target=_hold_and_release)
    holder.start()
    assert locked.wait(timeout=3.0)

    def _renewer() -> None:
        try:
            LeaseOwner("s1", 1, "token").renew(str(croot), now + 120.0)
        except HookError as err:
            touch_result.append(err.error)

    ren = threading.Thread(target=_renewer)
    ren.start()
    time.sleep(0.05)
    proceed.set()
    holder.join(timeout=3.0)
    ren.join(timeout=3.0)

    assert touch_result == ["lease_superseded"]
    assert load_lease_record(str(croot), "s1") is None


def test_gc_preserves_live_lease_before_container_dir_created(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    now = time.time()
    save_lease_record(
        str(croot),
        "in-flight",
        {
            "lease_id": "in-flight",
            "lease_epoch": 1,
            "provider": "claude",
            "container_dir": str(croot / "not-created-yet"),
            "ephemeral": True,
            "expires_at": now + 1800.0,
            "local_expires_at": now + 1800.0,
        },
    )
    save_lease_record(
        str(croot),
        "expired-orphan",
        {
            "lease_id": "expired-orphan",
            "lease_epoch": 1,
            "provider": "claude",
            "container_dir": str(croot / "gone"),
            "ephemeral": True,
            "expires_at": now - 10.0,
            "local_expires_at": now - 10.0,
        },
    )

    dry = gc_containers(str(croot), max_age_s=0.0, dry_run=True)
    assert dry["removed_leases"] == ["expired-orphan"]
    real = gc_containers(str(croot), max_age_s=0.0, dry_run=False)
    assert real["removed_leases"] == ["expired-orphan"]
    assert load_lease_record(str(croot), "in-flight") is not None
    assert load_lease_record(str(croot), "expired-orphan") is None


def test_resume_rejects_dot_token_and_destination_symlinks(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    c1 = croot / "c1"
    c1.mkdir(parents=True)
    assert register_native_link(str(croot), "agy", ".", str(c1)) is None
    assert resolve_native_container(str(croot), "agy", ".") is None

    src_ag = tmp_path / "src-ag"
    (src_ag / "antigravity-cli" / "brain" / "other-sess").mkdir(parents=True)
    (src_ag / "antigravity-cli" / "brain" / "other-sess" / "note.md").write_text(
        "private", encoding="utf-8"
    )
    (src_ag / "antigravity-cli" / "annotations").mkdir(parents=True)
    (src_ag / "antigravity-cli" / "annotations" / "..hidden").write_text(
        "secret", encoding="utf-8"
    )
    dst_dot = tmp_path / "dst-dot"
    assert not import_single_session("agy", str(src_ag), str(dst_dot), ".")
    assert not dst_dot.exists()

    outside = tmp_path / "outside-target"
    outside.mkdir()

    src_cl = tmp_path / "src-cl"
    (src_cl / "projects" / "-srv-app").mkdir(parents=True)
    (src_cl / "projects" / "-srv-app" / "s1.jsonl").write_text("{}\n", encoding="utf-8")
    dst_cl = tmp_path / "dst-cl"
    dst_cl.mkdir()
    os.symlink(str(outside), dst_cl / "projects")
    assert not import_single_session(
        "claude", str(src_cl), str(dst_cl), "s1", cwd="/srv/app"
    )
    assert list(outside.iterdir()) == []

    (src_ag / "antigravity-cli" / "conversations").mkdir(parents=True)
    (src_ag / "antigravity-cli" / "conversations" / "ag1.db").write_bytes(b"db")
    dst_ag = tmp_path / "dst-ag"
    (dst_ag / "antigravity-cli").mkdir(parents=True)
    os.symlink(str(outside), dst_ag / "antigravity-cli" / "conversations")
    assert not import_single_session("agy", str(src_ag), str(dst_ag), "ag1")
    assert list(outside.iterdir()) == []


def test_symlinked_containers_root_and_nested_dirlink_ro_mounts(
    tmp_path: Path,
) -> None:
    real_home = tmp_path / "real-home"
    real_root = real_home / ".agent-containers"
    (real_root / LEASES_DIR).mkdir(parents=True)
    link_home = tmp_path / "link-home"
    os.symlink(str(real_home), link_home)
    croot = link_home / ".agent-containers"

    # Claude template + nested symlink traversing an intermediate directory symlink.
    tpl_cl = real_root / TEMPLATES_DIR / "claude" / "skills"
    tpl_cl.mkdir(parents=True)
    ext_real = tmp_path / "ext-real"
    ext_real.mkdir()
    (ext_real / "note.md").write_text("nested-ok", encoding="utf-8")
    dirlink = tmp_path / "dirlink"
    os.symlink(str(ext_real), dirlink)
    os.symlink(str(dirlink / "note.md"), tpl_cl / "via_dirlink.md")

    cl_cfg = croot / "s1" / "claude"
    ro_cl = link_templates_and_collect_mounts(
        str(croot),
        "claude",
        str(cl_cfg),
        str(link_home / ".claude"),
        LinkOptions(mode="sandbox", host_home=str(link_home)),
    )
    assert (cl_cfg / "skills").is_symlink()
    mounted_cl = {m["src"] for m in ro_cl}
    assert str(dirlink / "note.md") in mounted_cl
    assert str(ext_real / "note.md") in mounted_cl

    # Codex template config.toml under symlinked containers_root.
    tpl_cx = real_root / TEMPLATES_DIR / "codex"
    tpl_cx.mkdir(parents=True)
    (tpl_cx / "config.toml").write_text('model = "gpt-5"\n', encoding="utf-8")
    cx_cfg = croot / "s1" / "codex"
    link_templates_and_collect_mounts(
        str(croot),
        "codex",
        str(cx_cfg),
        str(link_home / ".codex"),
        LinkOptions(mode="host", host_home=str(link_home)),
    )
    assert (cx_cfg / "config.toml").is_file()


def test_expired_higher_epoch_allows_prepare_and_rollback_handles_lock_oserror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    accounts = [{"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl-1")}]
    with live_hook_daemon(tmp_path, accounts) as (_, eng, daemon):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        cdir = Path(cfg.containers_root) / "reused-sess"
        cdir.mkdir(parents=True)
        now = time.time()
        save_lease_record(
            cfg.containers_root,
            "reused-sess",
            {
                "lease_id": "reused-sess",
                "lease_epoch": 99,
                "provider": "claude",
                "container_dir": str(cdir),
                "expires_at": now - 10.0,
                "local_expires_at": now - 10.0,
            },
        )
        prep = prepare(
            cfg,
            {"v": 1, "session_id": "reused-sess", "provider": "claude"},
        )
        assert prep["lease_epoch"] < 99
        release(cfg, prep)

        # Rollback preserves original error and still releases daemon lease on OSError.
        orig_lock = proto.leases_lock
        fail_lock = False

        def _flaky_lock(root: str) -> Any:
            if fail_lock:
                raise OSError("emfile")
            return orig_lock(root)

        def _boom(*_a: Any, **_kw: Any) -> Any:
            nonlocal fail_lock
            fail_lock = True
            raise RuntimeError("materialize failed")

        monkeypatch.setattr(proto, "leases_lock", _flaky_lock)
        monkeypatch.setattr(proto, "_materialize_container", _boom)
        with pytest.raises(RuntimeError, match="materialize failed"):
            prepare(cfg, {"v": 1, "session_id": "rb-err", "provider": "claude"})
        assert eng.active_leases() == []
