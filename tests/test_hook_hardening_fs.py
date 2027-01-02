"""Regression tests for hook filesystem locking, symlinks, templates, and GC."""

from __future__ import annotations

import fcntl
import json
import os
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from cliproxycli.hook.claude_creds import (
    write_claude_files,
)
from cliproxycli.hook.claude_locks import ClaudeCredLocks, claude_lock_dirs
from cliproxycli.hook.container import (
    load_or_create_machine_ids,
    mark_ephemeral,
    write_credentials,
)
from cliproxycli.hook.container_gc import gc_containers
from cliproxycli.hook.container_links import (
    EPHEMERAL_MARKER,
    LEASES_DIR,
    TEMPLATES_DIR,
    LinkOptions,
    link_templates_and_collect_mounts,
)
from cliproxycli.hook.lease_store import (
    lease_record_path,
    leases_lock,
    load_lease_record,
    save_lease_record,
)
from cliproxycli.hook.link_check import is_under
from cliproxycli.hook.resume import import_single_session


def test_claude_lock_reclaims_stale_and_times_out_on_fresh(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "c1" / "claude"
    cfg_dir.mkdir(parents=True)
    specs = claude_lock_dirs(str(cfg_dir))
    lock_dir, staleness_s = specs[2]
    os.mkdir(lock_dir)
    old_ts = time.time() - staleness_s - 5.0
    os.utime(lock_dir, (old_ts, old_ts))
    with ClaudeCredLocks(str(cfg_dir), timeout_s=0.3) as check:
        check()
    assert not os.path.exists(lock_dir)

    # Fresh lock still times out rather than stealing an active lock.
    os.mkdir(lock_dir)
    with pytest.raises(TimeoutError), ClaudeCredLocks(str(cfg_dir), timeout_s=0.15):
        pass
    os.rmdir(lock_dir)


def _write_claude(config: Path, payload: dict[str, Any], ids: dict[str, str]) -> None:
    with ClaudeCredLocks(str(config)) as check:
        write_claude_files(str(config), payload, ids, check)


@pytest.mark.parametrize("invalid", ["symlink", "corrupt"])
def test_claude_rejects_bad_credentials_before_account_change(
    tmp_path: Path, invalid: str
) -> None:
    ids = load_or_create_machine_ids(str(tmp_path))
    config = tmp_path / "claude"
    config.mkdir()
    account = config / ".claude.json"
    original = '{"oauthAccount":{"accountUuid":"old"},"cachedValue":1}'
    account.write_text(original)
    credentials = config / ".credentials.json"
    if invalid == "symlink":
        credentials.symlink_to(account)
    else:
        credentials.write_text("{")
    with pytest.raises((OSError, ValueError)):
        _write_claude(config, {"credentials": {}}, ids)
    assert account.read_text() == original
    if invalid == "symlink":
        assert credentials.is_symlink()
    else:
        assert credentials.read_text() == "{"


def test_claude_refresh_requires_existing_container(tmp_path: Path) -> None:
    ids = load_or_create_machine_ids(str(tmp_path))
    container = tmp_path / "released"
    with pytest.raises(FileNotFoundError):
        _write_claude(container / "claude", {"credentials": {}}, ids)
    assert not container.exists()


def test_claude_missing_oauth_account_and_symlink_guards(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    mids = load_or_create_machine_ids(str(croot))
    cl_dir = croot / "s1" / "claude"
    cl_dir.mkdir(parents=True)
    (cl_dir / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {"accountUuid": "old-a", "emailAddress": "a@x.test"},
                "cachedFoo": 1,
                "keep": True,
            }
        ),
        encoding="utf-8",
    )
    _write_claude(
        cl_dir,
        {"credentials": {"accessToken": "tok-new"}, "oauth_account": None},
        mids,
    )
    doc = json.loads((cl_dir / ".claude.json").read_text(encoding="utf-8"))
    assert "oauthAccount" not in doc and "cachedFoo" not in doc and doc["keep"] is True

    # Symlinked .claude.json is refused without copying target content.
    secret = tmp_path / "secret.json"
    secret.write_text('{"secret": "host-only"}', encoding="utf-8")
    (cl_dir / ".claude.json").unlink()
    os.symlink(secret, cl_dir / ".claude.json")
    with pytest.raises(OSError):
        _write_claude(
            cl_dir,
            {"credentials": {"accessToken": "t"}, "oauth_account": None},
            mids,
        )

    # Symlinked antigravity-cli directory is refused on write & link.
    ag_dir = croot / "s1" / "gemini"
    ag_dir.mkdir(parents=True)
    outside = tmp_path / "outside-agy"
    outside.mkdir()
    os.symlink(outside, ag_dir / "antigravity-cli")
    with pytest.raises(OSError):
        write_credentials("agy", str(ag_dir), {"token": {"access_token": "x"}}, mids)
    assert not (outside / "antigravity-oauth-token").exists()
    with pytest.raises(OSError):
        link_templates_and_collect_mounts(
            str(croot), "agy", str(ag_dir), str(tmp_path / "sb" / ".gemini")
        )


def test_is_under_root_and_forbidden_ancestor_symlinks(tmp_path: Path) -> None:
    assert is_under("/home/u/.claude", "/") is True
    assert is_under("/", "/") is True
    assert is_under("relative/path", "/") is False

    croot = tmp_path / "containers"
    sb_home = tmp_path / "sb"
    cl_tpl = croot / TEMPLATES_DIR / "claude"
    cl_tpl.mkdir(parents=True)
    os.symlink("/", cl_tpl / "root_link")
    os.symlink(str(croot), cl_tpl / "croot_link")
    os.symlink(str(sb_home), cl_tpl / "sb_link")
    leases_dir = croot / LEASES_DIR
    leases_dir.mkdir(parents=True)
    os.symlink(str(leases_dir), cl_tpl / "leases_link")
    (cl_tpl / "CLAUDE.md").write_text("ok", encoding="utf-8")

    cl_cfg = croot / "c1" / "claude"
    ro = link_templates_and_collect_mounts(
        str(croot),
        "claude",
        str(cl_cfg),
        str(sb_home / ".claude"),
        LinkOptions(mode="sandbox"),
    )
    assert not (cl_cfg / "root_link").exists()
    assert not (cl_cfg / "croot_link").exists()
    assert not (cl_cfg / "sb_link").exists()
    assert not (cl_cfg / "leases_link").exists()
    assert (cl_cfg / "CLAUDE.md").is_symlink()
    assert all(m["src"] == str(cl_tpl / "CLAUDE.md") for m in ro)


def test_codex_config_resyncs_template_edits_and_uses_host_home(tmp_path: Path) -> None:
    host_home = tmp_path / "configured-home"
    (host_home / ".codex").mkdir(parents=True)
    croot = tmp_path / "other" / "containers"
    cx_tpl = croot / TEMPLATES_DIR / "codex"
    cx_tpl.mkdir(parents=True)
    src_hook = str(host_home / ".codex" / "hooks.json")
    opts = LinkOptions(mode="sandbox", host_home=str(host_home))
    (cx_tpl / "config.toml").write_text(
        f'model = "v1"\n[hooks.state."{src_hook}:abc"]\ntrusted = true\n',
        encoding="utf-8",
    )
    cx_cfg = croot / "c1" / "codex"
    sb_cx = str(tmp_path / "sb" / ".codex")
    link_templates_and_collect_mounts(str(croot), "codex", str(cx_cfg), sb_cx, opts)
    txt1 = (cx_cfg / "config.toml").read_text(encoding="utf-8")
    assert 'model = "v1"' in txt1 and f"{sb_cx}/hooks.json:abc" in txt1

    # Template update propagates while untouched locally.
    (cx_tpl / "config.toml").write_text(
        f'model = "v2"\n[hooks.state."{src_hook}:abc"]\ntrusted = true\n',
        encoding="utf-8",
    )
    link_templates_and_collect_mounts(str(croot), "codex", str(cx_cfg), sb_cx, opts)
    txt2 = (cx_cfg / "config.toml").read_text(encoding="utf-8")
    assert 'model = "v2"' in txt2 and f"{sb_cx}/hooks.json:abc" in txt2

    # Removing hook-trust entries restores symlink when untouched.
    (cx_tpl / "config.toml").write_text('model = "v3"\n', encoding="utf-8")
    link_templates_and_collect_mounts(str(croot), "codex", str(cx_cfg), sb_cx, opts)
    assert (cx_cfg / "config.toml").is_symlink()


def test_resume_import_rejects_symlinks(tmp_path: Path) -> None:
    secret = tmp_path / "host-secret.txt"
    secret.write_text("TOP-SECRET", encoding="utf-8")

    src_cl = tmp_path / "src-cl"
    (src_cl / "projects" / "-srv-app").mkdir(parents=True)
    os.symlink(secret, src_cl / "projects" / "-srv-app" / "s1.jsonl")
    dst_cl = tmp_path / "dst-cl"
    assert not import_single_session(
        "claude", str(src_cl), str(dst_cl), "s1", cwd="/srv/app"
    )
    assert not (dst_cl / "projects" / "-srv-app" / "s1.jsonl").exists()

    src_cx = tmp_path / "src-cx"
    (src_cx / "sessions").mkdir(parents=True)
    os.symlink(secret, src_cx / "sessions" / "rollout-cx1.jsonl")
    dst_cx = tmp_path / "dst-cx"
    assert not import_single_session("codex", str(src_cx), str(dst_cx), "cx1")
    assert not (dst_cx / "sessions" / "rollout-cx1.jsonl").exists()

    src_ag = tmp_path / "src-ag"
    (src_ag / "antigravity-cli" / "conversations").mkdir(parents=True)
    os.symlink(secret, src_ag / "antigravity-cli" / "conversations" / "ag1.db")
    dst_ag = tmp_path / "dst-ag"
    assert not import_single_session("agy", str(src_ag), str(dst_ag), "ag1")
    assert not (dst_ag / "antigravity-cli" / "conversations" / "ag1.db").exists()


def test_gc_protects_live_ephemeral_leases(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    eph = croot / "live-eph"
    eph.mkdir(parents=True)
    mark_ephemeral(str(eph))
    old_ts = time.time() - 90000.0
    os.utime(eph / EPHEMERAL_MARKER, (old_ts, old_ts))
    leases_dir = croot / LEASES_DIR
    leases_dir.mkdir(parents=True)
    rec_path = leases_dir / "live-eph.json"
    rec_path.write_text(
        json.dumps(
            {
                "lease_id": "live-eph",
                "container_dir": str(eph),
                "ephemeral": True,
                "expires_at": time.time() + 1800.0,
            }
        ),
        encoding="utf-8",
    )
    os.utime(rec_path, (old_ts, old_ts))

    res_live = gc_containers(str(croot), max_age_s=86400.0, dry_run=False)
    assert res_live["removed_containers"] == []
    assert res_live["removed_leases"] == []
    assert eph.exists() and rec_path.exists()

    rec_path.write_text(
        json.dumps(
            {
                "lease_id": "live-eph",
                "container_dir": str(eph),
                "ephemeral": True,
                "expires_at": time.time() - 10.0,
            }
        ),
        encoding="utf-8",
    )
    os.utime(rec_path, (old_ts, old_ts))
    res_dead = gc_containers(str(croot), max_age_s=86400.0, dry_run=False)
    assert res_dead["removed_containers"] == ["live-eph"]
    assert res_dead["removed_leases"] == ["live-eph"]
    assert not eph.exists() and not rec_path.exists()


def test_gc_collects_expired_persistent_leases_and_aligns_liveness(
    tmp_path: Path,
) -> None:
    croot = tmp_path / "containers"
    now = time.time()
    old_ts = now - 90000.0

    persist = croot / "persist-old"
    persist.mkdir(parents=True)
    save_lease_record(
        str(croot),
        "persist-old",
        {
            "lease_id": "persist-old",
            "container_dir": str(persist),
            "ephemeral": False,
            "expires_at": now - 10000.0,
        },
    )
    os.utime(lease_record_path(str(croot), "persist-old"), (old_ts, old_ts))

    persist_recent = croot / "persist-recent"
    persist_recent.mkdir(parents=True)
    save_lease_record(
        str(croot),
        "persist-recent",
        {
            "lease_id": "persist-recent",
            "container_dir": str(persist_recent),
            "ephemeral": False,
            "expires_at": now - 10.0,
        },
    )

    updated_only_dir = croot / "updated-only"
    updated_only_dir.mkdir(parents=True)
    mark_ephemeral(str(updated_only_dir))
    os.utime(updated_only_dir / EPHEMERAL_MARKER, (old_ts, old_ts))
    save_lease_record(
        str(croot),
        "updated-only",
        {
            "lease_id": "updated-only",
            "container_dir": str(updated_only_dir),
            "ephemeral": True,
            "updated_at": now,
        },
    )

    nan_fallback_dir = croot / "nan-fallback"
    nan_fallback_dir.mkdir(parents=True)
    mark_ephemeral(str(nan_fallback_dir))
    os.utime(nan_fallback_dir / EPHEMERAL_MARKER, (old_ts, old_ts))
    save_lease_record(
        str(croot),
        "nan-fallback",
        {
            "lease_id": "nan-fallback",
            "container_dir": str(nan_fallback_dir),
            "ephemeral": True,
            "local_expires_at": float("nan"),
            "expires_at": now + 60.0,
        },
    )

    res = gc_containers(str(croot), max_age_s=86400.0, now=now, dry_run=False)
    assert res["removed_containers"] == []
    assert res["removed_leases"] == ["persist-old"]
    assert persist.is_dir()
    assert load_lease_record(str(croot), "persist-old") is None
    assert load_lease_record(str(croot), "persist-recent") is not None
    assert updated_only_dir.is_dir()
    assert load_lease_record(str(croot), "updated-only") is not None
    assert nan_fallback_dir.is_dir()
    assert load_lease_record(str(croot), "nan-fallback") is not None


def test_gc_holds_leases_lock_across_scan(
    tmp_path: Path,
) -> None:
    croot = tmp_path / "containers"
    active = croot / "active"
    active.mkdir(parents=True)
    mark_ephemeral(str(active))
    os.utime(active / EPHEMERAL_MARKER, (1, 1))
    now = time.time()

    entered = threading.Event()
    real_flock = fcntl.flock

    def _notify_flock(fd: int, op: int) -> None:
        entered.set()
        real_flock(fd, op)

    with leases_lock(str(croot)), patch.object(fcntl, "flock", _notify_flock):
        job = threading.Thread(
            target=gc_containers, args=(str(croot),), kwargs={"now": now}
        )
        job.start()
        assert entered.wait(3.0)
        save_lease_record(
            str(croot),
            "inuse",
            {"expires_at": now + 60.0, "container_dir": str(active)},
        )
    job.join(3.0)
    assert not job.is_alive()
    assert active.is_dir()
    assert load_lease_record(str(croot), "inuse") is not None


def test_gc_aborts_when_leases_dir_unreadable(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    active = croot / "active"
    active.mkdir(parents=True)
    mark_ephemeral(str(active))
    os.utime(active / EPHEMERAL_MARKER, (1, 1))
    now = time.time()
    save_lease_record(
        str(croot),
        "inuse",
        {"expires_at": now + 60.0, "container_dir": str(active)},
    )
    leases_dir = str(croot / "_leases")
    real_listdir = os.listdir

    def _fail_leases(path: str | int = ".") -> list[str]:
        if os.path.samefile(path, leases_dir):
            raise PermissionError("blocked")
        return real_listdir(path)

    with patch.object(os, "listdir", _fail_leases), pytest.raises(PermissionError):
        gc_containers(str(croot), max_age_s=86400.0, now=now, dry_run=False)
    assert active.is_dir()


def test_gc_preserves_unreadable_lease_and_clears_expired_agy_token(
    tmp_path: Path,
) -> None:
    croot = tmp_path / "containers"
    now = time.time()
    old_ts = now - 90000.0

    fresh = croot / "fresh"
    fresh.mkdir(parents=True)
    save_lease_record(
        str(croot),
        "active-rec",
        {"expires_at": now + 600.0, "container_dir": str(fresh)},
    )
    real_open = os.open

    def _fail_once(
        path: str, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if os.path.basename(path) == "active-rec.json":
            raise OSError("transient read error")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    with patch.object(os, "open", _fail_once), pytest.raises(OSError):
        gc_containers(str(croot), max_age_s=86400.0, now=now, dry_run=False)
    assert load_lease_record(str(croot), "active-rec") is not None

    agy_dir = croot / "agy-persist"
    tok_dir = agy_dir / "gemini" / "antigravity-cli"
    tok_dir.mkdir(parents=True)
    tok_file = tok_dir / "antigravity-oauth-token"
    tok_file.write_text('{"access_token":"stale"}', encoding="utf-8")
    save_lease_record(
        str(croot),
        "agy-old",
        {
            "provider": "agy",
            "expires_at": now - 60.0,
            "container_dir": str(agy_dir),
            "host_config_dir": str(agy_dir / "gemini"),
            "ephemeral": False,
        },
    )
    os.utime(croot / LEASES_DIR / "agy-old.json", (old_ts, old_ts))

    res = gc_containers(str(croot), max_age_s=86400.0, now=now, dry_run=False)
    assert res["removed_leases"] == ["agy-old"]
    assert agy_dir.is_dir()
    assert not tok_file.exists()
