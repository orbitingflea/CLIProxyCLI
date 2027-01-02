"""Regression tests for automatic stale-lease pruning during hook prepare/release."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import patch

from _hook_helpers import HookDaemonSpec, hook_cfg, live_hook_daemon

from cliproxycli.hook import state as hook_state
from cliproxycli.hook.claude_locks import ClaudeCredLocks
from cliproxycli.hook.container_gc import gc_containers
from cliproxycli.hook.container_links import DEFAULT_GC_MAX_AGE_S, LEASES_DIR
from cliproxycli.hook.protocol import prepare, release
from cliproxycli.hook.state import (
    LeaseOwner,
    cleanup_local_release,
    lease_record_path,
    load_lease_record,
    save_lease_record,
)


def _write_aged_lease(
    root: str,
    lease_id: str,
    record: dict[str, object],
    mtime: float,
) -> Path:
    save_lease_record(root, lease_id, record)
    path = Path(lease_record_path(root, lease_id))
    os.utime(path, (mtime, mtime))
    return path


def test_prepare_prunes_old_expired_leases_and_preserves_recent_active_and_nonregular(
    tmp_path: Path,
) -> None:
    accounts = [{"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")}]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(use_fake_clock=False)) as (
        _,
        _,
        daemon,
    ):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        root = cfg.containers_root
        now = time.time()
        old_ts = now - DEFAULT_GC_MAX_AGE_S - 600.0

        old_dir = Path(root) / "old-crashed"
        old_auth = old_dir / "codex" / "auth.json"
        old_auth.parent.mkdir(parents=True)
        old_auth.write_text("stale-cred", encoding="utf-8")
        _write_aged_lease(
            root,
            "old-crashed",
            {
                "lease_id": "old-crashed",
                "lease_epoch": 1,
                "provider": "codex",
                "container_dir": str(old_dir),
                "host_config_dir": str(old_dir / "codex"),
                "expires_at": old_ts,
                "local_expires_at": old_ts,
            },
            old_ts,
        )

        _write_aged_lease(
            root,
            "old-missing",
            {
                "lease_id": "old-missing",
                "lease_epoch": 1,
                "provider": "codex",
                "container_dir": str(Path(root) / "gone"),
                "expires_at": old_ts,
                "local_expires_at": old_ts,
            },
            old_ts,
        )

        recent_dir = Path(root) / "recent-expired"
        recent_auth = recent_dir / "codex" / "auth.json"
        recent_auth.parent.mkdir(parents=True)
        recent_auth.write_text("recent-cred", encoding="utf-8")
        save_lease_record(
            root,
            "recent-expired",
            {
                "lease_id": "recent-expired",
                "lease_epoch": 1,
                "provider": "codex",
                "container_dir": str(recent_dir),
                "host_config_dir": str(recent_dir / "codex"),
                "expires_at": now - 60.0,
                "local_expires_at": now - 60.0,
            },
        )

        active_dir = Path(root) / "still-active"
        active_auth = active_dir / "codex" / "auth.json"
        active_auth.parent.mkdir(parents=True)
        active_auth.write_text("live-cred", encoding="utf-8")
        _write_aged_lease(
            root,
            "still-active",
            {
                "lease_id": "still-active",
                "lease_epoch": 1,
                "provider": "codex",
                "container_dir": str(active_dir),
                "host_config_dir": str(active_dir / "codex"),
                "expires_at": now + 3600.0,
                "local_expires_at": now + 3600.0,
            },
            old_ts,
        )

        leases_dir = Path(root) / LEASES_DIR
        corrupt = leases_dir / "corrupt.json"
        corrupt.write_text("{bad json", encoding="utf-8")
        os.utime(corrupt, (old_ts, old_ts))
        target = tmp_path / "outside.json"
        target.write_text("{}", encoding="utf-8")
        symlink = leases_dir / "link.json"
        symlink.symlink_to(target)

        prep = prepare(
            cfg,
            {"v": 1, "session_id": "fresh-job", "provider": "codex", "ephemeral": True},
        )
        try:
            assert load_lease_record(root, "old-crashed") is None
            assert not old_auth.exists()
            assert old_dir.is_dir()
            assert load_lease_record(root, "old-missing") is None

            assert load_lease_record(root, "recent-expired") is not None
            assert recent_auth.read_text(encoding="utf-8") == "recent-cred"
            assert load_lease_record(root, "still-active") is not None
            assert active_auth.read_text(encoding="utf-8") == "live-cred"
            assert corrupt.exists()
            assert symlink.is_symlink()
        finally:
            release(
                cfg,
                {
                    "v": 1,
                    "lease_id": prep["lease_id"],
                    "lease_epoch": prep["lease_epoch"],
                },
            )


def test_release_prunes_old_expired_leases_and_skips_busy_claude_and_active_owners(
    tmp_path: Path,
) -> None:
    root = str(tmp_path)
    now = time.time()
    old_ts = now - DEFAULT_GC_MAX_AGE_S - 600.0

    shared = tmp_path / "shared"
    shared_auth = shared / "codex" / "auth.json"
    shared_auth.parent.mkdir(parents=True)
    shared_auth.write_text("live-shared", encoding="utf-8")
    save_lease_record(
        root,
        "live-owner",
        {
            "lease_id": "live-owner",
            "lease_epoch": 2,
            "provider": "codex",
            "container_dir": str(shared),
            "host_config_dir": str(shared / "codex"),
            "expires_at": now + 3600.0,
            "local_expires_at": now + 3600.0,
        },
    )
    _write_aged_lease(
        root,
        "old-shared",
        {
            "lease_id": "old-shared",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(shared),
            "host_config_dir": str(shared / "codex"),
            "expires_at": old_ts,
            "local_expires_at": old_ts,
        },
        old_ts,
    )

    busy_claude = tmp_path / "busy-claude" / "claude"
    busy_creds = busy_claude / ".credentials.json"
    busy_creds.parent.mkdir(parents=True)
    busy_creds.write_text('{"claudeAiOauth":{"accessToken":"stale"}}', encoding="utf-8")
    _write_aged_lease(
        root,
        "old-busy",
        {
            "lease_id": "old-busy",
            "lease_epoch": 1,
            "provider": "claude",
            "container_dir": str(busy_claude.parent),
            "host_config_dir": str(busy_claude),
            "expires_at": old_ts,
            "local_expires_at": old_ts,
        },
        old_ts,
    )

    reap_dir = tmp_path / "reap-me"
    reap_auth = reap_dir / "codex" / "auth.json"
    reap_auth.parent.mkdir(parents=True)
    reap_auth.write_text("stale-reap", encoding="utf-8")
    _write_aged_lease(
        root,
        "old-reap",
        {
            "lease_id": "old-reap",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(reap_dir),
            "host_config_dir": str(reap_dir / "codex"),
            "expires_at": old_ts,
            "local_expires_at": old_ts,
        },
        old_ts,
    )

    own_dir = tmp_path / "own"
    own_auth = own_dir / "codex" / "auth.json"
    own_auth.parent.mkdir(parents=True)
    own_auth.write_text("own-cred", encoding="utf-8")
    save_lease_record(
        root,
        "own",
        {
            "lease_id": "own",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(own_dir),
            "host_config_dir": str(own_dir / "codex"),
            "expires_at": now + 3600.0,
            "local_expires_at": now + 3600.0,
        },
    )

    with ClaudeCredLocks(str(busy_claude)):
        cleanup_local_release(root, LeaseOwner("own", 1, None))

    assert load_lease_record(root, "own") is None
    assert not own_auth.exists()
    assert load_lease_record(root, "old-reap") is None
    assert not reap_auth.exists()
    assert load_lease_record(root, "old-shared") is None
    assert shared_auth.read_text(encoding="utf-8") == "live-shared"
    assert load_lease_record(root, "old-busy") is not None
    assert busy_creds.exists()

    res = gc_containers(root, max_age_s=0)
    assert res["removed_leases"] == ["old-busy"]
    assert not busy_creds.exists()


def test_prune_preserves_symlinked_sibling_credentials(tmp_path: Path) -> None:
    root = str(tmp_path)
    now = time.time()
    old_ts = now - DEFAULT_GC_MAX_AGE_S - 600.0

    saved = tmp_path / "saved" / "codex"
    saved.mkdir(parents=True)
    saved_auth = saved / "auth.json"
    saved_auth.write_text("saved-secret", encoding="utf-8")
    link_dir = tmp_path / "stale-link"
    link_dir.symlink_to(tmp_path / "saved")
    _write_aged_lease(
        root,
        "stale-link",
        {
            "lease_id": "stale-link",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(link_dir),
            "host_config_dir": str(link_dir / "codex"),
            "expires_at": old_ts,
            "local_expires_at": old_ts,
        },
        old_ts,
    )

    own_dir = tmp_path / "own"
    (own_dir / "codex").mkdir(parents=True)
    save_lease_record(
        root,
        "own",
        {
            "lease_id": "own",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(own_dir),
            "host_config_dir": str(own_dir / "codex"),
            "expires_at": now + 3600.0,
            "local_expires_at": now + 3600.0,
        },
    )

    cleanup_local_release(root, LeaseOwner("own", 1, None))
    assert load_lease_record(root, "stale-link") is not None
    assert saved_auth.read_text(encoding="utf-8") == "saved-secret"


def test_prune_keeps_lease_on_fs_error_and_deduplicates_cred_clears(
    tmp_path: Path,
) -> None:
    root = str(tmp_path)
    now = time.time()
    old_ts = now - DEFAULT_GC_MAX_AGE_S - 600.0

    blocked = tmp_path / "blocked"
    blocked_auth = blocked / "codex" / "auth.json"
    blocked_auth.parent.mkdir(parents=True)
    blocked_auth.write_text("must-stay", encoding="utf-8")
    _write_aged_lease(
        root,
        "old-blocked",
        {
            "lease_id": "old-blocked",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(blocked),
            "host_config_dir": str(blocked / "codex"),
            "expires_at": old_ts,
            "local_expires_at": old_ts,
        },
        old_ts,
    )

    dup_dir = tmp_path / "dup-container"
    dup_auth = dup_dir / "codex" / "auth.json"
    dup_auth.parent.mkdir(parents=True)
    dup_auth.write_text("dup-cred", encoding="utf-8")
    for idx in range(3):
        _write_aged_lease(
            root,
            f"dup-{idx}",
            {
                "lease_id": f"dup-{idx}",
                "lease_epoch": idx + 1,
                "provider": "codex",
                "container_dir": str(dup_dir),
                "host_config_dir": str(dup_dir / "codex"),
                "expires_at": old_ts,
                "local_expires_at": old_ts,
            },
            old_ts,
        )

    own_dir = tmp_path / "own"
    (own_dir / "codex").mkdir(parents=True)
    save_lease_record(
        root,
        "own",
        {
            "lease_id": "own",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(own_dir),
            "host_config_dir": str(own_dir / "codex"),
            "expires_at": now + 3600.0,
            "local_expires_at": now + 3600.0,
        },
    )

    real_clear = hook_state.clear_staged_creds
    calls: list[str] = []

    def _counting_clear(containers_root: str, provider: str, path: str) -> bool:
        calls.append(os.path.realpath(path))
        return real_clear(containers_root, provider, path)

    os.chmod(blocked, 0o000)
    try:
        with patch.object(
            hook_state, "clear_staged_creds", side_effect=_counting_clear
        ):
            cleanup_local_release(root, LeaseOwner("own", 1, None))
    finally:
        os.chmod(blocked, 0o700)

    assert load_lease_record(root, "old-blocked") is not None
    assert blocked_auth.read_text(encoding="utf-8") == "must-stay"
    for idx in range(3):
        assert load_lease_record(root, f"dup-{idx}") is None
    assert not dup_auth.exists()
    assert calls.count(os.path.realpath(dup_dir / "codex")) == 1


def test_prepare_resuming_container_with_old_expired_lease_keeps_new_credentials(
    tmp_path: Path,
) -> None:
    accounts = [{"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx-1")}]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(use_fake_clock=False)) as (
        _,
        _,
        daemon,
    ):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        root = cfg.containers_root
        first = prepare(
            cfg,
            {"v": 1, "session_id": "resume-target", "provider": "codex"},
        )
        host_config_dir = Path(first["host_config_dir"])
        container_dir = host_config_dir.parent
        old_ts = time.time() - DEFAULT_GC_MAX_AGE_S - 600.0
        _write_aged_lease(
            root,
            "prior-crashed",
            {
                "lease_id": "prior-crashed",
                "lease_epoch": 1,
                "provider": "codex",
                "container_dir": str(container_dir),
                "host_config_dir": str(host_config_dir),
                "expires_at": old_ts,
                "local_expires_at": old_ts,
            },
            old_ts,
        )
        release(
            cfg,
            {
                "v": 1,
                "lease_id": first["lease_id"],
                "lease_epoch": first["lease_epoch"],
            },
        )
        assert load_lease_record(root, "prior-crashed") is None

        (host_config_dir / "auth.json").write_text("stale-again", encoding="utf-8")
        _write_aged_lease(
            root,
            "prior-crashed-2",
            {
                "lease_id": "prior-crashed-2",
                "lease_epoch": 1,
                "provider": "codex",
                "container_dir": str(container_dir),
                "host_config_dir": str(host_config_dir),
                "expires_at": old_ts,
                "local_expires_at": old_ts,
            },
            old_ts,
        )
        resumed = prepare(
            cfg,
            {"v": 1, "session_id": "resume-target", "provider": "codex"},
        )
        try:
            assert load_lease_record(root, "prior-crashed-2") is None
            assert load_lease_record(root, resumed["lease_id"]) is not None
            auth = host_config_dir / "auth.json"
            assert auth.exists()
            assert auth.read_text(encoding="utf-8") != "stale-again"
        finally:
            release(
                cfg,
                {
                    "v": 1,
                    "lease_id": resumed["lease_id"],
                    "lease_epoch": resumed["lease_epoch"],
                },
            )
