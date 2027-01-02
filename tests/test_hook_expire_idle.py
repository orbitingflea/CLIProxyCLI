"""Tests for resumable idle-expiring session containers (`expire_idle`)."""

from __future__ import annotations

import contextlib
import io
import os
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any, Literal

import pytest
from _hook_helpers import hook_cfg, live_hook_daemon, run_hook_cli
from test_daemon_server import _FakeClock

from cliproxycli.daemon import PoolEngine
from cliproxycli.hook import (
    HookConfig,
    HookError,
    WatchRunner,
    prepare,
    release,
    run_gc,
)
from cliproxycli.hook import protocol as proto
from cliproxycli.hook.container import EXPIRE_IDLE_MARKER, mark_ephemeral
from cliproxycli.hook.container_gc import gc_containers, remove_container
from cliproxycli.hook.container_links import BY_NATIVE_DIR, EPHEMERAL_MARKER
from cliproxycli.hook.lease_record import LeaseRecord
from cliproxycli.hook.lease_store import LAST_ACCOUNT_FILE, load_lease_record
from cliproxycli.hook.resume import register_native_link, resolve_native_container
from cliproxycli.hook.state import EXIT_USAGE
from cliproxycli.model import QuotaWindows, UsageSnapshot, WindowUsage


@contextlib.contextmanager
def _daemon(
    tmp_path: Path, accounts: list[dict[str, Any]]
) -> Generator[tuple[_FakeClock, PoolEngine, HookConfig]]:
    with live_hook_daemon(tmp_path, accounts) as (clock, eng, daemon):
        yield clock, eng, hook_cfg(tmp_path, daemon.base_url, home_name="hook-home")


def _set_usage(
    eng: PoolEngine,
    clock: _FakeClock,
    aid: str,
    provider: Literal["claude", "codex", "agy"],
    used_5h: float,
) -> None:
    now = clock()
    with eng.lock:
        eng.snapshots[aid] = UsageSnapshot(
            aid,
            provider,
            "healthy",
            now,
            QuotaWindows(WindowUsage(used_5h, now + 3600.0)),
        )


def _accounts(tmp_path: Path, provider: str) -> list[dict[str, Any]]:
    return [
        {"id": f"{provider}-a", "provider": provider, "home": str(tmp_path / "a")},
        {"id": f"{provider}-b", "provider": provider, "home": str(tmp_path / "b")},
    ]


@pytest.mark.parametrize("bad_val", ["true", 1, None, []])
def test_prepare_rejects_non_bool_expire_idle(tmp_path: Path, bad_val: Any) -> None:
    with _daemon(tmp_path, _accounts(tmp_path, "claude")) as (_clock, _eng, cfg):
        with pytest.raises(HookError) as exc:
            prepare(
                cfg,
                {
                    "v": 1,
                    "session_id": "bad-type",
                    "provider": "claude",
                    "expire_idle": bad_val,
                },
            )
        assert exc.value.exit_code == EXIT_USAGE
        assert exc.value.error == "invalid_field"
        assert exc.value.details == {"field": "expire_idle"}


def test_prepare_refuses_ephemeral_with_expire_idle(tmp_path: Path) -> None:
    with _daemon(tmp_path, _accounts(tmp_path, "claude")) as (_clock, _eng, cfg):
        rc, err = run_hook_cli(
            cfg,
            "prepare",
            {
                "v": 1,
                "session_id": "both-flags",
                "provider": "claude",
                "ephemeral": True,
                "expire_idle": True,
            },
        )
        assert rc == EXIT_USAGE
        assert err["error"] == "conflicting_fields"
        assert not (Path(cfg.containers_root) / "both-flags").exists()


@pytest.mark.parametrize("provider", ["claude", "codex", "agy"])
def test_expire_idle_preserves_state_account_and_resume_link(
    tmp_path: Path, provider: Literal["claude", "codex", "agy"]
) -> None:
    with _daemon(tmp_path, _accounts(tmp_path, provider)) as (clock, eng, cfg):
        _set_usage(eng, clock, f"{provider}-a", provider, 0.05)
        _set_usage(eng, clock, f"{provider}-b", provider, 0.80)

        p1 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "multi-turn",
                "provider": provider,
                "ephemeral": False,
                "expire_idle": True,
            },
        )
        cdir = Path(p1["host_config_dir"]).parent
        assert (cdir / EXPIRE_IDLE_MARKER).is_file()
        assert not (cdir / EPHEMERAL_MARKER).exists()
        assert (cdir / LAST_ACCOUNT_FILE).is_file()
        first_rec = load_lease_record(cfg.containers_root, p1["lease_id"])
        assert first_rec is not None
        first_aid = first_rec["account_id"]
        assert first_aid == f"{provider}-a"
        (Path(p1["host_config_dir"]) / "turn1.txt").write_text("saved", "utf-8")

        rel1 = release(
            cfg,
            {
                "v": 1,
                "lease_id": p1["lease_id"],
                "lease_epoch": p1["lease_epoch"],
                "native_session_id": "nat-idle-1",
            },
        )
        assert rel1["cleaned"] is False
        assert cdir.is_dir()
        link = Path(cfg.containers_root) / BY_NATIVE_DIR / provider / "nat-idle-1"
        assert link.is_symlink() and link.resolve() == cdir.resolve()

        _set_usage(eng, clock, f"{provider}-a", provider, 0.80)
        _set_usage(eng, clock, f"{provider}-b", provider, 0.05)

        p2 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "resumed-turn",
                "provider": provider,
                "resume_id": "nat-idle-1",
                "expire_idle": True,
            },
        )
        assert Path(p2["host_config_dir"]).parent.resolve() == cdir.resolve()
        assert (Path(p2["host_config_dir"]) / "turn1.txt").read_text("utf-8") == "saved"
        second_rec = load_lease_record(cfg.containers_root, p2["lease_id"])
        assert second_rec is not None
        assert second_rec["account_id"] == first_aid
        release(
            cfg, {"v": 1, "lease_id": p2["lease_id"], "lease_epoch": p2["lease_epoch"]}
        )


def test_gc_respects_active_lease_and_counts_prepare_renew_release_as_use(
    tmp_path: Path,
) -> None:
    with _daemon(tmp_path, _accounts(tmp_path, "claude")) as (_clock, _eng, cfg):
        p1 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "idle-gc",
                "provider": "claude",
                "expire_idle": True,
            },
        )
        cdir = Path(p1["host_config_dir"]).parent
        marker = cdir / EXPIRE_IDLE_MARKER
        old_ts = time.time() - 90000.0
        os.utime(marker, (old_ts, old_ts))

        assert run_gc(cfg, max_age_s=0.0)["removed_containers"] == []

        runner = WatchRunner(cfg, out_stream=io.StringIO(), renew_interval_s=0.0)
        entry, restarts = runner.track(
            {"lease_id": p1["lease_id"], "lease_epoch": p1["lease_epoch"]}
        )
        assert entry is not None and restarts == []
        assert marker.stat().st_mtime > old_ts + 80000.0

        os.utime(marker, (old_ts, old_ts))
        release(
            cfg,
            {
                "v": 1,
                "lease_id": p1["lease_id"],
                "lease_epoch": p1["lease_epoch"],
                "native_session_id": "nat-gc-1",
            },
        )
        assert marker.stat().st_mtime > old_ts + 80000.0
        assert run_gc(cfg, max_age_s=86400.0)["removed_containers"] == []

        os.utime(marker, (old_ts, old_ts))
        p2 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "idle-gc",
                "provider": "claude",
                "expire_idle": True,
            },
        )
        assert marker.stat().st_mtime > old_ts + 80000.0
        release(
            cfg, {"v": 1, "lease_id": p2["lease_id"], "lease_epoch": p2["lease_epoch"]}
        )

        os.utime(marker, (old_ts, old_ts))
        dry = run_gc(cfg, max_age_s=86400.0, dry_run=True)
        assert dry["removed_containers"] == ["idle-gc"]
        assert dry["removed_links"] == ["claude/nat-gc-1"]
        assert cdir.is_dir()

        rc, real = run_hook_cli(cfg, "gc")
        assert rc == 0
        assert real["removed_containers"] == ["idle-gc"]
        assert real["removed_links"] == ["claude/nat-gc-1"]
        assert not cdir.exists()
        assert not (
            Path(cfg.containers_root) / BY_NATIVE_DIR / "claude" / "nat-gc-1"
        ).is_symlink()


def test_last_prepare_decides_keep_vs_expire_idle_and_upgrades_legacy_marker(
    tmp_path: Path,
) -> None:
    with _daemon(tmp_path, _accounts(tmp_path, "codex")) as (_clock, _eng, cfg):
        p1 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "flip-me",
                "provider": "codex",
                "expire_idle": True,
            },
        )
        cdir = Path(p1["host_config_dir"]).parent
        assert (cdir / EXPIRE_IDLE_MARKER).is_file()
        release(
            cfg, {"v": 1, "lease_id": p1["lease_id"], "lease_epoch": p1["lease_epoch"]}
        )

        p2 = prepare(cfg, {"v": 1, "session_id": "flip-me", "provider": "codex"})
        assert not (cdir / EXPIRE_IDLE_MARKER).exists()
        release(
            cfg, {"v": 1, "lease_id": p2["lease_id"], "lease_epoch": p2["lease_epoch"]}
        )
        assert not (cdir / EXPIRE_IDLE_MARKER).exists()
        assert run_gc(cfg, max_age_s=0.0)["removed_containers"] == []
        assert cdir.is_dir()

        p3 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "flip-me",
                "provider": "codex",
                "expire_idle": True,
            },
        )
        assert (cdir / EXPIRE_IDLE_MARKER).is_file()
        release(
            cfg, {"v": 1, "lease_id": p3["lease_id"], "lease_epoch": p3["lease_epoch"]}
        )
        assert run_gc(cfg, max_age_s=0.0)["removed_containers"] == ["flip-me"]
        assert not cdir.exists()

        legacy = Path(cfg.containers_root) / "legacy-eph"
        legacy.mkdir(parents=True)
        mark_ephemeral(str(legacy))
        p4 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "legacy-eph",
                "provider": "codex",
                "expire_idle": True,
            },
        )
        assert not (legacy / EPHEMERAL_MARKER).exists()
        assert (legacy / EXPIRE_IDLE_MARKER).is_file()
        assert (legacy / LAST_ACCOUNT_FILE).is_file()
        rel4 = release(
            cfg, {"v": 1, "lease_id": p4["lease_id"], "lease_epoch": p4["lease_epoch"]}
        )
        assert rel4["cleaned"] is False
        assert legacy.is_dir()


def test_crashed_expire_idle_session_and_symlink_marker_safety(tmp_path: Path) -> None:
    with _daemon(tmp_path, _accounts(tmp_path, "codex")) as (_clock, _eng, cfg):
        p1 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "crashed-idle",
                "provider": "codex",
                "expire_idle": True,
            },
        )
        cdir = Path(p1["host_config_dir"]).parent
        marker = cdir / EXPIRE_IDLE_MARKER
        now = time.time()
        os.utime(marker, (now, now))
        res_early = run_gc(cfg, max_age_s=86400.0, now=now + 7200.0)
        assert res_early["removed_containers"] == []
        res_late = run_gc(cfg, max_age_s=86400.0, now=now + 90000.0)
        assert res_late["removed_containers"] == ["crashed-idle"]
        assert res_late["removed_leases"] == ["crashed-idle"]

        p_keep = prepare(
            cfg, {"v": 1, "session_id": "symlink-guard", "provider": "codex"}
        )
        keep_dir = Path(p_keep["host_config_dir"]).parent
        release(
            cfg,
            {
                "v": 1,
                "lease_id": p_keep["lease_id"],
                "lease_epoch": p_keep["lease_epoch"],
            },
        )
        target = tmp_path / "dummy"
        target.write_text("", "utf-8")
        os.symlink(target, keep_dir / EXPIRE_IDLE_MARKER)
        assert run_gc(cfg, max_age_s=0.0)["removed_containers"] == []
        assert keep_dir.is_dir()


def test_ephemeral_and_interleaved_keep_do_not_delete_or_rearm_expire_idle(
    tmp_path: Path,
) -> None:
    accounts = [
        {"id": "cl-1", "provider": "claude", "home": str(tmp_path / "cl")},
        {"id": "cx-1", "provider": "codex", "home": str(tmp_path / "cx")},
    ]
    with _daemon(tmp_path, accounts) as (_clock, _eng, cfg):
        p1 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "keep-safe",
                "provider": "claude",
                "expire_idle": True,
            },
        )
        cdir = Path(p1["host_config_dir"]).parent
        release(
            cfg, {"v": 1, "lease_id": p1["lease_id"], "lease_epoch": p1["lease_epoch"]}
        )
        old_ts = time.time() - 79200.0
        os.utime(cdir / EXPIRE_IDLE_MARKER, (old_ts, old_ts))

        p_eph = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "keep-safe",
                "provider": "claude",
                "ephemeral": True,
            },
        )
        assert (cdir / EXPIRE_IDLE_MARKER).is_file()
        assert (cdir / EXPIRE_IDLE_MARKER).stat().st_mtime > old_ts + 70000.0
        assert not (cdir / EPHEMERAL_MARKER).exists()
        rel = release(
            cfg,
            {
                "v": 1,
                "lease_id": p_eph["lease_id"],
                "lease_epoch": p_eph["lease_epoch"],
            },
        )
        assert rel["cleaned"] is False
        assert cdir.is_dir()
        assert (
            run_gc(cfg, max_age_s=86400.0, now=time.time() + 7200.0)[
                "removed_containers"
            ]
            == []
        )
        assert run_gc(cfg, max_age_s=0.0)["removed_containers"] == ["keep-safe"]
        assert not cdir.exists()

        p_a = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "shared-box",
                "provider": "claude",
                "expire_idle": True,
            },
        )
        shared = Path(p_a["host_config_dir"]).parent
        runner = WatchRunner(cfg, out_stream=io.StringIO(), renew_interval_s=0.0)
        entry, _ = runner.track(
            {"lease_id": p_a["lease_id"], "lease_epoch": p_a["lease_epoch"]}
        )
        assert entry is not None

        p_b = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "shared-box",
                "provider": "codex",
                "ephemeral": False,
            },
        )
        assert not (shared / EXPIRE_IDLE_MARKER).exists()
        runner._sync_all_tracked()
        assert not (shared / EXPIRE_IDLE_MARKER).exists()
        release(
            cfg,
            {"v": 1, "lease_id": p_b["lease_id"], "lease_epoch": p_b["lease_epoch"]},
        )
        assert not (shared / EXPIRE_IDLE_MARKER).exists()
        assert run_gc(cfg, max_age_s=0.0)["removed_containers"] == []
        assert shared.is_dir()


def test_gc_during_resume_acquire_fails_loudly_and_rolls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _daemon(tmp_path, _accounts(tmp_path, "codex")) as (_clock, _eng, cfg):
        p1 = prepare(
            cfg,
            {
                "v": 1,
                "session_id": "race-resume",
                "provider": "codex",
                "expire_idle": True,
            },
        )
        cdir = Path(p1["host_config_dir"]).parent
        (Path(p1["host_config_dir"]) / "session.txt").write_text("important", "utf-8")
        release(
            cfg,
            {
                "v": 1,
                "lease_id": p1["lease_id"],
                "lease_epoch": p1["lease_epoch"],
                "native_session_id": "nat-race-1",
            },
        )
        old_ts = time.time() - 90000.0
        os.utime(cdir / EXPIRE_IDLE_MARKER, (old_ts, old_ts))

        orig_acq = proto._acquire_from_daemon

        def _acq_with_gc(hcfg: HookConfig, body: dict[str, Any]) -> dict[str, Any]:
            run_gc(hcfg, max_age_s=86400.0)
            return orig_acq(hcfg, body)

        monkeypatch.setattr(proto, "_acquire_from_daemon", _acq_with_gc)
        with pytest.raises(HookError) as exc:
            prepare(
                cfg,
                {
                    "v": 1,
                    "session_id": "race-resume-2",
                    "provider": "codex",
                    "resume_id": "nat-race-1",
                    "expire_idle": True,
                },
            )
        assert exc.value.exit_code == EXIT_USAGE
        assert exc.value.error == "container_removed"
        assert not cdir.exists()
        assert load_lease_record(cfg.containers_root, "race-resume-2") is None


def test_unified_container_dir_rule_and_lease_record_parsing(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    dot_dir = croot / ".hidden"
    (dot_dir / "claude").mkdir(parents=True)
    mark_ephemeral(str(dot_dir))
    assert remove_container(str(croot), str(dot_dir)) is False
    assert gc_containers(str(croot), max_age_s=0.0)["removed_containers"] == []
    assert dot_dir.is_dir()
    assert register_native_link(str(croot), "claude", "nat-dot", str(dot_dir)) is None
    link = croot / BY_NATIVE_DIR / "claude" / "nat-dot"
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink("../../.hidden", link)
    assert resolve_native_container(str(croot), "claude", "nat-dot") is None
    rec = LeaseRecord.from_dict(
        {"lease_epoch": 2, "provider": "claude", "container_dir": str(dot_dir)},
        default_lease_id="job",
    )
    assert rec.matches_owner("job", 2, None)
    with pytest.raises(NotADirectoryError), rec.open_config_dir(str(croot)):
        pass
    bad_id = LeaseRecord.from_dict(
        {"lease_id": "", "lease_epoch": 2}, default_lease_id="job"
    )
    assert not bad_id.matches_owner("job", 2, None)


def test_gc_rejects_negative_and_non_finite_max_age(tmp_path: Path) -> None:
    croot = tmp_path / "c"
    idle = croot / "fresh"
    idle.mkdir(parents=True)
    mark_ephemeral(str(idle))
    cfg = HookConfig("http://127.0.0.1:1", "k", str(croot), str(tmp_path))
    for raw in ("-1", "-0.5", "nan", "inf", "-inf"):
        rc, err = run_hook_cli(cfg, "gc", extra=["--max-age-s", raw])
        assert rc == EXIT_USAGE and err["error"] == "invalid_max_age"
    for bad in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="max_age_s"):
            gc_containers(str(croot), max_age_s=bad)
    with pytest.raises(ValueError, match="now"):
        gc_containers(str(croot), now=float("nan"))
    assert idle.is_dir()
