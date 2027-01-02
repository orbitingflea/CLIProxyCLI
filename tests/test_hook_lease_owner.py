from __future__ import annotations

import fcntl
import io
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _hook_helpers import HookDaemonSpec, hook_cfg, live_hook_daemon, write_shim

from cliproxycli.hook import (
    HookConfig,
    HookError,
    WatchRunner,
    prepare,
    release,
    run_exec,
    run_gc,
)
from cliproxycli.hook import protocol as proto
from cliproxycli.hook.container import mark_ephemeral, write_credentials
from cliproxycli.hook.container_links import (
    EPHEMERAL_MARKER,
    LEASES_DIR,
    PROVIDER_SUBDIR,
)
from cliproxycli.hook.lease_store import (
    LeaseOwner,
    leases_lock,
    load_lease_record,
    next_request_seq,
    save_lease_record,
)
from cliproxycli.hook.resume import register_native_link
from cliproxycli.hook.state import parse_credential
from cliproxycli.providers.normalize import (
    build_codex_placeholder_payload,
)

REQUEST = {"v": 1, "provider": "codex", "session_id": "job"}


@pytest.fixture
def cfg(tmp_path: Path) -> Iterator[HookConfig]:
    accounts = [
        {"id": name, "provider": name, "home": str(tmp_path / "accounts" / name)}
        for name in ("codex", "claude", "agy")
    ]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(use_fake_clock=False)) as (
        _,
        _,
        daemon,
    ):
        yield hook_cfg(tmp_path, daemon.base_url)


@pytest.mark.parametrize(
    ("provider", "filename"),
    [
        ("codex", "installation_id"),
        ("agy", "antigravity-cli/installation_id"),
        ("claude", ".claude.json"),
        ("claude", ".credentials.json"),
    ],
)
def test_prepare_does_not_wait_for_a_pipe(
    cfg: HookConfig, provider: str, filename: str
) -> None:
    pipe = Path(cfg.containers_root) / "job" / PROVIDER_SUBDIR[provider] / filename
    pipe.parent.mkdir(parents=True)
    os.mkfifo(pipe)
    result = subprocess.run(
        [sys.executable, "-m", "cliproxycli.hook", "prepare"],
        env={
            "HOME": cfg.host_home,
            "CLIPROXYCLI_URL": cfg.server_url,
            "CLIPROXYCLI_KEY": cfg.client_key,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        input=json.dumps({**REQUEST, "provider": provider}),
        text=True,
        capture_output=True,
        timeout=5,
        check=False,
    )
    if provider == "claude":
        assert json.loads(result.stderr)["error"] == "hook_io_error"
        assert load_lease_record(cfg.containers_root, "job") is None
    else:
        assert result.returncode == 0, result.stderr
        assert pipe.is_file()


def test_prepare_serializes_registration_and_credentials(cfg: HookConfig) -> None:
    def stage(*args: Any, **kwargs: Any) -> None:
        with (
            (Path(cfg.containers_root) / "_leases/.lock").open() as lock,
            pytest.raises(BlockingIOError),
        ):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_credentials(*args, **kwargs)

    with patch("cliproxycli.hook.container.write_credentials", stage):
        launch = prepare(cfg, REQUEST)
    assert "lease_token" not in launch
    assert (Path(launch["host_config_dir"]) / "auth.json").exists()


def test_release_cannot_follow_swapped_config(cfg: HookConfig) -> None:
    launch = prepare(cfg, REQUEST)
    config = Path(launch["host_config_dir"])
    saved = config.parent / "saved"
    other = config.parent / "other"
    other.mkdir()
    auth = other / "auth.json"
    auth.write_text("other")
    original = os.unlink

    def swap(path: str, **kwargs: Any) -> None:
        if os.path.basename(path) == "auth.json":
            config.rename(saved)
            config.symlink_to(other)
        original(path, **kwargs)

    with patch.object(os, "unlink", swap):
        release(cfg, launch)
    assert auth.read_text() == "other"
    assert not (saved / "auth.json").exists()


def test_failed_exec_cleanup_is_retryable(cfg: HookConfig, tmp_path: Path) -> None:
    write_shim(tmp_path / "codex", "raise SystemExit(17)\n")
    original = os.unlink

    def deny(path: str, **kwargs: Any) -> None:
        if os.path.basename(path) == "auth.json":
            raise PermissionError
        original(path, **kwargs)

    with patch.object(os, "unlink", deny):
        assert (
            run_exec(cfg, ["--session-id", "job", "codex"], {"PATH": str(tmp_path)})
            == 17
        )
    record = load_lease_record(cfg.containers_root, "job")
    assert record
    auth = Path(record["host_config_dir"]) / "auth.json"
    assert auth.exists()
    release(cfg, {"v": 1, **record})
    assert not auth.exists()
    assert load_lease_record(cfg.containers_root, "job") is None


def test_exec_requires_a_token_before_start(cfg: HookConfig, tmp_path: Path) -> None:
    marker = tmp_path / "started"
    write_shim(tmp_path / "codex", f"open({str(marker)!r}, 'w').close()\n")
    with (
        patch("cliproxycli.hook.watch.load_lease_record", return_value=None),
        pytest.raises(HookError, match="restart_required"),
    ):
        run_exec(cfg, ["--session-id", "job", "codex"], {"PATH": str(tmp_path)})
    assert not marker.exists()


Watched = tuple[WatchRunner, io.StringIO, dict[str, Any]]


@pytest.fixture
def watched(tmp_path: Path) -> Watched:
    cfg = hook_cfg(tmp_path, "http://localhost")
    config = Path(cfg.containers_root) / "job/claude"
    config.mkdir(parents=True)
    record = {
        "lease_id": "job",
        "lease_epoch": 1,
        "lease_token": "original",
        "container_dir": str(config.parent),
        "host_config_dir": str(config),
        "provider": "claude",
        "updated_at": time.time(),
    }
    save_lease_record(cfg.containers_root, "job", record)
    out = io.StringIO()
    runner = WatchRunner(cfg, out_stream=out)
    with patch.object(runner._client, "request_json", return_value=(503, {})):
        runner.handle_command({"cmd": "track", **record})
    return runner, out, record


@pytest.mark.parametrize(
    "change",
    [
        {"lease_epoch": 2},
        {"lease_token": "next"},
        {"local_expires_at": 1},
        {"updated_at": 1},
    ],
)
def test_late_renewal_cannot_reclaim_lease(
    watched: Watched, change: dict[str, Any]
) -> None:
    runner, out, record = watched
    root = runner._cfg.containers_root
    record.update(change)
    save_lease_record(root, "job", record)
    result = {"status": "ok", "expires_at": time.time() + 200}
    with patch.object(
        runner._client, "request_json", return_value=(200, {"results": [result]})
    ):
        runner._sync_all_tracked()
    assert load_lease_record(root, "job") == record
    assert json.loads(out.getvalue())["reason"] == "lease_stale"
    assert "job" not in runner._tracked


@pytest.mark.parametrize("interrupted", [True, False])
def test_failed_publication_preserves_replacement_with_same_epoch(
    cfg: HookConfig, interrupted: bool
) -> None:
    def replace(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        with (Path(cfg.containers_root) / "_leases/.lock").open() as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = load_lease_record(cfg.containers_root, "job")
        assert record
        record["lease_token"] = "replacement"
        save_lease_record(cfg.containers_root, "job", record)
        config = Path(record["host_config_dir"])
        config.mkdir(parents=True)
        (config / "auth.json").write_text("replacement")
        if interrupted:
            raise OSError("interrupted")
        return []

    with (
        patch("cliproxycli.hook.protocol._materialize_container", replace),
        pytest.raises(
            OSError if interrupted else HookError,
            match="interrupted" if interrupted else "lease_superseded",
        ),
    ):
        prepare(cfg, REQUEST)
    current = load_lease_record(cfg.containers_root, "job")
    assert current and current["lease_token"] == "replacement"
    assert (Path(current["host_config_dir"]) / "auth.json").read_text() == "replacement"


def test_old_sync_cannot_retire_retracked_lease(watched: Watched) -> None:
    runner, out, record = watched
    old = runner._tracked["job"]
    record["lease_token"] = "replacement"
    save_lease_record(runner._cfg.containers_root, "job", record)
    with patch.object(runner._client, "request_json", return_value=(503, {})):
        runner.handle_command({"cmd": "track", **record})
    runner._emit_restarts(runner._apply_results([old], [{"status": "stale"}]))
    assert runner._tracked["job"].lease_token == "replacement"
    assert out.getvalue() == ""


def test_watch_retires_deleted_lease_after_sync(cfg: HookConfig) -> None:
    launch = prepare(cfg, REQUEST)
    out = io.StringIO()
    runner = WatchRunner(cfg, out_stream=out)
    runner.handle_command({"cmd": "track", **launch})
    (Path(cfg.containers_root) / "_leases/job.json").unlink()
    with patch.object(
        runner._client, "request_json", wraps=runner._client.request_json
    ) as sync:
        runner._sync_all_tracked()
        runner._sync_all_tracked()
    assert sync.call_count == 1
    assert "job" not in runner._tracked
    assert json.loads(out.getvalue())["reason"] == "lease_stale"


@pytest.mark.parametrize("action", ["untrack", "stop"])
def test_inflight_sync_after_untrack_or_stop_skips_local_renewal(
    watched: Watched, action: str
) -> None:
    runner, _out, record = watched
    root = runner._cfg.containers_root
    cdir = Path(record["container_dir"])
    record["ephemeral"] = True
    save_lease_record(root, "job", record)
    mark_ephemeral(str(cdir))
    marker = cdir / EPHEMERAL_MARKER
    old_mtime = time.time() - 3600.0
    os.utime(marker, (old_mtime, old_mtime))
    entry = runner._tracked["job"]
    if action == "stop":
        runner.stop()
    else:
        runner.handle_command({"cmd": "untrack", **record})
    runner._apply_results([entry], [{"status": "ok", "expires_at": time.time() + 999}])
    assert load_lease_record(root, "job") == record
    assert marker.stat().st_mtime == pytest.approx(old_mtime, abs=1.0)


def test_next_request_seq_recovers_malformed_and_rejects_non_regular(
    tmp_path: Path,
) -> None:
    root = str(tmp_path / "containers")
    seq_path = tmp_path / "containers" / LEASES_DIR / ".request_seq"
    assert next_request_seq(root) == 1
    seq_path.write_bytes(b"corrupt\xff\n")
    recovered = next_request_seq(root)
    assert recovered >= 10**15
    assert next_request_seq(root) == recovered + 1
    seq_path.unlink()
    seq_path.mkdir()
    with pytest.raises(OSError):
        next_request_seq(root)


@pytest.mark.parametrize("failure", ["bad_response", "expired"])
def test_pre_registration_prepare_failure_preserves_existing_local_lease(
    cfg: HookConfig, failure: str
) -> None:
    launch = prepare(cfg, REQUEST)
    existing = load_lease_record(cfg.containers_root, "job")
    assert existing is not None
    auth = Path(launch["host_config_dir"]) / "auth.json"
    orig_auth = auth.read_text()

    if failure == "bad_response":
        bad_acq: dict[str, Any] = {
            "lease_id": "job",
            "lease_epoch": existing["lease_epoch"],
            "provider": "codex",
            "credential": {},
        }
        expected = "invalid_daemon_response"
    else:
        bad_acq = {
            "lease_id": "job",
            "lease_epoch": existing["lease_epoch"] + 1,
            "lease_token": "tok-expired",
            "provider": "codex",
            "expires_at": time.time() - 60.0,
            "credential": {
                "provider": "codex",
                "payload": build_codex_placeholder_payload(
                    chatgpt_account_id="acct-1", email="u@example.test", now=time.time()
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
        expected = "lease_superseded"

    released: list[tuple[str, int]] = []

    def _spy_post(_hcfg: HookConfig, path: str, body: dict[str, Any]) -> dict[str, Any]:
        released.append((path, body["lease_epoch"]))
        return {"status": "released"}

    with (
        patch("cliproxycli.hook.protocol._acquire_from_daemon", return_value=bad_acq),
        patch("cliproxycli.hook.protocol._post_daemon", side_effect=_spy_post),
        pytest.raises(HookError, match=expected),
    ):
        prepare(cfg, REQUEST)
    assert released == [("/v1/leases/job/release", bad_acq["lease_epoch"])]
    assert load_lease_record(cfg.containers_root, "job") == existing
    assert auth.read_text() == orig_auth


def test_prepare_clears_old_provider_creds_on_reregister(
    cfg: HookConfig,
) -> None:
    first = prepare(cfg, REQUEST)
    codex_auth = Path(first["host_config_dir"]) / "auth.json"
    assert codex_auth.is_file()

    second = prepare(cfg, {**REQUEST, "provider": "claude"})
    assert not codex_auth.exists()
    claude_cred = Path(second["host_config_dir"]) / ".credentials.json"
    assert claude_cred.is_file()

    placeholder = build_codex_placeholder_payload(
        email="u@example.test", chatgpt_account_id="acct-u", now=time.time()
    )
    proxy_acq = {
        "lease_id": "job",
        "lease_epoch": second["lease_epoch"] + 1,
        "lease_token": "tok-proxy",
        "provider": "codex",
        "issued_at": time.time(),
        "expires_at": time.time() + 300.0,
        "credential": {
            "provider": "codex",
            "payload": placeholder,
        },
        "proxy": {
            "host": "127.0.0.1",
            "port": 8732,
            "username": "u",
            "password": "p",
            "ca_pem": "-----BEGIN CERTIFICATE-----\nFAKE\n-----END CERTIFICATE-----\n",
        },
    }
    saw_cred_during_materialize: list[bool] = []

    def _fail_materialize(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        saw_cred_during_materialize.append(claude_cred.exists())
        raise OSError("materialize failed")

    with (
        patch("cliproxycli.hook.protocol._acquire_from_daemon", return_value=proxy_acq),
        patch(
            "cliproxycli.hook.protocol._materialize_container",
            side_effect=_fail_materialize,
        ),
        pytest.raises(OSError, match="materialize failed"),
    ):
        prepare(cfg, {**REQUEST, "provider": "codex"})
    assert saw_cred_during_materialize == [False]
    assert not claude_cred.exists()


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize(
    ("provider", "filename"),
    [
        ("codex", "auth.json"),
        ("claude", ".credentials.json"),
        ("agy", "antigravity-cli/antigravity-oauth-token"),
    ],
)
def test_prepare_clears_only_direct_mode_creds_in_a_reused_directory(
    cfg: HookConfig, provider: str, filename: str, direct: bool
) -> None:
    request = {**REQUEST, "provider": provider}
    cred = Path(prepare(cfg, request)["host_config_dir"]) / filename
    if direct:
        record = load_lease_record(cfg.containers_root, "job")
        assert record is not None
        save_lease_record(cfg.containers_root, "job", {**record, "proxy_mode": False})
    seen: list[bool] = []

    def _interrupt(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        seen.append(cred.exists())
        raise OSError("interrupted")

    with (
        patch.object(proto, "_materialize_container", side_effect=_interrupt),
        pytest.raises(OSError, match="interrupted"),
    ):
        prepare(cfg, request)
    assert seen == [not direct]


@pytest.mark.parametrize("renamed", [False, True])
@pytest.mark.parametrize(
    ("provider", "filename"),
    [
        ("codex", "auth.json"),
        ("claude", ".credentials.json"),
        ("agy", "antigravity-cli/antigravity-oauth-token"),
    ],
)
def test_resume_clears_creds_of_an_expired_lease_with_another_id(
    cfg: HookConfig, provider: str, filename: str, renamed: bool
) -> None:
    request = {**REQUEST, "provider": provider}
    launch = prepare(cfg, request)
    session = Path(cfg.containers_root) / "job"
    if renamed:
        session = session.rename(session.with_name("moved"))
        session.with_name("job").symlink_to(session)
    cred = session / Path(launch["host_config_dir"]).name / filename
    record = load_lease_record(cfg.containers_root, "job")
    assert record is not None
    register_native_link(cfg.containers_root, provider, "native", str(session))
    save_lease_record(
        cfg.containers_root,
        "job",
        {**record, "proxy_mode": False, "local_expires_at": time.time() - 1},
    )
    seen: list[bool] = []

    def _interrupt(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        seen.append(cred.exists())
        raise OSError("interrupted")

    resume = {**request, "session_id": "next", "resume_id": "native"}
    with (
        patch.object(proto, "_materialize_container", side_effect=_interrupt),
        pytest.raises(OSError, match="interrupted"),
    ):
        prepare(cfg, resume)
    assert seen == [False]
    config_dir = Path(prepare(cfg, resume)["host_config_dir"])
    assert config_dir == session / config_dir.name


@pytest.mark.parametrize("name", ["bad\0name", "bad\ud800name"])
def test_a_record_with_an_impossible_path_does_not_stop_new_sessions(
    cfg: HookConfig, name: str
) -> None:
    save_lease_record(
        cfg.containers_root,
        "old",
        {
            "container_dir": f"{cfg.containers_root}/{name}",
            "provider": "codex",
            "expires_at": 1,
        },
    )
    assert prepare(cfg, REQUEST)["lease_id"] == "job"
    assert run_gc(cfg)["removed_leases"] == ["old"]


def test_direct_mode_reuse_keeps_other_claude_logins(cfg: HookConfig) -> None:
    request = {**REQUEST, "provider": "claude"}
    cred = Path(prepare(cfg, request)["host_config_dir"]) / ".credentials.json"
    logins = {"mcpOAuth": {"server": {"accessToken": "mcp"}}}
    cred.write_text(json.dumps({"claudeAiOauth": {"accessToken": "real"}, **logins}))
    record = load_lease_record(cfg.containers_root, "job")
    assert record is not None
    save_lease_record(cfg.containers_root, "job", {**record, "proxy_mode": False})
    seen: list[dict[str, Any]] = []

    def _interrupt(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        seen.append(json.loads(cred.read_text()))
        raise OSError("interrupted")

    with (
        patch.object(proto, "_materialize_container", side_effect=_interrupt),
        pytest.raises(OSError, match="interrupted"),
    ):
        prepare(cfg, request)
    assert seen == [logins]
    prepare(cfg, request)
    stored = json.loads(cred.read_text())
    assert stored.pop("claudeAiOauth")["accessToken"] != "real"
    assert stored == logins


def test_active_ownership_enforces_token_provider_exclusivity_and_no_symlinks(
    tmp_path: Path,
) -> None:
    root = str(tmp_path / "containers")
    cdir = tmp_path / "containers" / "job"
    (cdir / "claude").mkdir(parents=True)
    now = time.time()
    rec = {
        "lease_id": "job",
        "lease_epoch": 1,
        "lease_token": "tok-1",
        "provider": "claude",
        "container_dir": str(cdir),
        "expires_at": now + 300.0,
        "local_expires_at": now + 300.0,
        "updated_at": now,
    }
    save_lease_record(root, "job", rec)

    # Wildcard token is forbidden for active checks and renewal.
    with (
        leases_lock(root) as directory,
        pytest.raises(HookError, match="lease_superseded"),
    ):
        LeaseOwner("job", 1, None).record(directory)
    with pytest.raises(HookError, match="lease_superseded"):
        LeaseOwner("job", 1, None).renew(root, now + 600.0)

    # Provider mismatch fails closed.
    owner = LeaseOwner("job", 1, "tok-1")
    with (
        leases_lock(root) as directory,
        pytest.raises(HookError, match="lease_superseded"),
        owner.credentials(root, directory, provider="codex"),
    ):
        pass

    # Another active lease owning the same container/provider blocks writes and renew.
    save_lease_record(root, "other", {**rec, "lease_id": "other", "lease_token": "t2"})
    with (
        leases_lock(root) as directory,
        pytest.raises(HookError, match="lease_superseded"),
        owner.credentials(root, directory, provider="claude"),
    ):
        pass
    with pytest.raises(HookError, match="lease_superseded"):
        owner.renew(root, now + 600.0)
    (tmp_path / "containers" / LEASES_DIR / "other.json").unlink()

    # Symlinked container_dir rejects renewal without touching target marker.
    real_other = tmp_path / "containers" / "target"
    real_other.mkdir()
    target_marker = real_other / EPHEMERAL_MARKER
    target_marker.touch()
    old_mtime = now - 3600.0
    os.utime(target_marker, (old_mtime, old_mtime))
    (cdir / "claude").rmdir()
    cdir.rmdir()
    cdir.symlink_to(real_other)
    save_lease_record(root, "job", {**rec, "ephemeral": True})
    with pytest.raises(HookError, match="lease_superseded"):
        owner.renew(root, now + 600.0)
    assert target_marker.stat().st_mtime == pytest.approx(old_mtime, abs=1.0)


def test_parse_credential_rejects_real_token_and_watch_token_fence(
    watched: Watched,
) -> None:
    assert (
        parse_credential(
            "claude",
            {
                "provider": "claude",
                "payload": {"credentials": {"accessToken": "real-token"}},
            },
        )
        is None
    )
    runner, _out, record = watched
    with patch.object(runner._client, "request_json", return_value=(503, {})):
        entry, restarts = runner.track({**record, "lease_token": "stale-token"})
    assert entry is None and restarts == []
    assert runner._tracked["job"].lease_token == "original"


def test_prepare_rejects_symlinked_provider_subdir_before_acquire(
    cfg: HookConfig,
) -> None:
    root = Path(cfg.containers_root)
    other = root / "other" / "codex"
    other.mkdir(parents=True)
    (other / "auth.json").write_text("saved")
    (root / "job").mkdir()
    (root / "job" / "codex").symlink_to(other)
    with (
        patch("cliproxycli.hook.protocol._acquire_from_daemon") as acq,
        pytest.raises(NotADirectoryError),
    ):
        prepare(cfg, REQUEST)
    acq.assert_not_called()
    assert (other / "auth.json").read_text() == "saved"
    assert load_lease_record(cfg.containers_root, "job") is None


def test_prepare_skips_symlinked_candidate_when_another_is_free(
    cfg: HookConfig,
) -> None:
    root = Path(cfg.containers_root)
    outside = root / "outside"
    outside.mkdir(parents=True)
    (outside / "marker").write_text("saved")
    (root / "job").mkdir()
    (root / "job" / "claude").symlink_to(outside)

    seen_bodies: list[dict[str, Any]] = []
    orig_acq = proto._acquire_from_daemon

    def spy_acq(hcfg: HookConfig, body: dict[str, Any]) -> dict[str, Any]:
        seen_bodies.append(dict(body))
        return orig_acq(hcfg, body)

    with patch.object(proto, "_acquire_from_daemon", side_effect=spy_acq):
        first = prepare(cfg, {**REQUEST, "alternate_providers": ["claude"]})
    assert first["provider"] == "codex"
    assert "alternate_providers" not in seen_bodies[-1]
    release(cfg, first)

    fallback = prepare(
        cfg,
        {**REQUEST, "provider": "claude", "alternate_providers": ["codex"]},
    )
    assert fallback["provider"] == "codex"
    assert (outside / "marker").read_text() == "saved"

    save_lease_record(
        cfg.containers_root,
        "other-holder",
        {
            "lease_id": "other-holder",
            "lease_epoch": 1,
            "lease_token": "tok-other",
            "provider": "codex",
            "container_dir": str(root / "job"),
            "expires_at": time.time() + 300.0,
            "local_expires_at": time.time() + 300.0,
            "updated_at": time.time(),
        },
    )
    with (
        patch("cliproxycli.hook.protocol._acquire_from_daemon") as acq,
        pytest.raises(NotADirectoryError),
    ):
        prepare(cfg, {**REQUEST, "alternate_providers": ["claude"]})
    acq.assert_not_called()
    release(cfg, fallback)
