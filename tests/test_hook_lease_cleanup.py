from __future__ import annotations

import fcntl
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from _hook_helpers import (
    HookDaemonSpec,
    hook_cfg,
    live_hook_daemon,
    wait_until,
    write_shim,
)

from cliproxycli.hook import main
from cliproxycli.hook.claude_locks import ClaudeCredLocks
from cliproxycli.hook.container import (
    MACHINE_IDS_FILE,
    load_or_create_machine_ids,
    mark_ephemeral,
)
from cliproxycli.hook.container_gc import gc_containers
from cliproxycli.hook.container_links import EPHEMERAL_MARKER, LEASES_DIR
from cliproxycli.hook.http_client import HttpClient
from cliproxycli.hook.lease_store import (
    LeaseOwner,
    cleanup_local_release,
    load_lease_record,
    save_lease_record,
)
from cliproxycli.hook.state import EXIT_DAEMON_ERROR


@pytest.mark.parametrize("operation", ["release", "gc"])
@pytest.mark.parametrize("redirect", ["record", "symlink", "shared"])
def test_stale_record_cannot_clear_live_token(
    tmp_path: Path, operation: str, redirect: str
) -> None:
    active = tmp_path / "active"
    config = active / "gemini"
    token = config / "antigravity-cli" / "antigravity-oauth-token"
    token.parent.mkdir(parents=True)
    token.write_text("live")
    stale = tmp_path / "stale"
    stale.mkdir()
    if redirect == "symlink":
        (stale / "gemini").symlink_to(config)
        config = stale / "gemini"
    elif redirect == "shared":
        stale = active
    root = str(tmp_path)
    now = time.time()
    save_lease_record(
        root,
        "live",
        {"container_dir": str(active), "provider": "agy", "updated_at": now},
    )
    save_lease_record(
        root,
        "old",
        {
            "container_dir": str(stale),
            "host_config_dir": str(config),
            "provider": "agy",
            "lease_epoch": 1,
            "expires_at": now - 10,
        },
    )

    if operation == "gc":
        assert gc_containers(root, max_age_s=0)["removed_leases"] == ["old"]
    else:
        cleanup_local_release(root, LeaseOwner("old", 1, None))
    assert not (tmp_path / LEASES_DIR / "old.json").exists()
    assert token.read_text() == "live"


@pytest.mark.parametrize("operation", ["release", "gc"])
@pytest.mark.parametrize(
    ("link", "destination"), [("job", "saved/codex"), ("job/codex", "job/saved")]
)
def test_cleanup_preserves_sibling_credentials(
    tmp_path: Path, operation: str, link: str, destination: str
) -> None:
    container = tmp_path / "job"
    saved = tmp_path / destination
    saved.mkdir(parents=True)
    auth = saved / "auth.json"
    auth.write_text("saved")
    (tmp_path / link).symlink_to("saved")
    root = str(tmp_path)
    save_lease_record(
        root,
        "job",
        {"container_dir": str(container), "provider": "codex", "lease_epoch": 1},
    )

    if operation == "gc":
        gc_containers(root, max_age_s=0)
    else:
        cleanup_local_release(root, LeaseOwner("job", 1, None))
    assert not (tmp_path / LEASES_DIR / "job.json").exists()
    assert auth.read_text() == "saved"


def test_gc_cleans_other_sessions_while_one_claude_login_is_busy(
    tmp_path: Path,
) -> None:
    root = str(tmp_path)
    logins = {
        "a-busy": tmp_path / "a-busy/claude/.credentials.json",
        "b-free": tmp_path / "b-free/codex/auth.json",
    }
    for name, login in logins.items():
        login.parent.mkdir(parents=True)
        login.write_text("{}")
        save_lease_record(
            root,
            name,
            {
                "container_dir": str(tmp_path / name),
                "provider": login.parent.name,
                "expires_at": 1,
            },
        )
    dead_link = tmp_path / "_by_native/codex/gone"
    dead_link.parent.mkdir(parents=True)
    dead_link.symlink_to(tmp_path / "gone")

    with ClaudeCredLocks(str(logins["a-busy"].parent)):
        busy = gc_containers(root, max_age_s=0)
    assert busy["removed_leases"] == ["b-free"]
    assert busy["failed_leases"] == ["a-busy"]
    assert busy["removed_links"] == ["codex/gone"]
    assert logins["a-busy"].exists() and not logins["b-free"].exists()

    later = gc_containers(root, max_age_s=0)
    assert later["removed_leases"] == ["a-busy"]
    assert later["failed_leases"] == []
    assert not logins["a-busy"].exists()


def test_gc_preview_skips_concurrently_released_lease(tmp_path: Path) -> None:
    root = str(tmp_path)
    save_lease_record(root, "released", {"lease_epoch": 1})
    save_lease_record(root, "stale", {"expires_at": 1})
    leases = tmp_path / LEASES_DIR
    listdir = os.listdir

    def release_after_listing(path: int | str) -> list[str]:
        names = listdir(path)
        if "released.json" in names:
            (leases / "released.json").unlink()
        return names

    with patch.object(os, "listdir", release_after_listing):
        preview = gc_containers(root, dry_run=True)
    assert preview["removed_leases"] == ["stale"]
    assert sorted(leases.iterdir()) == [leases / "stale.json"]


@pytest.mark.parametrize("failure", ["denied", "replace", "move"])
def test_gc_requires_the_locked_lease_directory(tmp_path: Path, failure: str) -> None:
    active = tmp_path / "active"
    active.mkdir()
    mark_ephemeral(str(active))
    save_lease_record(
        str(tmp_path), "live", {"container_dir": str(active), "updated_at": time.time()}
    )
    leases = tmp_path / LEASES_DIR
    flock = fcntl.flock
    stat = os.stat
    locked = False

    def change_directory(fd: int, op: int) -> None:
        nonlocal locked
        if failure != "denied":
            leases.rename(tmp_path / "_moved")
            if failure == "replace":
                leases.mkdir()
        flock(fd, op)
        locked = True

    def deny_stat(path: str, **kwargs: Any) -> os.stat_result:
        if locked and failure == "denied" and path == str(leases):
            raise PermissionError("unavailable")
        return stat(path, **kwargs)

    with (
        patch.object(fcntl, "flock", change_directory),
        patch.object(os, "stat", deny_stat),
        pytest.raises(OSError),
    ):
        gc_containers(str(tmp_path), max_age_s=0)
    assert active.is_dir()


@pytest.mark.parametrize(
    "response", [401, 403, "stale", "invalid", "restart_required", "superseded", 503]
)
def test_exec_checks_initial_sync(tmp_path: Path, response: int | str) -> None:
    marker = tmp_path / "launched"
    write_shim(tmp_path / "codex", f"open({str(marker)!r}, 'w').close()\n")
    accounts = [{"id": "cx", "provider": "codex", "home": str(tmp_path / "cx")}]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(use_fake_clock=False)) as (
        _,
        eng,
        daemon,
    ):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        original = HttpClient.request_json

        def request(
            client: HttpClient, method: str, path: str, body: dict[str, Any]
        ) -> tuple[int, dict[str, Any]]:
            if path != "/v1/leases/sync":
                return original(client, method, path, body)
            if isinstance(response, int):
                return response, {"error": "sensitive"}
            if response == "superseded":
                record = load_lease_record(cfg.containers_root, "job")
                assert record is not None
                record["lease_epoch"] += 1
                save_lease_record(cfg.containers_root, "job", record)
                return 200, {"results": [{"status": "ok"}]}
            return 200, {"results": [{"status": response, "error": "sensitive"}]}

        err = io.StringIO()
        with patch.object(HttpClient, "request_json", request):
            rc = main(
                ["exec", "--session-id", "job", "--", "codex"],
                err_stream=err,
                env={
                    "HOME": cfg.host_home,
                    "PATH": str(tmp_path),
                    "CLIPROXYCLI_URL": cfg.server_url,
                    "CLIPROXYCLI_KEY": cfg.client_key,
                },
            )
        assert marker.exists() == (response == 503)
        assert rc == (0 if response == 503 else EXIT_DAEMON_ERROR)
        assert "sensitive" not in err.getvalue()
        assert not eng.active_leases()
        if response != 503:
            assert json.loads(err.getvalue())["error"] in {
                "restart_required",
                "lease_superseded",
            }
        auth = Path(cfg.containers_root) / "job/codex/auth.json"
        assert auth.exists() == (response == "superseded")


@pytest.mark.parametrize("custom_stream", [False, True])
def test_exec_reports_revocation_and_cleans_after_exit(
    tmp_path: Path, custom_stream: bool
) -> None:
    ready = tmp_path / "ready"
    finish = tmp_path / "finish"
    write_shim(
        tmp_path / "claude",
        "import pathlib, time\n"
        f"pathlib.Path({str(ready)!r}).touch()\n"
        f"while not pathlib.Path({str(finish)!r}).exists(): time.sleep(.02)\n"
        "raise SystemExit(17)\n",
    )
    accounts = [{"id": "cl", "provider": "claude", "home": str(tmp_path / "cl")}]
    with live_hook_daemon(tmp_path, accounts, HookDaemonSpec(use_fake_clock=False)) as (
        _,
        eng,
        daemon,
    ):
        cfg = hook_cfg(tmp_path, daemon.base_url)
        creds = Path(cfg.containers_root) / "job/claude/.credentials.json"
        errors = tmp_path / "errors"
        entrypoint = ["-m", "cliproxycli.hook"]
        if custom_stream:
            entrypoint = [
                "-c",
                "import sys\nfrom cliproxycli.hook import main\n"
                "with open(sys.argv.pop(1), 'w') as err:\n"
                "    sys.exit(main(err_stream=err))",
                str(errors),
            ]
        connected = threading.Event()
        sync = eng.sync

        def sync_and_signal(*args: Any) -> Any:
            result = sync(*args)
            if daemon.hub.stream_count():
                connected.set()
            return result

        with (
            patch.object(eng, "sync", sync_and_signal),
            (tmp_path / "stderr" if custom_stream else errors).open("w") as err,
            subprocess.Popen(
                [
                    sys.executable,
                    *entrypoint,
                    "exec",
                    "--session-id",
                    "job",
                    "--",
                    "claude",
                ],
                stderr=err,
                env={
                    "HOME": cfg.host_home,
                    "PATH": str(tmp_path),
                    "CLIPROXYCLI_URL": cfg.server_url,
                    "CLIPROXYCLI_KEY": cfg.client_key,
                    "PYTHONPATH": os.pathsep.join(sys.path),
                },
            ) as proc,
        ):
            try:
                assert connected.wait(5) and wait_until(ready.exists)
                assert eng.revoke_lease("runner1", "job")[0] == 1
                assert wait_until(lambda: "restart_required" in errors.read_text())
                assert "client_revoked" in errors.read_text()
                assert cfg.client_key not in errors.read_text()
                assert creds.is_file() and proc.poll() is None
            finally:
                finish.touch()
            assert proc.wait(timeout=5) == 17
        assert not creds.exists()


@pytest.mark.parametrize("provider", ["claude", "codex", "agy"])
def test_release_drops_own_record_when_other_owner_unknown(
    tmp_path: Path, provider: str
) -> None:
    root = str(tmp_path)
    container = tmp_path / "shared"
    container.mkdir()
    mark_ephemeral(str(container))
    save_lease_record(
        root,
        "own",
        {
            "lease_epoch": 4,
            "provider": provider,
            "container_dir": str(container),
            "ephemeral": True,
        },
    )
    other = tmp_path / LEASES_DIR / "other.json"
    other.touch()
    original = os.open

    def deny(path: str, flags: int, *args: int, **kwargs: Any) -> int:
        if os.path.basename(path) == other.name:
            raise PermissionError("unreadable")
        return original(path, flags, *args, **kwargs)

    with patch.object(os, "open", deny):
        assert not cleanup_local_release(root, LeaseOwner("own", 4, None))
    assert container.is_dir()
    assert not (tmp_path / LEASES_DIR / "own.json").exists()
    assert other.exists()


@pytest.mark.parametrize("operation", ["release", "gc"])
def test_symlinked_root_record_clears_credentials_from_real_root(
    tmp_path: Path, operation: str
) -> None:
    real_root = tmp_path / "real-containers"
    link_root = tmp_path / "link-containers"
    real_root.mkdir()
    link_root.symlink_to(real_root)
    auth = real_root / "job" / "codex" / "auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text("secret")
    save_lease_record(
        str(link_root),
        "job",
        {
            "lease_id": "job",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(link_root / "job"),
            "expires_at": time.time() - 10.0,
        },
    )
    if operation == "gc":
        assert gc_containers(str(real_root), max_age_s=0)["removed_leases"] == ["job"]
    else:
        cleanup_local_release(str(real_root), LeaseOwner("job", 1, None))
    assert not auth.exists()
    assert not (real_root / LEASES_DIR / "job.json").exists()


def test_machine_ids_lock_and_host_uuid_reject_symlinks_and_fifos(
    tmp_path: Path,
) -> None:
    root = tmp_path / "containers"
    root.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("untouched")
    (root / f"{MACHINE_IDS_FILE}.lock").symlink_to(victim)
    with pytest.raises(OSError):
        load_or_create_machine_ids(str(root))
    assert victim.read_text() == "untouched"

    (root / f"{MACHINE_IDS_FILE}.lock").unlink()
    host = tmp_path / "host"
    (host / ".codex").mkdir(parents=True)
    (host / ".gemini/antigravity-cli").mkdir(parents=True)
    os.mkfifo(host / ".codex/installation_id")
    real_uuid = tmp_path / "real_uuid"
    real_uuid.write_text("11111111-2222-4333-8444-555555555555")
    (host / ".gemini/antigravity-cli/installation_id").symlink_to(real_uuid)
    ids = load_or_create_machine_ids(str(root), host_home=str(host))
    assert ids["agy_installation_id"] != "11111111-2222-4333-8444-555555555555"
    assert len(ids["codex_installation_id"]) == 36


def test_release_ignores_symlinked_ephemeral_marker(tmp_path: Path) -> None:
    root = str(tmp_path)
    container = tmp_path / "job"
    container.mkdir()
    target = tmp_path / "regular"
    target.write_text("")
    (container / EPHEMERAL_MARKER).symlink_to(target)
    save_lease_record(
        root,
        "job",
        {
            "lease_id": "job",
            "lease_epoch": 1,
            "provider": "codex",
            "container_dir": str(container),
            "ephemeral": True,
        },
    )
    assert cleanup_local_release(root, LeaseOwner("job", 1, None)) is False
    assert container.is_dir()
    assert not (tmp_path / LEASES_DIR / "job.json").exists()
