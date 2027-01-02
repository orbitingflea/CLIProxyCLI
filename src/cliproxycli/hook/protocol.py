"""Core `cliproxycli-hook` protocol (`prepare`, `release`, `gc`)."""

from __future__ import annotations

import contextlib
import importlib
import os
import time
from os.path import join
from typing import Any

from cliproxycli.files import atomic_write_json
from cliproxycli.hook import container as ct
from cliproxycli.hook import container_links as cl
from cliproxycli.hook import launch
from cliproxycli.hook._protocol_parse import (
    _opt_str,
    _parse_acquire_response,
    _parse_prepare_input,
    _req_nonempty_str,
    _req_protocol_v1,
)
from cliproxycli.hook.claude_creds import ClaudeWrite, write_claude_leased
from cliproxycli.hook.container_links import LinkOptions
from cliproxycli.hook.http_client import HttpClient
from cliproxycli.hook.launch import prepare_proxy_env
from cliproxycli.hook.lease_record import LeaseRecord, opt_finite_float, opt_nonneg_int
from cliproxycli.hook.lease_store import (
    LAST_ACCOUNT_FILE,
    LeaseOwner,
    LeaseScan,
    cleanup_local_release,
    container_lock,
    leases_lock,
    next_request_seq,
    read_lease_file,
    save_lease_record,
    scan_leases,
    touch_marker,
)
from cliproxycli.hook.link_check import PROVIDER_DOTDIR
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    EXIT_NO_ACCOUNT,
    EXIT_USAGE,
    HookConfig,
    HookError,
    ensure_linux,
    resolve_path,
)


class _ActiveReplayError(HookError):
    pass


def _post_daemon(cfg: HookConfig, path: str, body: dict[str, Any]) -> dict[str, Any]:
    client = HttpClient(cfg.server_url, key=cfg.client_key, timeout_s=cfg.timeout_s)
    try:
        status, resp = client.request_json("POST", path, body)
    except (OSError, ValueError) as err:
        raise HookError(
            EXIT_DAEMON_ERROR, "daemon_unreachable", {"detail": str(err)}
        ) from err
    if status == 503 and resp.get("error") == "no_available_account":
        raise HookError(
            EXIT_NO_ACCOUNT,
            "no_available_account",
            {
                "reason": resp.get("reason"),
                "retry_after_s": resp.get("retry_after_s"),
            },
        )
    if status != 200:
        raise HookError(
            EXIT_DAEMON_ERROR,
            str(resp.get("error", f"http_{status:d}")),
            {"http_status": status},
        )
    return resp


def _acquire_from_daemon(cfg: HookConfig, body: dict[str, Any]) -> dict[str, Any]:
    return _post_daemon(cfg, "/v1/leases/acquire", body)


def _acquire_available(
    cfg: HookConfig,
    params: dict[str, Any],
    container_dir: str,
    alternates: tuple[str, ...],
) -> tuple[dict[str, Any], str, tuple[str, ...]]:
    with leases_lock(cfg.containers_root) as directory:
        primary_free, free_alts, _ = _check_container_available(
            directory, params["lease_id"], container_dir, params["provider"], alternates
        )

    attempts = (
        [(params["provider"], free_alts)]
        if primary_free
        else [(prov, ()) for prov in free_alts]
    )
    first_seq = next_request_seq(cfg.containers_root, count=len(attempts))
    failures: list[HookError] = []
    for offset, (prov, alts) in enumerate(attempts):
        cur_aid = (
            None
            if params["fork_source_dir"]
            or os.path.lexists(join(container_dir, cl.EPHEMERAL_MARKER))
            else _read_container_accounts(container_dir).get(prov)
        )
        body: dict[str, Any] = {
            "lease_id": params["lease_id"],
            "provider": prov,
            "lane": params["lane"],
            "request_seq": first_seq + offset,
        }
        for key, val in (
            ("alternate_providers", list(alts)),
            ("cwd", params["cwd"]),
            ("model", params["model"]),
            ("current_account_id", cur_aid),
        ):
            if val:
                body[key] = val
        try:
            return _acquire_from_daemon(cfg, body), prov, alts
        except HookError as err:
            if err.exit_code != EXIT_NO_ACCOUNT or not err.details.get("reason"):
                raise
            failures.append(err)
    waits = [
        (w, err.details.get("reason"))
        for err in failures
        if (w := opt_finite_float(err.details.get("retry_after_s"))) is not None
    ]
    retry_s, reason = (
        min(waits, key=lambda item: item[0])
        if waits
        else (None, next((r for e in failures if (r := e.details.get("reason"))), None))
    )
    raise HookError(
        EXIT_NO_ACCOUNT,
        "no_available_account",
        {"reason": reason, "retry_after_s": retry_s},
    )


def _resolve_container_dir(cfg: HookConfig, params: dict[str, Any]) -> tuple[str, bool]:
    if params["resume_id"] and not params["fork_source_dir"]:
        resume_mod = importlib.import_module("cliproxycli.hook.resume")
        resolved = resume_mod.resolve_native_container(
            cfg.containers_root, params["provider"], params["resume_id"]
        )
        if isinstance(resolved, str):
            return resolved, True
    return join(cfg.containers_root, params["lease_id"]), False


def _materialize_container(
    cfg: HookConfig,
    params: dict[str, Any],
    provider: str,
    host_config_dir: str,
    reused: bool,
) -> list[dict[str, Any]]:
    del reused
    mount_dst = join(params["target_home"], PROVIDER_DOTDIR[provider])
    return cl.link_templates_and_collect_mounts(
        cfg.containers_root,
        provider,
        host_config_dir,
        mount_dst,
        LinkOptions(mode=params["mode"], host_home=cfg.host_home),
    )


def _import_session(
    cfg: HookConfig,
    params: dict[str, Any],
    provider: str,
    host_config_dir: str,
    reused: bool,
) -> bool:
    resume_id, fork_src = params["resume_id"], params["fork_source_dir"]
    if not (resume_id and (fork_src or not reused)):
        return False
    src = (
        resolve_path(fork_src)
        if fork_src
        else join(cfg.host_home, PROVIDER_DOTDIR[provider])
    )
    return bool(
        importlib.import_module("cliproxycli.hook.resume").import_single_session(
            provider, src, host_config_dir, resume_id, cwd=params["cwd"]
        )
    )


def _check_container_available(
    directory: int,
    lease_id: str,
    container_dir: str,
    provider: str,
    alternates: tuple[str, ...] = (),
) -> tuple[bool, tuple[str, ...], LeaseScan]:
    if os.path.islink(container_dir):
        raise NotADirectoryError(container_dir)
    scan = scan_leases(directory, time.time(), exclude=lease_id)
    free: list[str] = []
    first_conflict: str | None = None
    first_symlink: str | None = None
    for cand in (provider, *alternates):
        raw_subdir = join(container_dir, cl.PROVIDER_SUBDIR[cand])
        if os.path.islink(raw_subdir):
            first_symlink = first_symlink or raw_subdir
            continue
        if (conflict := scan.owners.get(os.path.realpath(raw_subdir))) is None:
            free.append(cand)
        else:
            first_conflict = first_conflict or conflict
    if not free:
        if first_symlink is not None:
            raise NotADirectoryError(first_symlink)
        raise HookError(
            EXIT_USAGE,
            "container_in_use",
            {"active_lease_id": first_conflict, "container_dir": container_dir},
        )
    primary_free = free[0] == provider
    return primary_free, tuple(free[1:] if primary_free else free), scan


def _register_lease(
    root: str,
    directory: int,
    record: LeaseRecord,
    started_at: float,
    *,
    expire_idle: bool = False,
) -> None:
    lid, container = record.lease_id or "", record.container_dir or ""
    _, _, scan = _check_container_available(
        directory, lid, container, record.provider or ""
    )
    if not record.is_active():
        raise HookError(EXIT_DAEMON_ERROR, "lease_superseded")
    exists = os.path.isdir(container)
    if exists and not os.path.lexists(join(container, cl.EPHEMERAL_MARKER)):
        record.ephemeral = False
    doc: dict[str, Any] = {}
    with contextlib.suppress(FileNotFoundError):
        doc = read_lease_file(f"{lid}.json", dir_fd=directory, strict_io=True) or {}
    current = LeaseRecord.from_dict(doc)
    if current.supersedes(record, started_at):
        err_cls = (
            _ActiveReplayError
            if current.lease_epoch == record.lease_epoch
            and current.lease_token == record.lease_token
            else HookError
        )
        raise err_cls(EXIT_USAGE, "lease_superseded", {"lease_id": lid})
    old_path, new_path = current.config_realpath(), record.config_realpath()
    if old_path != new_path:
        scan.clear_credentials(root, current)
    expired = any(
        stale.config_realpath() == new_path for stale, _ in scan.stale.values()
    )
    # A session of the removed direct mode has real credentials on disk.
    if expired or (old_path == new_path and doc.get("proxy_mode") is False):
        scan.clear_credentials(root, record)
    if not exists and (record.ephemeral or expire_idle):
        cl.ensure_session_dir(root, container)
        try:
            (ct.mark_ephemeral if record.ephemeral else ct.mark_expire_idle)(container)
        except BaseException:
            with contextlib.suppress(OSError):
                os.rmdir(container)
            raise
    save_lease_record(root, lid, record)
    if scan.stale:
        importlib.import_module("cliproxycli.hook.container_gc").prune_stale_leases(
            root, directory, scan, time.time()
        )


def _read_container_accounts(container_dir: str) -> dict[str, str]:
    doc = read_lease_file(join(container_dir, LAST_ACCOUNT_FILE)) or {}
    return {
        k: v
        for k, v in doc.items()
        if isinstance(k, str) and k and isinstance(v, str) and v
    }


def _finalize_container(
    root: str, container_dir: str, record: LeaseRecord, params: dict[str, Any]
) -> None:
    if record.ephemeral:
        ct.mark_ephemeral(container_dir)
        return
    with contextlib.suppress(FileNotFoundError):
        os.unlink(join(container_dir, cl.EPHEMERAL_MARKER))
    if params["expire_idle"]:
        ct.mark_expire_idle(container_dir)
    elif not params["ephemeral"]:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(join(container_dir, ct.EXPIRE_IDLE_MARKER))
    else:
        touch_marker(root, container_dir, ct.EXPIRE_IDLE_MARKER)
    if record.provider and record.account_id:
        accounts = _read_container_accounts(container_dir)
        if accounts.get(record.provider) != record.account_id:
            accounts[record.provider] = record.account_id
            atomic_write_json(join(container_dir, LAST_ACCOUNT_FILE), accounts)


def prepare(cfg: HookConfig, req: dict[str, Any]) -> dict[str, Any]:
    """Acquire a lease, materialize container files, and return launch spec."""
    ensure_linux()
    params = _parse_prepare_input(cfg, req)
    root, lid = cfg.containers_root, params["lease_id"]
    container_dir, reused = _resolve_container_dir(cfg, params)
    if reused and req.get("require_import"):
        raise HookError(EXIT_USAGE, "session_already_registered")
    alternates = (
        ()
        if params["resume_id"] or params["fork_source_dir"]
        else params["alternate_providers"]
    )
    started_at = time.time()
    acq, req_provider, req_alts = _acquire_available(
        cfg, params, container_dir, alternates
    )
    lease_epoch = opt_nonneg_int(acq.get("lease_epoch"))
    if lease_epoch is None:
        raise HookError(EXIT_DAEMON_ERROR, "invalid_daemon_response")
    owner = LeaseOwner(lid, lease_epoch, None)
    registered = False
    try:
        selected, cred = _parse_acquire_response(acq, req_provider, req_alts)
        record = LeaseRecord.from_acquire(
            params,
            acq,
            selected,
            container_dir,
            ephemeral=params["ephemeral"] and not reused,
        )
        if not record.lease_token or not record.host_config_dir:
            raise HookError(EXIT_DAEMON_ERROR, "invalid_daemon_response")
        owner = LeaseOwner(lid, lease_epoch, record.lease_token)
        host_config_dir = record.host_config_dir
        machine_ids = ct.resolve_machine_ids(
            root, cred.get("machine_ids"), host_home=cfg.host_home
        )
        proxy_env, ca_path = prepare_proxy_env(cfg, acq, selected)
        with container_lock(root, container_dir):
            with leases_lock(root) as directory:
                if (
                    reused
                    and not os.path.islink(container_dir)
                    and not os.path.isdir(container_dir)
                ):
                    raise HookError(
                        EXIT_USAGE,
                        "container_removed",
                        {"container_dir": container_dir},
                    )
                _register_lease(
                    root,
                    directory,
                    record,
                    started_at,
                    expire_idle=params["expire_idle"],
                )
                registered = True
            ro_mounts = _materialize_container(
                cfg, params, selected, host_config_dir, reused
            )
            imported = _import_session(cfg, params, selected, host_config_dir, reused)
            if params["mode"] == "sandbox" and not any(
                m.get("dst") == ca_path for m in ro_mounts
            ):
                ro_mounts.append({"src": ca_path, "dst": ca_path, "rw": False})
            mounts, env, extra_args = launch.build_mounts_and_env(
                selected,
                host_config_dir,
                launch.LaunchTarget(params["target_home"], ro_mounts),
                params["mode"],
                command_kind=params["command_kind"],
            )
            env.update(proxy_env)

            def _finish(rec: LeaseRecord) -> None:
                _finalize_container(root, container_dir, rec, params)

            if selected == "claude":
                write_claude_leased(
                    root,
                    owner,
                    ClaudeWrite(
                        cred["payload"],
                        machine_ids,
                        on_written=_finish,
                        force_transcript_sync=imported,
                    ),
                    container_locked=True,
                )
            else:
                with (
                    leases_lock(root) as directory,
                    owner.credentials(root, directory, provider=selected) as (
                        rec,
                        path,
                    ),
                ):
                    ct.write_credentials(selected, path, cred["payload"], machine_ids)
                    _finish(rec)
    except BaseException as err:
        if not isinstance(err, _ActiveReplayError):
            with contextlib.suppress(HookError, OSError):
                release_lease(cfg, owner, None, None, registered)
        raise
    return {
        "v": 1,
        "lease_id": lid,
        "lease_epoch": lease_epoch,
        "provider": selected,
        "host_config_dir": host_config_dir,
        "mounts": mounts,
        "env": env,
        "extra_args": extra_args,
    }


def release(cfg: HookConfig, req: dict[str, Any]) -> dict[str, Any]:
    """Release a lease with epoch fencing, index `_by_native`, and clean up."""
    ensure_linux()
    _req_protocol_v1(req)
    raw_id = _req_nonempty_str(req, "lease_id")
    lease_id = ct.safe_id(raw_id)
    if lease_id != raw_id:
        raise HookError(EXIT_USAGE, "invalid_lease_id")
    epoch = opt_nonneg_int(req.get("lease_epoch"))
    if epoch is None:
        raise HookError(EXIT_USAGE, "invalid_field", {"field": "lease_epoch"})
    native_id = _opt_str(req, "native_session_id")
    raw_report = req.get("report")
    if raw_report is not None and not isinstance(raw_report, dict):
        raise HookError(EXIT_USAGE, "invalid_field", {"field": "report"})

    return release_lease(cfg, LeaseOwner(lease_id, epoch, None), native_id, raw_report)


def release_lease(
    cfg: HookConfig,
    owner: LeaseOwner,
    native_id: str | None = None,
    report: dict[str, Any] | None = None,
    clean_local: bool = True,
) -> dict[str, Any]:
    body: dict[str, Any] = {"lease_epoch": owner.lease_epoch}
    if report is not None:
        body["report"] = report
    cleaned = False
    resp: dict[str, Any] = {}
    daemon_failed = False
    try:
        resp = _post_daemon(cfg, f"/v1/leases/{owner.lease_id}/release", body)
    except BaseException:
        daemon_failed = True
        raise
    finally:
        if clean_local and opt_nonneg_int(resp.get("current_epoch")) in (
            None,
            owner.lease_epoch,
        ):
            ignored: tuple[type[BaseException], ...] = (
                (HookError, OSError)
                if daemon_failed
                else (HookError, FileNotFoundError)
            )
            with contextlib.suppress(*ignored):
                cleaned = cleanup_local_release(cfg.containers_root, owner, native_id)
    return {"v": 1, "status": str(resp.get("status", "released")), "cleaned": cleaned}


def run_gc(
    cfg: HookConfig,
    *,
    max_age_s: float = cl.DEFAULT_GC_MAX_AGE_S,
    now: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run local `.ephemeral` container, stale lease, and dead-link GC."""
    ensure_linux()
    return dict(
        importlib.import_module("cliproxycli.hook.container_gc").gc_containers(
            cfg.containers_root, max_age_s=max_age_s, now=now, dry_run=dry_run
        )
    )
