"""Container deletion and 24h ephemeral/lease/dead-link garbage collection."""

from __future__ import annotations

import contextlib
import importlib
import os
import stat
import time
from collections.abc import Generator
from typing import Any

from cliproxycli.hook.container import EXPIRE_IDLE_MARKER
from cliproxycli.hook.container_links import (
    BY_NATIVE_DIR,
    DEFAULT_GC_MAX_AGE_S,
    EPHEMERAL_MARKER,
)
from cliproxycli.hook.lease_record import opt_finite_float
from cliproxycli.hook.lease_store import (
    LeaseScan,
    lease_directory,
    leases_lock,
    scan_leases,
)
from cliproxycli.hook.link_check import container_dir_name, is_real_dir


def _is_direct_container_dir(containers_root: str, cand_abs: str) -> bool:
    return container_dir_name(containers_root, cand_abs) is not None and is_real_dir(
        cand_abs
    )


def remove_container(containers_root: str, container_dir: str) -> bool:
    """Safely delete `container_dir` if it lives directly under `containers_root`."""
    cand_abs = os.path.abspath(container_dir)
    if not _is_direct_container_dir(containers_root, cand_abs):
        return False
    importlib.import_module("shutil").rmtree(cand_abs)
    return True


def _marker_mtime(cdir: str) -> float | None:
    mtimes: list[float] = []
    for name in (EPHEMERAL_MARKER, EXPIRE_IDLE_MARKER):
        try:
            info = os.lstat(os.path.join(cdir, name))
        except FileNotFoundError:
            continue
        if stat.S_ISREG(info.st_mode):
            mtimes.append(info.st_mtime)
    return max(mtimes) if mtimes else None


@contextlib.contextmanager
def _try_lock_dir(cdir: str) -> Generator[bool]:
    fcntl = importlib.import_module("fcntl")
    try:
        fd = os.open(cdir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        yield False
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True
    finally:
        os.close(fd)


def _gc_ephemeral_containers(
    root: str, scan: LeaseScan, cutoff: float, dry_run: bool
) -> set[str]:
    removed: set[str] = set()
    for name in os.listdir(root):
        cdir = os.path.join(root, name)
        if not _is_direct_container_dir(root, cdir):
            continue
        owner = os.path.realpath(cdir)
        if owner in scan.owners:
            continue
        mtime = _marker_mtime(cdir)
        if mtime is None or mtime > cutoff:
            continue
        with _try_lock_dir(cdir) as locked:
            if locked and (dry_run or remove_container(root, cdir)):
                removed.add(owner)
    return removed


def prune_stale_leases(
    containers_root: str,
    directory: int,
    scan: LeaseScan,
    now: float,
    *,
    max_age_s: float = DEFAULT_GC_MAX_AGE_S,
) -> int:
    """Clear credentials and unlink expired lease files older than `max_age_s`."""
    cutoff = now - max_age_s
    removed = 0
    for name, (record, mtime) in scan.stale.items():
        stale_since = max(
            mtime,
            record.expiry if record.expiry is not None else (record.updated_at or 0.0),
        )
        if (
            mtime <= 0
            or stale_since > cutoff
            or not record.has_safe_container(containers_root)
        ):
            continue
        try:
            scan.clear_credentials(containers_root, record)
            os.unlink(name, dir_fd=directory)
        except OSError:
            continue
        removed += 1
    return removed


def _gc_containers(
    containers_root: str,
    *,
    max_age_s: float = DEFAULT_GC_MAX_AGE_S,
    now: float | None = None,
    dry_run: bool = False,
) -> tuple[dict[str, Any], LeaseScan]:
    age = opt_finite_float(max_age_s)
    if age is None or age < 0:
        raise ValueError("max_age_s must be a finite non-negative number")
    ts = time.time() if now is None else opt_finite_float(now)
    if ts is None:
        raise ValueError("now must be a finite number")
    cutoff = ts - age
    result: dict[str, Any] = {
        "v": 1,
        "removed_containers": [],
        "removed_leases": [],
        "failed_leases": [],
        "removed_links": [],
        "dry_run": dry_run,
    }
    if not os.path.isdir(containers_root):
        return result, LeaseScan()
    open_directory = lease_directory if dry_run else leases_lock
    with open_directory(containers_root) as directory:
        scan = scan_leases(directory, ts)
        removed = _gc_ephemeral_containers(containers_root, scan, cutoff, dry_run)
        result["removed_containers"] = sorted(map(os.path.basename, removed))
        for name, (record, mtime) in scan.stale.items():
            cdir = record.container_dir
            if cdir and os.path.realpath(cdir) not in removed and os.path.isdir(cdir):
                if mtime > cutoff:
                    continue
                if not dry_run:
                    try:
                        scan.clear_credentials(containers_root, record)
                    except OSError:
                        result["failed_leases"].append(name[:-5])
                        continue
            if not dry_run:
                os.unlink(name, dir_fd=directory)
            result["removed_leases"].append(name[:-5])
        result["removed_links"] = _gc_native_links(containers_root, dry_run, removed)
    return result, scan


def plan_gc_containers(
    containers_root: str,
    *,
    max_age_s: float = DEFAULT_GC_MAX_AGE_S,
    now: float | None = None,
) -> tuple[dict[str, Any], LeaseScan]:
    """Return `(dry_run_plan, scan)` from a single read-only lease scan."""
    return _gc_containers(containers_root, max_age_s=max_age_s, now=now, dry_run=True)


def gc_containers(
    containers_root: str,
    *,
    max_age_s: float = DEFAULT_GC_MAX_AGE_S,
    now: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove expired `.ephemeral` containers, stale leases, and dead links.

    A lease whose login cannot be cleared now stays for the next run.
    """
    result, _ = _gc_containers(
        containers_root, max_age_s=max_age_s, now=now, dry_run=dry_run
    )
    return result


def _gc_native_links(
    containers_root: str, dry_run: bool, removed_containers: set[str]
) -> list[str]:
    removed: list[str] = []
    base = os.path.join(containers_root, BY_NATIVE_DIR)
    if not is_real_dir(base):
        return removed
    for prov in sorted(os.listdir(base)):
        pdir = os.path.join(base, prov)
        if not is_real_dir(pdir):
            continue
        for name in sorted(os.listdir(pdir)):
            link = os.path.join(pdir, name)
            if os.path.islink(link) and (
                not os.path.exists(link) or os.path.realpath(link) in removed_containers
            ):
                if not dry_run:
                    with contextlib.suppress(OSError):
                        os.unlink(link)
                removed.append(f"{prov}/{name}")
    return removed
