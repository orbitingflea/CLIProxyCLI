"""Idempotent `_templates` planning, drift checks, and atomic reconciliation."""

from __future__ import annotations

import errno
import os
import stat
import tempfile
from collections.abc import Sequence
from pathlib import PurePath
from typing import Any, Literal, NamedTuple

from cliproxycli.files import read_regular_file
from cliproxycli.hook.container import PROVIDERS
from cliproxycli.hook.container_links import templates_lock
from cliproxycli.hook.link_check import (
    PROVIDER_DOTDIR,
    PROVIDER_SUBDIR,
    TEMPLATES_DIR,
    ForbiddenLinkError,
    LinkTarget,
    LinkWalk,
    PrivatePaths,
    is_real_dir,
    provider_homes,
    tree_mounts,
)
from cliproxycli.hook.state import ensure_linux


class ProviderSpec(NamedTuple):
    """Declarative allowlist of template-owned files and dirs per provider."""

    files: tuple[str, ...]
    dirs: tuple[str, ...]


TEMPLATE_SPECS: dict[str, ProviderSpec] = {
    "claude": ProviderSpec(
        files=("CLAUDE.md", "settings.json", "settings.local.json"),
        dirs=("skills", "agents", "hooks"),
    ),
    "codex": ProviderSpec(
        files=("AGENTS.md", "config.toml", "hooks.json"),
        dirs=("skills", "agents", "prompts", "rules"),
    ),
    "agy": ProviderSpec(
        files=(
            "AGENTS.md",
            "GEMINI.md",
            "config/config.json",
            "config/hooks.json",
            "config/mcp_config.json",
            "config/skills.json",
            "antigravity-cli/settings.json",
        ),
        dirs=("config/skills",),
    ),
}


class PlanCtx(NamedTuple):
    """Per-provider paths and forbidden roots for template planning."""

    provider: str
    subdir: str
    dotdir: str
    tpl_dir: str
    forbidden: PrivatePaths


class PlanOp(NamedTuple):
    """One planned reconciliation action or drift finding."""

    provider: str
    rel_path: str
    action: Literal["unchanged", "unreconciled", "link", "copy", "remove"]
    drift_kind: str
    src: str | None
    dst: str
    target: str | None = None
    detail: str = ""


def _lstat(path: str) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def _external_target(ctx: PlanCtx, rel: str, src: str) -> tuple[str, LinkTarget] | None:
    walk = LinkWalk(src)
    hop = walk.step(PrivatePaths())
    managed = os.path.dirname(rel) in TEMPLATE_SPECS[ctx.provider].dirs
    folder = os.path.dirname(hop.path)

    def hidden(path: str) -> bool:
        return (
            managed and path.startswith(folder + "/.") and ctx.forbidden.overlaps(path)
        )

    while stat.S_ISLNK(hop.mode):
        try:
            hop = walk.step(PrivatePaths())
        except FileNotFoundError as err:
            if hidden(err.filename) and ".." not in walk.pending:
                return None
            raise
        if not ctx.forbidden.overlaps(hop.path):
            return hop.path, walk.finish(ctx.forbidden, hop)
    if hidden(hop.path):
        return None
    raise ForbiddenLinkError(f"target stays under forbidden root: {src}")


def _unrec(ctx: PlanCtx, rel: str, kind: str, src: str | None, detail: str) -> PlanOp:
    dst = ctx.tpl_dir if not rel else os.path.join(ctx.tpl_dir, rel)
    rpath = ctx.subdir if not rel else f"{ctx.subdir}/{rel}"
    return PlanOp(ctx.provider, rpath, "unreconciled", kind, src, dst, None, detail)


def _plan_link(
    ctx: PlanCtx, rel: str, src: str, target: str, *, dst_absent: bool = False
) -> PlanOp:
    dst, rpath = os.path.join(ctx.tpl_dir, rel), f"{ctx.subdir}/{rel}"
    if dst_absent or not os.path.lexists(dst):
        return PlanOp(ctx.provider, rpath, "link", "missing", src, dst, target, target)
    if os.path.islink(dst):
        try:
            actual = os.readlink(dst)
            expected = target
            if not os.path.isabs(actual):
                base = os.path.realpath(os.path.dirname(dst), strict=True)
                expected = os.path.relpath(target, base)
            matches = PurePath(actual) == PurePath(expected) and os.path.exists(dst)
        except OSError:
            matches = False
        if matches:
            return PlanOp(ctx.provider, rpath, "unchanged", "", src, dst)
        detail = f"expected {target}"
        return PlanOp(
            ctx.provider, rpath, "link", "target_mismatch", src, dst, target, detail
        )
    kind = "real_dir_in_templates" if is_real_dir(dst) else "type_mismatch"
    return PlanOp(ctx.provider, rpath, "link", kind, src, dst, target, f"-> {target}")


def _plan_regular_file(
    ctx: PlanCtx, rel: str, src: str, *, dst_absent: bool = False
) -> PlanOp:
    dst, rpath = os.path.join(ctx.tpl_dir, rel), f"{ctx.subdir}/{rel}"
    try:
        src_info = read_regular_file(src)
    except OSError as err:
        return _unrec(ctx, rel, "unreadable_source", src, str(err))
    if dst_absent or not os.path.lexists(dst):
        return PlanOp(
            ctx.provider, rpath, "copy", "missing", src, dst, None, "copy file"
        )
    if os.path.islink(dst) or not os.path.isfile(dst):
        msg = "replace non-file with regular copy"
        return PlanOp(ctx.provider, rpath, "copy", "type_mismatch", src, dst, None, msg)
    try:
        dst_info = read_regular_file(dst)
    except OSError:
        dst_info = None
    if src_info == dst_info:
        return PlanOp(ctx.provider, rpath, "unchanged", "", src, dst)
    msg = "file bytes or executable bit differ"
    return PlanOp(ctx.provider, rpath, "copy", "content_mismatch", src, dst, None, msg)


def _plan_remove(
    ctx: PlanCtx, rel: str, src: str | None = None, *, dst_absent: bool = False
) -> PlanOp | None:
    dst = os.path.join(ctx.tpl_dir, rel)
    if dst_absent or not os.path.lexists(dst):
        return None
    if src:
        kind, detail = "type_mismatch", "replace non-directory"
    else:
        kind = "real_dir_in_templates" if is_real_dir(dst) else "extra"
        detail = "stale entry"
    rpath = f"{ctx.subdir}/{rel}"
    return PlanOp(ctx.provider, rpath, "remove", kind, src, dst, None, detail)


def _link_error(err: OSError) -> str:
    if (
        isinstance(err, (FileNotFoundError, NotADirectoryError))
        or err.errno == errno.ELOOP
    ):
        return "broken_source_symlink"
    return "unreadable_source"


def _plan_symlink(
    ctx: PlanCtx,
    rel: str,
    *,
    dst_absent: bool = False,
    directory: bool = False,
) -> PlanOp | None:
    src = os.path.join(ctx.dotdir, rel)
    try:
        result = _external_target(ctx, rel, src)
        if result is None:
            return _plan_remove(ctx, rel, dst_absent=dst_absent)
        target, trace = result
        if stat.S_ISDIR(trace.mode):
            tree_mounts(trace.path, ctx.forbidden)
        elif directory:
            return _unrec(ctx, rel, "type_mismatch", src, "target is not a dir")
    except OSError as err:
        return _unrec(ctx, rel, _link_error(err), src, str(err))
    except ForbiddenLinkError as err:
        return _unrec(ctx, rel, "forbidden_source_symlink", src, str(err))
    return _plan_link(ctx, rel, src, target, dst_absent=dst_absent)


def _plan_entry(ctx: PlanCtx, rel: str, *, dst_absent: bool = False) -> PlanOp | None:
    src, dst = os.path.join(ctx.dotdir, rel), os.path.join(ctx.tpl_dir, rel)
    try:
        st = _lstat(src)
    except OSError as err:
        return _unrec(ctx, rel, "unreadable_source", src, str(err))
    if st is None:
        return _plan_remove(ctx, rel, dst_absent=dst_absent)
    if stat.S_ISLNK(st.st_mode):
        return _plan_symlink(ctx, rel, dst_absent=dst_absent)
    if stat.S_ISDIR(st.st_mode):
        frozen = not dst_absent and is_real_dir(dst)
        note = (
            "real dir in source and frozen copy in _templates; symlink from outside"
            if frozen
            else "real dir in source dotdir; move outside dotdir and symlink"
        )
        return _unrec(ctx, rel, "real_dir_in_source", src, note)
    if stat.S_ISREG(st.st_mode):
        return _plan_regular_file(ctx, rel, src, dst_absent=dst_absent)
    return _unrec(ctx, rel, "type_mismatch", src, "unsupported source entry type")


def _managed_names(path: str) -> set[str]:
    return {name for name in os.listdir(path) if not name.startswith(".")}


def _plan_managed_dir(ctx: PlanCtx, rel: str) -> list[PlanOp]:
    src, dst = os.path.join(ctx.dotdir, rel), os.path.join(ctx.tpl_dir, rel)
    try:
        st = _lstat(src)
        if st and stat.S_ISLNK(st.st_mode):
            op = _plan_symlink(ctx, rel, directory=True)
            return [op] if op else []
        if st and not stat.S_ISDIR(st.st_mode):
            return [_unrec(ctx, rel, "type_mismatch", src, "expected dir")]
        names = _managed_names(src) if st else set()
    except OSError as err:
        return [_unrec(ctx, rel, "unreadable_source", src, str(err))]

    ops: list[PlanOp] = []
    replace = False
    try:
        if _template_directory(dst):
            names.update(_managed_names(dst))
    except NotADirectoryError:
        replace = True
        if op := _plan_remove(ctx, rel, src if st else None):
            ops.append(op)
    except OSError as err:
        return [_unrec(ctx, rel, "unreadable_template", src, str(err))]
    for name in sorted(names):
        op = _plan_entry(ctx, f"{rel}/{name}", dst_absent=replace)
        if op:
            ops.append(op)
    return ops


def _spec_parents(spec: ProviderSpec) -> list[str]:
    parents: set[str] = {""}
    for rel in (*spec.files, *spec.dirs):
        cur = os.path.dirname(rel)
        while cur:
            parents.add(cur)
            cur = os.path.dirname(cur)
    return sorted(parents)


def _template_directory(path: str) -> bool:
    st = _lstat(path)
    if st is None:
        return False
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f"non-dir parent in _templates: {path}")
    if not os.access(path, os.R_OK | os.X_OK):
        raise PermissionError(f"cannot access template directory: {path}")
    return True


def _template_error(err: OSError) -> str:
    return (
        "type_mismatch"
        if isinstance(err, NotADirectoryError)
        else "unreadable_template"
    )


def _parent_problem(ctx: PlanCtx, rel: str) -> PlanOp | None:
    dst = os.path.join(ctx.tpl_dir, rel) if rel else ctx.tpl_dir
    src = os.path.join(ctx.dotdir, rel) if rel else ctx.dotdir
    try:
        dest = _template_directory(dst)
    except OSError as err:
        return _unrec(ctx, rel, _template_error(err), None, str(err))
    try:
        st = _lstat(src)
        if st and stat.S_ISLNK(st.st_mode):
            st = os.stat(src)
    except OSError as err:
        return _unrec(ctx, rel, _link_error(err), src, str(err))
    if st is None and not rel and dest:
        return _unrec(
            ctx,
            rel,
            "missing_source_dotdir",
            src,
            "source dotdir is missing while _templates exists",
        )
    if st and not stat.S_ISDIR(st.st_mode):
        return _unrec(
            ctx, rel, "type_mismatch", src, "source parent is not a directory"
        )
    return None


def _under_bad_parent(rel: str, bad_rels: set[str]) -> bool:
    return "" in bad_rels or any(
        rel == bad or rel.startswith(bad + "/") for bad in bad_rels
    )


def _plan_provider(ctx: PlanCtx) -> list[PlanOp]:
    spec = TEMPLATE_SPECS[ctx.provider]
    bad_rels: set[str] = set()
    ops: list[PlanOp] = []
    for rel in _spec_parents(spec):
        if not _under_bad_parent(rel, bad_rels) and (
            problem := _parent_problem(ctx, rel)
        ):
            bad_rels.add(rel)
            ops.append(problem)
    for rel_file in spec.files:
        if not _under_bad_parent(rel_file, bad_rels):
            op = _plan_entry(ctx, rel_file)
            if op is not None:
                ops.append(op)
    for rel_dir in spec.dirs:
        if not _under_bad_parent(rel_dir, bad_rels):
            ops.extend(_plan_managed_dir(ctx, rel_dir))
    return ops


def plan_templates(
    home: str, containers: str, providers: tuple[str, ...]
) -> list[PlanOp]:
    """Validate template ancestors before inspecting any provider entries."""
    root = os.path.join(containers, TEMPLATES_DIR)
    try:
        _template_directory(root)
    except OSError as err:
        return [
            PlanOp(
                provider,
                TEMPLATES_DIR,
                "unreconciled",
                _template_error(err),
                None,
                root,
                detail=str(err),
            )
            for provider in providers
        ]

    forbidden = PrivatePaths.covering({containers} | provider_homes(home))
    ops: list[PlanOp] = []
    for provider in providers:
        subdir = PROVIDER_SUBDIR[provider]
        source = os.path.join(home, PROVIDER_DOTDIR[provider])
        dest = os.path.join(root, subdir)
        ctx = PlanCtx(provider, subdir, source, dest, forbidden)
        ops.extend(_plan_provider(ctx))
    return ops


def _op_to_drift(op: PlanOp) -> dict[str, Any]:
    return {
        "provider": op.provider,
        "path": op.rel_path,
        "kind": op.drift_kind,
        "src": op.src,
        "dst": op.dst,
        "detail": op.detail,
    }


def _stage_replacement(op: PlanOp, tmp: str) -> None:
    if op.action == "link" and op.target is not None:
        os.symlink(op.target, tmp)
    elif op.action == "copy" and op.src is not None:
        data, mode = read_regular_file(op.src)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
    else:
        raise ValueError(f"invalid replacement: {op.action}")


def _apply_op(op: PlanOp, tpl_root: str) -> None:
    if os.path.lexists(tpl_root) and not is_real_dir(tpl_root):
        raise OSError(f"refusing non-directory _templates root: {tpl_root}")
    os.makedirs(tpl_root, mode=0o700, exist_ok=True)
    real_root = os.path.realpath(tpl_root)
    with tempfile.TemporaryDirectory(dir=real_root, prefix=".sync-") as scratch:
        new = os.path.join(scratch, "new")
        old = os.path.join(scratch, "old")
        if op.action != "remove":
            _stage_replacement(op, new)
            os.makedirs(os.path.dirname(op.dst), mode=0o700, exist_ok=True)
        if is_real_dir(op.dst) or (op.action == "remove" and os.path.lexists(op.dst)):
            os.rename(op.dst, old)
        try:
            if op.action != "remove":
                os.replace(new, op.dst)
        except BaseException:
            if os.path.lexists(old):
                os.rename(old, op.dst)
            raise


def check_templates(
    host_home: str,
    containers_root: str,
    *,
    providers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read-only drift check comparing dotdirs against `_templates`."""
    ensure_linux()
    selected = tuple(dict.fromkeys(providers or PROVIDERS))
    ops = plan_templates(host_home, containers_root, selected)
    drifts = [_op_to_drift(op) for op in ops if op.action != "unchanged"]
    return {
        "v": 1,
        "ok": not drifts,
        "providers": list(selected),
        "checked": len(ops),
        "drifts": drifts,
    }


def _run_sync(
    host_home: str,
    containers_root: str,
    selected: tuple[str, ...],
    *,
    dry_run: bool,
) -> dict[str, Any]:
    ops = plan_templates(host_home, containers_root, selected)
    linked: list[str] = []
    copied: list[str] = []
    removed: list[str] = []
    unreconciled: list[dict[str, Any]] = []
    unchanged = 0
    for op in ops:
        if op.action == "unchanged":
            unchanged += 1
        elif op.action == "unreconciled":
            unreconciled.append(_op_to_drift(op))
        else:
            if not dry_run:
                _apply_op(op, os.path.join(containers_root, TEMPLATES_DIR))
            if op.action == "link":
                linked.append(op.rel_path)
            elif op.action == "copy":
                copied.append(op.rel_path)
            elif op.action == "remove":
                removed.append(op.rel_path)
    return {
        "v": 1,
        "ok": not unreconciled,
        "dry_run": dry_run,
        "providers": list(selected),
        "linked": linked,
        "copied": copied,
        "removed": removed,
        "unchanged": unchanged,
        "unreconciled": unreconciled,
    }


def sync_templates(
    host_home: str,
    containers_root: str,
    *,
    providers: Sequence[str] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Reconcile `_templates` against `$HOME` dotdirs idempotently under flock."""
    ensure_linux()
    selected = tuple(dict.fromkeys(providers or PROVIDERS))
    if dry_run:
        return _run_sync(host_home, containers_root, selected, dry_run=True)
    with templates_lock(containers_root, exclusive=True):
        return _run_sync(host_home, containers_root, selected, dry_run=False)
