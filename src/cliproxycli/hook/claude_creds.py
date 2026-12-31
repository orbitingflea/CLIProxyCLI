"""Claude account file writes and transcript sync."""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from cliproxycli.files import (
    atomic_write_bytes,
    encode_json_bytes,
    escape_surrogates,
    read_json_object,
    read_regular_bytes,
)
from cliproxycli.hook.claude_locks import DEFAULT_LOCK_TIMEOUT_S, ClaudeCredLocks
from cliproxycli.hook.lease_record import LeaseRecord
from cliproxycli.hook.state import (
    EXIT_DAEMON_ERROR,
    HookError,
    LeaseOwner,
    container_lock,
    leases_lock,
    try_leases_lock,
)

_USER_EMAIL_RE = re.compile(
    r"(The user's email address is )([^\s]+@[^\s]+?)(\.(?:\s|$))"
)
_CLAUDE_ACCOUNT_CACHE_KEYS = frozenset(
    {
        "additionalModelOptionsAnsweredAt",
        "codeReviewOffer",
        "codeReviewOffOrgUuid",
    }
)


def claude_acct_identity(acct: Any) -> tuple[str | None, str | None, str | None]:
    """Extract `(accountUuid, organizationUuid, emailAddress)` from dict."""
    if not isinstance(acct, dict):
        return None, None, None

    def text(key: str) -> str | None:
        value = acct.get(key)
        return value if isinstance(value, str) else None

    return text("accountUuid"), text("organizationUuid"), text("emailAddress")


def clear_claude_account_caches(cfg_doc: dict[str, Any]) -> None:
    """Remove per-account and per-org caches from `.claude.json` on rollover."""
    for key in [
        k
        for k in cfg_doc
        if k in _CLAUDE_ACCOUNT_CACHE_KEYS
        or k.startswith("cached")
        or k.endswith(("Cache", "CacheSlots"))
    ]:
        del cfg_doc[key]


def _stat_mtime_ns(path: str) -> int:
    try:
        return os.lstat(path).st_mtime_ns
    except OSError:
        return 0


def write_claude_files(
    host_config_dir: str,
    payload: dict[str, Any],
    machine_ids: dict[str, str],
    check: Callable[[], None],
    *,
    sync_unchanged: bool = False,
) -> tuple[str | None, str | None, str | None] | None:
    """Validate both Claude files before replacing either, under the caller's locks.

    Return the identity that transcripts must move to, or None without a change.
    """
    cred_path = os.path.join(host_config_dir, ".credentials.json")
    cfg_path = os.path.join(host_config_dir, ".claude.json")
    new_acct = payload.get("oauth_account")
    new_id = claude_acct_identity(new_acct)
    cfg_doc = read_json_object(cfg_path, strict=True)
    cred_doc = read_json_object(cred_path, strict=True)
    cred_doc["claudeAiOauth"] = payload["credentials"]
    prev_ns = max(_stat_mtime_ns(cred_path), _stat_mtime_ns(cfg_path))
    target_ns = max(time.time_ns(), prev_ns + 1_000_000_000) if prev_ns > 0 else None
    prev_id = claude_acct_identity(cfg_doc.get("oauthAccount"))
    if (prev_id != (None, None, None) and new_id != prev_id) or (
        new_acct is None and "oauthAccount" in cfg_doc
    ):
        clear_claude_account_caches(cfg_doc)
    cfg_doc["userID"] = machine_ids["claude_user_id"]
    cfg_doc["machineID"] = machine_ids["claude_machine_id"]
    cfg_doc.setdefault("hasCompletedOnboarding", True)
    if new_acct is not None:
        cfg_doc["oauthAccount"] = new_acct
    else:
        cfg_doc.pop("oauthAccount", None)
    for path, data in (
        (cred_path, encode_json_bytes(cred_doc, compact=True)),
        (cfg_path, encode_json_bytes(cfg_doc)),
    ):
        check()
        atomic_write_bytes(path, data, mtime_ns=target_ns)
    return new_id if any(new_id) and (sync_unchanged or new_id != prev_id) else None


def sync_claude_transcript_identity(
    host_config_dir: str,
    identity: tuple[str | None, str | None, str | None],
) -> int:
    """Update Claude transcript owner/userEmail metadata after account switch."""
    projects_dir = os.path.join(host_config_dir, "projects")
    if os.path.islink(projects_dir) or not os.path.isdir(projects_dir):
        return 0
    updated = 0
    for root, dirs, files in os.walk(projects_dir, followlinks=False):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for fname in files:
            if not fname.endswith(".jsonl"):
                continue
            fpath = os.path.join(root, fname)
            if os.path.islink(fpath):
                continue
            if _rewrite_claude_transcript_file(fpath, identity):
                updated += 1
    return updated


def _rewrite_claude_transcript_file(
    fpath: str, identity: tuple[str | None, str | None, str | None]
) -> bool:
    raw_bytes = read_regular_bytes(fpath)
    if raw_bytes is None:
        return False
    try:
        raw = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return False
    if "session-owner" not in raw and "session_context" not in raw:
        return False
    trailing_nl = raw.endswith("\n")
    raw_lines = raw[:-1].split("\n") if trailing_nl else raw.split("\n")
    file_changed = False
    out_lines: list[str] = []
    for line in raw_lines:
        new_line, line_changed = _rewrite_claude_jsonl_line(line, identity)
        out_lines.append(new_line)
        file_changed = file_changed or line_changed
    if not file_changed:
        return False
    suffix = "\n" if trailing_nl else ""
    atomic_write_bytes(
        fpath, ("\n".join(out_lines) + suffix).encode("utf-8"), mode=0o600
    )
    return True


def _rewrite_claude_jsonl_line(
    line: str, identity: tuple[str | None, str | None, str | None]
) -> tuple[str, bool]:
    if "session-owner" not in line and "session_context" not in line:
        return line, False
    try:
        obj = json.loads(line)
    except ValueError:
        return line, False
    if not isinstance(obj, dict):
        return line, False
    account_uuid, org_uuid, email = identity
    changed = False
    rec_type = obj.get("type")
    if rec_type == "session-owner":
        if account_uuid and obj.get("accountUuid") != account_uuid:
            obj["accountUuid"] = account_uuid
            changed = True
        if org_uuid and obj.get("organizationUuid") != org_uuid:
            obj["organizationUuid"] = org_uuid
            changed = True
    elif rec_type == "attachment" and email:
        att = obj.get("attachment")
        if isinstance(att, dict) and att.get("type") == "session_context":
            changed = _rewrite_claude_session_context(obj, att, email)
    if not changed:
        return line, False
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    return escape_surrogates(raw), True


def _rewrite_claude_session_context(
    obj: dict[str, Any], att: dict[str, Any], email: str
) -> bool:
    rendered = obj.get("rendered")
    texts = [(att.get("context"), "userEmail")]
    texts += [(i, "content") for i in rendered] if isinstance(rendered, list) else []
    changed = False
    for item, key in texts:
        if isinstance(item, dict) and isinstance(old := item.get(key), str):
            item[key] = _USER_EMAIL_RE.sub(
                lambda m: f"{m.group(1)}{email}{m.group(3)}", old
            )
            changed = changed or item[key] != old
    return changed


@dataclass(frozen=True, slots=True)
class ClaudeWrite:
    """Payload, device IDs, and callbacks for one leased Claude write."""

    payload: dict[str, Any]
    machine_ids: dict[str, str]
    allow: Callable[[LeaseRecord], bool] | None = None
    on_written: Callable[[LeaseRecord], None] | None = None
    force_transcript_sync: bool = False


def _pin_claude(
    owner: LeaseOwner,
    root: str,
    allow: Callable[[LeaseRecord], bool] | None,
    expected: str | None = None,
) -> tuple[str, str] | None:
    with (
        leases_lock(root) as directory,
        owner.credentials(root, directory, provider="claude") as (rec, path),
    ):
        if allow is not None and not allow(rec):
            return None
        real = os.path.realpath(path)
        if (expected is not None and real != expected) or rec.container_dir is None:
            raise HookError(EXIT_DAEMON_ERROR, "lease_superseded")
        return rec.container_dir, real


def write_claude_leased(
    root: str,
    owner: LeaseOwner,
    spec: ClaudeWrite,
    *,
    container_locked: bool = False,
) -> bool:
    """Publish Claude files and transcripts without blocking `leases_lock`."""
    pinned = _pin_claude(owner, root, spec.allow)
    if pinned is None:
        return False
    cdir, target = pinned
    identity = None
    written_rec: LeaseRecord | None = None
    waited = 0.0
    lock = contextlib.nullcontext() if container_locked else container_lock(root, cdir)
    with lock:
        try:
            while True:
                with ClaudeCredLocks(target) as check:
                    t0 = time.monotonic()
                    with try_leases_lock(root) as directory:
                        if directory is not None:
                            with owner.credentials(
                                root, directory, provider="claude"
                            ) as (rec, path):
                                if spec.allow is not None and not spec.allow(rec):
                                    return False
                                if os.path.realpath(path) != target:
                                    raise HookError(
                                        EXIT_DAEMON_ERROR, "lease_superseded"
                                    )
                                identity = write_claude_files(
                                    path,
                                    spec.payload,
                                    spec.machine_ids,
                                    check,
                                    sync_unchanged=spec.force_transcript_sync,
                                )
                                written_rec = rec
                                if spec.on_written is not None:
                                    spec.on_written(rec)
                            break
                if waited >= DEFAULT_LOCK_TIMEOUT_S:
                    raise TimeoutError("timed out waiting for leases lock")
                if _pin_claude(owner, root, spec.allow, target) is None:
                    return False
                waited += max(0.001, time.monotonic() - t0)
        finally:
            if identity is not None and written_rec is not None:
                with written_rec.open_config_dir(root) as path:
                    if os.path.realpath(path) == target:
                        sync_claude_transcript_identity(path, identity)
    return True
