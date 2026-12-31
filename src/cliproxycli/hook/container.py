"""Session IDs, stable device IDs, credential writers, and proxy CA bundle."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import os
import re
import time
from collections.abc import Mapping
from typing import Any

from cliproxycli.files import (
    atomic_write_bytes,
    atomic_write_json,
    encode_json_bytes,
    read_json_object,
    read_regular_bytes,
)
from cliproxycli.hook.container_links import EPHEMERAL_MARKER

PROVIDERS = ("claude", "codex", "agy")
MACHINE_IDS_FILE = "_machine_ids.json"
PROXY_CA_FILE = "_proxy_ca.pem"
EXPIRE_IDLE_MARKER = ".expire_idle"

_CLEAN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,119}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_ID_PATTERNS: dict[str, re.Pattern[str]] = {
    "claude_user_id": _HEX64_RE,
    "claude_machine_id": _HEX64_RE,
    "codex_installation_id": _UUID_RE,
    "agy_installation_id": _UUID_RE,
}
_SYSTEM_CA_PATHS = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
)


def safe_id(raw: str) -> str:
    """Sanitize `raw` into a collision-resistant, path- and URL-safe ID."""
    if not isinstance(raw, str) or not raw:
        raise ValueError("identifier must be a non-empty string")
    if _CLEAN_ID_RE.fullmatch(raw) is not None:
        return raw
    digest = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", raw).strip("_-")[:64]
    if not slug or not slug[0].isalnum():
        slug = f"s-{slug}" if slug else "s"
    return f"{slug}-{digest}"


def _hex64() -> str:
    return os.urandom(32).hex()


def _uuid4() -> str:
    return str(importlib.import_module("uuid").uuid4())


def _valid_id(key: str, val: Any) -> str | None:
    pat = _ID_PATTERNS.get(key)
    if pat is None or not isinstance(val, str):
        return None
    norm = val.strip().lower()
    return norm if pat.fullmatch(norm) else None


def _read_host_uuid(path: str) -> str | None:
    raw = read_regular_bytes(path)
    if raw is None:
        return None
    try:
        text = raw[:128].decode("utf-8").strip().lower()
    except UnicodeDecodeError:
        return None
    return text if _UUID_RE.fullmatch(text) else None


def _seed_machine_ids_from_host(host_home: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not host_home:
        return out
    claude_cfg = read_json_object(os.path.join(host_home, ".claude.json"))
    if not claude_cfg:
        claude_cfg = read_json_object(
            os.path.join(host_home, ".claude", ".claude.json")
        )
    for src_key, dst_key in (
        ("userID", "claude_user_id"),
        ("machineID", "claude_machine_id"),
    ):
        val = claude_cfg.get(src_key)
        if isinstance(val, str) and _HEX64_RE.fullmatch(val.lower()):
            out[dst_key] = val.lower()
    for rel, dst_key in (
        ((".codex", "installation_id"), "codex_installation_id"),
        ((".gemini", "antigravity-cli", "installation_id"), "agy_installation_id"),
    ):
        found = _read_host_uuid(os.path.join(host_home, *rel))
        if found:
            out[dst_key] = found
    return out


def load_or_create_machine_ids(
    containers_root: str, *, host_home: str | None = None
) -> dict[str, str]:
    """Atomically load or initialize stable `_machine_ids.json` under flock."""
    fcntl = importlib.import_module("fcntl")
    os.makedirs(containers_root, mode=0o700, exist_ok=True)
    path = os.path.join(containers_root, MACHINE_IDS_FILE)
    fd = os.open(path + ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        existing = read_json_object(path)
        specs = (
            ("claude_user_id", _hex64),
            ("claude_machine_id", _hex64),
            ("codex_installation_id", _uuid4),
            ("agy_installation_id", _uuid4),
        )
        ids = {k: v for k, _ in specs if isinstance(v := existing.get(k), str) and v}
        if len(ids) < len(specs):
            seeded = _seed_machine_ids_from_host(host_home)
            for key, gen in specs:
                ids.setdefault(key, seeded.get(key) or gen())
            atomic_write_bytes(path, encode_json_bytes(ids), fsync=True)
        return ids
    finally:
        os.close(fd)


def resolve_machine_ids(
    containers_root: str,
    override: Mapping[str, Any] | None = None,
    *,
    host_home: str | None = None,
) -> dict[str, str]:
    """Load `_machine_ids.json` and overlay any valid daemon-supplied IDs."""
    ids = load_or_create_machine_ids(containers_root, host_home=host_home)
    if isinstance(override, Mapping):
        for key, raw in override.items():
            valid = _valid_id(key, raw)
            if valid is not None:
                ids[key] = valid
    return ids


def write_proxy_ca_bundle(containers_root: str, ca_pem: Any) -> str:
    """Persist public proxy CA PEM (with system CAs) for `SSL_CERT_FILE`."""
    if (
        not isinstance(ca_pem, str)
        or "-----BEGIN CERTIFICATE-----" not in ca_pem
        or "PRIVATE KEY" in ca_pem
    ):
        raise ValueError("invalid proxy CA certificate PEM")
    norm_pem = ca_pem.strip() + "\n"
    bundle = norm_pem.encode("utf-8")
    for path in _SYSTEM_CA_PATHS:
        if system := read_regular_bytes(path, follow_symlinks=True):
            bundle = system.rstrip(b"\r\n") + b"\n" + bundle
            break
    os.makedirs(containers_root, mode=0o700, exist_ok=True)
    bundle_path = os.path.join(containers_root, PROXY_CA_FILE)
    if read_regular_bytes(bundle_path) != bundle:
        atomic_write_bytes(bundle_path, bundle, mode=0o644)
    return bundle_path


def _open_real_subdir(parent: str, name: str) -> int:
    path = os.path.join(parent, name)
    with contextlib.suppress(FileExistsError):
        os.mkdir(path, 0o700)
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)


def write_credentials(
    provider: str,
    host_config_dir: str,
    payload: dict[str, Any],
    machine_ids: dict[str, str],
) -> None:
    """Atomically write Codex or agy credentials and stable device IDs."""
    os.makedirs(host_config_dir, mode=0o700, exist_ok=True)
    if provider == "codex":
        codex_doc = dict(payload)
        if not codex_doc.get("last_refresh"):
            codex_doc["last_refresh"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            )
        atomic_write_json(os.path.join(host_config_dir, "auth.json"), codex_doc)
        atomic_write_bytes(
            os.path.join(host_config_dir, "installation_id"),
            machine_ids["codex_installation_id"].encode("ascii"),
        )
    else:
        dir_fd = _open_real_subdir(host_config_dir, "antigravity-cli")
        try:
            directory = f"/proc/self/fd/{dir_fd}"
            atomic_write_bytes(
                os.path.join(directory, "antigravity-oauth-token"),
                encode_json_bytes(payload, compact=True),
            )
            atomic_write_bytes(
                os.path.join(directory, "installation_id"),
                machine_ids["agy_installation_id"].encode("ascii"),
            )
        finally:
            os.close(dir_fd)


def _mark_file(container_dir: str, name: str) -> None:
    marker = os.path.join(container_dir, name)
    now_ns = time.time_ns()
    if os.path.lexists(marker) and not os.path.islink(marker):
        os.utime(marker, ns=(now_ns, now_ns))
    else:
        atomic_write_bytes(marker, b"", mode=0o600)


def mark_ephemeral(container_dir: str) -> None:
    """Create or touch `.ephemeral` inside `container_dir`."""
    _mark_file(container_dir, EPHEMERAL_MARKER)


def mark_expire_idle(container_dir: str) -> None:
    """Create or touch `.expire_idle` inside `container_dir`."""
    _mark_file(container_dir, EXPIRE_IDLE_MARKER)
