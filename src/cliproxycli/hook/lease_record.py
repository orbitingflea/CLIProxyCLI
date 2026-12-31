"""Typed local lease record shared by hook state, protocol, watch, and GC."""

from __future__ import annotations

import contextlib
import math
import os
import time
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from typing import Any

from cliproxycli._forwarder_shared import MAX_TIMEOUT_S, opt_positive_timeout
from cliproxycli.hook.link_check import PROVIDER_SUBDIR, container_dir_name

__all__ = [
    "MAX_TIMEOUT_S",
    "LeaseRecord",
    "opt_finite_float",
    "opt_nonneg_int",
    "opt_positive_timeout",
    "opt_str",
]

_FALLBACK_ACTIVE_AGE_S = 3600.0


def opt_nonneg_int(val: Any) -> int | None:
    """Return `val` as a non-negative int (excluding bool), or None."""
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def opt_finite_float(val: Any) -> float | None:
    """Return `val` as a finite float, or None."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        fval = float(val)
        if math.isfinite(fval):
            return fval
    return None


def opt_str(val: Any) -> str | None:
    """Return `val` if it is a non-empty string, else None."""
    return val if isinstance(val, str) and val else None


def _opt_path(val: Any) -> str | None:
    """Return `val` if it is a string that the file system can hold, else None."""
    path = opt_str(val)
    try:
        return path if path and b"\0" not in os.fsencode(path) else None
    except UnicodeEncodeError:
        return None


@dataclass(slots=True)
class LeaseRecord:
    """Parsed local lease metadata stored in `_leases/<lease_id>.json`."""

    lease_id: str | None = None
    lease_epoch: int | None = None
    lease_token: str | None = None
    provider: str | None = None
    account_id: str | None = None
    container_dir: str | None = None
    host_config_dir: str | None = None
    ephemeral: bool = False
    model: str | None = None
    cwd: str | None = None
    expires_at: float | None = None
    local_expires_at: float | None = None
    lease_ttl_s: float | None = None
    daemon_offset: float | None = None
    updated_at: float | None = None

    @classmethod
    def from_dict(
        cls, doc: Mapping[str, Any] | None, *, default_lease_id: str | None = None
    ) -> LeaseRecord:
        if doc is None:
            return cls()
        raw_prov = doc.get("provider")
        provider = (
            raw_prov
            if isinstance(raw_prov, str) and raw_prov in PROVIDER_SUBDIR
            else None
        )
        lease_id = opt_str(doc["lease_id"]) if "lease_id" in doc else default_lease_id
        return cls(
            lease_id=lease_id,
            lease_epoch=opt_nonneg_int(doc.get("lease_epoch")),
            lease_token=opt_str(doc.get("lease_token")),
            provider=provider,
            account_id=opt_str(doc.get("account_id")),
            container_dir=_opt_path(doc.get("container_dir")),
            host_config_dir=opt_str(doc.get("host_config_dir")),
            ephemeral=bool(doc.get("ephemeral", False)),
            model=opt_str(doc.get("model")),
            cwd=opt_str(doc.get("cwd")),
            expires_at=opt_finite_float(doc.get("expires_at")),
            local_expires_at=opt_finite_float(doc.get("local_expires_at")),
            lease_ttl_s=opt_finite_float(doc.get("lease_ttl_s")),
            daemon_offset=opt_finite_float(doc.get("daemon_offset")),
            updated_at=opt_finite_float(doc.get("updated_at")),
        )

    @classmethod
    def from_acquire(
        cls,
        params: Mapping[str, Any],
        acq: Mapping[str, Any],
        selected: str,
        container_dir: str,
        *,
        ephemeral: bool,
    ) -> LeaseRecord:
        ts = time.time()
        issued_at = opt_finite_float(acq.get("issued_at"))
        expires_at = opt_finite_float(acq.get("expires_at"))
        lease_ttl_s = (
            expires_at - issued_at
            if issued_at is not None
            and expires_at is not None
            and expires_at > issued_at
            else None
        )
        return cls(
            lease_id=opt_str(params.get("lease_id")),
            lease_epoch=opt_nonneg_int(acq.get("lease_epoch")),
            lease_token=opt_str(acq.get("lease_token")),
            provider=selected,
            account_id=opt_str(acq.get("account_id")),
            container_dir=container_dir,
            host_config_dir=os.path.join(container_dir, PROVIDER_SUBDIR[selected]),
            ephemeral=ephemeral,
            model=opt_str(params.get("model")),
            cwd=opt_str(params.get("cwd")),
            expires_at=expires_at,
            local_expires_at=(
                ts + lease_ttl_s if lease_ttl_s is not None else expires_at
            ),
            lease_ttl_s=lease_ttl_s,
            daemon_offset=issued_at - ts if issued_at is not None else None,
            updated_at=ts,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lease_id": self.lease_id,
            "lease_epoch": self.lease_epoch,
            "lease_token": self.lease_token,
            "provider": self.provider,
            "account_id": self.account_id,
            "container_dir": self.container_dir,
            "host_config_dir": self.host_config_dir,
            "ephemeral": self.ephemeral,
            "model": self.model,
            "cwd": self.cwd,
            "expires_at": self.expires_at,
            "local_expires_at": self.local_expires_at,
            "lease_ttl_s": self.lease_ttl_s,
            "daemon_offset": self.daemon_offset,
            "updated_at": self.updated_at,
        }

    @property
    def expiry(self) -> float | None:
        return (
            self.local_expires_at
            if self.local_expires_at is not None
            else self.expires_at
        )

    def is_active(self, *, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        if (exp := self.expiry) is not None:
            return exp > ts
        return (
            self.updated_at is not None
            and ts - self.updated_at < _FALLBACK_ACTIVE_AGE_S
        )

    def matches_owner(
        self, lease_id: str, lease_epoch: int, lease_token: str | None
    ) -> bool:
        return (
            self.lease_id == lease_id
            and self.lease_epoch == lease_epoch
            and (lease_token is None or self.lease_token == lease_token)
        )

    def supersedes(self, incoming: LeaseRecord, started_at: float) -> bool:
        if self.lease_epoch is None or incoming.lease_epoch is None:
            return False
        active = self.is_active()
        if self.lease_epoch > incoming.lease_epoch:
            return active or (
                self.updated_at is not None and started_at < self.updated_at
            )
        return (
            active
            and self.lease_epoch == incoming.lease_epoch
            and self.lease_token == incoming.lease_token
        )

    def renew(self, expiry: float, *, now: float | None = None) -> float:
        ts = time.time() if now is None else now
        local = expiry
        if self.daemon_offset is not None:
            local -= self.daemon_offset
        elif self.lease_ttl_s and self.lease_ttl_s > 0:
            local = ts + self.lease_ttl_s
        self.expires_at = expiry
        self.local_expires_at = local
        self.updated_at = ts
        return local

    def config_realpath(self) -> str | None:
        if self.container_dir is None or self.provider is None:
            return None
        return os.path.realpath(
            os.path.join(self.container_dir, PROVIDER_SUBDIR[self.provider])
        )

    def has_safe_container(self, root: str) -> bool:
        if self.container_dir is None:
            return True
        name = container_dir_name(root, self.container_dir)
        if name is None or os.path.islink(os.path.join(root, name)):
            return False
        return self.provider is None or not os.path.islink(
            os.path.join(root, name, PROVIDER_SUBDIR[self.provider])
        )

    @contextlib.contextmanager
    def open_config_dir(self, root: str) -> Generator[str]:
        if self.container_dir is None or self.provider is None:
            raise NotADirectoryError
        name = container_dir_name(root, self.container_dir)
        if name is None:
            raise NotADirectoryError(self.container_dir)
        flags = os.O_DIRECTORY | os.O_NOFOLLOW
        parent = os.open(os.path.join(root, name), flags)
        try:
            fd = os.open(PROVIDER_SUBDIR[self.provider], flags, dir_fd=parent)
        finally:
            os.close(parent)
        try:
            yield f"/proc/self/fd/{fd}"
        finally:
            os.close(fd)
