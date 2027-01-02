"""Shared public types for the CLIProxyCLI transparent credential proxy."""

from __future__ import annotations

import os
import re
import socket
import ssl
from dataclasses import dataclass, field
from typing import Protocol

from cliproxycli.model import Provider

_CTL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MAX_DETAIL_CHARS = 200


def _format_os_error(err: OSError) -> str:
    msg = err.strerror or str(err)
    if (
        isinstance(err, (socket.gaierror, socket.herror))
        or err.errno is None
        or err.errno <= 0
    ):
        return msg
    try:
        os_msg = os.strerror(err.errno)
    except ValueError:
        return msg
    if not msg:
        return os_msg
    if os_msg.lower() in msg.lower():
        return msg
    return f"{os_msg}: {msg}"


def format_transport_error(err: BaseException) -> str:
    """Return a single-line bounded reason string for an OS or TLS error."""
    if isinstance(err, ssl.SSLCertVerificationError):
        parts = [
            p
            for p in (
                getattr(err, "reason", None),
                getattr(err, "verify_message", None),
            )
            if p
        ]
        raw = ": ".join(parts) if parts else str(err)
    elif isinstance(err, ssl.SSLError):
        raw = getattr(err, "reason", None) or err.strerror or str(err)
    elif isinstance(err, OSError):
        raw = _format_os_error(err)
    else:
        raw = str(err)
    clean = " ".join(_CTL_RE.sub(" ", raw).split())
    if not clean:
        return type(err).__name__
    if len(clean) > _MAX_DETAIL_CHARS:
        return clean[: _MAX_DETAIL_CHARS - 3].rstrip() + "..."
    return clean


class ProxyError(Exception):
    """HTTP-level proxy error with status code, error code, and message."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True, slots=True)
class ProxyLeaseContext:
    """Resolved active lease and real upstream token for one proxy session."""

    client_name: str
    lease_id: str
    lease_epoch: int
    provider: Provider
    account_id: str
    access_token: str = field(repr=False)
    expires_at: float
    chatgpt_account_id: str | None = None
    account_email: str | None = None


@dataclass(frozen=True, slots=True)
class ProxyLeaseRecovering:
    """Post-restart recovery state for a signed lease awaiting sync or token load."""

    remaining_s: float
    provider: Provider


type ProxyLeaseLookup = ProxyLeaseContext | ProxyLeaseRecovering | None


class LeaseResolver(Protocol):
    """Control-plane lookup resolving a verified proxy credential to a live lease."""

    def resolve_proxy_lease(
        self, client_name: str, lease_id: str, lease_epoch: int
    ) -> ProxyLeaseLookup: ...
