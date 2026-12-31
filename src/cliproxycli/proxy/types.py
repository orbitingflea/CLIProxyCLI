"""Shared public types for the CLIProxyCLI transparent credential proxy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from cliproxycli.model import Provider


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
