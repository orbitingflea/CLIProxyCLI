"""Shared types, events, report application, and label resolution for the daemon."""

from __future__ import annotations

import random
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal, Protocol

from cliproxycli.config import AccountConfig
from cliproxycli.model import (
    AccountSpec,
    ForcedSwitch,
    Lease,
    NoAccountReason,
    Provider,
    QuotaWindows,
    SelectionReason,
    UsageSnapshot,
    WindowUsage,
    resolve_quota_family,
)
from cliproxycli.providers.base import (
    DEFAULT_PROVIDER_COMMANDS,
    AccountMeta,
    IssuedCredential,
    ProviderCommands,
)
from cliproxycli.providers.claude_credits import SendFn
from cliproxycli.tokens import ProxyCredential

_DEFAULT_REPORT_COOLDOWN_S = 300.0


class TunnelWaker(Protocol):
    """Part of the proxy server that the pool uses."""

    def wake_lease(self, client_name: str, lease_id: str, lease_epoch: int) -> int:
        """Make the tunnels of a lease recheck it, and return how many there are."""


@dataclass(frozen=True, slots=True)
class CachedAccessToken:
    """Daemon-only real upstream access token cached in memory for proxy injection."""

    access_token: str = field(repr=False)
    provider: Provider
    expires_at: float | None
    email: str | None
    chatgpt_account_id: str | None
    ticket: str


@dataclass(frozen=True, slots=True)
class PoolOptions:
    """Optional runtime overrides for `PoolEngine`."""

    signing_key: bytes | None = field(default=None, repr=False)
    commands: ProviderCommands = DEFAULT_PROVIDER_COMMANDS
    clock: Callable[[], float] = time.time
    rng: random.Random | None = None
    claude_credit_sender: SendFn | None = None


@dataclass(frozen=True, slots=True)
class LeaseReport:
    """Runner-supplied rate-limit, error, or usage observation for a lease."""

    error_kind: str | None = None
    rate_limit_reset_at: float | None = None
    five_hour: WindowUsage | None = None
    seven_day: WindowUsage | None = None
    family: str | None = None


PoolEvent = ForcedSwitch
EventCallback = Callable[[PoolEvent], object]


@dataclass(frozen=True, slots=True)
class AcquireOutcome:
    """Result of `PoolEngine.acquire`."""

    ok: bool
    lease: Lease | None = None
    lease_token: str | None = None
    credential: IssuedCredential | None = None
    proxy_credential: ProxyCredential | None = None
    selection_reason: SelectionReason = "no_available_account"
    no_account_reason: NoAccountReason | None = None
    retry_after_s: float | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class LeaseOpResult:
    """Result of `PoolEngine.release` or `PoolEngine.report` with epoch fencing."""

    status: Literal["released", "accepted", "stale_ignored", "not_found"]
    account_id: str | None = None
    current_epoch: int | None = None
    forced_switches: tuple[ForcedSwitch, ...] = ()


@dataclass(frozen=True, slots=True)
class SyncItem:
    """One signed `lease_token` presented by a client during `sync`."""

    lease_token: str
    model: str | None = None
    cwd: str | None = None


@dataclass(frozen=True, slots=True)
class SyncEntry:
    """Reconciliation result for one `SyncItem`."""

    status: Literal["ok", "restart_required", "stale", "invalid"]
    lease_id: str | None = None
    lease_epoch: int | None = None
    lease: Lease | None = None
    forced_switch: ForcedSwitch | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class PoolReloadResult:
    """Summary of an atomic `PoolEngine.reload`."""

    added: tuple[str, ...]
    removed: tuple[str, ...]
    updated: tuple[str, ...]
    forced_switches: tuple[ForcedSwitch, ...]


@dataclass(frozen=True, slots=True)
class AccountRuntimeStatus:
    """Live view of one pool account for usage and management endpoints."""

    spec: AccountSpec
    snapshot: UsageSnapshot
    active_load: float
    active_leases: int
    cooldown_until: float | None
    meta: AccountMeta
    display_label: str


def read_lease_report(lease: Lease, report: LeaseReport, now: float) -> UsageSnapshot:
    """Return only what `report` itself says about the account of `lease`."""
    aid, provider = lease.account_id, lease.provider
    kind = (report.error_kind or "").strip().lower()
    if kind in ("needs_login", "auth_failed"):
        return UsageSnapshot(aid, provider, "needs_login", now, error_detail=kind)
    if kind in ("account_error", "disabled"):
        return UsageSnapshot(
            aid, provider, "error", now, error_detail=kind, persistent_error=True
        )
    reset = report.rate_limit_reset_at
    until: float | None = None
    if kind in ("rate_limit", "quota_exhausted") or reset is not None:
        later = reset is not None and reset > now
        until = reset if later else now + _DEFAULT_REPORT_COOLDOWN_S
    windows = QuotaWindows(report.five_hour, report.seven_day)
    if until is None and windows == QuotaWindows():
        return UsageSnapshot(aid, provider)
    snap = UsageSnapshot(aid, provider, "healthy", now, error_detail=kind or None)
    family = (
        report.family or resolve_quota_family("agy", lease.model)
        if provider == "agy"
        else None
    )
    if family is None:
        return replace(snap, windows=windows, limited_until=until)
    limits = {} if until is None else {family: until}
    return replace(
        snap,
        families=MappingProxyType({family: windows}),
        family_limited_until=MappingProxyType(limits),
    )


def resolve_display_labels(
    accounts: Sequence[AccountConfig],
    metas: Mapping[str, AccountMeta],
    email_slugs: Mapping[str, str],
) -> dict[str, str]:
    """Resolve per-provider unique display labels from slugs and `[email_slugs]`."""
    reserved: dict[str, set[str]] = {}
    cands: dict[str, str] = {}
    counts: dict[str, Counter[str]] = {}
    for acct in accounts:
        aid, prov = acct.spec.id, acct.spec.provider
        seen = reserved.setdefault(prov, set())
        if acct.spec.slug:
            seen.add(acct.spec.slug)
            continue
        seen.add(aid)
        email = metas[aid].email
        if email and email_slugs:
            cand = email_slugs.get(email.strip().lower())
            if cand is not None:
                cands[aid] = cand
                counts.setdefault(prov, Counter())[cand] += 1
    labels: dict[str, str] = {}
    for acct in accounts:
        aid, prov = acct.spec.id, acct.spec.provider
        if acct.spec.slug:
            labels[aid] = acct.spec.slug
            continue
        cand = cands.get(aid)
        if cand is not None and cand not in reserved[prov] and counts[prov][cand] == 1:
            labels[aid] = cand
        else:
            labels[aid] = aid
    return labels
