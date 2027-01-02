"""Lease acquisition for `PoolEngine`."""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

from cliproxycli.config import ClientConfig
from cliproxycli.daemon.events import (
    SelectContext,
    build_select_event,
    build_selection_attempt,
)
from cliproxycli.daemon.lease_core import HeldLease, Offer
from cliproxycli.daemon.pool_state import AccountRead, cache_access_token_locked
from cliproxycli.daemon.pool_switches import (
    lease_room_locked,
    snapshot_locked,
    wake_tunnels,
)
from cliproxycli.daemon.types import AcquireOutcome
from cliproxycli.files import format_os_error
from cliproxycli.model import (
    AcquireRequest,
    Lease,
    NoAccountReason,
    Provider,
    SelectionReason,
    resolve_quota_family,
)
from cliproxycli.policy import (
    evaluate_account,
    select_account,
)
from cliproxycli.providers.base import IssuedCredential, LeaseContext
from cliproxycli.tokens import (
    ProxyCredential,
    client_with_key,
    sign_lease_token,
    sign_proxy_credential,
    validate_lease_id,
)

if TYPE_CHECKING:
    from cliproxycli.daemon.pool import PoolEngine

_LOG = logging.getLogger("cliproxycli.daemon.pool")
_DEFAULT_RNG = random.Random()


def provider_order(
    request: AcquireRequest,
    cur_aid: str | None,
    *,
    alternate_route_prob: float = 1.0,
    rng: random.Random | None = None,
) -> tuple[Provider, ...]:
    """Return ordered providers to try for `request`.

    New/stateless requests (`cur_aid is None`) try `alternate_providers` first
    with probability `alternate_route_prob` and `request.provider` first
    otherwise, falling back to the remaining providers. Sticky sessions
    (`cur_aid is not None`) always try `request.provider` first to preserve
    prompt cache, then fall back to alternates.
    """
    alts: list[Provider] = []
    for prov in request.alternate_providers:
        if prov != request.provider and prov not in alts:
            alts.append(prov)
    if not alts:
        return (request.provider,)
    if cur_aid is not None or not (alternate_route_prob > 0.0):
        return (request.provider, *alts)
    if (
        alternate_route_prob >= 1.0
        or (rng or _DEFAULT_RNG).random() < alternate_route_prob
    ):
        return (*alts, request.provider)
    return (request.provider, *alts)


def combine_failures(
    primary: Provider,
    failures: Sequence[tuple[Provider, NoAccountReason | None, float | None]],
) -> tuple[NoAccountReason | None, float | None]:
    """Combine per-provider no-account outcomes into one summary outcome."""
    waits = [r for _, _, r in failures if r is not None]
    reason = next(
        (r for prov, r, _ in failures if prov == primary and r is not None), None
    )
    return reason, min(waits) if waits else None


class _AcquireCtx(NamedTuple):
    engine: PoolEngine
    client_name: str
    lease_id: str
    client_key: str | None
    max_tries: int
    epoch: int


class _Admission(NamedTuple):
    fit_ok: bool
    room_ok: bool
    denied: AcquireOutcome | None


class _InstalledLease(NamedTuple):
    lease: Lease
    lease_token: str
    proxy_cred: ProxyCredential


def _admit_client_locked(acq: _AcquireCtx) -> ClientConfig | AcquireOutcome:
    """Return the client if it may take a lease now, else why not."""
    engine, name, error = acq.engine, acq.client_name, None
    if acq.client_key is None:
        client = engine.clients_by_name.get(name)
    else:
        client = client_with_key(engine.clients, name, acq.client_key)
        error = "unauthorized" if client is None else None
    if client is not None and client.role != "usage":
        return client
    return AcquireOutcome(False, no_account_reason="no_scoped_account", error=error)


def acquire_lease(
    engine: PoolEngine,
    client_name: str,
    lease_id: str,
    request: AcquireRequest,
    *,
    client_key: str | None = None,
) -> AcquireOutcome:
    """Select an account via R6 (with optional routing) and issue credentials."""
    validate_lease_id(lease_id)
    attempts: list[dict[str, Any]] = []
    key = (client_name, lease_id)
    with engine.lock:
        client = engine.clients_by_name.get(client_name)
        tries = max(1, len(engine.accounts))
        acq = _AcquireCtx(engine, client_name, lease_id, client_key, tries, 0)
        admitted = _admit_client_locked(acq)
        denied = admitted if isinstance(admitted, AcquireOutcome) else None
        if denied is None:
            epoch = engine.lease_core.begin(key, request.request_seq)
            if epoch is None:
                denied = AcquireOutcome(False)
            else:
                acq = acq._replace(epoch=epoch)
        cur = engine.held.get(key)
        if (
            cur is not None
            and cur.lease.provider == request.provider
            and cur.lease.expires_at > engine.now()
        ):
            request = replace(request, current_account_id=cur.lease.account_id)
        order = (
            ()
            if denied
            else provider_order(
                request,
                request.current_account_id,
                alternate_route_prob=engine.cfg.policy.alternate_route_prob,
                rng=engine.rng,
            )
        )
    outcome: AcquireOutcome | None = None
    try:
        outcome = denied or _acquire_routed(acq, request, order, attempts)
    finally:
        if client is not None and (outcome is None or outcome.error != "unauthorized"):
            recorded = outcome or AcquireOutcome(False, error="internal_error")
            sel_ctx = SelectContext(client_name, lease_id)
            engine.event_log.write(
                build_select_event(engine.now(), sel_ctx, request, recorded, attempts)
            )
        if outcome is None:
            try:
                engine.save_leases()
            except OSError as err:
                _LOG.warning("the leases are not saved yet (%s)", format_os_error(err))
        elif not outcome.ok:
            engine.save_leases()
    return outcome


def _acquire_routed(
    acq: _AcquireCtx,
    request: AcquireRequest,
    order: tuple[Provider, ...],
    attempts: list[dict[str, Any]],
) -> AcquireOutcome:
    failures: list[tuple[Provider, NoAccountReason | None, float | None]] = []
    for prov in order:
        prov_req = replace(
            request,
            client_name=acq.client_name,
            provider=prov,
            alternate_providers=(),
            current_account_id=(
                request.current_account_id if prov == request.provider else None
            ),
        )
        outcome = _acquire_for_provider(acq, prov_req, attempts)
        if outcome.no_account_reason is None or outcome.error is not None:
            return outcome
        failures.append((prov, outcome.no_account_reason, outcome.retry_after_s))
    no_reason, retry_s = combine_failures(request.provider, failures)
    return AcquireOutcome(False, no_account_reason=no_reason, retry_after_s=retry_s)


def _acquire_for_provider(
    acq: _AcquireCtx,
    request: AcquireRequest,
    attempts: list[dict[str, Any]],
) -> AcquireOutcome:
    engine = acq.engine
    key = (acq.client_name, acq.lease_id)
    issue_failed: set[str] = set()
    for _ in range(acq.max_tries + 1):
        excluded = request.exclude_account_ids | issue_failed
        current = request.current_account_id
        req = replace(
            request,
            current_account_id=None if current in excluded else current,
            exclude_account_ids=excluded,
        )
        with engine.lock:
            client = _admit_client_locked(acq)
            if isinstance(client, AcquireOutcome):
                return client
            params = engine.cfg.policy
            pool = snapshot_locked(
                engine,
                engine.now(),
                exclude_lease=key,
                include_cooldowns=True,
                provider=req.provider,
            )
            sel = select_account(req, pool, params=params, rng=engine.rng)
            if sel.account_id is None:
                if issue_failed and sel.no_account_reason == "no_scoped_account":
                    sel = replace(sel, no_account_reason="all_unhealthy")
                outcome = AcquireOutcome(
                    False,
                    no_account_reason=sel.no_account_reason,
                    retry_after_s=sel.retry_after_s,
                )
                break
            read = engine.account_read_locked(sel.account_id)
        read, cred = read.issue(engine, LeaseContext())
        if isinstance(cred, str):
            if read.mark_failure(engine, cred):
                issue_failed.add(sel.account_id)
            failure = "issue_failed"
        else:
            outcome = _commit_lease(acq, req, (read, sel.reason), cred)
            if outcome is not None:
                break
            failure = "commit_failed"
        attempts.append(
            {
                "provider": req.provider,
                "account_id": sel.account_id,
                "reason": sel.reason,
                failure: True,
            }
        )
    else:
        return AcquireOutcome(False, no_account_reason="all_unhealthy")
    attempts.append(
        build_selection_attempt(
            req, pool, sel, params=params, issue_failed_ids=issue_failed
        )
    )
    return outcome


def _admission_locked(
    acq: _AcquireCtx,
    request: AcquireRequest,
    read: AccountRead,
    cred: IssuedCredential,
    now: float,
) -> _Admission:
    engine = acq.engine
    client_room, account_room = lease_room_locked(
        engine, (acq.client_name, acq.lease_id), cred.account_id, now
    )
    room_ok = client_room and account_room
    client = _admit_client_locked(acq)
    if isinstance(client, AcquireOutcome):
        return _Admission(False, room_ok, client)
    fit_ok = _account_fits_locked(engine, read, request, client, now)
    if fit_ok:
        cache_access_token_locked(engine, cred, read.ticket)
    denied = (
        AcquireOutcome(False, no_account_reason="concurrency_limited")
        if not client_room
        else None
    )
    return _Admission(fit_ok, room_ok, denied)


def _install_lease_locked(
    acq: _AcquireCtx,
    request: AcquireRequest,
    read: AccountRead,
    cred: IssuedCredential,
    now: float,
) -> _InstalledLease | AcquireOutcome | None:
    engine = acq.engine
    key = (acq.client_name, acq.lease_id)
    fit_ok, room_ok, denied = _admission_locked(acq, request, read, cred, now)
    ends = now + engine.cfg.lease_ttl_s
    offer = Offer(acq.epoch, request.request_seq, ends, fit_ok, room_ok)
    expires_at = engine.lease_core.grant(key, offer)
    if expires_at is None:
        return AcquireOutcome(False) if fit_ok and room_ok else denied
    lease = Lease(
        client_name=acq.client_name,
        lease_id=acq.lease_id,
        provider=request.provider,
        account_id=cred.account_id,
        lane=request.lane,
        lease_epoch=acq.epoch,
        issued_at=now,
        expires_at=expires_at,
        model=request.model,
        cwd=request.cwd,
    )
    home = engine.accounts[cred.account_id].home
    engine.held[key] = HeldLease(lease, home)
    lease_token = sign_lease_token(engine.signing_key, *key, acq.epoch)
    proxy_cred = sign_proxy_credential(
        engine.signing_key,
        acq.client_name,
        acq.lease_id,
        acq.epoch,
        client_key=engine.clients_by_name[acq.client_name].key,
    )
    return _InstalledLease(lease, lease_token, proxy_cred)


def _commit_lease(
    acq: _AcquireCtx,
    request: AcquireRequest,
    picked: tuple[AccountRead, SelectionReason],
    cred: IssuedCredential,
) -> AcquireOutcome | None:
    read, sel_reason = picked
    engine = acq.engine
    installed: _InstalledLease | AcquireOutcome | None = None
    try:
        with engine.changing():
            installed = _install_lease_locked(acq, request, read, cred, engine.now())
    except OSError:
        if isinstance(installed, _InstalledLease):
            with engine.lock:
                held = engine.held.get(installed.lease.key)
                if held is not None and held.lease == installed.lease:
                    engine.end_lease_locked(installed.lease)
            wake_tunnels(engine)
        raise
    if not isinstance(installed, _InstalledLease):
        return installed
    return AcquireOutcome(
        ok=True,
        lease=installed.lease,
        lease_token=installed.lease_token,
        credential=cred,
        proxy_credential=installed.proxy_cred,
        selection_reason=sel_reason,
    )


def _account_fits_locked(
    engine: PoolEngine,
    read: AccountRead,
    request: AcquireRequest,
    client_cfg: ClientConfig,
    now: float,
) -> bool:
    if not read.current_locked(engine):
        return False
    aid = read.adapter.account_id
    spec = engine.accounts[aid].spec
    if spec.disabled or not client_cfg.spec.may_use(spec, request.cwd):
        return False
    family = resolve_quota_family(request.provider, request.model)
    snap = engine.snapshots.for_use(aid)
    strict = spec.leave_when_used_up and aid != request.current_account_id
    return evaluate_account(spec, snap, family, now, strict_leave=strict).usable
