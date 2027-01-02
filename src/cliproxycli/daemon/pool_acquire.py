"""Lease acquisition for `PoolEngine`."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import random
import threading
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from cliproxycli.config import ClientConfig
from cliproxycli.daemon.account_state import PROGRAM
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
from cliproxycli.policy import evaluate_account, select_account
from cliproxycli.programs import ProgramError, Resident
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
_STANDALONE_LOCK = threading.Lock()
_STANDALONE: dict[tuple[str | None, str | None], Resident] = {}
_STOP = AcquireOutcome(False)


def _standalone() -> Resident:
    key = (os.environ.get(PROGRAM.env), os.environ.get("PATH"))
    with _STANDALONE_LOCK:
        if (proc := _STANDALONE.get(key)) is not None:
            with contextlib.suppress(ProgramError):
                proc.check()
                return proc
        _STANDALONE.clear()
        _STANDALONE[key] = proc = PROGRAM.start()
        return proc


def _ask(program: Resident, verb: str, *words: str) -> str:
    return program.ask("\t".join((verb, "0.0", "0.0", *words)))


def _wait(wait_s: float | None) -> str:
    return "" if wait_s is None else repr(wait_s)


def _prefer_alt(
    req: AcquireRequest,
    cur_aid: str | None,
    prob: float,
    rng: random.Random | None,
) -> bool:
    if cur_aid is not None or not (prob > 0.0):
        return False
    if not any(p != req.provider for p in req.alternate_providers):
        return False
    return prob >= 1.0 or (rng or _DEFAULT_RNG).random() < prob


def provider_order(
    request: AcquireRequest,
    cur_aid: str | None,
    *,
    alternate_route_prob: float = 1.0,
    rng: random.Random | None = None,
) -> tuple[Provider, ...]:
    """Return ordered providers to try for `request` via the proven failover core."""
    prefer = _prefer_alt(request, cur_aid, alternate_route_prob, rng)
    reply = _ask(
        _standalone(),
        "failover_plan",
        request.provider,
        ",".join(request.alternate_providers),
        "1" if cur_aid is not None else "0",
        "1" if prefer else "0",
    )
    return cast(tuple[Provider, ...], tuple(reply.split(",")))


def combine_failures(
    primary: Provider,
    failures: Sequence[tuple[Provider, NoAccountReason | None, float | None]],
) -> tuple[NoAccountReason | None, float | None]:
    """Combine per-provider no-account outcomes via the proven failover core."""
    words = [w for p, r, s in failures for w in (p, r or "", _wait(s))]
    reason, _, wait = _ask(
        _standalone(), "failover_combine", primary, *words
    ).partition("\t")
    return (
        cast(NoAccountReason, reason) if reason else None,
        float(wait) if wait else None,
    )


class _AcquireCtx(NamedTuple):
    engine: PoolEngine
    client_name: str
    lease_id: str
    client_key: str | None
    max_tries: int
    epoch: int


class _Step(NamedTuple):
    provider: Provider
    sticky_active: bool
    issue_failed: frozenset[str] = frozenset()


class _Admission(NamedTuple):
    fit_ok: bool
    room_ok: bool
    denied: AcquireOutcome | None


class _InstalledLease(NamedTuple):
    lease: Lease
    lease_token: str
    proxy_cred: ProxyCredential


def _decode(reply: str, stop: AcquireOutcome) -> _Step | AcquireOutcome:
    parts = reply.split("\t")
    if parts[0] == "continue" and len(parts) == 4:
        failed = frozenset(json.loads(f"[{parts[3]}]")) if parts[3] else frozenset()
        return _Step(cast(Provider, parts[1]), parts[2] == "1", failed)
    if parts[0] == "exhausted" and len(parts) == 3:
        reason = cast(NoAccountReason, parts[1]) if parts[1] else None
        wait_s = float(parts[2]) if parts[2] else None
        return AcquireOutcome(False, no_account_reason=reason, retry_after_s=wait_s)
    if parts[0] == "stop" and len(parts) == 1:
        return stop
    raise ProgramError(f"unexpected failover reply: {reply}")


def _denied(program: Resident, sid: str, out: AcquireOutcome) -> _Step | AcquireOutcome:
    args = (
        out.no_account_reason or "",
        _wait(out.retry_after_s),
        "1" if out.error is not None else "0",
    )
    return _decode(_ask(program, "failover_commit_denied", sid, *args), out)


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
            denied = AcquireOutcome(False) if epoch is None else None
            acq = acq if epoch is None else acq._replace(epoch=epoch)
        cur = engine.held.get(key)
        if (
            cur is not None
            and cur.lease.provider == request.provider
            and cur.lease.expires_at > engine.now()
        ):
            request = replace(request, current_account_id=cur.lease.account_id)
        prefer = not denied and _prefer_alt(
            request,
            request.current_account_id,
            engine.cfg.policy.alternate_route_prob,
            engine.rng,
        )
    outcome: AcquireOutcome | None = None
    try:
        outcome = denied or _acquire_routed(acq, request, prefer, attempts)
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


def _step_once(
    acq: _AcquireCtx,
    sid: str,
    step: _Step,
    req: AcquireRequest,
    attempts: list[dict[str, Any]],
) -> _Step | AcquireOutcome:
    engine, program = acq.engine, acq.engine.snapshots.program
    with engine.lock:
        client = _admit_client_locked(acq)
        if isinstance(client, AcquireOutcome):
            picked = None
        else:
            params = engine.cfg.policy
            pool = snapshot_locked(
                engine,
                engine.now(),
                exclude_lease=(acq.client_name, acq.lease_id),
                include_cooldowns=True,
                provider=req.provider,
            )
            sel = select_account(req, pool, params=params, rng=engine.rng)
            read = (
                None
                if sel.account_id is None
                else engine.account_read_locked(sel.account_id)
            )
            picked = (params, pool, sel, read)
    if isinstance(client, AcquireOutcome):
        return _denied(program, sid, client)
    assert picked is not None
    params, pool, sel, read = picked
    if sel.account_id is None or read is None:
        raw = _ask(
            program,
            "failover_no_candidate",
            sid,
            sel.no_account_reason or "",
            _wait(sel.retry_after_s),
        )
        raw_eff, sep, rest = raw.partition("\t")
        if not sep:
            raise ProgramError(f"unexpected failover_no_candidate reply: {raw}")
        eff = cast(NoAccountReason, raw_eff) if raw_eff else None
        sel_eff = replace(sel, no_account_reason=eff)
        attempts.append(
            build_selection_attempt(
                req, pool, sel_eff, params=params, issue_failed_ids=step.issue_failed
            )
        )
        stop = AcquireOutcome(
            False, no_account_reason=eff, retry_after_s=sel.retry_after_s
        )
        return _decode(rest, stop)
    read, cred = read.issue(engine, LeaseContext())
    if isinstance(cred, str):
        marked = "1" if read.mark_failure(engine, cred) else "0"
        fail_key = "issue_failed"
        reply = _ask(
            program, "failover_issue_failed", sid, json.dumps(sel.account_id), marked
        )
    else:
        outcome = _commit_lease(acq, req, (read, sel.reason), cred)
        if outcome is not None:
            attempts.append(
                build_selection_attempt(
                    req, pool, sel, params=params, issue_failed_ids=step.issue_failed
                )
            )
            if not outcome.ok:
                return _denied(program, sid, outcome)
            if _ask(program, "failover_committed", sid) != "win":
                raise ProgramError("unexpected failover_committed reply")
            return outcome
        fail_key = "commit_failed"
        reply = _ask(program, "failover_commit_failed", sid)
    attempts.append(
        {
            "provider": req.provider,
            "account_id": sel.account_id,
            "reason": sel.reason,
            fail_key: True,
        }
    )
    return _decode(reply, _STOP)


def _acquire_routed(
    acq: _AcquireCtx,
    request: AcquireRequest,
    prefer_alt: bool,
    attempts: list[dict[str, Any]],
) -> AcquireOutcome:
    program, sticky = acq.engine.snapshots.program, request.current_account_id
    sid, prov, sticky_flag = _ask(
        program,
        "failover_start",
        request.provider,
        ",".join(request.alternate_providers),
        json.dumps(sticky) if sticky is not None else "",
        "1" if sticky is not None and sticky in request.exclude_account_ids else "0",
        "1" if prefer_alt else "0",
        str(acq.max_tries),
    ).split("\t")
    step = _Step(cast(Provider, prov), sticky_flag == "1")
    try:
        while True:
            req = replace(
                request,
                client_name=acq.client_name,
                provider=step.provider,
                alternate_providers=(),
                current_account_id=sticky if step.sticky_active else None,
                exclude_account_ids=request.exclude_account_ids | step.issue_failed,
            )
            res = _step_once(acq, sid, step, req, attempts)
            if isinstance(res, AcquireOutcome):
                return res
            step = res
    finally:
        with contextlib.suppress(ProgramError):
            _ask(program, "failover_close", sid)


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
