"""HTTP request parsing and JSON serialization helpers for `cliproxyclid`."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from ipaddress import ip_address
from typing import Any

from cliproxycli._validate import is_folder_name
from cliproxycli.config import HistoryConfig
from cliproxycli.daemon.quota_history import (
    DEFAULT_HISTORY_LIMIT,
    DEFAULT_HISTORY_WINDOW_S,
    MAX_HISTORY_LIMIT,
    HistoryQuery,
)
from cliproxycli.daemon.types import (
    AccountRuntimeStatus,
    AcquireOutcome,
    LeaseReport,
    SyncEntry,
    SyncItem,
)
from cliproxycli.model import (
    LANES,
    PROVIDERS,
    AcquireRequest,
    ClientRole,
    ClientSpec,
    ForcedSwitch,
    Lane,
    Lease,
    Provider,
    QuotaWindows,
    VisibilityScope,
    WindowUsage,
)
from cliproxycli.policy import evaluate_account
from cliproxycli.providers.base import IssuedCredential
from cliproxycli.reset_credits import (
    ConsumeResult,
    format_reset_credits,
    prune_expired_reset_credits,
)
from cliproxycli.tokens import validate_lease_id, validate_proxy_placeholder_payload

_PROVS_MAP: dict[str, Provider] = {p: p for p in PROVIDERS}
_LANES_MAP: dict[str, Lane] = {ln: ln for ln in LANES}
_HOST_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*\.?$"
)


def bearer_key(auth_header: str | None) -> str | None:
    """Extract the secret token from an `Authorization: Bearer <key>` header."""
    if not auth_header:
        return None
    parts = auth_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1]


def json_obj(body: bytes) -> dict[str, Any]:
    """Decode a UTF-8 JSON object body, defaulting empty bytes to `{}`."""
    try:
        obj = json.loads(body or b"{}")
    except (ValueError, RecursionError) as err:
        raise ValueError("body must be valid JSON") from err
    if not isinstance(obj, dict):
        raise ValueError("body must be a JSON object")
    return obj


def parse_acquire(client_name: str, body: bytes) -> tuple[str, AcquireRequest]:
    """Validate a `/v1/leases/acquire` JSON body into `(lease_id, request)`."""
    doc = json_obj(body)
    lease_id = validate_lease_id(_req_str(doc, "lease_id"))
    prov = _PROVS_MAP.get(_req_str(doc, "provider"))
    lane = _LANES_MAP.get(_req_str(doc, "lane"))
    if prov is None or lane is None:
        raise ValueError("invalid provider or lane")
    alts = _opt_providers(doc, "alternate_providers", primary=prov)
    raw_seq = doc.get("request_seq", 0)
    if (
        not isinstance(raw_seq, int)
        or isinstance(raw_seq, bool)
        or raw_seq < 0
        or raw_seq >= (1 << 64)
    ):
        raise ValueError("request_seq must be an unsigned 64-bit integer")
    req = AcquireRequest(
        provider=prov,
        lane=lane,
        client_name=client_name,
        cwd=_opt_str(doc, "cwd"),
        model=_opt_str(doc, "model"),
        current_account_id=_opt_str(doc, "current_account_id"),
        exclude_account_ids=frozenset(_opt_str_list(doc, "exclude_account_ids")),
        alternate_providers=alts,
        request_seq=raw_seq,
    )
    return lease_id, req


def format_credential(cred: IssuedCredential) -> dict[str, Any]:
    """Serialize `IssuedCredential` for clients (never emits `access_token`)."""
    validate_proxy_placeholder_payload(
        cred.provider, cred.payload, secret_token=cred.access_token
    )
    out: dict[str, Any] = {
        "provider": cred.provider,
        "account_id": cred.account_id,
        "payload": cred.payload,
        "sha": cred.sha,
        "expires_at": cred.expires_at,
        "email": cred.email,
        "org": cred.org,
    }
    if cred.chatgpt_account_id is not None:
        out["chatgpt_account_id"] = cred.chatgpt_account_id
    if cred.machine_ids:
        out["machine_ids"] = dict(cred.machine_ids)
    return out


def resolve_proxy_host(bound_host: str, fallback_host: str | None = None) -> str | None:
    """Resolve advertised proxy host, substituting `fallback_host` for wildcard."""
    try:
        bound_ip = ip_address(bound_host)
    except ValueError:
        return bound_host or None
    if not bound_ip.is_unspecified:
        return bound_host
    cand = (fallback_host or "").strip()
    if cand.startswith("[") and cand.endswith("]"):
        cand = cand[1:-1]
    if not cand or not cand.isascii():
        return None
    try:
        fb_ip = ip_address(cand)
    except ValueError:
        return (
            cand if _HOST_RE.fullmatch(cand) is not None and len(cand) <= 253 else None
        )
    if fb_ip.is_unspecified or bound_ip.version != fb_ip.version:
        return None
    return str(fb_ip)


def format_acquire(
    out: AcquireOutcome,
    *,
    proxy_address: tuple[str, int] | None = None,
    request_host: str | None = None,
    ca_cert_path: str | None = None,
    ca_pem: str | None = None,
) -> tuple[int, dict[str, Any]]:
    """Serialize an `AcquireOutcome` into `(http_status, json_payload)`."""
    if not out.ok or out.lease is None or out.credential is None:
        return 503, {
            "error": out.error or "no_available_account",
            "reason": out.no_account_reason,
            "retry_after_s": out.retry_after_s,
        }
    lease, cred = out.lease, out.credential
    if cred.provider != lease.provider or out.proxy_credential is None:
        raise ValueError("refusing to serialize mismatched credential for lease")
    pcred = out.proxy_credential
    proxy_info: dict[str, Any] = {
        "username": pcred.username,
        "password": pcred.password,
        "ca_cert_path": ca_cert_path,
        "ca_pem": ca_pem,
    }
    if proxy_address is not None:
        host, port = proxy_address
        adv_host = resolve_proxy_host(host, request_host)
        proxy_info["port"] = port
        if adv_host is not None:
            proxy_info["host"] = adv_host
            proxy_info["url"] = pcred.proxy_url(adv_host, port)
    body: dict[str, Any] = {
        "lease_id": lease.lease_id,
        "lease_epoch": lease.lease_epoch,
        "lease_token": out.lease_token,
        "provider": lease.provider,
        "account_id": lease.account_id,
        "lane": lease.lane,
        "issued_at": lease.issued_at,
        "expires_at": lease.expires_at,
        "selection_reason": out.selection_reason,
        "credential": format_credential(cred),
        "proxy": proxy_info,
    }
    return 200, body


def parse_sync_items(body: bytes) -> list[SyncItem]:
    """Validate a `/v1/leases/sync` JSON body into `SyncItem` entries."""
    doc = json_obj(body)
    raw_items = doc.get("leases", [])
    if not isinstance(raw_items, list):
        raise ValueError("leases must be a list")
    items: list[SyncItem] = []
    for entry in raw_items:
        if not isinstance(entry, dict):
            raise ValueError("sync entry must be an object")
        items.append(
            SyncItem(
                lease_token=_req_str(entry, "lease_token"),
                model=_opt_str(entry, "model"),
                cwd=_opt_str(entry, "cwd"),
            )
        )
    return items


def format_sync_entry(entry: SyncEntry) -> dict[str, Any]:
    """Serialize one `SyncEntry` for `/v1/leases/sync` responses."""
    sw = entry.forced_switch
    return {
        "status": entry.status,
        "lease_id": entry.lease_id,
        "lease_epoch": entry.lease_epoch,
        "account_id": entry.lease.account_id if entry.lease else None,
        "provider": entry.lease.provider if entry.lease else None,
        "expires_at": entry.lease.expires_at if entry.lease else None,
        "reason": sw.reason if sw else None,
        "deadline_at": sw.deadline_at if sw else None,
        "error": entry.error,
    }


def req_epoch(doc: dict[str, Any]) -> int:
    """Validate and return a non-negative integer `lease_epoch` from `doc`."""
    val = doc.get("lease_epoch")
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    raise ValueError("lease_epoch must be a non-negative integer")


def parse_report(raw: Any) -> LeaseReport:
    """Validate a runner report dict into a `LeaseReport`."""
    if not isinstance(raw, dict):
        raise ValueError("report must be an object")
    return LeaseReport(
        error_kind=_opt_str(raw, "error_kind"),
        rate_limit_reset_at=_opt_num(raw, "rate_limit_reset_at"),
        five_hour=_parse_window(raw.get("five_hour"), "five_hour"),
        seven_day=_parse_window(raw.get("seven_day"), "seven_day"),
        family=_opt_str(raw, "family"),
    )


def format_switch(sw: ForcedSwitch) -> dict[str, Any]:
    """Serialize one `ForcedSwitch` for release/report/reload responses."""
    return {
        "client_name": sw.client_name,
        "lease_id": sw.lease_id,
        "lease_epoch": sw.lease_epoch,
        "account_id": sw.account_id,
        "reason": sw.reason,
        "deadline_at": sw.deadline_at,
    }


@dataclass(frozen=True, slots=True)
class UsageResponseMeta:
    """Pool identity and caller visibility scope for usage and history responses."""

    pool_id: str
    visibility_scope: VisibilityScope
    client_role: ClientRole | None = None


def format_usage_statuses(
    statuses: Sequence[AccountRuntimeStatus],
    now: float,
    *,
    meta: UsageResponseMeta,
) -> dict[str, Any]:
    """Serialize pre-filtered `AccountRuntimeStatus` entries for `/v1/usage`."""
    payload: dict[str, Any] = {
        "now": now,
        "pool_id": meta.pool_id,
        "visibility_scope": meta.visibility_scope,
        "accounts": [_format_account_status(st, now) for st in statuses],
    }
    if meta.client_role is not None:
        payload["client_role"] = meta.client_role
    return payload


def format_lease(lease: Lease) -> dict[str, Any]:
    """Serialize one active `Lease` for management inspection."""
    return {
        "client_name": lease.client_name,
        "lease_id": lease.lease_id,
        "provider": lease.provider,
        "account_id": lease.account_id,
        "lane": lease.lane,
        "lease_epoch": lease.lease_epoch,
        "issued_at": lease.issued_at,
        "expires_at": lease.expires_at,
        "model": lease.model,
        "cwd": lease.cwd,
    }


def format_client_status(
    spec: ClientSpec, *, active_leases: int, active_connections: int
) -> dict[str, Any]:
    """Serialize a secret-free client policy and runtime usage entry."""
    return {
        "name": spec.name,
        "role": spec.role,
        "allowed_providers": sorted(spec.allowed_providers),
        "allowed_groups": sorted(spec.allowed_groups),
        "max_requests_per_minute": spec.max_requests_per_minute,
        "max_concurrent_leases": spec.max_concurrent_leases,
        "max_concurrent_connections": spec.max_concurrent_connections,
        "active_leases": active_leases,
        "active_connections": active_connections,
    }


def _account_availability(status: AccountRuntimeStatus, now: float) -> str:
    spec, snap = status.spec, status.snapshot
    if spec.disabled:
        return "disabled"
    if status.cooldown_until is not None and status.cooldown_until > now:
        return "limited"
    cand = evaluate_account(spec, snap, None, now, strict_leave=spec.leave_when_used_up)
    if cand.quota_status == "unhealthy":
        return "unhealthy"
    if cand.quota_status in ("rate_limited", "exhausted"):
        return "limited"
    if (
        spec.max_concurrent_leases is not None
        and status.active_leases >= spec.max_concurrent_leases
    ):
        return "limited"
    return "unread" if cand.quota_status == "unread" else "available"


def _format_account_status(status: AccountRuntimeStatus, now: float) -> dict[str, Any]:
    spec, snap = status.spec, status.snapshot
    return {
        "id": spec.id,
        "provider": spec.provider,
        "display_label": status.display_label,
        "groups": sorted(spec.groups),
        "disabled": spec.disabled,
        "backup": spec.backup,
        "weight_5h": spec.weight_5h,
        "weight_7d": spec.weight_7d,
        "health": snap.health,
        "availability": _account_availability(status, now),
        "read_at": snap.read_at,
        "active_load": status.active_load,
        "active_leases": status.active_leases,
        "cooldown_until": status.cooldown_until,
        "remaining_floor_5h": spec.floor_5h.to_dict(),
        "remaining_floor_7d": spec.floor_7d.to_dict(),
        "leave_when_used_up": spec.leave_when_used_up,
        "email": status.meta.email,
        "org": status.meta.org,
        "plan": status.meta.plan,
        "reset_credits": format_reset_credits(
            prune_expired_reset_credits(status.meta.reset_credits, now)
        ),
        "windows": _format_windows(snap.windows),
        "families": {fam: _format_windows(qw) for fam, qw in snap.families.items()},
        "limited_until": snap.limited_until,
        "family_limited_until": dict(snap.family_limited_until),
        "error_detail": snap.error_detail,
    }


def _format_windows(qw: QuotaWindows) -> dict[str, Any]:
    return {
        "five_hour": _format_window(qw.five_hour),
        "seven_day": _format_window(qw.seven_day),
    }


def _format_window(win: WindowUsage | None) -> dict[str, Any] | None:
    if win is None:
        return None
    return {"used_fraction": win.used_fraction, "reset_at": win.reset_at}


_HISTORY_QUERY_KEYS = frozenset(
    {"since", "until", "provider", "account_id", "step_s", "limit"}
)


def parse_history_query(params: Mapping[str, str], now: float) -> HistoryQuery:
    """Validate URL query parameters for quota history read endpoints."""
    unknown = set(params) - _HISTORY_QUERY_KEYS
    if unknown:
        raise ValueError(f"unknown query parameters: {sorted(unknown)}")
    until = _query_float(params, "until", now)
    since = _query_float(params, "since", until - DEFAULT_HISTORY_WINDOW_S)
    if until < since:
        raise ValueError("until must be >= since")
    prov: Provider | None = None
    if "provider" in params and params["provider"] != "":
        prov = _PROVS_MAP.get(params["provider"])
        if prov is None:
            raise ValueError("invalid provider")
    aid = params.get("account_id") or None
    if aid is not None and not is_folder_name(aid):
        raise ValueError("invalid account_id")
    step_s = _query_float(params, "step_s", 0.0)
    if step_s < 0.0:
        raise ValueError("step_s must be >= 0")
    limit = _query_int(params, "limit", DEFAULT_HISTORY_LIMIT)
    if not 1 <= limit <= MAX_HISTORY_LIMIT:
        raise ValueError(f"limit must be in [1, {MAX_HISTORY_LIMIT:d}]")
    return HistoryQuery(
        since=since,
        until=until,
        provider=prov,
        account_id=aid,
        step_s=step_s,
        limit=limit,
    )


def format_history_response(
    now: float,
    query: HistoryQuery,
    cfg: HistoryConfig,
    result: tuple[Sequence[Mapping[str, Any]], bool],
    *,
    meta: UsageResponseMeta,
) -> dict[str, Any]:
    """Serialize secret-free quota history response payload."""
    points, truncated = result
    return {
        "now": now,
        "pool_id": meta.pool_id,
        "visibility_scope": meta.visibility_scope,
        "since": query.since,
        "until": query.until,
        "interval_s": cfg.interval_s,
        "retention_days": cfg.retention_days,
        "truncated": truncated,
        "points": list(points),
    }


def parse_consume_credit(body: bytes) -> str | None:
    """Validate optional `{credit_id?: string | null}` consume request body."""
    doc = json_obj(body)
    unknown = set(doc) - {"credit_id"}
    if unknown:
        raise ValueError(f"unknown keys: {sorted(unknown)}")
    raw = doc.get("credit_id")
    if raw is None:
        return None
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    raise ValueError("credit_id must be a non-empty string")


def format_consume_result(res: ConsumeResult) -> tuple[int, dict[str, Any]]:
    """Serialize `ConsumeResult` into `(http_status, json_payload)`."""
    if not res.ok:
        payload: dict[str, Any] = {"error": res.error}
        if res.retryable:
            payload["retryable"] = True
        return res.http_status, payload
    return 200, {
        "status": "ok",
        "account_id": res.account_id,
        "provider": res.provider,
        "outcome": res.outcome,
        "credit_id": res.credit_id,
        "refreshed": res.refreshed,
        "reset_credits": format_reset_credits(res.reset_credits),
    }


def _query_float(params: Mapping[str, str], key: str, default: float) -> float:
    raw = params.get(key, "")
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError as err:
        raise ValueError(f"{key} must be a finite number") from err
    if not math.isfinite(val):
        raise ValueError(f"{key} must be a finite number")
    return val


def _query_int(params: Mapping[str, str], key: str, default: int) -> int:
    raw = params.get(key, "").strip()
    if not raw:
        return default
    if not raw.isascii() or not (
        raw.isdigit() or (raw[0] == "-" and raw[1:].isdigit())
    ):
        raise ValueError(f"{key} must be an integer")
    return int(raw)


def _req_str(doc: dict[str, Any], key: str) -> str:
    val = doc.get(key)
    if isinstance(val, str) and val:
        return val
    raise ValueError(f"{key} must be a non-empty string")


def _opt_str(doc: dict[str, Any], key: str) -> str | None:
    val = doc.get(key)
    if val is None:
        return None
    if isinstance(val, str):
        return val or None
    raise ValueError(f"{key} must be a string")


def _opt_str_list(doc: dict[str, Any], key: str) -> list[str]:
    val = doc.get(key)
    if val is None:
        return []
    if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
        raise ValueError(f"{key} must be a list of strings")
    return val


def _opt_providers(
    doc: dict[str, Any], key: str, *, primary: Provider
) -> tuple[Provider, ...]:
    raw = _opt_str_list(doc, key)
    out: list[Provider] = []
    for item in raw:
        prov = _PROVS_MAP.get(item)
        if prov is None:
            raise ValueError(f"{key} contains invalid provider")
        if prov != primary and prov not in out:
            out.append(prov)
    return tuple(out)


def _opt_num(doc: dict[str, Any], key: str) -> float | None:
    val = doc.get(key)
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            fval = float(val)
        except OverflowError:
            fval = math.inf
        if math.isfinite(fval):
            return fval
    raise ValueError(f"{key} must be a finite number")


def _parse_window(raw: Any, name: str) -> WindowUsage | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{name} must be an object")
    used = _opt_num(raw, "used_fraction")
    if used is None or not 0.0 <= used <= 1.0:
        raise ValueError(f"{name}.used_fraction must be in [0, 1]")
    return WindowUsage(used, _opt_num(raw, "reset_at"))
