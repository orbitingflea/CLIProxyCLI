"""Pure usage normalization and proxy placeholder builders."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from cliproxycli._validate import finite, iso_time
from cliproxycli.model import (
    AccountHealth,
    QuotaWindows,
    UsageSnapshot,
    WindowUsage,
    resolve_quota_family,
)
from cliproxycli.tokens import (
    PLACEHOLDER_AGY_ACCESS_TOKEN,
    PLACEHOLDER_AGY_REFRESH_TOKEN,
    PLACEHOLDER_CLAUDE_ACCESS_TOKEN,
    PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
    PLACEHOLDER_CODEX_REFRESH_TOKEN,
    PLACEHOLDER_TTL_S,
    build_placeholder_codex_jwt,
    strip_secret_keys,
)

WEEK_S = 7 * 86400.0
DEFAULT_CLAUDE_SCOPES: tuple[str, ...] = (
    "user:inference",
    "user:profile",
    "user:sessions:claude_code",
)
DEFAULT_AGY_AUTH_METHOD = "consumer"
_CLAUDE_PLACEHOLDER_META_KEYS: tuple[str, ...] = (
    "subscriptionType",
    "rateLimitTier",
)


@dataclass(frozen=True, slots=True)
class AgyBucket:
    """One parsed quota bucket from `agy -p /usage --output-format json`."""

    family: str
    id: str
    window: str
    remaining_fraction: float
    reset_time: str | None
    disabled: bool = False


@dataclass(frozen=True, slots=True)
class AgyUsage:
    """Parsed `agy` usage snapshot with bucket list, plan, and read timestamp."""

    buckets: tuple[AgyBucket, ...]
    read_at: float
    plan: str | None = None


def str_field(obj: Any, key: str) -> str | None:
    """Return `obj[key]` if `obj` is a dict containing a non-empty string there."""
    if not isinstance(obj, dict):
        return None
    val = obj.get(key)
    return val if isinstance(val, str) and val else None


def quota_window(used: float, reset_at: float | None) -> WindowUsage:
    """Return a window with `used` kept in [0, 1]."""
    return WindowUsage(max(0.0, min(1.0, used)), reset_at)


def normalize_claude_usage(
    account_id: str, reply: Mapping[str, Any], read_at: float
) -> UsageSnapshot:
    """Normalize a Claude `get_usage` reply into a `UsageSnapshot`."""
    limits = reply.get("rate_limits") if reply.get("rate_limits_available") else None
    if not isinstance(limits, dict):
        return UsageSnapshot(account_id, "claude", "unknown", read_at)
    w5 = _pct_window(limits.get("five_hour"))
    w7 = _pct_window(limits.get("seven_day"))
    families = _claude_scoped_families(limits.get("model_scoped"), read_at)
    return UsageSnapshot(
        account_id,
        "claude",
        "healthy" if w5 or w7 or families else "unknown",
        read_at,
        QuotaWindows(w5, w7),
        MappingProxyType(families),
    )


def codex_limits(reply: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Return the Codex limits object of an `account/rateLimits/read` reply."""
    by_id = reply.get("rateLimitsByLimitId")
    limits = by_id.get("codex") if isinstance(by_id, Mapping) else None
    if not isinstance(limits, Mapping):
        limits = reply.get("rateLimits")
    return limits if isinstance(limits, Mapping) else None


def normalize_codex_usage(
    account_id: str, reply: Mapping[str, Any], read_at: float
) -> UsageSnapshot:
    """Normalize a Codex `account/rateLimits/read` reply into a `UsageSnapshot`."""
    limits = codex_limits(reply)
    if limits is None or (limits.get("limitId") or "codex") != "codex":
        return UsageSnapshot(account_id, "codex", "unknown", read_at)
    w5: WindowUsage | None = None
    w7: WindowUsage | None = None
    for key, default_weekly in (("primary", False), ("secondary", True)):
        win = limits.get(key)
        if not isinstance(win, dict):
            continue
        pct = finite(win.get("usedPercent"))
        if pct is None:
            continue
        parsed = quota_window(pct / 100.0, finite(win.get("resetsAt")))
        mins = finite(win.get("windowDurationMins"))
        is_weekly = mins * 60.0 >= WEEK_S if mins is not None else default_weekly
        if is_weekly:
            w7 = parsed
        else:
            w5 = parsed
    health: AccountHealth = "healthy" if w5 or w7 else "unknown"
    return UsageSnapshot(account_id, "codex", health, read_at, QuotaWindows(w5, w7))


def normalize_agy_usage(account_id: str, read: AgyUsage) -> UsageSnapshot:
    """Normalize an `AgyUsage` read into a family-keyed `UsageSnapshot`."""
    by_fam: dict[str, dict[str, WindowUsage]] = {}
    for bucket in read.buckets:
        if bucket.window not in ("5h", "weekly"):
            continue
        fam = _agy_bucket_family(bucket.id, bucket.window, bucket.family)
        if bucket.disabled:
            by_fam.setdefault(fam, {})[bucket.window] = WindowUsage(1.0, None)
            continue
        by_fam.setdefault(fam, {})[bucket.window] = quota_window(
            1.0 - bucket.remaining_fraction, iso_time(bucket.reset_time)
        )
    families = {
        fam: QuotaWindows(ws.get("5h"), ws.get("weekly")) for fam, ws in by_fam.items()
    }
    return UsageSnapshot(
        account_id,
        "agy",
        "healthy" if families else "unknown",
        read.read_at,
        QuotaWindows(),
        MappingProxyType(families),
    )


def parse_agy_bucket(family: Any, raw: Any) -> AgyBucket:
    """Validate and parse one raw bucket object from `agy` JSON output."""
    if not isinstance(raw, dict):
        raise ValueError("malformed bucket")
    frac = finite(raw.get("remaining_fraction"))
    if (
        not isinstance(family, str)
        or not isinstance(raw.get("id"), str)
        or not isinstance(raw.get("window"), str)
        or frac is None
        or not 0.0 <= frac <= 1.0
        or not isinstance(raw.get("reset_time"), (str, type(None)))
    ):
        raise ValueError("malformed bucket")
    return AgyBucket(
        family=family,
        id=raw["id"],
        window=raw["window"],
        remaining_fraction=frac,
        reset_time=raw.get("reset_time"),
        disabled=raw.get("disabled") is True,
    )


def _claude_placeholder_scopes(oauth: Mapping[str, Any] | None) -> list[str]:
    raw = oauth.get("scopes") if oauth is not None else None
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        scopes = [item for item in raw if isinstance(item, str) and item.strip()]
        if scopes:
            return scopes
    return list(DEFAULT_CLAUDE_SCOPES)


def build_claude_placeholder_payload(
    oauth_account: Mapping[str, Any] | None,
    *,
    now: float,
    oauth: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a secret-free Claude proxy-mode credential payload."""
    acct_copy = (strip_secret_keys(oauth_account) if oauth_account else None) or None
    creds: dict[str, Any] = {
        "accessToken": PLACEHOLDER_CLAUDE_ACCESS_TOKEN,
        "refreshToken": PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
        "expiresAt": int((now + PLACEHOLDER_TTL_S) * 1000),
        "scopes": _claude_placeholder_scopes(oauth),
    }
    if oauth is not None:
        for key in _CLAUDE_PLACEHOLDER_META_KEYS:
            val = oauth.get(key)
            if isinstance(val, str) and val:
                creds[key] = val
    return {
        "credentials": creds,
        "oauth_account": acct_copy,
    }


def build_codex_placeholder_payload(
    *,
    chatgpt_account_id: str | None,
    email: str | None,
    now: float,
) -> dict[str, Any]:
    """Build a secret-free Codex proxy-mode `auth.json` payload with non-secret IDs."""
    jwt = build_placeholder_codex_jwt(
        now=now, chatgpt_account_id=chatgpt_account_id, account_email=email
    )
    tokens: dict[str, Any] = {
        "access_token": jwt,
        "id_token": jwt,
        "refresh_token": PLACEHOLDER_CODEX_REFRESH_TOKEN,
    }
    if chatgpt_account_id:
        tokens["account_id"] = chatgpt_account_id
    return {
        "auth_mode": "chatgpt",
        "OPENAI_API_KEY": None,
        "tokens": tokens,
    }


def build_agy_placeholder_payload(
    *,
    email: str | None,
    now: float,
    auth_method: str | None = None,
) -> dict[str, Any]:
    """Build a secret-free Agy proxy-mode token payload."""
    expiry = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + PLACEHOLDER_TTL_S))
    method = (
        auth_method.strip()
        if isinstance(auth_method, str) and auth_method.strip()
        else DEFAULT_AGY_AUTH_METHOD
    )
    doc: dict[str, Any] = {
        "token": {
            "access_token": PLACEHOLDER_AGY_ACCESS_TOKEN,
            "refresh_token": PLACEHOLDER_AGY_REFRESH_TOKEN,
            "token_type": "Bearer",
            "expiry": expiry,
        },
        "auth_method": method,
    }
    if email:
        doc["id_token_email"] = email
    return doc


def _pct_window(raw: Any) -> WindowUsage | None:
    if not isinstance(raw, dict):
        return None
    util = finite(raw.get("utilization"))
    if util is None:
        return None
    return quota_window(util / 100.0, iso_time(raw.get("resets_at")))


def _claude_scoped_families(raw_limits: Any, read_at: float) -> dict[str, QuotaWindows]:
    if not isinstance(raw_limits, Sequence) or isinstance(raw_limits, (str, bytes)):
        return {}
    out: dict[str, QuotaWindows] = {}
    for entry in raw_limits:
        if not isinstance(entry, dict):
            continue
        name = str_field(entry, "display_name")
        win = _pct_window(entry)
        if not name or win is None or not (fam := name.strip().lower()):
            continue
        prev = out.get(fam)
        if (
            prev
            and prev.seven_day
            and prev.seven_day.headroom(1.0, read_at) < win.headroom(1.0, read_at)
        ):
            continue
        out[fam] = QuotaWindows(None, win)
    return out


def _agy_bucket_family(bid: str, window: str, group_name: str) -> str:
    suffix = "-" + window
    if bid.endswith(suffix) and len(bid) > len(suffix):
        return bid[: -len(suffix)].lower()
    return resolve_quota_family("agy", bid) or group_name.strip().lower() or "agy"
