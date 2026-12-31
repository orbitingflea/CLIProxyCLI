"""Pure domain models, parsers, and plan helpers for quota and reset credits."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from cliproxycli._validate import finite, iso_time

ConsumeOutcome = Literal["reset", "nothing_to_reset", "no_credit", "already_redeemed"]
ConsumeErrorCode = Literal[
    "invalid_credit_id",
    "claims_unavailable",
    "unknown_account",
    "unauthorized",
    "forbidden",
    "unsupported_provider",
    "claude_reset_credits_disabled",
    "cooldown",
    "busy",
    "rate_limited",
    "needs_login",
    "unconfirmed",
    "upstream_error",
]

CLAUDE_GRANT_ID_RE = re.compile(r"^[a-z0-9_-]{1,40}$")
CLAUDE_ORG_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_COMPLETE_TS_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$"
)

_CLAUDE_RESET_KINDS = {
    "session": (0, "5-hour reset", "Refills your 5-hour limit."),
    "weekly": (1, "Weekly reset", "Refills your weekly limit."),
    "fable": (
        2,
        "Fable reset",
        (
            "Refills your Fable allowance and gives back what Fable used on your "
            "weekly limit. It doesn't reset your whole week."
        ),
    ),
    "full": (3, "Full reset", "Refills your 5-hour and weekly limits."),
}


@dataclass(frozen=True, slots=True)
class ResetCreditOption:
    """One selectable reset-credit category or entry for an account."""

    credit_id: str
    kind: str
    label: str
    description: str
    available_count: int
    expires_at: float | None = None


@dataclass(frozen=True, slots=True)
class _CodexCredit:
    credit_id: str | None
    expires_at: float | None


@dataclass(frozen=True, slots=True)
class ResetCreditsSummary:
    """Normalized secret-free reset-credit balance for one pool account."""

    available_count: int
    next_expires_at: float | None = None
    next_credit_id: str | None = None
    options: tuple[ResetCreditOption, ...] = ()
    codex_credits: tuple[_CodexCredit, ...] = ()

    def after_claude_claim(
        self, grant: str, *, used: bool
    ) -> ResetCreditsSummary | None:
        """Drop one reset of `grant` if it was `used`, else the whole grant.

        A grant that is not in `options` changes nothing.
        """
        if all(o.credit_id != grant for o in self.options):
            return self
        remaining = tuple(
            (
                replace(o, available_count=o.available_count - 1)
                if o.credit_id == grant
                else o
            )
            for o in self.options
            if o.credit_id != grant or (used and o.available_count > 1)
        )
        return _claude_summary(remaining, self.next_credit_id) if remaining else None


@dataclass(frozen=True, slots=True)
class ConsumeResult:
    """Outcome of one click.

    `used_by` is the login that this click used a reset of. `request_id` is the
    request that used one, now or at an earlier click.
    """

    ok: bool
    account_id: str
    provider: str | None = None
    outcome: ConsumeOutcome | None = None
    credit_id: str | None = None
    refreshed: bool = False
    reset_credits: ResetCreditsSummary | None = None
    error: ConsumeErrorCode | None = None
    retryable: bool = False
    http_status: int = 200
    used_by: str | None = None
    request_id: str | None = None


def _non_empty_str(val: Any) -> str | None:
    if isinstance(val, str):
        stripped = val.strip()
        return stripped or None
    return None


def _non_neg_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
        return val
    return None


def validate_claude_grant_id(value: str) -> bool:
    """Return whether `value` matches Claude Code's `grant_id` pattern."""
    return CLAUDE_GRANT_ID_RE.fullmatch(value) is not None


def validate_claude_org(value: str) -> bool:
    """Return whether `value` is a URL-safe Claude organization UUID/slug."""
    return CLAUDE_ORG_RE.fullmatch(value) is not None


def resolve_claude_plan(
    subscription_type: Any, rate_limit_tier: Any = None
) -> str | None:
    """Derive a clean Claude plan label from official CLI or login metadata."""
    sub = _non_empty_str(subscription_type)
    tier = _non_empty_str(rate_limit_tier)
    if sub is not None:
        low_sub = sub.lower()
        low_tier = tier.lower() if tier is not None else ""
        if low_sub == "max":
            if low_tier.endswith("_20x") or "max_20x" in low_tier:
                return "max_20x"
            if low_tier.endswith("_5x") or "max_5x" in low_tier:
                return "max_5x"
        return sub
    return tier


def resolve_codex_plan(usage_plan: Any, login_plan: Any = None) -> str | None:
    """Prefer backend `planType` (unless `'unknown'`) over cached JWT plan type."""
    u = _non_empty_str(usage_plan)
    if u is not None and u.lower() != "unknown":
        return u
    fb = _non_empty_str(login_plan)
    return fb if fb is not None else u


def resolve_agy_plan(usage_data: Any) -> str | None:
    """Extract Antigravity tier/plan from official `/usage` output."""
    if isinstance(usage_data, Mapping):
        for key in ("plan", "tier", "current_tier", "currentTier"):
            val = usage_data.get(key)
            if isinstance(val, Mapping):
                picked = _non_empty_str(val.get("name")) or _non_empty_str(
                    val.get("id")
                )
                if picked is not None:
                    return picked
            elif (picked := _non_empty_str(val)) is not None:
                return picked
    return None


def parse_codex_reset_credits(raw: Any) -> ResetCreditsSummary | None:
    """Parse Codex `account/rateLimits/read` `rateLimitResetCredits` summary."""
    if not isinstance(raw, Mapping):
        return None
    avail = _non_neg_int(raw.get("availableCount"))
    if avail is None:
        return None
    details = []
    raw_credits = raw.get("credits")
    if isinstance(raw_credits, Sequence) and not isinstance(raw_credits, (str, bytes)):
        for item in raw_credits:
            if not isinstance(item, Mapping) or item.get("status") != "available":
                continue
            exp = finite(item.get("expiresAt"))
            details.append(
                _CodexCredit(
                    _non_empty_str(item.get("id")), exp if exp and exp > 0 else None
                )
            )
    return _codex_summary(avail, tuple(details))


def _codex_summary(
    count: int, details: tuple[_CodexCredit, ...]
) -> ResetCreditsSummary:
    if count <= 0 or not details:
        return ResetCreditsSummary(available_count=max(count, 0))
    first = min(details, key=lambda c: c.expires_at or math.inf)
    return ResetCreditsSummary(
        available_count=count,
        next_expires_at=first.expires_at,
        next_credit_id=first.credit_id
        or next((c.credit_id for c in details if c.credit_id), None),
        codex_credits=details,
    )


def _claude_grant_kind(grant: Mapping[str, Any]) -> str:
    if grant.get("gives_back_weekly") is True:
        return "fable"
    gtype = grant.get("type")
    if gtype in ("session", "weekly", "full"):
        return str(gtype)
    clears = grant.get("clears")
    items = (
        list(clears)
        if isinstance(clears, Sequence) and not isinstance(clears, (str, bytes))
        else []
    )
    has_session = "five_hour" in items
    has_other = any(x != "five_hour" for x in items)
    if has_session and not has_other:
        return "session"
    if has_other and not has_session:
        return "weekly"
    return "full"


def _parse_live_claude_grant(raw: Any, now: float) -> ResetCreditOption | None:
    if not isinstance(raw, Mapping):
        return None
    gid = raw.get("id")
    left = _non_neg_int(raw.get("resets_left"))
    if (
        not isinstance(gid, str)
        or not validate_claude_grant_id(gid)
        or left is None
        or left <= 0
        or raw.get("paused") is True
        or raw.get("usable_now") is not True
    ):
        return None
    raw_ends = raw.get("ends_at")
    ends_at: float | None = None
    if raw_ends is not None:
        if isinstance(raw_ends, str) and _COMPLETE_TS_RE.fullmatch(raw_ends):
            ends_at = iso_time(raw_ends)
        if ends_at is None or ends_at <= now:
            return None
    kind = _claude_grant_kind(raw)
    _, label, description = _CLAUDE_RESET_KINDS[kind]
    return ResetCreditOption(gid, kind, label, description, left, ends_at)


def parse_claude_reset_credits(raw: Any, now: float) -> ResetCreditsSummary | None:
    """Parse Anthropic `cedar_ember` payload into a `ResetCreditsSummary`."""
    if not isinstance(raw, Mapping) or raw.get("eligible") is not True:
        return None
    raw_grants = raw.get("grants")
    options = []
    if isinstance(raw_grants, Sequence) and not isinstance(raw_grants, (str, bytes)):
        for item in raw_grants:
            if (option := _parse_live_claude_grant(item, now)) is not None:
                options.append(option)
    options.sort(
        key=lambda o: (_CLAUDE_RESET_KINDS[o.kind][0], o.expires_at or math.inf)
    )
    return _claude_summary(tuple(options), raw.get("next_grant_id"))


def _claude_summary(
    options: tuple[ResetCreditOption, ...], preferred: str | None
) -> ResetCreditsSummary:
    if not options:
        return ResetCreditsSummary(available_count=0)
    chosen = min(
        options, key=lambda o: (o.credit_id != preferred, o.expires_at or math.inf)
    )
    return ResetCreditsSummary(
        available_count=sum(o.available_count for o in options),
        next_expires_at=chosen.expires_at,
        next_credit_id=chosen.credit_id,
        options=options,
    )


def summary_has_expired(summary: ResetCreditsSummary | None, now: float) -> bool:
    """Return whether any grant or expiry in `summary` has passed at `now`."""
    if summary is None:
        return False
    if summary.next_expires_at is not None and summary.next_expires_at <= now:
        return True
    return any(
        opt.expires_at is not None and opt.expires_at <= now for opt in summary.options
    )


def prune_expired_reset_credits(
    summary: ResetCreditsSummary | None, now: float
) -> ResetCreditsSummary | None:
    """Drop expired grants/expiries from `summary` as of `now`."""
    if summary is None or not summary_has_expired(summary, now):
        return summary
    if summary.options:
        live = tuple(
            opt
            for opt in summary.options
            if opt.expires_at is None or opt.expires_at > now
        )
        return _claude_summary(live, summary.next_credit_id)
    details = tuple(
        c for c in summary.codex_credits if c.expires_at is None or c.expires_at > now
    )
    expired = len(summary.codex_credits) - len(details)
    return _codex_summary(summary.available_count - expired, details)


def format_reset_credits(summary: ResetCreditsSummary | None) -> dict[str, Any] | None:
    """Serialize `ResetCreditsSummary` into a JSON-safe dictionary."""
    if summary is None:
        return None
    return {
        "available_count": summary.available_count,
        "next_expires_at": summary.next_expires_at,
        "next_credit_id": summary.next_credit_id,
        "options": [asdict(opt) for opt in summary.options],
    }
