"""Core immutable domain models for the CLIProxyCLI scheduling engine."""

from __future__ import annotations

import math
import posixpath
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from sys import float_info
from types import MappingProxyType
from typing import Literal, NamedTuple

Provider = Literal["claude", "codex", "agy"]
Lane = Literal["long", "short", "call"]
ClientRole = Literal["runner", "usage", "admin"]
VisibilityScope = Literal["full", "scoped"]
AccountHealth = Literal["healthy", "unknown", "rate_limited", "needs_login", "error"]
SelectionReason = Literal[
    "keep_current", "selected", "selected_unread", "no_available_account"
]
NoAccountReason = Literal[
    "no_accounts",
    "all_disabled",
    "no_scoped_account",
    "all_unhealthy",
    "all_rate_limited",
    "all_exhausted",
    "concurrency_limited",
]
ForcedSwitchReason = Literal[
    "client_revoked",
    "account_removed",
    "account_disabled",
    "scope_changed",
    "needs_login",
    "account_error",
    "rate_limited",
    "cutoff_reached",
    "credential_expiring",
]

PROVIDERS: tuple[Provider, ...] = ("claude", "codex", "agy")
LANES: tuple[Lane, ...] = ("long", "short", "call")
LANE_WEIGHTS: Mapping[Lane, float] = MappingProxyType(
    {"long": 1.0, "short": 0.4, "call": 0.1}
)
DEFAULT_CUTOFF_5H = 0.97
DEFAULT_CUTOFF_7D = 0.99
DEFAULT_FLOOR_STEP = 0.2
FIVE_HOUR_S = 5 * 3600.0
SEVEN_DAY_S = 7 * 86400.0
_FLOOR_EPS = 1e-12

_EMPTY_FAMILIES: Mapping[str, QuotaWindows] = MappingProxyType({})
_EMPTY_FLOATS: Mapping[str, float] = MappingProxyType({})
_EMPTY_INTS: Mapping[str, int] = MappingProxyType({})
_NO_5H_CAP_RATIO = 4.0 / 3.0
_3P_PREFIXES = (
    "3p",
    "claude",
    "opus",
    "sonnet",
    "haiku",
    "gpt",
    "o1",
    "o3",
    "o4",
    "openai",
    "anthropic",
)
_CLAUDE_FAMILIES = ("opus", "sonnet", "haiku")


@dataclass(frozen=True, slots=True)
class RemainingFloor:
    """Stepped minimum remaining-quota floor from cycle start to reset."""

    start: float
    end: float
    step: float = DEFAULT_FLOOR_STEP
    margin: float = 0.0

    @classmethod
    def from_cutoff(cls, cutoff: float) -> RemainingFloor:
        """Build a flat floor equivalent to a static used-quota `cutoff`."""
        rem = 1.0 - cutoff
        return cls(start=rem, end=rem)

    def shifted(self, margin: float) -> RemainingFloor:
        """Return a stricter floor raised by `margin`."""
        return RemainingFloor(self.start, self.end, self.step, self.margin + margin)

    def min_remaining(
        self, reset_at: float | None, now: float, duration_s: float
    ) -> float:
        """Return the minimum remaining quota fraction required at `now`."""
        if self.start == self.end or reset_at is None or reset_at <= now:
            return self.start + self.margin
        rem_frac = min(1.0, (reset_at - now) / duration_s)
        linear = self.start * rem_frac
        if linear <= self.end + _FLOOR_EPS:
            return self.end + self.margin
        steps = math.floor((self.start - linear) / self.step + _FLOOR_EPS)
        return max(self.end, self.start - steps * self.step) + self.margin

    def headroom(self, win: WindowUsage, now: float, duration_s: float) -> float:
        """Return usable share of `1 - end` above this floor at `now`, in [0, 1]."""
        cap = 1.0 - (self.end + self.margin)
        if cap <= 0.0 or not math.isfinite(win.used_fraction):
            return 0.0
        used = (
            0.0
            if win.used_fraction <= 0.0
            or (win.reset_at is not None and win.reset_at <= now)
            else win.used_fraction
        )
        usable = 1.0 - (used + self.min_remaining(win.reset_at, now, duration_s))
        return 0.0 if usable <= _FLOOR_EPS else usable / cap

    def to_dict(self) -> dict[str, float]:
        """Serialize this floor into a JSON-safe dictionary."""
        if self.start == self.end:
            return {"start": self.start, "end": self.end}
        return {"start": self.start, "end": self.end, "step": self.step}


NEAR_CUTOFF = 0.02
DEFAULT_FLOOR_5H = RemainingFloor.from_cutoff(DEFAULT_CUTOFF_5H)
DEFAULT_FLOOR_7D = RemainingFloor.from_cutoff(DEFAULT_CUTOFF_7D)


@dataclass(frozen=True, slots=True)
class WindowUsage:
    """One normalized quota window with used fraction in [0, 1] and reset time."""

    used_fraction: float
    reset_at: float | None = None

    def headroom(self, cutoff: float, now: float) -> float:
        """Return remaining fraction of `cutoff` left at `now`, in [0.0, 1.0]."""
        return RemainingFloor.from_cutoff(cutoff).headroom(self, now, 1.0)


@dataclass(frozen=True, slots=True)
class QuotaWindows:
    """Normalized 5-hour and 7-day usage windows for one account or family."""

    five_hour: WindowUsage | None = None
    seven_day: WindowUsage | None = None


@dataclass(frozen=True, slots=True)
class UsageSnapshot:
    """In-memory normalized usage and health snapshot for one pool account."""

    account_id: str
    provider: Provider
    health: AccountHealth = "unknown"
    read_at: float | None = None
    windows: QuotaWindows = QuotaWindows()
    families: Mapping[str, QuotaWindows] = _EMPTY_FAMILIES
    limited_until: float | None = None
    family_limited_until: Mapping[str, float] = _EMPTY_FLOATS
    error_detail: str | None = None
    persistent_error: bool = False

    @property
    def shut_out(self) -> bool:
        """Whether the provider lets nobody use this account for now."""
        return self.health in ("needs_login", "error")

    def resolve_windows(
        self,
        family: str | None,
        now: float,
        floor_5h: RemainingFloor,
        floor_7d: RemainingFloor,
    ) -> tuple[WindowUsage | None, WindowUsage | None, float | None]:
        """Return the limiting windows, breaking cutoff ties by latest reset."""
        windows, limits = self._quota_scope(family)
        return (
            _worst_window((w.five_hour for w in windows), now, floor_5h, FIVE_HOUR_S),
            _worst_window((w.seven_day for w in windows), now, floor_7d, SEVEN_DAY_S),
            max(
                (v for v in (self.limited_until, *limits) if v is not None),
                default=None,
            ),
        )

    def _quota_scope(
        self, family: str | None
    ) -> tuple[tuple[QuotaWindows, ...], Iterable[float]]:
        families, limits = self.families, self.family_limited_until
        if self.provider == "claude":
            if family is None:
                return (self.windows,), ()
            matched = (
                (families[family],)
                if family in families
                else tuple(w for k, w in families.items() if k and k in family)
            )
            return (self.windows, *matched), (
                v for k, v in limits.items() if k == family or (k and k in family)
            )
        if family is not None and (
            family in families
            or not families
            or self.windows.five_hour
            or self.windows.seven_day
        ):
            return (families.get(family, self.windows),), (
                (limits[family],) if family in limits else ()
            )
        return tuple(families.values()) or (self.windows,), limits.values()


@dataclass(frozen=True, slots=True)
class ClientSpec:
    """Secret-free access scope and rate/concurrency limits for one client."""

    name: str
    role: ClientRole = "runner"
    allowed_providers: frozenset[Provider] = frozenset()
    allowed_groups: frozenset[str] = frozenset()
    max_requests_per_minute: int | None = None
    max_concurrent_leases: int | None = None
    max_concurrent_connections: int | None = None

    def allows_provider(self, provider: Provider) -> bool:
        """Return whether this client may use `provider`."""
        return not self.allowed_providers or provider in self.allowed_providers

    def may_see(self, account: AccountSpec) -> bool:
        """Return whether `account` is one of the accounts open to this client."""
        return (
            self.allows_provider(account.provider)
            and (not self.allowed_groups or bool(account.groups & self.allowed_groups))
            and (not account.allowed_clients or self.name in account.allowed_clients)
        )

    def visibility_scope(self, accounts: Iterable[AccountSpec]) -> VisibilityScope:
        """Return `"full"` if this client can see all `accounts` unrestricted."""
        if (
            all(self.allows_provider(provider) for provider in PROVIDERS)
            and not self.allowed_groups
            and all(self.may_see(account) for account in accounts)
        ):
            return "full"
        return "scoped"

    def may_use(self, account: AccountSpec, cwd: str | None) -> bool:
        """Return whether this client may use `account` for work in `cwd`."""
        return self.may_see(account) and account.allows_cwd(cwd)


@dataclass(frozen=True, slots=True)
class AccountSpec:
    """Static scheduling and access-scope configuration for one pool account."""

    id: str
    provider: Provider
    slug: str = ""
    groups: frozenset[str] = frozenset()
    disabled: bool = False
    floor_5h: RemainingFloor = DEFAULT_FLOOR_5H
    floor_7d: RemainingFloor = DEFAULT_FLOOR_7D
    leave_when_used_up: bool = False
    allowed_clients: frozenset[str] = frozenset()
    allowed_cwd_prefixes: tuple[str, ...] = ()
    backup: int = 0
    weight_5h: float | None = None
    weight_7d: float = 1.0
    has_five_hour: bool = True
    has_seven_day: bool = True
    max_concurrent_leases: int | None = None
    max_concurrent_connections: int | None = None
    eff_w5: float = field(init=False, repr=False, compare=False)
    log_weight_5h: float = field(init=False, repr=False, compare=False)
    cwd_matchers: tuple[tuple[str, str], ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        matchers = tuple(
            (p, "/" if p == "/" else p + "/") for p in self.allowed_cwd_prefixes
        )
        object.__setattr__(self, "cwd_matchers", matchers)
        weight, ratio = (
            (self.weight_7d, _NO_5H_CAP_RATIO)
            if self.weight_5h is None and not self.has_five_hour
            else (self.weight_5h or 1.0, 1)
        )
        object.__setattr__(self, "eff_w5", min(weight * ratio, float_info.max))
        object.__setattr__(self, "log_weight_5h", math.log2(weight) + math.log2(ratio))

    @property
    def display_label(self) -> str:
        """Display label for this account, preferring `slug` over `id`."""
        return self.slug or self.id

    def allows_cwd(self, cwd: str | None) -> bool:
        """Return whether this account may be used for work in `cwd`."""
        if not self.cwd_matchers:
            return True
        norm = norm_path(cwd) if cwd else ""
        return any(norm == p or norm.startswith(s) for p, s in self.cwd_matchers)


@dataclass(frozen=True, slots=True)
class Lease:
    """In-memory active lease record indexed by `(client_name, lease_id)`."""

    client_name: str
    lease_id: str
    provider: Provider
    account_id: str
    lane: Lane
    lease_epoch: int
    issued_at: float
    expires_at: float
    model: str | None = None
    cwd: str | None = None

    @property
    def key(self) -> tuple[str, str]:
        """Stable lookup key `(client_name, lease_id)` for the lease table."""
        return (self.client_name, self.lease_id)


@dataclass(frozen=True, slots=True)
class PolicyParams:
    """Tuning parameters for the R6 dual-window smooth pace scheduling policy."""

    alpha_long: float = 2.5
    alpha_short: float = 2.0
    alpha_call: float = 1.5
    beta: float = 0.5
    theta5_long: float = 0.25
    theta7_long: float = 0.10
    theta5_short: float = 0.10
    min_weight5_ratio_long: float = 0.45
    min_weight5_ratio_short: float = 0.0
    min_tau7_hours: float = 6.0
    alternate_route_prob: float = 1.0


DEFAULT_PARAMS = PolicyParams()


@dataclass(frozen=True, slots=True)
class PoolSnapshot:
    """Immutable view of accounts, usage snapshots, load, and client scopes."""

    now: float
    accounts: Sequence[AccountSpec]
    snapshots: Mapping[str, UsageSnapshot]
    active_load: Mapping[str, float] = _EMPTY_FLOATS
    active_leases_by_account: Mapping[str, int] = _EMPTY_INTS
    active_leases_by_client: Mapping[str, int] = _EMPTY_INTS
    clients: Mapping[str, ClientSpec] | None = None


@dataclass(frozen=True, slots=True)
class AcquireRequest:
    """Inputs describing one account selection or renewal request."""

    provider: Provider
    lane: Lane
    client_name: str
    cwd: str | None = None
    model: str | None = None
    current_account_id: str | None = None
    exclude_account_ids: frozenset[str] = frozenset()
    alternate_providers: tuple[Provider, ...] = ()
    request_seq: int = 0


class Candidate(NamedTuple):
    """One account as the policy judges it for one request or lease.

    `h5` and `h7` are the usable shares above the floors, 1.0 without a window.
    """

    spec: AccountSpec
    health: AccountHealth
    quota_status: Literal[
        "eligible", "unread", "unhealthy", "rate_limited", "exhausted"
    ]
    five_hour: WindowUsage | None
    seven_day: WindowUsage | None
    h5: float
    h7: float
    floor_7d: RemainingFloor
    limited_until: float | None
    ready_at: float | None
    blocked: (
        Literal["disabled", "excluded", "out_of_scope", "concurrency_limited"] | None
    ) = None

    @property
    def status(self) -> str:
        return self.blocked or self.quota_status

    @property
    def usable(self) -> bool:
        return self.blocked is None and self.quota_status in ("eligible", "unread")

    @property
    def failure(self) -> ForcedSwitchReason | None:
        """Why no lease may stay on this account, not even for its grace time."""
        if self.health == "needs_login":
            return "needs_login"
        if self.health == "error":
            return "account_error"
        return "rate_limited" if self.quota_status == "rate_limited" else None


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """Outcome of one R6 account selection call."""

    account_id: str | None
    reason: SelectionReason
    no_account_reason: NoAccountReason | None = None
    retry_after_s: float | None = None
    candidates: tuple[Candidate, ...] = field(default=(), repr=False, compare=False)


@dataclass(frozen=True, slots=True)
class ForcedSwitch:
    """One active lease that must be restarted or moved off its account."""

    client_name: str
    lease_id: str
    lease_epoch: int
    account_id: str
    reason: ForcedSwitchReason
    deadline_at: float | None = None


def resolve_quota_family(provider: Provider, model: str | None) -> str | None:
    """Map `(provider, model)` to a quota family key, or None if unspecified."""
    cleaned = "" if model is None else model.strip().lower()
    if not cleaned:
        return None
    if provider == "agy":
        if "gemini" in cleaned:
            return "gemini"
        return "3p" if cleaned.startswith(_3P_PREFIXES) else cleaned
    if provider == "claude":
        return next((fam for fam in _CLAUDE_FAMILIES if fam in cleaned), cleaned)
    return cleaned


def norm_path(path: str) -> str:
    """Normalize a POSIX path to one leading slash, as `os.getcwd` returns it."""
    return posixpath.normpath(path).replace("//", "/")


def _worst_window(
    wins: Iterable[WindowUsage | None],
    now: float,
    floor: RemainingFloor,
    duration_s: float,
) -> WindowUsage | None:
    def priority(w: WindowUsage) -> tuple[float, float]:
        reset = w.reset_at
        return -floor.headroom(w, now, duration_s), (
            reset if reset is not None else math.inf
        )

    return max((w for w in wins if w is not None), key=priority, default=None)


def hours_until(reset_at: float | None, now: float) -> float | None:
    return (
        (reset_at - now) * (1.0 / 3600.0)
        if reset_at is not None and reset_at > now
        else None
    )
