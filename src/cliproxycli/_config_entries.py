"""Account and client table validation helpers for CLIProxyCLI config."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Any

from cliproxycli._validate import (
    HOME_RULE,
    KEY_RULE,
    SLUG_RULE,
    StrRule,
    check,
    check_int,
    check_keys,
    check_list,
    check_num,
    check_pos_int,
    check_text,
    check_unique_strings,
    expand_home_path,
    is_folder_name,
    is_group_name,
    is_key,
    is_slug,
    is_str,
    is_table,
    need,
    opt_bool,
)
from cliproxycli.model import (
    DEFAULT_FLOOR_STEP,
    NEAR_CUTOFF,
    PROVIDERS,
    AccountSpec,
    ClientRole,
    ClientSpec,
    Provider,
    RemainingFloor,
    norm_path,
)

_PROVS_MAP: dict[str, Provider] = {p: p for p in PROVIDERS}
_ROLES_MAP: dict[str, ClientRole] = {
    "runner": "runner",
    "usage": "usage",
    "admin": "admin",
}
_PROVIDER_RULE = StrRule("'claude', 'codex', or 'agy'", _PROVS_MAP.__contains__)
_GROUP_RULE = StrRule(
    "a non-empty printable group name without ':' or whitespace", is_group_name
)
_CLIENT_NAME_RULE = StrRule("non-empty without ':'", lambda v: bool(v) and ":" not in v)
_CWD_RULE = StrRule("an absolute POSIX path", lambda v: v.startswith("/"), norm_path)

_ACCOUNT_KEYS = {
    "id",
    "provider",
    "home",
    "slug",
    "groups",
    "disabled",
    "cutoff_5h",
    "cutoff_7d",
    "remaining_floor_5h",
    "remaining_floor_7d",
    "leave_when_used_up",
    "allowed_clients",
    "allowed_cwd_prefixes",
    "backup",
    "weight_5h",
    "weight_7d",
    "has_five_hour",
    "has_seven_day",
    "max_concurrent_leases",
    "max_concurrent_connections",
}
_CLIENT_KEYS = {"key", *(f.name for f in fields(ClientSpec))}


@dataclass(frozen=True, slots=True)
class ClientConfig:
    """One authenticated API client paired with its secret bearer key."""

    spec: ClientSpec
    key: str = field(repr=False)

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def role(self) -> ClientRole:
        return self.spec.role


@dataclass(frozen=True, slots=True)
class AccountConfig:
    """One pool account's scheduling spec paired with its private home path."""

    spec: AccountSpec
    home: str


def parse_clients(raw: Any, *, management_key: str = "") -> tuple[ClientConfig, ...]:
    """Validate `[[clients]]` entries into immutable `ClientConfig` records."""
    check_list("config", "clients", raw, "a table", is_table)
    out: list[ClientConfig] = []
    names: set[str] = set()
    keys: dict[str, str] = {}
    for idx, item in enumerate(raw, 1):
        where = f"config: client #{idx:d}"
        check_keys(where, item, _CLIENT_KEYS)
        need(where, item, "name")
        need(where, item, "key")
        name = check_text(
            where, "name", item["name"], _CLIENT_NAME_RULE.rule, _CLIENT_NAME_RULE.ok
        )
        if name in names:
            raise ValueError(f"config: client name {name!r} is used twice")
        names.add(name)
        cwhere = f"config: client {name!r}"
        key = check_text(cwhere, "key", item["key"], KEY_RULE, is_key)
        if management_key and key == management_key:
            raise ValueError(f"{cwhere}: key must differ from [management].key")
        if key in keys:
            raise ValueError(f"{cwhere} shares a key with client {keys[key]!r}")
        keys[key] = name
        role = check_text(
            cwhere,
            "role",
            item.get("role", "runner"),
            "'runner', 'usage', or 'admin'",
            _ROLES_MAP.__contains__,
        )
        spec = ClientSpec(
            name=name,
            role=_ROLES_MAP[role],
            allowed_providers=frozenset(
                _PROVS_MAP[p]
                for p in _opt_str_list(
                    cwhere, item, "allowed_providers", _PROVIDER_RULE
                )
            ),
            allowed_groups=frozenset(
                _opt_str_list(cwhere, item, "allowed_groups", _GROUP_RULE)
            ),
            max_requests_per_minute=check_pos_int(
                cwhere, item, "max_requests_per_minute"
            ),
            max_concurrent_leases=check_pos_int(cwhere, item, "max_concurrent_leases"),
            max_concurrent_connections=check_pos_int(
                cwhere, item, "max_concurrent_connections"
            ),
        )
        out.append(ClientConfig(spec=spec, key=key))
    return tuple(out)


def parse_accounts(
    raw: Any, state_dir: str, def_c5: float, def_c7: float
) -> tuple[AccountConfig, ...]:
    """Validate `[[accounts]]` entries into immutable `AccountConfig` records."""
    check_list("config", "accounts", raw, "a table", is_table)
    out: list[AccountConfig] = []
    seen_ids: set[str] = set()
    seen_homes: set[str] = set()
    seen_labels: dict[Provider, set[str]] = {p: set() for p in PROVIDERS}
    for idx, item in enumerate(raw, 1):
        entry = _parse_one_account(idx, item, state_dir, def_c5, def_c7)
        aid, prov = entry.spec.id, entry.spec.provider
        if aid in seen_ids:
            raise ValueError(f"config: account id {aid!r} is used twice")
        seen_ids.add(aid)
        label = entry.spec.display_label
        if label in seen_labels[prov]:
            raise ValueError(
                f"config: account {aid!r}: display label {label!r} is reused"
            )
        seen_labels[prov].add(label)
        real_home = os.path.realpath(entry.home)
        if prov == "claude" and os.path.basename(real_home) == ".claude":
            raise ValueError(
                f"config: account {aid!r}: private home must not be named '.claude'"
            )
        if real_home in seen_homes:
            raise ValueError(
                f"config: account {aid!r}: home collides with another account"
            )
        seen_homes.add(real_home)
        out.append(entry)
    return tuple(out)


def _parse_one_account(
    idx: int,
    item: dict[str, Any],
    state_dir: str,
    def_c5: float,
    def_c7: float,
) -> AccountConfig:
    aid_raw = item.get("id")
    where = (
        f"config: account {aid_raw!r}"
        if is_str(aid_raw)
        else f"config: account #{idx:d}"
    )
    check_keys(where, item, _ACCOUNT_KEYS)
    need(where, item, "id")
    need(where, item, "provider")
    aid = check_text(where, "id", item["id"], "a folder name", is_folder_name)
    prov = check_text(
        where, "provider", item["provider"], _PROVIDER_RULE.rule, _PROVIDER_RULE.ok
    )
    home = _parse_home(where, item, os.path.join(state_dir, "accounts", aid, "home"))
    f5 = _parse_floor(where, item, "cutoff_5h", "remaining_floor_5h", def_c5)
    f7 = _parse_floor(where, item, "cutoff_7d", "remaining_floor_7d", def_c7)
    leave = opt_bool(where, item, "leave_when_used_up", False)
    if leave and (f5.end >= 1.0 - NEAR_CUTOFF or f7.end >= 1.0 - NEAR_CUTOFF):
        raise ValueError(
            f"{where}: cutoffs must be > {NEAR_CUTOFF:g} when leave_when_used_up"
        )
    spec = AccountSpec(
        id=aid,
        provider=_PROVS_MAP[prov],
        slug=_parse_slug(where, item),
        groups=frozenset(_opt_str_list(where, item, "groups", _GROUP_RULE)),
        disabled=opt_bool(where, item, "disabled", False),
        floor_5h=f5,
        floor_7d=f7,
        leave_when_used_up=leave,
        allowed_clients=frozenset(
            _opt_str_list(where, item, "allowed_clients", _CLIENT_NAME_RULE)
        ),
        allowed_cwd_prefixes=_opt_str_list(
            where, item, "allowed_cwd_prefixes", _CWD_RULE
        ),
        backup=check_int(
            where, "backup", item.get("backup", 0), ">= 0", lambda v: v >= 0
        ),
        weight_5h=_opt_weight(where, item, "weight_5h"),
        weight_7d=_opt_weight(where, item, "weight_7d") or 1.0,
        has_five_hour=opt_bool(where, item, "has_five_hour", True),
        has_seven_day=opt_bool(where, item, "has_seven_day", True),
        max_concurrent_leases=check_pos_int(where, item, "max_concurrent_leases"),
        max_concurrent_connections=check_pos_int(
            where, item, "max_concurrent_connections"
        ),
    )
    return AccountConfig(spec=spec, home=home)


def _parse_home(where: str, item: dict[str, Any], default: str) -> str:
    if "home" not in item:
        return expand_home_path(f"{where}: home (under state_dir)", default)
    home = check_text(where, "home", item["home"], HOME_RULE, bool)
    return expand_home_path(f"{where}: home", home)


def _parse_slug(where: str, item: dict[str, Any]) -> str:
    if "slug" not in item:
        return ""
    return check_text(where, "slug", item["slug"], SLUG_RULE, is_slug)


def _opt_str_list(
    where: str, item: dict[str, Any], key: str, rule: StrRule
) -> tuple[str, ...]:
    return check_unique_strings(where, key, item.get(key, []), rule)


def _opt_cutoff(where: str, item: dict[str, Any], key: str, default: float) -> float:
    if key not in item:
        return default
    return check_num(where, key, item[key], "> 0 and <= 1", lambda v: 0.0 < v <= 1.0)


def _opt_weight(where: str, item: dict[str, Any], key: str) -> float | None:
    if key not in item:
        return None
    return check_num(where, key, item[key], "> 0", lambda v: v > 0.0)


def _parse_floor(
    where: str, item: dict[str, Any], cut_key: str, floor_key: str, default: float
) -> RemainingFloor:
    if floor_key not in item:
        return RemainingFloor.from_cutoff(_opt_cutoff(where, item, cut_key, default))
    if cut_key in item:
        raise ValueError(f"{where}: cannot set both {cut_key} and {floor_key}")
    raw = item[floor_key]
    fwhere = f"{where}.{floor_key}"
    check(where, floor_key, raw, "a table", is_table)
    check_keys(fwhere, raw, {"start", "end", "step"})
    need(fwhere, raw, "start")
    need(fwhere, raw, "end")
    end = check_num(fwhere, "end", raw["end"], ">= 0 and < 1", lambda v: 0 <= v < 1)
    start = check_num(fwhere, "start", raw["start"], ">= end", lambda v: v >= end)
    step = _opt_cutoff(fwhere, raw, "step", DEFAULT_FLOOR_STEP)
    return RemainingFloor(start=start, end=end, step=step)
