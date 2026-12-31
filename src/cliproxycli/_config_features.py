"""Quota history and opt-in Claude reset-credit config sections."""

from __future__ import annotations

import os
from dataclasses import dataclass, fields
from typing import Any

from cliproxycli._validate import (
    DAY_S,
    SLUG_RULE,
    check,
    check_int,
    check_keys,
    check_num,
    check_text,
    is_email_key,
    is_group_name,
    is_slug,
    is_table,
    opt_bool,
)

DEFAULT_HISTORY_INTERVAL_S = 60.0
DEFAULT_HISTORY_RETENTION_DAYS = 14
MIN_HISTORY_INTERVAL_S = 10.0
MAX_HISTORY_INTERVAL_S = 3600.0
MIN_HISTORY_RETENTION_DAYS = 7
MAX_HISTORY_RETENTION_DAYS = 30

DEFAULT_CLAUDE_CREDITS_READ_INTERVAL_S = 6 * 3600.0
DEFAULT_CLAUDE_CREDITS_RETRY_INTERVAL_S = 1800.0


@dataclass(frozen=True, slots=True)
class HistoryConfig:
    """Daemon-side secret-free quota history sampling and retention config."""

    enabled: bool = True
    interval_s: float = DEFAULT_HISTORY_INTERVAL_S
    retention_days: int = DEFAULT_HISTORY_RETENTION_DAYS


@dataclass(frozen=True, slots=True)
class ClaudeResetCreditsConfig:
    """Default-off opt-in configuration for Claude reset-credit queries/claims."""

    enabled: bool = False
    bun_path: str = "bun"
    claude_path: str = "claude"
    read_interval_s: float = DEFAULT_CLAUDE_CREDITS_READ_INTERVAL_S
    retry_interval_s: float = DEFAULT_CLAUDE_CREDITS_RETRY_INTERVAL_S


DEFAULT_HISTORY_CONFIG = HistoryConfig()
DEFAULT_CLAUDE_RESET_CREDITS_CONFIG = ClaudeResetCreditsConfig()
_HISTORY_KEYS = {f.name for f in fields(HistoryConfig)}
_CLAUDE_CREDITS_KEYS = {f.name for f in fields(ClaudeResetCreditsConfig)}


def _num_in_range(
    where: str,
    table: dict[str, Any],
    key: str,
    default: float,
    bounds: tuple[float, float],
) -> float:
    if key not in table:
        return default
    lo, hi = bounds
    rule = f">= {lo:g} and <= {hi:g}"
    return check_num(where, key, table[key], rule, lambda v: lo <= v <= hi)


def _cmd_str(where: str, table: dict[str, Any], key: str, default: str) -> str:
    raw = table.get(key, default)
    val = check_text(where, key, raw, "non-empty", lambda v: bool(v.strip()))
    return os.path.expanduser(val.strip())


def parse_history(raw: Any) -> HistoryConfig:
    """Validate optional `[history]` table into `HistoryConfig`."""
    if raw is None:
        return DEFAULT_HISTORY_CONFIG
    where = "config: [history]"
    check("config", "[history]", raw, "a table", is_table)
    check_keys(where, raw, _HISTORY_KEYS)
    return HistoryConfig(
        enabled=opt_bool(where, raw, "enabled", True),
        interval_s=_num_in_range(
            where,
            raw,
            "interval_s",
            DEFAULT_HISTORY_INTERVAL_S,
            (MIN_HISTORY_INTERVAL_S, MAX_HISTORY_INTERVAL_S),
        ),
        retention_days=check_int(
            where,
            "retention_days",
            raw.get("retention_days", DEFAULT_HISTORY_RETENTION_DAYS),
            f">= {MIN_HISTORY_RETENTION_DAYS:d} and <= {MAX_HISTORY_RETENTION_DAYS:d}",
            lambda v: MIN_HISTORY_RETENTION_DAYS <= v <= MAX_HISTORY_RETENTION_DAYS,
        ),
    )


def parse_claude_reset_credits_config(raw: Any) -> ClaudeResetCreditsConfig:
    """Validate optional `[claude_reset_credits]` table (default-off)."""
    if raw is None:
        return DEFAULT_CLAUDE_RESET_CREDITS_CONFIG
    where = "config: [claude_reset_credits]"
    check("config", "[claude_reset_credits]", raw, "a table", is_table)
    check_keys(where, raw, _CLAUDE_CREDITS_KEYS)
    return ClaudeResetCreditsConfig(
        enabled=opt_bool(where, raw, "enabled", False),
        bun_path=_cmd_str(where, raw, "bun_path", "bun"),
        claude_path=_cmd_str(where, raw, "claude_path", "claude"),
        read_interval_s=_num_in_range(
            where,
            raw,
            "read_interval_s",
            DEFAULT_CLAUDE_CREDITS_READ_INTERVAL_S,
            (60.0, float(DAY_S)),
        ),
        retry_interval_s=_num_in_range(
            where,
            raw,
            "retry_interval_s",
            DEFAULT_CLAUDE_CREDITS_RETRY_INTERVAL_S,
            (10.0, float(DAY_S)),
        ),
    )


def parse_agy_probe_models(raw: Any) -> dict[str, str]:
    """Validate optional `[agy_probe_models]` group-to-model table."""
    if raw is None:
        return {}
    where = "config: [agy_probe_models]"
    check("config", "[agy_probe_models]", raw, "a table", is_table)
    out: dict[str, str] = {}
    for idx, (k, v) in enumerate(raw.items(), 1):
        label = f"group {idx:d}"
        check_text(where, label, k, "a group name", is_group_name)
        out[k] = check_text(where, k, v, "non-empty", bool)
    return out


def parse_email_slugs(raw: Any) -> dict[str, str]:
    """Validate optional `[email_slugs]` email-to-slug table."""
    if raw is None:
        return {}
    where = "config: [email_slugs]"
    check("config", "[email_slugs]", raw, "a table", is_table)
    out: dict[str, str] = {}
    for idx, (k, v) in enumerate(raw.items(), 1):
        label = f"email key {idx:d}"
        norm = check_text(where, label, k, "an email", is_email_key).lower()
        if norm in out:
            raise ValueError(f"{where}: email {norm!r} is used twice")
        out[norm] = check_text(where, k, v, SLUG_RULE, is_slug)
    return out
