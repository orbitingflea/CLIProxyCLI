"""Fail-closed TOML value and path validation helpers for CLIProxyCLI."""

from __future__ import annotations

import ipaddress
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

DAY_S = 86400
KEY_LEN = (16, 4096)
KEY_RULE = f"{KEY_LEN[0]:d} to {KEY_LEN[1]:d} visible ASCII chars"
SLUG_RULE = "non-empty printable slug"
HOME_RULE = "absolute once '~' is expanded, ending in a name (not '.' or '..')"

Check = Callable[[Any], bool]
_DOMAIN_LABEL_RE = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def check_keys(where: str, table: dict[str, Any], known: set[str]) -> None:
    """Reject unknown keys in a TOML table so typos never fall back silently."""
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")


def need(where: str, table: dict[str, Any], key: str) -> None:
    """Require `key` to be present in `table`."""
    if key not in table:
        raise ValueError(f"{where}: {key} is missing")


def is_str(value: Any) -> bool:
    return isinstance(value, str)


def is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def is_table(value: Any) -> bool:
    return isinstance(value, dict)


def finite(value: Any) -> float | None:
    """Return a finite float for numeric values, or None otherwise."""
    if not is_number(value):
        return None
    try:
        num = float(value)
    except OverflowError:
        return None
    return num if math.isfinite(num) else None


def iso_time(value: Any) -> float | None:
    """Return the Unix seconds of an ISO-8601 time with an offset, or None otherwise."""
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    return moment.timestamp() if moment.tzinfo is not None else None


def is_ip(value: str) -> bool:
    """Return whether `value` is a valid IPv4 or IPv6 address literal."""
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return False
    return True


def is_key(value: str) -> bool:
    """Return whether `value` is a printable ASCII secret key of valid length."""
    return KEY_LEN[0] <= len(value) <= KEY_LEN[1] and all(
        "!" <= ch <= "~" for ch in value
    )


def is_base_url(value: str) -> bool:
    """Return whether `value` is an http/https origin without path or query."""
    if not value or any(ch.isspace() for ch in value):
        return False
    try:
        parsed = urlsplit(value)
        port_ok = parsed.port is None or parsed.port > 0
    except ValueError:
        return False
    return (
        port_ok
        and parsed.scheme in ("http", "https")
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.path in ("", "/")
        and not (parsed.query or parsed.fragment)
    )


def is_folder_name(value: str) -> bool:
    """Return whether `value` is a single safe directory name."""
    return value not in ("", ".", "..") and "/" not in value and "\0" not in value


def is_group_name(value: str) -> bool:
    """Return whether `value` is a non-empty group token without whitespace or `:`."""
    return (
        bool(value)
        and ":" not in value
        and value.isprintable()
        and not any(ch.isspace() for ch in value)
    )


def is_slug(value: str) -> bool:
    """Return whether `value` is a non-empty printable display slug."""
    return bool(value) and value == value.strip() and value.isprintable()


def is_email_key(value: str) -> bool:
    """Return whether `value` looks like `local@domain` without whitespace."""
    if not value or not value.isprintable() or any(ch.isspace() for ch in value):
        return False
    parts = value.split("@")
    return len(parts) == 2 and all(parts)


def _is_valid_tld(label: str) -> bool:
    if len(label) < 2:
        return False
    if all("a" <= ch <= "z" for ch in label):
        return True
    return label.startswith("xn--") and len(label) >= 5


def is_domain(value: str) -> bool:
    """Return whether `value` is a valid public-style DNS hostname, not an IP."""
    host = value.lower()
    if len(host) > 253 or host.endswith(".localhost"):
        return False
    labels = host.split(".")
    return (
        len(labels) >= 2
        and _is_valid_tld(labels[-1])
        and all(_DOMAIN_LABEL_RE.fullmatch(lbl) for lbl in labels)
    )


def is_url_path_prefix(value: str) -> bool:
    """Return whether `value` is a clean URL path prefix starting with `/`."""
    return (
        value.startswith("/")
        and value.isprintable()
        and not any(ch.isspace() for ch in value)
        and "?" not in value
        and "#" not in value
    )


def expand_home_path(where: str, raw: str) -> str:
    """Expand `~` and verify `raw` is an absolute path ending in a plain name."""
    raw.encode("utf-8")
    expanded = os.path.expanduser(raw).rstrip("/")
    if not os.path.isabs(expanded) or not is_folder_name(os.path.basename(expanded)):
        raise ValueError(f"{where} must be {HOME_RULE}")
    return expanded


def toml_type(value: Any) -> str:
    """Return the human-readable TOML type name of `value` without leaking data."""
    for pred, label in (
        (is_bool, "a boolean"),
        (is_int, "an integer"),
        (is_number, "a float"),
        (is_str, "a string"),
        (is_table, "a table"),
        (lambda v: isinstance(v, list), "an array"),
    ):
        if pred(value):
            return label
    return "a date or time"


def check(where: str, key: str, value: Any, expected: str, ok: Check) -> None:
    """Verify `value` matches the expected TOML type predicate `ok`."""
    if not ok(value):
        raise ValueError(f"{where}: {key} must be {expected}, not {toml_type(value)}")


def check_list(where: str, key: str, value: Any, expected: str, ok: Check) -> None:
    """Verify `value` is a list whose elements each satisfy `ok`."""
    check(where, key, value, "an array", lambda v: isinstance(v, list))
    for idx, item in enumerate(value, 1):
        check(where, f"{key} item {idx:d}", item, expected, ok)


def check_value(where: str, key: str, value: Any, rule: str, ok: Check) -> None:
    """Verify a typed `value` satisfies semantic predicate `ok`."""
    if not ok(value):
        raise ValueError(f"{where}: {key} must be {rule}")


def check_nul(where: str, key: str, value: str) -> None:
    """Verify a config string contains no embedded NUL characters."""
    check_value(where, key, value, "free of NUL characters", lambda v: "\0" not in v)


def check_text(where: str, key: str, value: Any, rule: str, ok: Check) -> str:
    """Return `value` if it is a string without NUL that satisfies `ok`."""
    check(where, key, value, "a string", is_str)
    check_nul(where, key, value)
    check_value(where, key, value, rule, ok)
    return value


def check_int(where: str, key: str, value: Any, rule: str, ok: Check) -> int:
    """Return `value` if it is an integer that satisfies `ok`."""
    check(where, key, value, "an integer", is_int)
    check_value(where, key, value, rule, ok)
    return value


def check_num(where: str, key: str, value: Any, rule: str, ok: Check) -> float:
    """Return `value` as a float if it is a finite number that satisfies `ok`."""
    check(where, key, value, "a number", is_number)
    num = finite(value)
    if num is None or not ok(num):
        raise ValueError(f"{where}: {key} must be {rule}")
    return num


def opt_bool(where: str, table: dict[str, Any], key: str, default: bool) -> bool:
    """Return the boolean `table[key]`, or `default` if it is not set."""
    value = table.get(key, default)
    check(where, key, value, "a boolean", is_bool)
    return value


@dataclass(frozen=True, slots=True)
class StrRule:
    """Validation and optional normalization rule for a unique string array."""

    rule: str
    ok: Callable[[str], bool]
    norm: Callable[[str], str] | None = None


def check_unique_strings(
    where: str, key: str, raw: Any, item_rule: StrRule
) -> tuple[str, ...]:
    """Validate `raw` as an array of unique strings satisfying `item_rule`."""
    check_list(where, key, raw, "a string", is_str)
    out: list[str] = []
    seen: set[str] = set()
    for idx, val in enumerate(raw, 1):
        label = f"{key} item {idx:d}"
        check_text(where, label, val, item_rule.rule, item_rule.ok)
        cleaned = item_rule.norm(val) if item_rule.norm is not None else val
        if cleaned in seen:
            raise ValueError(f"{where}: {key} lists {cleaned!r} twice")
        seen.add(cleaned)
        out.append(cleaned)
    return tuple(out)


def check_pos_int(where: str, table: dict[str, Any], key: str) -> int | None:
    """Validate an optional positive integer field in `table`."""
    if key not in table:
        return None
    return check_int(where, key, table[key], "> 0", lambda v: v > 0)
