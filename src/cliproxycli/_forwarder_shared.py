"""Stdlib-only constants and pure helpers shared by the loopback forwarder."""

from __future__ import annotations

import math
import urllib.parse
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

MAX_TIMEOUT_S = 86400.0

DEFAULT_ALLOWED_DOMAINS: Mapping[Literal["claude", "codex", "agy"], tuple[str, ...]] = (
    MappingProxyType(
        {
            "claude": ("api.anthropic.com", "claude.ai", "platform.claude.com"),
            "codex": (
                "api.openai.com",
                "chatgpt.com",
                "auth.openai.com",
            ),
            "agy": (
                "cloudcode-pa.googleapis.com",
                "daily-cloudcode-pa.googleapis.com",
                "autopush-cloudcode-pa.googleapis.com",
                "oauth2.googleapis.com",
                "www.googleapis.com",
                "antigravity-unleash.goog",
            ),
        }
    )
)

FORBIDDEN_TELEMETRY_DOMAINS: frozenset[str] = frozenset(
    {"ab.chatgpt.com", "play.googleapis.com"}
)

_PROVIDER_ORDER: tuple[str, ...] = tuple(DEFAULT_ALLOWED_DOMAINS)


def forwarder_port(base: int, provider: str) -> int:
    """Use one loopback listener per provider in the shared forwarder."""
    if not 1 <= base <= 65536 - len(_PROVIDER_ORDER):
        raise ValueError("invalid forwarder port range")
    return base + _PROVIDER_ORDER.index(provider)


def parse_base_url(base_url: str) -> tuple[str, int, str]:
    """Parse `http://host[:port][/prefix]` into `(host, port, prefix)`."""
    text = base_url.strip()
    if not text.isascii() or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in text):
        raise ValueError("cliproxyclid URL must be printable ASCII without spaces")
    if not text.startswith("http://"):
        raise ValueError("cliproxyclid URL must start with http://")
    parts = urllib.parse.urlsplit(text)
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValueError("cliproxyclid URL must not include credentials or query")
    host = parts.hostname or ""
    port = parts.port if parts.port is not None else 80
    if not host or not 1 <= port <= 65535:
        raise ValueError("invalid host or port in URL")
    prefix = parts.path.rstrip("/")
    return host, port, prefix


def opt_positive_timeout(raw: Any) -> float | None:
    """Return `raw` as a finite float in `(0, MAX_TIMEOUT_S]`, or None."""
    if isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return val if math.isfinite(val) and 0.0 < val <= MAX_TIMEOUT_S else None
