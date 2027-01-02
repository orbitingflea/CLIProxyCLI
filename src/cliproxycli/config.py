"""Fail-closed configuration parsing for CLIProxyCLI."""

from __future__ import annotations

import ipaddress
import os
import posixpath
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any

from cliproxycli._config_entries import (
    AccountConfig,
    ClientConfig,
    parse_accounts,
    parse_clients,
)
from cliproxycli._config_features import (
    DEFAULT_CLAUDE_RESET_CREDITS_CONFIG,
    DEFAULT_HISTORY_CONFIG,
    ClaudeResetCreditsConfig,
    HistoryConfig,
    parse_agy_probe_models,
    parse_claude_reset_credits_config,
    parse_email_slugs,
    parse_history,
)
from cliproxycli._forwarder_shared import (
    DEFAULT_ALLOWED_DOMAINS,
    FORBIDDEN_TELEMETRY_DOMAINS,
)
from cliproxycli._validate import (
    DAY_S,
    KEY_RULE,
    StrRule,
    check,
    check_int,
    check_keys,
    check_num,
    check_pos_int,
    check_text,
    check_unique_strings,
    check_value,
    is_domain,
    is_ip,
    is_key,
    is_table,
    is_url_path_prefix,
)
from cliproxycli.files import read_regular_file
from cliproxycli.model import (
    DEFAULT_CUTOFF_5H,
    DEFAULT_CUTOFF_7D,
    DEFAULT_PARAMS,
    PROVIDERS,
    ClientSpec,
    PolicyParams,
    Provider,
)

DEFAULT_LISTEN = "127.0.0.1"
DEFAULT_PORT = 8731
DEFAULT_PROXY_PORT = 8732
DEFAULT_MANAGEMENT_PORT = 8733
DEFAULT_STATE_DIR = "~/.local/state/cliproxycli"
DEFAULT_MAX_REQUEST_BODY_BYTES = 32 * 1024 * 1024
DEFAULT_UPSTREAM_COOLDOWN_S = 60.0
DEFAULT_UPSTREAM_CONNECT_TIMEOUT_S = 30.0
DEFAULT_UPSTREAM_RESPONSE_TIMEOUT_S = 300.0
DEFAULT_CLIENT_TIMEOUT_S = 30.0
DEFAULT_SWITCH_GRACE_S = 300.0

DEFAULT_DENIED_PATH_PREFIXES: Mapping[Provider, tuple[str, ...]] = MappingProxyType(
    {
        "claude": (
            "/api/oauth/create_api_key",
            "/api/oauth/claude_cli/create_api_key",
            "/v1/oauth/revoke",
            "/api/auth/logout",
            "/api/organizations/billing",
        ),
        "codex": (
            "/oauth/revoke",
            "/v1/organization/admin_api_keys",
            "/backend-api/accounts/logout",
        ),
        "agy": ("/revoke", "/o/oauth2/revoke"),
    }
)

_EMPTY_STR_MAP: Mapping[str, str] = MappingProxyType({})
_EMPTY_CLIENT_SPECS: Mapping[str, ClientSpec] = MappingProxyType({})

_POS: tuple[str, Callable[[float], bool]] = ("> 0", lambda v: v > 0.0)
_UNIT: tuple[str, Callable[[float], bool]] = ("in [0, 1]", lambda v: 0.0 <= v <= 1.0)
_POS_DAY: tuple[str, Callable[[float], bool]] = (
    f"> 0 and <= {DAY_S:d}",
    lambda v: 0 < v <= DAY_S,
)
_NONNEG_DAY: tuple[str, Callable[[float], bool]] = (
    f">= 0 and <= {DAY_S:d}",
    lambda v: 0 <= v <= DAY_S,
)
_UNIT_POS: tuple[str, Callable[[float], bool]] = (
    "> 0 and <= 1",
    lambda v: 0 < v <= 1.0,
)

_POLICY_BOUNDS: tuple[tuple[str, str, Callable[[float], bool]], ...] = (
    ("alpha_long", *_POS),
    ("alpha_short", *_POS),
    ("alpha_call", *_POS),
    ("beta", ">= 0", lambda v: v >= 0.0),
    ("theta5_long", *_UNIT),
    ("theta7_long", *_UNIT),
    ("theta5_short", *_UNIT),
    ("min_weight5_ratio_long", *_UNIT),
    ("min_weight5_ratio_short", *_UNIT),
    ("min_tau7_hours", *_POS),
    ("alternate_route_prob", *_UNIT),
)

_SCALAR_NUMS: tuple[tuple[str, str, Callable[[float], bool]], ...] = (
    ("usage_ttl_s", *_POS_DAY),
    ("poll_interval_s", *_POS_DAY),
    ("probe_s", *_NONNEG_DAY),
    ("probe_jitter_s", *_NONNEG_DAY),
    ("lease_ttl_s", *_POS_DAY),
    ("switch_grace_s", *_NONNEG_DAY),
    ("recovery_window_s", ">= 0 and <= 3600", lambda v: 0 <= v <= 3600.0),
    ("client_timeout_s", *_POS_DAY),
    ("refresh_margin_s", *_POS_DAY),
    ("max_age_s", *_POS_DAY),
    ("cutoff_5h", *_UNIT_POS),
    ("cutoff_7d", *_UNIT_POS),
)

_PROXY_NUM_KEYS = (
    "upstream_cooldown_s",
    "upstream_connect_timeout_s",
    "upstream_response_timeout_s",
)


@dataclass(frozen=True, slots=True)
class ProxyConfig:
    """Header-only transparent HTTPS/WebSocket credential proxy configuration."""

    listen: str = DEFAULT_LISTEN
    port: int = DEFAULT_PROXY_PORT
    ca_cert_path: str | None = None
    ca_key_path: str | None = None
    max_request_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES
    upstream_cooldown_s: float = DEFAULT_UPSTREAM_COOLDOWN_S
    upstream_connect_timeout_s: float = DEFAULT_UPSTREAM_CONNECT_TIMEOUT_S
    upstream_response_timeout_s: float = DEFAULT_UPSTREAM_RESPONSE_TIMEOUT_S
    allowed_domains: Mapping[Provider, tuple[str, ...]] = DEFAULT_ALLOWED_DOMAINS
    denied_path_prefixes: Mapping[Provider, tuple[str, ...]] = (
        DEFAULT_DENIED_PATH_PREFIXES
    )


@dataclass(frozen=True, slots=True)
class ManagementConfig:
    """Isolated management API configuration; disabled when `key` is empty."""

    listen: str = DEFAULT_LISTEN
    port: int = DEFAULT_MANAGEMENT_PORT
    key: str = field(default="", repr=False)

    @property
    def enabled(self) -> bool:
        """Whether the management API is enabled (non-empty secret key)."""
        return bool(self.key)


DEFAULT_PROXY_CONFIG = ProxyConfig()
DEFAULT_MANAGEMENT_CONFIG = ManagementConfig()
_PROXY_KEYS = {f.name for f in fields(ProxyConfig)}
_MANAGEMENT_KEYS = {f.name for f in fields(ManagementConfig)}


@dataclass(frozen=True, slots=True)
class Config:
    """Validated immutable snapshot of CLIProxyCLI `config.toml`."""

    listen: str = DEFAULT_LISTEN
    port: int = DEFAULT_PORT
    state_dir: str = os.path.expanduser(DEFAULT_STATE_DIR)
    usage_ttl_s: float = 300.0
    poll_interval_s: float = 15.0
    probe_s: float = 1800.0
    probe_jitter_s: float = 120.0
    lease_ttl_s: float = 3600.0
    switch_grace_s: float = DEFAULT_SWITCH_GRACE_S
    recovery_window_s: float = 30.0
    refresh_margin_s: float = 3600.0
    max_age_s: float = 21600.0
    cutoff_5h: float = DEFAULT_CUTOFF_5H
    cutoff_7d: float = DEFAULT_CUTOFF_7D
    codex_probe_model: str | None = None
    agy_probe_models: Mapping[str, str] = _EMPTY_STR_MAP
    policy: PolicyParams = DEFAULT_PARAMS
    proxy: ProxyConfig = DEFAULT_PROXY_CONFIG
    management: ManagementConfig = DEFAULT_MANAGEMENT_CONFIG
    history: HistoryConfig = DEFAULT_HISTORY_CONFIG
    claude_reset_credits: ClaudeResetCreditsConfig = DEFAULT_CLAUDE_RESET_CREDITS_CONFIG
    email_slugs: Mapping[str, str] = _EMPTY_STR_MAP
    clients: tuple[ClientConfig, ...] = ()
    accounts: tuple[AccountConfig, ...] = ()
    client_timeout_s: float = DEFAULT_CLIENT_TIMEOUT_S
    _client_specs: Mapping[str, ClientSpec] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        specs = (
            MappingProxyType({c.spec.name: c.spec for c in self.clients})
            if self.clients
            else _EMPTY_CLIENT_SPECS
        )
        object.__setattr__(self, "_client_specs", specs)

    @property
    def client_specs(self) -> Mapping[str, ClientSpec]:
        """Secret-free mapping from client name to `ClientSpec`."""
        return self._client_specs


_DEFAULT_CONFIG = Config()
_TOP_KEYS = {f.name for f in fields(Config) if f.init}


def format_base_url(host: str, port: int) -> str:
    """Format an IP address and TCP port as an `http://` base URL."""
    fmt = f"[{host}]" if ipaddress.ip_address(host).version == 6 else host
    return f"http://{fmt}:{port:d}"


def with_bind_override(
    cfg: Config, *, listen: str | None = None, port: int | None = None
) -> Config:
    """Return `cfg` with validated bind overrides applied and port isolation checked."""
    new_listen, new_port = _check_bind(
        "config",
        cfg.listen if listen is None else listen,
        cfg.port if port is None else port,
    )
    if new_listen == cfg.listen and new_port == cfg.port:
        return cfg
    updated = replace(cfg, listen=new_listen, port=new_port)
    _check_port_conflicts(updated)
    return updated


def load_config(
    path: str | os.PathLike[str],
    *,
    listen: str | None = None,
    port: int | None = None,
) -> Config:
    """Read and validate a private TOML config file, applying any bind override."""
    raw, _ = read_regular_file(
        os.path.expanduser(os.fspath(path)), follow_symlinks=True, private=True
    )
    cfg = parse_config(tomllib.loads(raw.decode("utf-8")))
    if listen is None and port is None:
        return cfg
    return with_bind_override(cfg, listen=listen, port=port)


def parse_config(top: dict[str, Any]) -> Config:
    """Validate a decoded TOML mapping into an immutable `Config`."""
    check_keys("config", top, _TOP_KEYS)
    scalars = _parse_scalars(top)
    proxy = _parse_proxy(top.get("proxy"))
    management = _parse_management(top.get("management"))
    accounts = parse_accounts(
        top.get("accounts", []),
        scalars["state_dir"],
        scalars.get("cutoff_5h", _DEFAULT_CONFIG.cutoff_5h),
        scalars.get("cutoff_7d", _DEFAULT_CONFIG.cutoff_7d),
    )
    clients = parse_clients(
        top.get("clients", []),
        management_key=management.key,
    )
    cfg = Config(
        **scalars,
        agy_probe_models=MappingProxyType(
            parse_agy_probe_models(top.get("agy_probe_models"))
        ),
        policy=_parse_policy(top.get("policy")),
        proxy=proxy,
        management=management,
        history=parse_history(top.get("history")),
        claude_reset_credits=parse_claude_reset_credits_config(
            top.get("claude_reset_credits")
        ),
        email_slugs=MappingProxyType(parse_email_slugs(top.get("email_slugs"))),
        clients=clients,
        accounts=accounts,
    )
    _check_port_conflicts(cfg)
    return cfg


def _is_unscoped_ip(value: str) -> bool:
    return is_ip(value) and "%" not in value


def _check_bind(where: str, listen: Any, port: Any) -> tuple[str, int]:
    return (
        check_text(where, "listen", listen, "an IP address", _is_unscoped_ip),
        check_int(where, "port", port, ">= 1 and <= 65535", lambda v: 1 <= v <= 65535),
    )


def _bind_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    ip = ipaddress.ip_address(host)
    if isinstance(ip, ipaddress.IPv6Address):
        return ip.ipv4_mapped or ip
    return ip


def _endpoints_collide(a: tuple[str, int], b: tuple[str, int]) -> bool:
    if a[1] != b[1]:
        return False
    ip_a, ip_b = _bind_ip(a[0]), _bind_ip(b[0])
    if ip_a.version == ip_b.version:
        return ip_a == ip_b or ip_a.is_unspecified or ip_b.is_unspecified
    return (ip_a if ip_a.version == 6 else ip_b).is_unspecified


def _check_port_conflicts(cfg: Config) -> None:
    endpoints: list[tuple[str, tuple[str, int]]] = [
        ("control", (cfg.listen, cfg.port)),
        ("[proxy]", (cfg.proxy.listen, cfg.proxy.port)),
    ]
    if cfg.management.enabled:
        endpoints.append(("[management]", (cfg.management.listen, cfg.management.port)))
    for idx, (name_a, ep_a) in enumerate(endpoints):
        for name_b, ep_b in endpoints[idx + 1 :]:
            if _endpoints_collide(ep_a, ep_b):
                raise ValueError(
                    f"config: {name_b} bind address collides with {name_a}"
                )


def _parse_scalars(top: dict[str, Any]) -> dict[str, Any]:
    listen, port = _check_bind(
        "config", top.get("listen", DEFAULT_LISTEN), top.get("port", DEFAULT_PORT)
    )
    state_dir = check_text(
        "config",
        "state_dir",
        top.get("state_dir", DEFAULT_STATE_DIR),
        "non-empty",
        bool,
    )
    out: dict[str, Any] = {
        "listen": listen,
        "port": port,
        "state_dir": os.path.expanduser(state_dir),
    }
    for key, rule, ok in _SCALAR_NUMS:
        if key in top:
            out[key] = check_num("config", key, top[key], rule, ok)
    usage_ttl = out.get("usage_ttl_s", _DEFAULT_CONFIG.usage_ttl_s)
    max_age = out.get("max_age_s", _DEFAULT_CONFIG.max_age_s)
    check_value(
        "config",
        "max_age_s",
        max_age,
        ">= usage_ttl_s",
        lambda v: v >= usage_ttl,
    )
    if (model := top.get("codex_probe_model")) is not None:
        out["codex_probe_model"] = check_text(
            "config", "codex_probe_model", model, "non-empty", bool
        )
    return out


def _parse_policy(raw: Any) -> PolicyParams:
    if raw is None:
        return DEFAULT_PARAMS
    where = "config: [policy]"
    check("config", "[policy]", raw, "a table", is_table)
    check_keys(where, raw, {k for k, _, _ in _POLICY_BOUNDS})
    vals = {
        k: check_num(where, k, raw[k], rule, ok)
        for k, rule, ok in _POLICY_BOUNDS
        if k in raw
    }
    return PolicyParams(**vals)


def is_allowed_proxy_domain(host: str) -> bool:
    """Return whether `host` is a valid non-telemetry public-style DNS hostname."""
    return is_domain(host) and host.lower() not in FORBIDDEN_TELEMETRY_DOMAINS


def normalize_path_prefix(raw_path: str) -> str:
    """Return a canonical lowercase POSIX URL path with no leading `//`."""
    replaced = raw_path.replace("\\", "/")
    if not replaced.startswith("/"):
        replaced = "/" + replaced
    norm = posixpath.normpath(replaced)
    while norm.startswith("//"):
        norm = norm[1:]
    return norm.lower()


_DOMAIN_RULE = StrRule(
    "a valid non-telemetry DNS hostname (not an IP or localhost)",
    is_allowed_proxy_domain,
    str.lower,
)
_DENIED_PATH_RULE = StrRule(
    "an ASCII URL path starting with '/' without whitespace, query, '\\', '%', or ';'",
    lambda v: (
        is_url_path_prefix(v) and v.isascii() and not any(ch in v for ch in "\\%;")
    ),
    normalize_path_prefix,
)


def _parse_proxy(raw: Any) -> ProxyConfig:
    if raw is None:
        return DEFAULT_PROXY_CONFIG
    where = "config: [proxy]"
    check("config", "[proxy]", raw, "a table", is_table)
    check_keys(where, raw, _PROXY_KEYS)
    listen, port = _check_bind(
        where,
        raw.get("listen", DEFAULT_LISTEN),
        raw.get("port", DEFAULT_PROXY_PORT),
    )
    ca_cert = _opt_path(where, raw, "ca_cert_path")
    ca_key = _opt_path(where, raw, "ca_key_path")
    if (ca_cert is None) != (ca_key is None):
        raise ValueError(
            f"{where}: ca_cert_path and ca_key_path must both be set or both omitted"
        )
    nums: dict[str, Any] = {
        key: check_num(where, key, raw[key], *_POS_DAY)
        for key in _PROXY_NUM_KEYS
        if key in raw
    }
    domains = _parse_provider_rules(
        where,
        "allowed_domains",
        raw.get("allowed_domains"),
        DEFAULT_ALLOWED_DOMAINS,
        _DOMAIN_RULE,
    )
    denied = _parse_provider_rules(
        where,
        "denied_path_prefixes",
        raw.get("denied_path_prefixes"),
        DEFAULT_DENIED_PATH_PREFIXES,
        _DENIED_PATH_RULE,
    )
    return ProxyConfig(
        listen=listen,
        port=port,
        ca_cert_path=ca_cert,
        ca_key_path=ca_key,
        max_request_body_bytes=check_pos_int(where, raw, "max_request_body_bytes")
        or DEFAULT_MAX_REQUEST_BODY_BYTES,
        allowed_domains=MappingProxyType(domains),
        denied_path_prefixes=MappingProxyType(denied),
        **nums,
    )


def _parse_provider_rules(
    parent_where: str,
    section: str,
    raw: Any,
    defaults: Mapping[Provider, tuple[str, ...]],
    item_rule: StrRule,
) -> dict[Provider, tuple[str, ...]]:
    out = dict(defaults)
    if raw is None:
        return out
    where = f"{parent_where}.{section}"
    check(parent_where, section, raw, "a table", is_table)
    check_keys(where, raw, set(PROVIDERS))
    for prov in PROVIDERS:
        if prov in raw:
            out[prov] = check_unique_strings(where, prov, raw[prov], item_rule)
    return out


def _parse_management(raw: Any) -> ManagementConfig:
    if raw is None:
        return DEFAULT_MANAGEMENT_CONFIG
    where = "config: [management]"
    check("config", "[management]", raw, "a table", is_table)
    check_keys(where, raw, _MANAGEMENT_KEYS)
    listen, port = _check_bind(
        where,
        raw.get("listen", DEFAULT_LISTEN),
        raw.get("port", DEFAULT_MANAGEMENT_PORT),
    )
    check_value(
        where,
        "listen",
        listen,
        "a loopback IP address",
        lambda v: ipaddress.ip_address(v).is_loopback,
    )
    key = check_text(
        where, "key", raw.get("key", ""), KEY_RULE, lambda v: not v or is_key(v)
    )
    return ManagementConfig(listen=listen, port=port, key=key)


def _opt_path(where: str, table: dict[str, Any], key: str) -> str | None:
    if key not in table:
        return None
    return os.path.expanduser(check_text(where, key, table[key], "non-empty", bool))
