"""Unit tests for fail-closed configuration parsing and hot-reload ConfigStore."""

from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from cliproxycli import config as c
from cliproxycli import model as m
from cliproxycli.config_store import ConfigStore

KEY_A = "client-key-alpha-0123456789"
KEY_B = "client-key-bravo-0123456789"
MGMT_KEY = "management-secret-0123456789"


def reload_store(store: ConfigStore) -> int:
    """Reload `store` from its file; return the version this put into effect."""
    return store.reload_with(lambda _cfg: lambda *_: store.version)


def test_parse_config_defaults_and_urls() -> None:
    cfg = c.parse_config({})
    assert cfg.listen == c.DEFAULT_LISTEN
    assert cfg.port == c.DEFAULT_PORT
    assert cfg.client_timeout_s == pytest.approx(30.0)
    assert cfg.policy == m.DEFAULT_PARAMS
    assert cfg.proxy.port == c.DEFAULT_PROXY_PORT
    assert cfg.proxy.max_request_body_bytes == c.DEFAULT_MAX_REQUEST_BODY_BYTES
    assert cfg.proxy.upstream_connect_timeout_s == pytest.approx(30.0)
    assert cfg.proxy.upstream_response_timeout_s == pytest.approx(300.0)
    assert "api.anthropic.com" in cfg.proxy.allowed_domains["claude"]
    assert "ab.chatgpt.com" not in cfg.proxy.allowed_domains["codex"]
    assert "play.googleapis.com" not in cfg.proxy.allowed_domains["agy"]
    assert "/api/oauth/create_api_key" in cfg.proxy.denied_path_prefixes["claude"]
    assert not cfg.management.enabled
    assert cfg.management.listen == "127.0.0.1"
    assert cfg.management.key == ""
    assert c.format_base_url("::1", 8731) == "http://[::1]:8731"


def test_load_full_config_and_secret_redaction(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    toml_path = tmp_path / "config.toml"
    toml_path.write_text(
        f"""
listen = "127.0.0.1"
port = 9001
state_dir = "{state_dir}"
usage_ttl_s = 120
client_timeout_s = 15
max_age_s = 3600
cutoff_5h = 0.95
cutoff_7d = 0.98
codex_probe_model = "gpt-5-codex"

[policy]
alpha_long = 2.2
min_weight5_ratio_short = 0.25

[proxy]
listen = "127.0.0.1"
port = 9002
ca_cert_path = "{tmp_path / 'ca.pem'}"
ca_key_path = "{tmp_path / 'ca.key'}"
max_request_body_bytes = 1048576
upstream_cooldown_s = 45
upstream_connect_timeout_s = 20
upstream_response_timeout_s = 180

[proxy.allowed_domains]
claude = ["api.anthropic.com", "Platform.Claude.Com"]

[proxy.denied_path_prefixes]
codex = ["/oauth/revoke"]

[management]
listen = "127.0.0.1"
port = 9003
key = "{MGMT_KEY}"

[agy_probe_models]
gemini = "gemini-2.5-pro"

[email_slugs]
"User@Example.COM" = "u1"

[[clients]]
name = "sandbox-a"
key = "{KEY_A}"
role = "runner"
allowed_providers = ["claude", "codex"]
allowed_groups = ["sandbox"]
max_requests_per_minute = 120
max_concurrent_leases = 4
max_concurrent_connections = 16

[[accounts]]
id = "cl-1"
provider = "claude"
slug = "primary"
groups = ["sandbox", "pro"]
cutoff_5h = 0.90
leave_when_used_up = true
allowed_clients = ["sandbox-a"]
allowed_cwd_prefixes = ["//work/app/", "/srv/../opt/repo"]
backup = 0
weight_5h = 2.0
weight_7d = 3.0
max_concurrent_leases = 2
max_concurrent_connections = 8
""",
        encoding="utf-8",
    )

    toml_path.chmod(0o600)
    cfg = c.load_config(toml_path)
    assert cfg.port == 9001
    assert cfg.client_timeout_s == pytest.approx(15.0)
    assert cfg.policy.alpha_long == pytest.approx(2.2)
    assert cfg.policy.min_weight5_ratio_short == pytest.approx(0.25)
    assert cfg.proxy.upstream_connect_timeout_s == pytest.approx(20.0)
    assert cfg.proxy.upstream_response_timeout_s == pytest.approx(180.0)
    assert cfg.proxy.allowed_domains["claude"] == (
        "api.anthropic.com",
        "platform.claude.com",
    )
    assert cfg.proxy.allowed_domains["codex"] == c.DEFAULT_ALLOWED_DOMAINS["codex"]
    assert cfg.proxy.denied_path_prefixes["codex"] == ("/oauth/revoke",)
    assert cfg.management.enabled
    assert cfg.email_slugs == {"user@example.com": "u1"}
    assert cfg.agy_probe_models == {"gemini": "gemini-2.5-pro"}

    assert len(cfg.clients) == 1
    cli = cfg.clients[0]
    assert cli.name == "sandbox-a"
    assert cli.role == "runner"
    assert cli.spec.allowed_providers == frozenset({"claude", "codex"})
    assert cli.spec.allowed_groups == frozenset({"sandbox"})
    assert cli.spec.max_requests_per_minute == 120
    assert cli.spec.max_concurrent_leases == 4
    assert cli.spec.max_concurrent_connections == 16
    assert KEY_A not in repr(cli)
    assert MGMT_KEY not in repr(cfg.management)
    assert "sandbox-a" in cfg.client_specs

    assert len(cfg.accounts) == 1
    acct = cfg.accounts[0]
    assert acct.spec.id == "cl-1"
    assert acct.spec.groups == frozenset({"sandbox", "pro"})
    assert acct.spec.allowed_cwd_prefixes == ("/work/app", "/opt/repo")
    assert acct.spec.max_concurrent_leases == 2
    assert acct.spec.max_concurrent_connections == 8
    assert acct.home == str(state_dir / "accounts" / "cl-1" / "home")


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown_key": 1},
        {"listen": "not-an-ip"},
        {"port": 0},
        {"port": 70000},
        {"port": True},
        {"usage_ttl_s": 500, "max_age_s": 100},
        {"client_timeout_s": 0},
        {"client_timeout_s": -1},
        {"client_timeout_s": 86401},
        {"client_timeout_s": True},
        {"client_timeout_s": "30"},
        {"client_timeout_s": float("inf")},
        {"codex_base_url": "https://proxy.example.test"},
        {"policy": {"unknown": 1}},
        {"policy": {"alpha_long": 0}},
        {"policy": {"agy_restart_lead_s": 100}},
        {"policy": {"agy_restart_deadline_lead_s": 100}},
        {"proxy": {"enabled": True}},
        {"proxy": {"port": 8731}},
        {"proxy": {"listen": "0.0.0.0", "port": 8731}},
        {"clients": [{"name": "c1", "key": KEY_A, "proxy_mode": True}]},
        {"clients": [{"name": "c1", "key": KEY_A, "allow_agy_refresh_token": False}]},
        {"proxy": {"max_request_body_bytes": 0}},
        {"proxy": {"upstream_connect_timeout_s": 0}},
        {"proxy": {"upstream_connect_timeout_s": -5}},
        {"proxy": {"upstream_connect_timeout_s": 86401}},
        {"proxy": {"upstream_connect_timeout_s": True}},
        {"proxy": {"upstream_connect_timeout_s": "30"}},
        {"proxy": {"upstream_response_timeout_s": 0}},
        {"proxy": {"upstream_response_timeout_s": -1}},
        {"proxy": {"upstream_response_timeout_s": 86401}},
        {"proxy": {"upstream_response_timeout_s": False}},
        {"proxy": {"upstream_response_timeout_s": float("inf")}},
        {"proxy": {"allowed_domains": {"claude": ["127.0.0.1"]}}},
        {"proxy": {"allowed_domains": {"claude": ["localhost"]}}},
        {"proxy": {"allowed_domains": {"claude": ["a\n.com"]}}},
        {"proxy": {"allowed_domains": {"claude": ["*.anthropic.com"]}}},
        {
            "proxy": {
                "allowed_domains": {
                    "claude": ["api.anthropic.com", "API.ANTHROPIC.COM"]
                }
            }
        },
        {"proxy": {"denied_path_prefixes": {"claude": ["no-leading-slash"]}}},
        {"proxy": {"denied_path_prefixes": {"claude": ["/bad?query=1"]}}},
        {"proxy": {"denied_path_prefixes": {"claude": ["/api/%63reate"]}}},
        {"proxy": {"denied_path_prefixes": {"claude": ["/api\\auth"]}}},
        {"proxy": {"denied_path_prefixes": {"claude": ["/api/auth;v=1"]}}},
        {"proxy": {"denied_path_prefixes": {"claude": ["/api/caf\u00e9"]}}},
        {
            "proxy": {
                "denied_path_prefixes": {
                    "claude": ["/api/auth/logout", "/API/AUTH/LOGOUT/"]
                }
            }
        },
        {"listen": "::1%lo", "port": 8731},
        {"management": {"listen": "::1%lo", "key": MGMT_KEY}},
        {"management": {"port": 8731, "key": MGMT_KEY}},
        {"management": {"key": "too-short"}},
        {
            "proxy": {"port": 8733},
            "management": {"port": 8733, "key": MGMT_KEY},
        },
        {
            "management": {"key": MGMT_KEY},
            "clients": [{"name": "c1", "key": MGMT_KEY}],
        },
        {"clients": [{"name": "bad:name", "key": KEY_A}]},
        {"clients": [{"name": "c1", "key": KEY_A}, {"name": "c1", "key": KEY_B}]},
        {"clients": [{"name": "c1", "key": KEY_A}, {"name": "c2", "key": KEY_A}]},
        {"clients": [{"name": "c1", "key": KEY_A, "role": "superadmin"}]},
        {"clients": [{"name": "c1", "key": KEY_A, "allowed_providers": ["other"]}]},
        {
            "clients": [
                {"name": "c1", "key": KEY_A, "allowed_providers": ["claude", "claude"]}
            ]
        },
        {"clients": [{"name": "c1", "key": KEY_A, "allowed_groups": ["bad group"]}]},
        {"clients": [{"name": "c1", "key": KEY_A, "max_requests_per_minute": 0}]},
        {"accounts": [{"id": "../escape", "provider": "claude"}]},
        {"accounts": [{"id": "a1", "provider": "other"}]},
        {"accounts": [{"id": "a1", "provider": "claude", "home": "/tmp/.claude"}]},
        {
            "accounts": [
                {"id": "a1", "provider": "claude", "home": "/tmp/shared-home"},
                {"id": "a2", "provider": "codex", "home": "/tmp/shared-home"},
            ]
        },
        {
            "accounts": [
                {"id": "a1", "provider": "claude", "slug": "same"},
                {"id": "a2", "provider": "claude", "slug": "same"},
            ]
        },
        {
            "accounts": [
                {
                    "id": "a1",
                    "provider": "claude",
                    "cutoff_5h": 0.02,
                    "leave_when_used_up": True,
                }
            ]
        },
        {
            "accounts": [
                {"id": "a1", "provider": "claude", "allowed_cwd_prefixes": ["rel"]}
            ]
        },
        {
            "accounts": [
                {
                    "id": "a1",
                    "provider": "claude",
                    "allowed_cwd_prefixes": ["/work/app/", "/work/app"],
                }
            ]
        },
        {"accounts": [{"id": "a1", "provider": "claude", "max_concurrent_leases": 0}]},
        {"email_slugs": {"not-an-email": "x"}},
        {"email_slugs": {"a@b.com": "x", "A@B.COM": "y"}},
        {"management": {"listen": "0.0.0.0", "key": MGMT_KEY}},
        {"management": {"listen": "::", "key": MGMT_KEY}},
        {"proxy": {"allowed_domains": {"claude": ["sub.localhost"]}}},
        {"proxy": {"allowed_domains": {"claude": ["127.1"]}}},
        {"proxy": {"allowed_domains": {"claude": ["0x7f.0.0.1"]}}},
        {"proxy": {"allowed_domains": {"claude": ["127.0.0.0x1"]}}},
        {"proxy": {"allowed_domains": {"claude": ["0177.0.0.0x1"]}}},
        {"proxy": {"allowed_domains": {"claude": ["127.0.0.0xab"]}}},
        {"proxy": {"allowed_domains": {"claude": ["example.a"]}}},
        {"proxy": {"allowed_domains": {"claude": ["example.xn--"]}}},
        {"proxy": {"ca_cert_path": "/tmp/ca.pem"}},
        {"proxy": {"ca_key_path": "/tmp/ca.key"}},
        {"listen": "::", "port": 8731, "proxy": {"port": 8731}},
    ],
)
def test_parse_config_rejects_invalid_inputs(raw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        c.parse_config(raw)


@pytest.mark.parametrize(
    ("control", "proxy"),
    [
        ("127.0.0.1", "::ffff:127.0.0.1"),
        ("::ffff:7f00:1", "0.0.0.0"),
        ("::ffff:0.0.0.0", "127.0.0.1"),
        ("::ffff:127.0.0.1", "::ffff:0.0.0.0"),
        ("::", "::ffff:127.0.0.1"),
    ],
)
def test_mapped_bind_conflicts(control: str, proxy: str) -> None:
    cfg = c.parse_config({"listen": control, "proxy": {"listen": proxy, "port": 9100}})
    with pytest.raises(ValueError, match="collides"):
        c.with_bind_override(cfg, port=9100)


@pytest.mark.parametrize(
    ("control", "proxy"),
    [
        ("127.0.0.2", "::ffff:127.0.0.1"),
        ("::ffff:127.0.0.2", "::ffff:127.0.0.1"),
        ("::1", "::ffff:0.0.0.0"),
    ],
)
def test_distinct_mapped_binds(control: str, proxy: str) -> None:
    c.parse_config(
        {
            "listen": control,
            "port": 9100,
            "proxy": {"listen": proxy, "port": 9100},
        }
    )


def test_with_bind_override_checks_conflicts() -> None:
    cfg = c.parse_config({"proxy": {"port": 9100}})
    same = c.with_bind_override(cfg, listen=cfg.listen, port=cfg.port)
    assert same is cfg
    moved = c.with_bind_override(cfg, port=9200)
    assert moved.port == 9200
    with pytest.raises(ValueError, match="collides"):
        c.with_bind_override(cfg, port=9100)


def test_config_store_atomic_hot_reload_and_fail_closed(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        f"""
port = 9101
[[clients]]
name = "c1"
key = "{KEY_A}"
""",
        encoding="utf-8",
    )

    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file, port=9150)
    assert store.version == 1
    assert store.current.port == 9150

    assert reload_store(store) == 1

    cfg_file.write_text("port = [broken\n", encoding="utf-8")
    with pytest.raises(ValueError):
        reload_store(store)
    assert store.version == 1
    assert len(store.current.clients) == 1

    cfg_file.write_text("unknown_flag = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        reload_store(store)
    assert store.version == 1

    tmp_new = tmp_path / "config.toml.new"
    tmp_new.write_text(
        f"""
port = 9101
[[clients]]
name = "c1"
key = "{KEY_A}"
[[clients]]
name = "c2"
key = "{KEY_B}"
""",
        encoding="utf-8",
    )
    tmp_new.chmod(0o600)
    os.replace(tmp_new, cfg_file)
    assert reload_store(store) == 2
    assert store.current.port == 9150
    assert len(store.current.clients) == 2

    cfg_file.write_text("port = 9102\n", encoding="utf-8")
    assert reload_store(store) == 3


@pytest.mark.parametrize("mode", [0o640, 0o604])
def test_config_open_to_other_users_is_refused(tmp_path: Path, mode: int) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("port = 9101\n", encoding="utf-8")
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    cfg_file.chmod(mode)
    with pytest.raises(ValueError, match="chmod 600"):
        ConfigStore.load(cfg_file)
    with pytest.raises(ValueError, match="chmod 600"):
        reload_store(store)
    assert store.version == 1


def test_readers_see_reloads_in_order(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text("usage_ttl_s = 100\n", encoding="utf-8")
    cfg_file.chmod(0o600)
    store = ConfigStore.load(cfg_file)
    started, done = threading.Barrier(5), threading.Event()

    def read() -> list[float]:
        seen = [store.current.usage_ttl_s]
        started.wait()
        last = False
        while not last:
            last = done.is_set()
            if (value := store.current.usage_ttl_s) != seen[-1]:
                seen.append(value)
        return seen

    with ThreadPoolExecutor(4) as workers:
        readers = [workers.submit(read) for _ in range(4)]
        started.wait()
        try:
            for value in (110, 120, 130, 140):
                cfg_file.write_text(f"usage_ttl_s = {value}\n", encoding="utf-8")
                reload_store(store)
                assert store.current.usage_ttl_s == value
        finally:
            done.set()
        for reader in readers:
            seen = reader.result()
            assert (seen[0], seen[-1]) == (100, 140) and seen == sorted(seen)


def test_internationalized_domain_is_allowed() -> None:
    idn = c.parse_config({"proxy": {"allowed_domains": {"claude": ["api.xn--p1ai"]}}})
    assert idn.proxy.allowed_domains["claude"] == ("api.xn--p1ai",)


@pytest.mark.parametrize(
    "raw",
    [
        {"proxy": {"enabled": True}},
        {"proxy": {"enabled": False}},
        {"codex_base_url": "http://127.0.0.1:8731"},
        {"policy": {"agy_restart_lead_s": 300.0}},
        {"policy": {"agy_restart_deadline_lead_s": 60.0}},
        {"clients": [{"name": "c1", "key": KEY_A, "proxy_mode": True}]},
        {"clients": [{"name": "c1", "key": KEY_A, "proxy_mode": False}]},
        {"clients": [{"name": "c1", "key": KEY_A, "allow_agy_refresh_token": True}]},
    ],
)
def test_removed_direct_mode_config_keys_are_rejected(raw: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        c.parse_config(raw)
