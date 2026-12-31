"""Layer 1: deterministic-seeded filesystem/mount differential fuzzer."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from _diff_fuzz_model import (
    FsFuzzCase,
    SandboxView,
    generate_fs_cases,
    make_cred_payload,
    reserved_entries,
    seed_template_world,
)
from e2e.wire_fuzz_pki import make_agy_doc, make_claude_creds, make_codex_tokens
from e2e.wire_fuzz_seed import snapshot_dir, write_file

from cliproxycli.config import parse_config
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.hook.claude_creds import write_claude_files
from cliproxycli.hook.claude_locks import ClaudeCredLocks
from cliproxycli.hook.container import (
    load_or_create_machine_ids,
    write_credentials,
)
from cliproxycli.hook.container_links import (
    TEMPLATES_DIR,
    LinkOptions,
    clear_staged_creds,
    link_templates_and_collect_mounts,
)
from cliproxycli.hook.launch import LaunchTarget, build_mounts_and_env
from cliproxycli.hook.link_check import PROVIDER_DOTDIR, PROVIDER_SUBDIR
from cliproxycli.hook.protocol import prepare, release
from cliproxycli.hook.state import HookConfig
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE

DEFAULT_SEED = int(os.environ.get("CLIPROXYCLI_FUZZ_SEED", "20261206"))
DEFAULT_CASES = int(os.environ.get("CLIPROXYCLI_FUZZ_CASES", "36"))
_NOW = 1_800_000_000.0


def _check_launch_spec(
    case: FsFuzzCase,
    host_cfg: Path,
    mount_dst: Path,
    launch: tuple[list[dict[str, Any]], dict[str, str], list[str]],
) -> None:
    mounts, env, extra = launch
    if case.mode == "host":
        if case.provider == "claude":
            assert mounts == [] and extra == []
            assert env == {
                "CLAUDE_CONFIG_DIR": str(host_cfg),
                "DISABLE_TELEMETRY": "1",
            }
        elif case.provider == "codex":
            assert mounts == [] and extra == ["-c", "analytics.enabled=false"]
            assert env == {"CODEX_HOME": str(host_cfg)}
        elif case.command_kind == "acp":
            assert mounts == []
            assert extra == [
                "--gemini-dir",
                str(host_cfg),
                "--app-data-dir",
                "antigravity-cli",
                "--disable-telemetry",
            ]
            assert env["AGY_ACP_FORCE_FILE_TOKEN_STORAGE"] == "1"
        else:
            assert mounts == [{"src": str(host_cfg), "dst": str(mount_dst), "rw": True}]
            assert extra == []
            assert env["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] == "1"
    else:
        if case.provider == "claude":
            assert extra == []
            assert env == {
                "CLAUDE_CONFIG_DIR": str(mount_dst),
                "DISABLE_TELEMETRY": "1",
            }
        elif case.provider == "codex":
            assert extra == ["-c", "analytics.enabled=false"]
            assert env == {}
        elif case.command_kind == "acp":
            assert extra == ["--disable-telemetry"]
            assert env["AGY_ACP_FORCE_FILE_TOKEN_STORAGE"] == "1"
        else:
            assert extra == []
            assert env["AGY_CLI_FORCE_FILE_TOKEN_STORAGE"] == "1"
        assert mounts[0] == {"src": str(host_cfg), "dst": str(mount_dst), "rw": True}
        ro_mounts = mounts[1:]
        assert all(m["rw"] is False for m in ro_mounts)
        ro_srcs = [m["src"] for m in ro_mounts]
        assert len(ro_srcs) == len(set(ro_srcs))


def _check_runtime_writability(
    case: FsFuzzCase,
    croot: Path,
    host_cfg: Path,
    mount_dst: Path,
    view: SandboxView | None,
) -> None:
    assert not host_cfg.is_symlink()
    if case.provider == "codex":
        assert (host_cfg / "skills").is_dir()
        assert not (host_cfg / "skills").is_symlink()
        if view is not None:
            assert view.is_writable_dir(str(mount_dst / "skills"))
        (host_cfg / "skills" / ".system").mkdir(exist_ok=True)
    if case.provider == "agy":
        assert (host_cfg / "antigravity-cli").is_dir()
        assert not (host_cfg / "antigravity-cli").is_symlink()
        if view is not None:
            assert view.is_writable_dir(str(mount_dst / "antigravity-cli"))
        assert clear_staged_creds(str(croot), "agy", str(host_cfg)) is True
        assert not (host_cfg / "antigravity-cli" / "antigravity-oauth-token").exists()
    (host_cfg / "runtime_probe.tmp").write_text("ok", encoding="utf-8")


def _assert_reserved_excluded(host_cfg: Path, case: FsFuzzCase) -> None:
    if not case.include_reserved:
        return
    parent, names = reserved_entries(host_cfg, case.provider)
    for name in names:
        cand = parent / name
        assert not cand.is_symlink()
        if cand.is_file():
            assert cand.read_text(encoding="utf-8") != "should-never-link"


def _check_case_fs_parity(tmp_path: Path, case: FsFuzzCase) -> None:
    root = tmp_path / f"case_{case.case_idx:03d}"
    host_home = root / "home"
    host_home.mkdir(parents=True)
    target_home = (
        root / "sandbox-home"
        if case.mode == "sandbox" and case.sandbox_alt_home
        else host_home
    )
    croot = host_home / ".agent-containers"
    mount_dst = target_home / PROVIDER_DOTDIR[case.provider]
    expected = seed_template_world(root, croot, mount_dst, case)
    tpl_before = snapshot_dir(croot / TEMPLATES_DIR)

    host_cfg = croot / f"sess-{case.case_idx:03d}" / PROVIDER_SUBDIR[case.provider]
    ids = load_or_create_machine_ids(str(croot), host_home=str(host_home))
    ro_mounts = link_templates_and_collect_mounts(
        str(croot),
        case.provider,
        str(host_cfg),
        str(mount_dst),
        LinkOptions(mode=case.mode, host_home=str(host_home)),
    )
    payload = make_cred_payload(case.provider, f"c{case.case_idx}")
    if case.provider == "claude":
        with ClaudeCredLocks(str(host_cfg)) as check:
            write_claude_files(str(host_cfg), payload, ids, check)
    else:
        write_credentials(case.provider, str(host_cfg), payload, ids)
    launch = build_mounts_and_env(
        case.provider,
        str(host_cfg),
        LaunchTarget(str(target_home), ro_mounts),
        case.mode,
        command_kind=case.command_kind,
    )
    _check_launch_spec(case, host_cfg, mount_dst, launch)

    view = SandboxView(launch[0]) if case.mode == "sandbox" else None
    for rel, want in expected.items():
        got = (
            view.read_bytes(str(mount_dst / rel))
            if view is not None
            else (host_cfg / rel).read_bytes()
        )
        assert got == want, f"seed={case.seed} idx={case.case_idx} diff {rel}"
    for forbidden in ("loop_a", "loop_b", "dangling.txt", "backref.txt"):
        assert not os.path.lexists(host_cfg / forbidden)
    _assert_reserved_excluded(host_cfg, case)
    if case.provider == "claude":
        cl_settings = json.loads(
            (host_cfg / "settings.json").read_text(encoding="utf-8")
        )
        assert cl_settings["env"]["DISABLE_TELEMETRY"] == "1"
    _check_runtime_writability(case, croot, host_cfg, mount_dst, view)
    assert snapshot_dir(croot / TEMPLATES_DIR) == tpl_before


@pytest.mark.parametrize(
    "case",
    generate_fs_cases(DEFAULT_SEED, DEFAULT_CASES),
    ids=lambda c: f"s{c.seed}_i{c.case_idx:02d}_{c.provider}_{c.mode}_{c.command_kind}",
)
def test_layer1_fs_mount_differential_fuzz(tmp_path: Path, case: FsFuzzCase) -> None:
    _check_case_fs_parity(tmp_path, case)


def _check_provider_cred_and_id(prov: str, hdir: Path) -> str:
    if prov == "claude":
        cred = hdir / ".credentials.json"
        assert stat.S_IMODE(os.stat(cred).st_mode) == 0o600
        cfg_doc = json.loads((hdir / ".claude.json").read_text(encoding="utf-8"))
        return str(cfg_doc["userID"])
    if prov == "codex":
        assert stat.S_IMODE(os.stat(hdir / "auth.json").st_mode) == 0o600
        return (hdir / "installation_id").read_text(encoding="utf-8")
    tok_p = hdir / "antigravity-cli" / "antigravity-oauth-token"
    assert stat.S_IMODE(os.stat(tok_p).st_mode) == 0o600
    return (hdir / "antigravity-cli" / "installation_id").read_text(encoding="utf-8")


def _seed_default_home(home: Path) -> dict[str, tuple[str, str]]:
    for dot in (".claude", ".codex", ".gemini"):
        d = home / dot
        d.mkdir(parents=True)
        (d / "sentinel.txt").write_text("keep-untouched", encoding="utf-8")
    (home / ".claude.json").write_text('{"sentinel":true}', encoding="utf-8")
    return snapshot_dir(home)


def _assert_defaults_unchanged(
    home: Path, before_all: dict[str, tuple[str, str]]
) -> None:
    for rel_name in (".claude", ".codex", ".gemini", ".claude.json"):
        if (home / rel_name).is_dir():
            before = {
                k[len(rel_name) + 1 :] if k != rel_name else ".": v
                for k, v in before_all.items()
                if k == rel_name or k.startswith(rel_name + os.sep)
            }
            assert snapshot_dir(home / rel_name) == before
        else:
            assert (home / rel_name).read_text(encoding="utf-8") == '{"sentinel":true}'


def _seed_private_accounts(
    state: Path, accounts: tuple[tuple[str, str], ...]
) -> list[str]:
    secrets: list[str] = []
    for idx, (aid, prov) in enumerate(accounts, start=1):
        home = state / "accounts" / aid / "home"
        if prov == "claude":
            creds, acct = make_claude_creds(idx, int(_NOW))
            secrets.extend((creds["accessToken"], creds["refreshToken"]))
            write_file(home / ".credentials.json", json.dumps({"claudeAiOauth": creds}))
            write_file(home / ".claude.json", json.dumps({"oauthAccount": acct}))
        elif prov == "codex":
            tokens = make_codex_tokens(idx, int(_NOW))
            secrets.extend(v for k, v in tokens.items() if k.endswith("_token"))
            write_file(
                home / "auth.json",
                json.dumps(
                    {
                        "auth_mode": "chatgpt",
                        "OPENAI_API_KEY": None,
                        "tokens": tokens,
                    }
                ),
            )
        else:
            doc = make_agy_doc(idx, int(_NOW))
            secrets.extend(
                (doc["token"]["access_token"], doc["token"]["refresh_token"])
            )
            write_file(home / AGY_TOKEN_FILE, json.dumps(doc))
    return secrets


def test_layer1_detects_codex_id_token_alone(tmp_path: Path) -> None:
    secrets = _seed_private_accounts(tmp_path, (("cx-1", "codex"),))
    auth = json.loads((tmp_path / "accounts/cx-1/home/auth.json").read_text())
    proxy = tmp_path / "proxy"
    write_file(proxy / "auth.json", auth["tokens"]["id_token"])
    with pytest.raises(AssertionError, match="real secret leaked"):
        _assert_no_secrets_under(proxy, secrets)


def _start_test_daemon(
    tmp_path: Path,
    accounts: tuple[tuple[str, str], ...],
    runner_key: str,
) -> tuple[CLIProxyDaemon, PoolEngine, list[str]]:
    state = tmp_path / "state"
    secrets = _seed_private_accounts(state, accounts)
    cfg = parse_config(
        {
            "state_dir": str(state),
            "clients": [{"name": "runner", "key": runner_key, "role": "runner"}],
            "accounts": [
                {"id": aid, "provider": prov, "slug": aid} for aid, prov in accounts
            ],
        }
    )
    eng = PoolEngine(cfg, options=PoolOptions(clock=lambda: _NOW))
    srv = CLIProxyDaemon(
        eng,
        options=DaemonOptions(port=0, proxy_port=0, start_pool=False),
    ).start()
    return srv, eng, secrets


def _assert_no_secrets_under(root: Path, secrets: list[str]) -> None:
    for path in root.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        text = path.read_bytes().decode("utf-8", "replace")
        for sec in secrets:
            assert sec not in text, f"real secret leaked into {path}"


def test_layer1_lifecycle_and_default_home_isolation(tmp_path: Path) -> None:
    """Fuzz multi-step prepare/release sequences in proxy mode."""
    runner_key = "fuzz-runner-key-0123456789"
    srv, eng, secrets = _start_test_daemon(
        tmp_path,
        (("cl-1", "claude"), ("cx-1", "codex"), ("ag-1", "agy")),
        runner_key,
    )
    try:
        home = tmp_path / "user-home"
        defaults_before = _seed_default_home(home)
        croot = home / ".agent-containers"
        hcfg = HookConfig(srv.base_url, runner_key, str(croot), str(home))
        seen_ids: dict[str, set[str]] = {"claude": set(), "codex": set(), "agy": set()}
        seq = ("claude", "codex", "agy", "claude", "codex", "agy")
        for idx, prov in enumerate(seq):
            mode = "sandbox" if idx % 2 else "host"
            prep = prepare(
                hcfg,
                {
                    "v": 1,
                    "session_id": f"life-{idx}",
                    "provider": prov,
                    "lane": "call" if idx < 3 else "long",
                    "cwd": str(tmp_path),
                    "mode": mode,
                    "target_home": (
                        str(tmp_path / "sb-home") if mode == "sandbox" else None
                    ),
                    "command_kind": "acp" if prov == "agy" and idx >= 3 else "cli",
                    "ephemeral": idx < 3,
                },
            )
            assert "proxy_mode" not in prep
            env = prep["env"]
            assert env["HTTPS_PROXY"].startswith("http://")
            assert "HTTP_PROXY" not in env
            assert os.path.isfile(env["SSL_CERT_FILE"])
            if mode == "sandbox":
                assert any(
                    m["dst"] == env["SSL_CERT_FILE"] and m["rw"] is False
                    for m in prep["mounts"]
                )
            _assert_no_secrets_under(croot, secrets)
            hdir = Path(prep["host_config_dir"])
            seen_ids[prov].add(_check_provider_cred_and_id(prov, hdir))
            rel = release(
                hcfg,
                {
                    "v": 1,
                    "lease_id": prep["lease_id"],
                    "lease_epoch": prep["lease_epoch"],
                    "reason": "exit",
                },
            )
            assert rel["status"] == "released"
            if idx < 3:
                assert rel["cleaned"] is True and not hdir.parent.exists()
            elif prov == "agy":
                assert not (
                    hdir / "antigravity-cli" / "antigravity-oauth-token"
                ).exists()
        for prov, id_set in seen_ids.items():
            assert len(id_set) == 1, f"{prov} machine ID drifted: {id_set}"
        _assert_defaults_unchanged(home, defaults_before)
    finally:
        srv.stop()
        eng.close()
