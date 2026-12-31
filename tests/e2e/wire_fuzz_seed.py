"""Template, pool, and Case 1 vanilla directory seeders for Layer 2 fuzzing."""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import time
from pathlib import Path

from cliproxycli.hook.container import MACHINE_IDS_FILE
from cliproxycli.hook.container_links import (
    PROVIDER_SUBDIR,
    TEMPLATES_DIR,
)
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from e2e.wire_fuzz_pki import (
    ADMIN_KEY,
    FIXED_MACHINE_IDS,
    RUNNER_KEY,
    make_agy_doc,
    make_claude_creds,
    make_codex_tokens,
)
from e2e.wire_fuzz_spec import WireFuzzSpec

HOOK_MARKER = "FUZZ_CODEX_HOOK_MARKER"


def write_file(path: Path, text: str, mode: int = 0o600) -> None:
    """Create parent dirs, write UTF-8 `text`, and chmod `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    os.chmod(path, mode)


def codex_trust_hash(event_snake: str, cmd: str, timeout: int = 30) -> str:
    """Compute Codex hook trust hash matching official `hooks.json` schema."""
    hook = {"async": False, "command": cmd, "timeout": timeout, "type": "command"}
    identity = {"event_name": event_snake, "hooks": [hook]}
    canon = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canon.encode("utf-8")).hexdigest()


def snapshot_dir(root: Path) -> dict[str, tuple[str, str]]:
    """Capture SHA-256 and symlink snapshot of `root`."""
    snap: dict[str, tuple[str, str]] = {}
    if not root.exists():
        return snap
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        snap[os.path.relpath(dirpath, root)] = ("dir", "")
        for name in [*dirnames, *filenames]:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            if os.path.islink(full):
                snap[rel] = ("link", os.readlink(full))
            elif os.path.isfile(full):
                digest = hashlib.sha256(Path(full).read_bytes()).hexdigest()
                snap[rel] = ("file", digest)
    return snap


def diff_snapshots(
    before: dict[str, tuple[str, str]], after: dict[str, tuple[str, str]]
) -> list[str]:
    """Return `+`/`-`/`~` path diff between two `snapshot_dir` maps."""
    diffs: list[str] = []
    for key in sorted(set(before) | set(after)):
        if key not in before:
            diffs.append(f"+{key}")
        elif key not in after:
            diffs.append(f"-{key}")
        elif before[key] != after[key]:
            diffs.append(f"~{key}")
    return diffs


def write_pool_config(
    cfg_path: Path,
    state_dir: Path,
    *,
    disabled: set[str] | None = None,
) -> None:
    """Write a validated `cliproxyclid` TOML config."""
    off = disabled or set()
    lines = [
        f"state_dir = {json.dumps(str(state_dir), ensure_ascii=False)}",
        "probe_s = 0",
        "poll_interval_s = 3600",
        "refresh_margin_s = 600",
        f'\n[[clients]]\nname = "fuzz-runner"\nkey = "{RUNNER_KEY}"\nrole = "runner"',
        f'\n[[clients]]\nname = "fuzz-admin"\nkey = "{ADMIN_KEY}"\nrole = "admin"',
    ]
    for aid, prov in (
        ("cl-1", "claude"),
        ("cl-2", "claude"),
        ("cx-1", "codex"),
        ("cx-2", "codex"),
        ("ag-1", "agy"),
        ("ag-2", "agy"),
    ):
        dis = "true" if aid in off else "false"
        lines.append(
            f'\n[[accounts]]\nid = "{aid}"\nprovider = "{prov}"\n'
            f'slug = "{aid}"\ndisabled = {dis}'
        )
    write_file(cfg_path, "\n".join(lines) + "\n", 0o600)


def _write_codex_auth(
    dst: Path, num: int, now_int: int, *, near_expiry: bool
) -> dict[str, str]:
    exp_s = 200 if near_expiry else 28800
    toks = make_codex_tokens(num, now_int, exp_offset_s=exp_s)
    lr = time.strftime(
        "%Y-%m-%dT%H:%M:%SZ",
        time.gmtime(now_int - 9 * 86400 if near_expiry else now_int),
    )
    doc = {
        "auth_mode": "chatgpt",
        "OPENAI_API_KEY": None,
        "tokens": toks,
        "last_refresh": lr,
    }
    write_file(dst / "auth.json", json.dumps(doc, indent=2))
    write_file(dst / "installation_id", FIXED_MACHINE_IDS["codex_installation_id"])
    return toks


def _claude_identity_json(acct: dict[str, object]) -> str:
    return json.dumps(
        {
            "userID": FIXED_MACHINE_IDS["claude_user_id"],
            "machineID": FIXED_MACHINE_IDS["claude_machine_id"],
            "oauthAccount": acct,
            "hasCompletedOnboarding": True,
        }
    )


def seed_pool_accounts(
    state_dir: Path, cfg_path: Path, now_int: int, spec: WireFuzzSpec
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Seed synthetic pool accounts and return `(primary_tokens, all_secrets)`."""
    tokens_out: dict[str, str] = {}
    secrets: list[str] = []
    for num in (1, 2):
        cl_creds, cl_acct = make_claude_creds(num, now_int)
        secrets.extend((cl_creds["accessToken"], cl_creds["refreshToken"]))
        if num == 1:
            tokens_out["claude"] = cl_creds["accessToken"]
        cl_home = state_dir / "accounts" / f"cl-{num}" / "home"
        write_file(
            cl_home / ".credentials.json", json.dumps({"claudeAiOauth": cl_creds})
        )
        write_file(cl_home / ".claude.json", _claude_identity_json(cl_acct))
        cx_home = state_dir / "accounts" / f"cx-{num}" / "home"
        near = num == 1 and spec.token_state == "near_expiry"
        cx = _write_codex_auth(cx_home, num, now_int, near_expiry=near)
        cx_ref = make_codex_tokens(num, now_int, exp_offset_s=32400, jti_suffix="-ref")
        secrets.extend(v for k, v in cx.items() if k.endswith("_token"))
        secrets.append(cx_ref["access_token"])
        if num == 1:
            tokens_out["codex"] = cx["access_token"]

        ag_doc = make_agy_doc(num, now_int)
        secrets.extend(
            (ag_doc["token"]["access_token"], ag_doc["token"]["refresh_token"])
        )
        if num == 1:
            tokens_out["agy"] = ag_doc["token"]["access_token"]
        ag_home = state_dir / "accounts" / f"ag-{num}" / "home"
        write_file(ag_home / AGY_TOKEN_FILE, json.dumps(ag_doc, separators=(",", ":")))
        write_file(
            ag_home / ".gemini" / "antigravity-cli" / "installation_id",
            FIXED_MACHINE_IDS["agy_installation_id"],
        )
    write_pool_config(
        cfg_path,
        state_dir,
        disabled={"cl-2", "cx-2", "ag-2"},
    )
    return tokens_out, tuple(secrets)


def _seed_codex_templates(
    tpl: Path, scratch: Path, home: Path, work: Path, codex_hooks: bool
) -> list[str]:
    write_file(tpl / "AGENTS.md", "Answer concisely.\n", 0o644)
    write_file(
        tpl / "skills" / "demo-skill" / "SKILL.md",
        "---\nname: demo-skill\ndescription: Demo codex skill.\n---\nOk.\n",
        0o644,
    )
    cfg_lines = [
        'model = "gpt-5.4"',
        "check_for_update_on_startup = false",
        f"[projects.{json.dumps(str(work), ensure_ascii=False)}]",
        'trust_level = "trusted"',
    ]
    markers: list[str] = []
    if codex_hooks:
        hook_py = scratch / "ipc" / "cx_hook.py"
        payload = {
            "hookSpecificOutput": {
                "hookEventName": "SessionStart",
                "additionalContext": HOOK_MARKER,
            }
        }
        write_file(
            hook_py,
            f"#!/usr/bin/env python3\nprint({json.dumps(json.dumps(payload))})\n",
            0o755,
        )
        hcmd = f"python3 {shlex.quote(str(hook_py))}"
        hhash = codex_trust_hash("session_start", hcmd, timeout=30)
        hooks_doc = {
            "hooks": {
                "SessionStart": [
                    {"hooks": [{"type": "command", "command": hcmd, "timeout": 30}]}
                ]
            }
        }
        write_file(tpl / "hooks.json", json.dumps(hooks_doc, indent=2), 0o644)
        trust_key = f"{home / '.codex' / 'hooks.json'}:session_start:0:0"
        cfg_lines += [
            "[features]",
            "codex_hooks = true",
            f"[hooks.state.{json.dumps(trust_key, ensure_ascii=False)}]",
            "enabled = true",
            f'trusted_hash = "{hhash}"',
        ]
        markers.append(HOOK_MARKER)
    write_file(tpl / "config.toml", "\n".join(cfg_lines) + "\n", 0o644)
    return markers


def _seed_claude_or_agy_templates(
    tpl: Path, ext_root: Path, spec: WireFuzzSpec
) -> list[str]:
    markers: list[str] = []
    if spec.provider == "claude":
        write_file(tpl / "CLAUDE.md", "Answer concisely.\n", 0o644)
        write_file(
            tpl / "settings.json",
            json.dumps({"permissions": {"defaultMode": "default"}}) + "\n",
            0o644,
        )
        write_file(
            tpl / "skills" / "local-skill" / "SKILL.md",
            "---\nname: local-skill\ndescription: Local skill.\n---\nOk.\n",
            0o644,
        )
        if spec.nested_ext_skills:
            ext_sk = ext_root / "skills" / "ext-fuzz-skill"
            write_file(
                ext_sk / "SKILL.md",
                "---\nname: ext-fuzz-skill\ndescription: Ext symlink skill.\n---\n",
                0o644,
            )
            os.symlink(str(ext_sk), tpl / "skills" / "ext-fuzz-skill")
            markers.append("ext-fuzz-skill")
        return markers
    write_file(tpl / "GEMINI.md", "Answer concisely.\n", 0o644)
    write_file(
        tpl / "antigravity-cli" / "skills" / "demo-skill" / "SKILL.md",
        "---\nname: demo-skill\ndescription: Demo agy skill.\n---\nOk.\n",
        0o644,
    )
    if spec.agy_config_dir:
        write_file(tpl / "config" / "hooks.json", "{}\n", 0o644)
        write_file(tpl / "config" / "mcp_config.json", '{"mcpServers":{}}\n', 0o644)
    return markers


def seed_home_and_templates(
    scratch: Path, home: Path, work: Path, spec: WireFuzzSpec
) -> tuple[Path, tuple[str, ...]]:
    """Reset home/work, seed default sentinels, `_templates`, and markers."""
    for path in (home, work):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    write_file(work / "README.md", f"# Fuzz {spec.case_id}\n", 0o644)
    for dot in (".claude", ".codex", ".gemini"):
        write_file(home / dot / "sentinel.txt", "default-untouched", 0o644)
    write_file(home / ".claude.json", '{"sentinel":"default-untouched"}', 0o600)
    croot = home / ".agent-containers"
    write_file(croot / MACHINE_IDS_FILE, json.dumps(FIXED_MACHINE_IDS, indent=2), 0o600)
    ext_root = scratch / "ext_store"
    if ext_root.exists():
        shutil.rmtree(ext_root)
    ext_root.mkdir(parents=True)
    tpl = croot / TEMPLATES_DIR / PROVIDER_SUBDIR[spec.provider]
    if spec.provider == "codex":
        markers = _seed_codex_templates(tpl, scratch, home, work, spec.codex_hooks)
    else:
        markers = _seed_claude_or_agy_templates(tpl, ext_root, spec)
    return ext_root, tuple(markers)


def update_vanilla_creds(
    dst: Path, spec: WireFuzzSpec, now_int: int, acct_num: int
) -> None:
    """Update credentials in-place in a Case 1 container (keeps transcripts)."""
    if spec.provider == "claude":
        creds, acct = make_claude_creds(acct_num, now_int)
        write_file(dst / ".credentials.json", json.dumps({"claudeAiOauth": creds}))
        write_file(dst / ".claude.json", _claude_identity_json(acct))
    elif spec.provider == "codex":
        near = acct_num == 1 and spec.token_state == "near_expiry"
        _write_codex_auth(dst, acct_num, now_int, near_expiry=near)
    else:
        doc = make_agy_doc(acct_num, now_int)
        write_file(
            dst / "antigravity-cli" / "antigravity-oauth-token",
            json.dumps(doc, separators=(",", ":")),
        )
        write_file(
            dst / "antigravity-cli" / "installation_id",
            FIXED_MACHINE_IDS["agy_installation_id"],
        )


def materialize_vanilla_container(
    dst: Path,
    croot: Path,
    spec: WireFuzzSpec,
    now_int: int,
    opts: tuple[int, Path | None] = (1, None),
) -> None:
    """Build Case 1 dereferenced vanilla container with real refresh tokens."""
    acct_num, trust_hooks_path = opts
    if dst.exists():
        shutil.rmtree(dst)
    tpl = croot / TEMPLATES_DIR / PROVIDER_SUBDIR[spec.provider]
    if tpl.exists():
        shutil.copytree(tpl, dst, symlinks=False)
    else:
        dst.mkdir(parents=True, exist_ok=True)
    update_vanilla_creds(dst, spec, now_int, acct_num)
    if spec.provider == "claude":
        settings_p = dst / "settings.json"
        doc = (
            json.loads(settings_p.read_text(encoding="utf-8"))
            if settings_p.exists()
            else {}
        )
        env_map = dict(doc.get("env") or {})
        env_map["DISABLE_TELEMETRY"] = "1"
        doc["env"] = env_map
        write_file(settings_p, json.dumps(doc, indent=2) + "\n", 0o600)
    if spec.provider == "codex" and spec.codex_hooks and trust_hooks_path:
        cfg_p = dst / "config.toml"
        text = cfg_p.read_text(encoding="utf-8")
        old_key = json.dumps(
            f"{croot.parent / '.codex' / 'hooks.json'}:session_start:0:0",
            ensure_ascii=False,
        )
        new_key = json.dumps(
            f"{trust_hooks_path}:session_start:0:0", ensure_ascii=False
        )
        cfg_p.write_text(text.replace(old_key, new_key), encoding="utf-8")
