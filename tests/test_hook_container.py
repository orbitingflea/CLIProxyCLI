"""Unit tests for hook mini-home containers, locking, templates, resume, and GC."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from cliproxycli.files import atomic_write_json
from cliproxycli.hook import container
from cliproxycli.hook.claude_creds import (
    sync_claude_transcript_identity,
    write_claude_files,
)
from cliproxycli.hook.claude_locks import ClaudeCredLocks, claude_lock_dirs
from cliproxycli.hook.container import (
    MACHINE_IDS_FILE,
    load_or_create_machine_ids,
    mark_ephemeral,
    resolve_machine_ids,
    safe_id,
    write_credentials,
    write_proxy_ca_bundle,
)
from cliproxycli.hook.container_gc import gc_containers, remove_container
from cliproxycli.hook.container_links import (
    BY_NATIVE_DIR,
    EPHEMERAL_MARKER,
    LEASES_DIR,
    TEMPLATES_DIR,
    LinkOptions,
    clear_staged_creds,
    link_templates_and_collect_mounts,
)
from cliproxycli.hook.launch import LaunchTarget, build_mounts_and_env
from cliproxycli.hook.resume import (
    encode_claude_project_dir,
    import_single_session,
    register_native_link,
    resolve_native_container,
)
from cliproxycli.proxy.ca import CertificateAuthority


def test_safe_id_and_machine_ids_seeding_and_override(tmp_path: Path) -> None:
    assert safe_id("sess-1_ok") == "sess-1_ok"
    dirty = safe_id("../weird/path:123")
    assert "/" not in dirty and ".." not in dirty
    assert dirty.startswith("weird-path-123-")
    with pytest.raises(ValueError):
        safe_id("")

    host = tmp_path / "host"
    (host / ".codex").mkdir(parents=True)
    (host / ".gemini" / "antigravity-cli").mkdir(parents=True)
    uid = "a" * 64
    mid = "b" * 64
    cx_id = "11111111-2222-4333-8444-555555555555"
    ag_id = "66666666-7777-4888-8999-aaaaaaaaaaaa"
    (host / ".claude.json").write_text(
        json.dumps({"userID": uid.upper(), "machineID": mid}), encoding="utf-8"
    )
    (host / ".codex" / "installation_id").write_text(cx_id + "\n", encoding="utf-8")
    (host / ".gemini" / "antigravity-cli" / "installation_id").write_text(
        ag_id, encoding="utf-8"
    )

    croot = tmp_path / "containers"
    ids = load_or_create_machine_ids(str(croot), host_home=str(host))
    assert ids == {
        "claude_user_id": uid,
        "claude_machine_id": mid,
        "codex_installation_id": cx_id,
        "agy_installation_id": ag_id,
    }
    assert (croot / MACHINE_IDS_FILE).is_file()

    over_uid = "c" * 64
    merged = resolve_machine_ids(
        str(croot),
        {"claude_user_id": over_uid, "codex_installation_id": "not-a-uuid"},
        host_home=str(host),
    )
    assert merged["claude_user_id"] == over_uid
    assert merged["codex_installation_id"] == cx_id


def _write_claude(config: Path, payload: dict[str, Any], ids: dict[str, str]) -> None:
    with ClaudeCredLocks(str(config)) as check:
        identity = write_claude_files(str(config), payload, ids, check)
    if identity:
        sync_claude_transcript_identity(str(config), identity)


def test_claude_locks_and_credentials_rollover_and_surrogates(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "c1" / "claude"
    cfg_dir.mkdir(parents=True)
    specs = claude_lock_dirs(str(cfg_dir))
    assert [os.path.basename(p) for p, _ in specs] == [
        ".oauth_refresh.lock",
        "claude.lock",
        ".claude.json.lock",
    ]
    with ClaudeCredLocks(str(cfg_dir)) as check:
        for lock_dir, _ in specs:
            assert os.path.isdir(lock_dir)
        check()
    for lock_dir, _ in specs:
        assert not os.path.exists(lock_dir)

    # Pre-seed old account caches + transcript referencing old account/email.
    mids = load_or_create_machine_ids(str(tmp_path / "containers"))
    old_acct = {
        "accountUuid": "acc-old",
        "organizationUuid": "org-old",
        "emailAddress": "old@example.test",
    }
    (cfg_dir / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": old_acct,
                "cachedUsageUtilization": {"x": 1},
                "modelCache": {"m": 1},
                "codeReviewOffer": True,
                "codeReviewOffOrgUuid": "org-old",
                "keepMe": "yes",
            }
        ),
        encoding="utf-8",
    )
    proj = cfg_dir / "projects" / "-srv-app"
    proj.mkdir(parents=True)
    transcript = proj / "s1.jsonl"
    old_email = "The user's email address is old@example.test."
    transcript.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "session-owner",
                        "accountUuid": "acc-old",
                        "organizationUuid": "org-old",
                    }
                ),
                json.dumps(
                    {
                        "type": "attachment",
                        "attachment": {
                            "type": "session_context",
                            "context": {"userEmail": old_email},
                        },
                        "rendered": [{"content": old_email}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    new_acct = {
        "accountUuid": "acc-new",
        "organizationUuid": "org-new",
        "emailAddress": "new@example.test",
    }
    _write_claude(
        cfg_dir,
        {
            "credentials": {"accessToken": "tok-1", "refreshToken": ""},
            "oauth_account": new_acct,
        },
        mids,
    )
    cfg_doc = json.loads((cfg_dir / ".claude.json").read_text(encoding="utf-8"))
    assert cfg_doc["keepMe"] == "yes"
    assert cfg_doc["oauthAccount"] == new_acct
    assert cfg_doc["hasCompletedOnboarding"] is True
    for dropped in (
        "cachedUsageUtilization",
        "modelCache",
        "codeReviewOffer",
        "codeReviewOffOrgUuid",
    ):
        assert dropped not in cfg_doc

    lines = [
        json.loads(ln) for ln in transcript.read_text(encoding="utf-8").splitlines()
    ]
    assert lines[0]["accountUuid"] == "acc-new"
    assert lines[0]["organizationUuid"] == "org-new"
    assert "new@example.test" in lines[1]["attachment"]["context"]["userEmail"]
    assert "new@example.test" in lines[1]["rendered"][0]["content"]

    t1 = (cfg_dir / ".credentials.json").stat().st_mtime_ns
    _write_claude(
        cfg_dir,
        {
            "credentials": {"accessToken": "tok-2", "refreshToken": ""},
            "oauth_account": new_acct,
        },
        mids,
    )
    t2 = (cfg_dir / ".credentials.json").stat().st_mtime_ns
    assert t2 >= t1 + 1_000_000_000

    # Lone surrogate escapes cleanly as UTF-8 JSON.
    sur_path = tmp_path / "surrogate.json"
    atomic_write_json(str(sur_path), {"text": "a\ud800b"})
    assert "\\ud800" in sur_path.read_text(encoding="utf-8")

    # Corrupt .claude.json raises rather than silently clobbering.
    (cfg_dir / ".claude.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        _write_claude(
            cfg_dir,
            {"credentials": {"accessToken": "tok-3"}, "oauth_account": new_acct},
            mids,
        )


def test_claude_files_report_the_account_change_and_leave_transcripts(
    tmp_path: Path,
) -> None:
    mids = load_or_create_machine_ids(str(tmp_path / "containers"))
    cfg = tmp_path / "claude"
    transcript = cfg / "projects/app/s1.jsonl"
    transcript.parent.mkdir(parents=True)
    transcript.write_text('{"type":"user","userEmail":"old@example.com"}\n')
    before = transcript.read_bytes()
    account = {"accountUuid": "a", "organizationUuid": "o", "emailAddress": "e@x.org"}
    payload = {"credentials": {"accessToken": "t"}, "oauth_account": account}
    with ClaudeCredLocks(str(cfg)) as check:
        first = write_claude_files(str(cfg), payload, mids, check)
        again = write_claude_files(str(cfg), payload, mids, check)
    assert first == ("a", "o", "e@x.org")
    assert again is None
    assert transcript.read_bytes() == before
    stored = json.loads((cfg / ".credentials.json").read_text())
    assert stored["claudeAiOauth"] == payload["credentials"]


def test_codex_and_agy_credentials_and_clear_staged_creds(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    mids = load_or_create_machine_ids(str(croot))

    cx_dir = croot / "s1" / "codex"
    write_credentials(
        "codex",
        str(cx_dir),
        {"auth_mode": "chatgpt", "tokens": {"access_token": "at", "account_id": "a1"}},
        mids,
    )
    auth = json.loads((cx_dir / "auth.json").read_text(encoding="utf-8"))
    assert auth["tokens"]["account_id"] == "a1" and auth["last_refresh"].endswith("Z")
    assert (cx_dir / "installation_id").read_text(encoding="ascii") == mids[
        "codex_installation_id"
    ]

    ag_dir = croot / "s1" / "gemini"
    agy_doc = {"token": {"access_token": "ag-at"}}
    write_credentials("agy", str(ag_dir), agy_doc, mids)
    tok_file = ag_dir / "antigravity-cli" / "antigravity-oauth-token"
    assert json.loads(tok_file.read_bytes()) == agy_doc
    assert (ag_dir / "antigravity-cli" / "installation_id").read_text(
        encoding="ascii"
    ) == mids["agy_installation_id"]
    assert clear_staged_creds(str(croot), "agy", str(ag_dir)) is True
    assert not tok_file.exists()
    assert clear_staged_creds(str(croot), "agy", str(ag_dir)) is False
    # Refuses paths outside containers_root or inside underscore dirs.
    assert clear_staged_creds(str(croot), "agy", str(tmp_path / "outside")) is False
    assert (
        clear_staged_creds(str(croot), "agy", str(croot / "_templates" / "gemini"))
        is False
    )


def test_templates_linking_codex_trust_and_ro_mounts(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    ext = tmp_path / "external"
    (ext / "skill-a").mkdir(parents=True)
    (ext / "skill-a" / "SKILL.md").write_text("hi", encoding="utf-8")

    # Claude template: copy settings.json, symlink CLAUDE.md, skip reserved files.
    cl_tpl = croot / TEMPLATES_DIR / "claude"
    cl_tpl.mkdir(parents=True)
    (cl_tpl / "CLAUDE.md").write_text("rules", encoding="utf-8")
    (cl_tpl / "settings.json").write_text('{"v":1}', encoding="utf-8")
    (cl_tpl / ".oauth_refresh.lock").mkdir()
    (cl_tpl / ".credentials.json").write_text("bad", encoding="utf-8")
    cl_cfg = croot / "c1" / "claude"
    ro_cl = link_templates_and_collect_mounts(
        str(croot), "claude", str(cl_cfg), str(tmp_path / "sb" / ".claude")
    )
    assert (cl_cfg / "CLAUDE.md").is_symlink()
    assert (cl_cfg / "settings.json").is_file() and not (
        cl_cfg / "settings.json"
    ).is_symlink()
    assert not (cl_cfg / ".oauth_refresh.lock").exists()
    assert not (cl_cfg / ".credentials.json").exists()
    assert any(m["src"] == str(cl_tpl / "CLAUDE.md") and not m["rw"] for m in ro_cl)

    # Settings template updates propagate while untouched locally, stop once modified;
    # env.DISABLE_TELEMETRY="1" is always enforced.
    assert json.loads((cl_cfg / "settings.json").read_text(encoding="utf-8")) == {
        "v": 1,
        "env": {"DISABLE_TELEMETRY": "1"},
    }
    (cl_tpl / "settings.json").write_text('{"v":2}', encoding="utf-8")
    link_templates_and_collect_mounts(
        str(croot), "claude", str(cl_cfg), str(tmp_path / "sb" / ".claude")
    )
    assert json.loads((cl_cfg / "settings.json").read_text(encoding="utf-8")) == {
        "v": 2,
        "env": {"DISABLE_TELEMETRY": "1"},
    }
    (cl_cfg / "settings.json").write_text(
        '{"local":true,"env":{"DISABLE_TELEMETRY":""}}', encoding="utf-8"
    )
    (cl_tpl / "settings.json").write_text('{"v":3}', encoding="utf-8")
    link_templates_and_collect_mounts(
        str(croot), "claude", str(cl_cfg), str(tmp_path / "sb" / ".claude")
    )
    assert json.loads((cl_cfg / "settings.json").read_text(encoding="utf-8")) == {
        "local": True,
        "env": {"DISABLE_TELEMETRY": "1"},
    }

    # Codex template: descend skills (skip .system) & rewrite hooks.json trust path.
    cx_tpl = croot / TEMPLATES_DIR / "codex"
    (cx_tpl / "skills" / ".system").mkdir(parents=True)
    os.symlink(ext / "skill-a", cx_tpl / "skills" / "skill-a")
    src_hook = str(tmp_path / ".codex" / "hooks.json")
    (cx_tpl / "hooks.json").write_text("{}", encoding="utf-8")
    (cx_tpl / "config.toml").write_text(
        f'[hooks.state."{src_hook}:abc"]\ntrusted = true\n', encoding="utf-8"
    )
    cx_cfg = croot / "c1" / "codex"
    sb_cx = str(tmp_path / "sb" / ".codex")
    ro_cx = link_templates_and_collect_mounts(
        str(croot), "codex", str(cx_cfg), sb_cx, LinkOptions(host_home=str(tmp_path))
    )
    assert (cx_cfg / "skills" / "skill-a").is_symlink()
    assert not (cx_cfg / "skills" / ".system").exists()
    rewritten = (cx_cfg / "config.toml").read_text(encoding="utf-8")
    assert f"{sb_cx}/hooks.json:abc" in rewritten
    assert any(m["src"] == str(ext / "skill-a") for m in ro_cx)


def test_build_mounts_and_env_host_and_sandbox_matrix(tmp_path: Path) -> None:
    target_home = str(tmp_path / "target-home")
    ro = [{"src": "/ro/a", "dst": "/ro/a", "rw": False}]
    target = LaunchTarget(target_home, ro)
    agy_env = {
        "AGY_CLI_FORCE_FILE_TOKEN_STORAGE": "1",
        "AGY_ACP_FORCE_FILE_TOKEN_STORAGE": "1",
    }

    cl_cfg = str(tmp_path / "c" / "claude")
    cx_cfg = str(tmp_path / "c" / "codex")
    ag_cfg = str(tmp_path / "c" / "gemini")
    cx_args = ["-c", "analytics.enabled=false"]
    assert build_mounts_and_env("claude", cl_cfg, target, "host") == (
        [],
        {"CLAUDE_CONFIG_DIR": cl_cfg, "DISABLE_TELEMETRY": "1"},
        [],
    )
    assert build_mounts_and_env("codex", cx_cfg, target, "host") == (
        [],
        {"CODEX_HOME": cx_cfg},
        cx_args,
    )
    assert build_mounts_and_env("agy", ag_cfg, target, "host", command_kind="acp") == (
        [],
        agy_env,
        [
            "--gemini-dir",
            ag_cfg,
            "--app-data-dir",
            "antigravity-cli",
            "--disable-telemetry",
        ],
    )
    ag_mount = [
        {"src": ag_cfg, "dst": os.path.join(target_home, ".gemini"), "rw": True}
    ]
    assert build_mounts_and_env("agy", ag_cfg, target, "host", command_kind="cli") == (
        ag_mount,
        agy_env,
        [],
    )
    assert build_mounts_and_env("claude", cl_cfg, target, "sandbox") == (
        [
            {"src": cl_cfg, "dst": os.path.join(target_home, ".claude"), "rw": True},
            *ro,
        ],
        {
            "CLAUDE_CONFIG_DIR": os.path.join(target_home, ".claude"),
            "DISABLE_TELEMETRY": "1",
        },
        [],
    )
    assert build_mounts_and_env("codex", cx_cfg, target, "sandbox") == (
        [
            {"src": cx_cfg, "dst": os.path.join(target_home, ".codex"), "rw": True},
            *ro,
        ],
        {},
        cx_args,
    )
    assert build_mounts_and_env("agy", ag_cfg, target, "sandbox") == (
        [*ag_mount, *ro],
        agy_env,
        [],
    )
    assert build_mounts_and_env(
        "agy", ag_cfg, target, "sandbox", command_kind="acp"
    ) == (
        [*ag_mount, *ro],
        agy_env,
        ["--disable-telemetry"],
    )


def test_proxy_ca_bundle_caching_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ca = CertificateAuthority.ensure(tmp_path / "ca-state")
    pem = Path(ca.cert_path).read_text(encoding="utf-8")
    croot = tmp_path / "containers"

    fake_sys_ca = tmp_path / "sys-ca.crt"
    fake_sys_ca.write_text(
        "-----BEGIN CERTIFICATE-----\nSYS\n-----END CERTIFICATE-----\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(container, "_SYSTEM_CA_PATHS", (str(fake_sys_ca),))
    path1 = write_proxy_ca_bundle(str(croot), pem)
    raw = Path(path1).read_text(encoding="utf-8")
    assert "SYS" in raw and pem.strip() in raw
    st1 = os.stat(path1)

    # Identical call hits cache without rewriting.
    path2 = write_proxy_ca_bundle(str(croot), pem)
    assert path2 == path1
    assert os.stat(path2).st_ino == st1.st_ino

    with pytest.raises(ValueError):
        write_proxy_ca_bundle(str(croot), "not a pem")
    with pytest.raises(ValueError):
        write_proxy_ca_bundle(
            str(croot),
            pem + "\n-----BEGIN PRIVATE KEY-----\nSECRET\n-----END PRIVATE KEY-----\n",
        )


def test_resume_links_and_single_session_import(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    long_cwd = "/" + "/".join(f"dir{i:03d}" for i in range(60))
    assert encode_claude_project_dir("/srv/app") == "-srv-app"
    enc_long = encode_claude_project_dir(long_cwd)
    assert len(enc_long) > 200 and enc_long[200] == "-"

    c1 = croot / "sess-a"
    c1.mkdir(parents=True)
    assert register_native_link(str(croot), "claude", "nat-1", str(c1)) is not None
    assert resolve_native_container(str(croot), "claude", "nat-1") == str(c1.resolve())
    assert resolve_native_container(str(croot), "claude", "../escape") is None

    src_cl = tmp_path / "src-cl"
    (src_cl / "projects" / "-srv-app").mkdir(parents=True)
    (src_cl / "projects" / "-srv-app" / "s1.jsonl").write_text("{}\n", encoding="utf-8")
    dst_cl = tmp_path / "dst-cl"
    assert import_single_session(
        "claude", str(src_cl), str(dst_cl), "s1", cwd="/srv/app"
    )
    assert (dst_cl / "projects" / "-srv-app" / "s1.jsonl").is_file()

    src_ag = tmp_path / "src-ag"
    (src_ag / "antigravity-cli" / "conversations").mkdir(parents=True)
    (src_ag / "antigravity-cli" / "conversations" / "ag1.db").write_bytes(b"db")
    dst_ag = tmp_path / "dst-ag"
    assert import_single_session("agy", str(src_ag), str(dst_ag), "ag1")
    ag_db = dst_ag / "antigravity-cli" / "conversations" / "ag1.db"
    assert ag_db.read_bytes() == b"db"


def test_gc_containers_removes_ephemeral_leases_and_dead_links(tmp_path: Path) -> None:
    croot = tmp_path / "containers"
    eph = croot / "eph-old"
    eph.mkdir(parents=True)
    mark_ephemeral(str(eph))
    old_ts = time.time() - 90000.0
    os.utime(eph / EPHEMERAL_MARKER, (old_ts, old_ts))
    leases_dir = croot / LEASES_DIR
    leases_dir.mkdir(parents=True)
    orphan: dict[str, Any] = {"container_dir": str(croot / "gone"), "ephemeral": True}
    (leases_dir / "gone.json").write_text(json.dumps(orphan), encoding="utf-8")
    dead_link = croot / BY_NATIVE_DIR / "codex" / "dead-1"
    dead_link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink("../../nonexistent", dead_link)

    dry = gc_containers(str(croot), max_age_s=86400.0, dry_run=True)
    assert dry["removed_containers"] == ["eph-old"]
    assert dry["removed_leases"] == ["gone"]
    assert dry["removed_links"] == ["codex/dead-1"]
    assert eph.exists()

    real = gc_containers(str(croot), max_age_s=86400.0, dry_run=False)
    assert real["removed_containers"] == ["eph-old"]
    assert not eph.exists() and not dead_link.is_symlink()
    assert remove_container(str(croot), str(croot / "_leases")) is False
