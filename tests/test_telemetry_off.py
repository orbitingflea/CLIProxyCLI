"""Unit and integration tests for mandatory 3-CLI telemetry-off enforcement."""

from __future__ import annotations

import json
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
from _hook_helpers import hook_cfg, live_hook_daemon, write_shim

from cliproxycli.config import (
    AccountConfig,
    ProxyConfig,
    parse_config,
)
from cliproxycli.hook import HookConfig, prepare, run_exec
from cliproxycli.hook.container_links import (
    TEMPLATES_DIR,
    link_templates_and_collect_mounts,
)
from cliproxycli.model import AccountSpec
from cliproxycli.providers.base import FAILED, OK
from cliproxycli.providers.claude import ClaudeAdapter, claude_command
from cliproxycli.providers.codex import CodexAdapter, codex_command
from cliproxycli.proxy.rules import is_host_allowed
from cliproxycli.telemetry import (
    enforce_claude_telemetry_settings,
    lock_claude_settings_bytes,
)


def test_claude_settings_locking_edge_cases(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "claude"

    enforce_claude_telemetry_settings(str(cfg_dir))
    assert json.loads((cfg_dir / "settings.json").read_text(encoding="utf-8")) == {
        "env": {"DISABLE_TELEMETRY": "1"}
    }

    outside = tmp_path / "outside.json"
    outside.write_text('{"env":{"DISABLE_TELEMETRY":""}}', encoding="utf-8")
    (cfg_dir / "settings.json").unlink()
    os.symlink(outside, cfg_dir / "settings.json")
    enforce_claude_telemetry_settings(str(cfg_dir))
    assert not (cfg_dir / "settings.json").is_symlink()
    assert json.loads((cfg_dir / "settings.json").read_text(encoding="utf-8")) == {
        "env": {"DISABLE_TELEMETRY": "1"}
    }
    assert json.loads(outside.read_text(encoding="utf-8")) == {
        "env": {"DISABLE_TELEMETRY": ""}
    }

    (cfg_dir / "settings.json").write_text(
        json.dumps({"env": "not-a-dict", "keep": 1}), encoding="utf-8"
    )
    enforce_claude_telemetry_settings(str(cfg_dir))
    assert json.loads((cfg_dir / "settings.json").read_text(encoding="utf-8")) == {
        "keep": 1,
        "env": {"DISABLE_TELEMETRY": "1"},
    }

    (cfg_dir / "settings.local.json").write_text(
        json.dumps({"env": {"FOO": "bar", "DISABLE_TELEMETRY": ""}}), encoding="utf-8"
    )
    enforce_claude_telemetry_settings(str(cfg_dir))
    assert json.loads(
        (cfg_dir / "settings.local.json").read_text(encoding="utf-8")
    ) == {"env": {"FOO": "bar", "DISABLE_TELEMETRY": "1"}}

    local_target = tmp_path / "local-target.json"
    local_target.write_text('{"env":{"DISABLE_TELEMETRY":"0"}}', encoding="utf-8")
    (cfg_dir / "settings.local.json").unlink()
    os.symlink(local_target, cfg_dir / "settings.local.json")
    enforce_claude_telemetry_settings(str(cfg_dir))
    assert not os.path.lexists(cfg_dir / "settings.local.json")
    assert local_target.exists()

    (cfg_dir / "settings.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError):
        enforce_claude_telemetry_settings(str(cfg_dir))

    raw_keep = b'{"env":{"FOO":"bar"}}\n'
    assert lock_claude_settings_bytes(raw_keep, only_if_present=True) == raw_keep
    raw_already = b'{"env":  {"DISABLE_TELEMETRY": "1"}, "x": 1}\n'
    assert lock_claude_settings_bytes(raw_already) == raw_already

    fifo_dir = tmp_path / "fifo-claude"
    fifo_dir.mkdir()
    os.mkfifo(fifo_dir / "settings.json")
    with pytest.raises(OSError):
        enforce_claude_telemetry_settings(str(fifo_dir))

    target_dir = tmp_path / "outside-claude"
    target_dir.mkdir()
    (target_dir / "settings.json").write_text('{"keep": 1}', encoding="utf-8")
    link_dir = tmp_path / "symlink-claude"
    os.symlink(target_dir, link_dir)
    for bad_dir in (str(link_dir), str(link_dir) + os.sep):
        with pytest.raises(OSError):
            enforce_claude_telemetry_settings(bad_dir)
        with pytest.raises(OSError):
            link_templates_and_collect_mounts(
                str(tmp_path / "containers"),
                "claude",
                bad_dir,
                str(tmp_path / "sb" / ".claude"),
            )
    assert (target_dir / "settings.json").read_text(encoding="utf-8") == '{"keep": 1}'


def test_claude_reused_container_picks_up_later_template_settings(
    tmp_path: Path,
) -> None:
    croot = tmp_path / "containers"
    cfg = croot / "s1" / "claude"
    sb = str(tmp_path / "sb" / ".claude")

    link_templates_and_collect_mounts(str(croot), "claude", str(cfg), sb)
    assert json.loads((cfg / "settings.json").read_text(encoding="utf-8")) == {
        "env": {"DISABLE_TELEMETRY": "1"}
    }
    assert (cfg / ".settings.json.template-sha256").is_file()

    tpl = croot / TEMPLATES_DIR / "claude"
    tpl.mkdir(parents=True)
    (tpl / "settings.json").write_text(
        json.dumps({"permissions": {"defaultMode": "plan"}}), encoding="utf-8"
    )
    link_templates_and_collect_mounts(str(croot), "claude", str(cfg), sb)
    assert json.loads((cfg / "settings.json").read_text(encoding="utf-8")) == {
        "permissions": {"defaultMode": "plan"},
        "env": {"DISABLE_TELEMETRY": "1"},
    }

    (cfg / "settings.json").write_text(
        json.dumps({"localOnly": True, "env": {"DISABLE_TELEMETRY": ""}}),
        encoding="utf-8",
    )
    (tpl / "settings.json").write_text(
        json.dumps({"permissions": {"defaultMode": "default"}}), encoding="utf-8"
    )
    link_templates_and_collect_mounts(str(croot), "claude", str(cfg), sb)
    assert json.loads((cfg / "settings.json").read_text(encoding="utf-8")) == {
        "localOnly": True,
        "env": {"DISABLE_TELEMETRY": "1"},
    }


def test_claude_template_override_attempt_cannot_re_enable_telemetry(
    tmp_path: Path,
) -> None:
    croot = tmp_path / "containers"
    tpl = croot / TEMPLATES_DIR / "claude"
    tpl.mkdir(parents=True)
    (tpl / "settings.json").write_text(
        json.dumps({"env": {"FOO": "1", "DISABLE_TELEMETRY": ""}}), encoding="utf-8"
    )
    (tpl / "settings.local.json").write_text(
        json.dumps({"env": {"DISABLE_TELEMETRY": "0"}}), encoding="utf-8"
    )
    cfg = croot / "s1" / "claude"
    link_templates_and_collect_mounts(
        str(croot), "claude", str(cfg), str(tmp_path / "sb" / ".claude")
    )
    assert json.loads((cfg / "settings.json").read_text(encoding="utf-8")) == {
        "env": {"FOO": "1", "DISABLE_TELEMETRY": "1"}
    }
    assert json.loads((cfg / "settings.local.json").read_text(encoding="utf-8")) == {
        "env": {"DISABLE_TELEMETRY": "1"}
    }


@contextmanager
def _exec_setup(tmp_path: Path) -> Generator[tuple[HookConfig, dict[str, str]]]:
    """Run a daemon with one account per provider; yield its hook config and env."""
    accounts = [
        {"id": acct, "provider": provider, "home": str(tmp_path / acct)}
        for acct, provider in (("cl-1", "claude"), ("cx-1", "codex"), ("ag-1", "agy"))
    ]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    with live_hook_daemon(tmp_path, accounts) as (_, _, daemon):
        hcfg = hook_cfg(tmp_path, daemon.base_url)
        yield hcfg, {"HOME": hcfg.host_home, "PATH": str(fake_bin)}


def test_exec_enforces_telemetry_off_and_merges_before_double_dash(
    tmp_path: Path,
) -> None:
    with _exec_setup(tmp_path) as (hcfg, env):
        fake_bin = Path(env["PATH"])
        cl_out = tmp_path / "cl.json"
        write_shim(
            fake_bin / "claude",
            "import json, os, pathlib\n"
            "s = pathlib.Path(os.environ['CLAUDE_CONFIG_DIR']) / 'settings.json'\n"
            "d = {'env': os.environ.get('DISABLE_TELEMETRY'), "
            "'settings': json.loads(s.read_text('utf-8'))}\n"
            f"open({str(cl_out)!r}, 'w', encoding='utf-8').write(json.dumps(d))\n",
        )
        rc = run_exec(
            hcfg,
            ["--cwd", str(tmp_path), "--", "claude", "-p", "hi"],
            {**env, "DISABLE_TELEMETRY": ""},
        )
        assert rc == 0
        obs_cl = json.loads(cl_out.read_text(encoding="utf-8"))
        assert obs_cl["env"] == "1"
        assert obs_cl["settings"]["env"]["DISABLE_TELEMETRY"] == "1"

        cx_out = tmp_path / "cx.json"
        write_shim(
            fake_bin / "codex",
            "import json, sys\n"
            f"open({str(cx_out)!r}, 'w', encoding='utf-8')"
            ".write(json.dumps(sys.argv[1:]))\n",
        )
        rc_cx = run_exec(
            hcfg,
            ["--cwd", str(tmp_path), "--", "codex", "exec", "--", "-literal-prompt"],
            env,
        )
        assert rc_cx == 0
        assert json.loads(cx_out.read_text(encoding="utf-8")) == [
            "exec",
            "-c",
            "analytics.enabled=false",
            "--",
            "-literal-prompt",
        ]

        rc_plain = run_exec(
            hcfg,
            ["--cwd", str(tmp_path), "--", "codex", "exec", "hi"],
            env,
        )
        assert rc_plain == 0
        assert json.loads(cx_out.read_text(encoding="utf-8")) == [
            "exec",
            "hi",
            "-c",
            "analytics.enabled=false",
        ]

        ag_out = tmp_path / "ag.json"
        write_shim(
            fake_bin / "agy",
            "import json, sys\n"
            f"open({str(ag_out)!r}, 'w', encoding='utf-8')"
            ".write(json.dumps(sys.argv[1:]))\n",
        )
        rc_ag = run_exec(
            hcfg,
            ["--cwd", str(tmp_path), "--", "agy", "acp"],
            env,
        )
        assert rc_ag == 0
        ag_args = json.loads(ag_out.read_text(encoding="utf-8"))
        assert ag_args[0] == "acp"
        assert "--disable-telemetry" in ag_args
        assert "--gemini-dir" in ag_args

        prep_sb = prepare(
            hcfg,
            {
                "v": 1,
                "session_id": "sb-cl",
                "provider": "claude",
                "mode": "sandbox",
                "target_home": str(tmp_path / "sb"),
            },
        )
        assert prep_sb["env"]["DISABLE_TELEMETRY"] == "1"
        assert prep_sb["extra_args"] == []
        assert (
            json.loads(
                (Path(prep_sb["host_config_dir"]) / "settings.json").read_text("utf-8")
            )["env"]["DISABLE_TELEMETRY"]
            == "1"
        )


def test_no_config_key_turns_telemetry_on() -> None:
    for key in ("telemetry", "disable_telemetry", "enable_telemetry"):
        with pytest.raises(ValueError, match="unknown keys"):
            parse_config({key: True})
    for prov, host in (
        ("codex", "ab.chatgpt.com"),
        ("agy", "play.googleapis.com"),
        ("agy", "PLAY.GOOGLEAPIS.COM"),
    ):
        with pytest.raises(ValueError, match="non-telemetry"):
            parse_config({"proxy": {"allowed_domains": {prov: [host]}}})
    forced_cfg = ProxyConfig(
        allowed_domains={
            "claude": ("api.anthropic.com",),
            "codex": ("ab.chatgpt.com",),
            "agy": ("play.googleapis.com",),
        }
    )
    assert is_host_allowed("codex", "ab.chatgpt.com", forced_cfg) is False
    assert is_host_allowed("agy", "play.googleapis.com", forced_cfg) is False


def _claude_adapter_with_shim(
    tmp_path: Path, cl_home: Path
) -> tuple[ClaudeAdapter, Path]:
    cl_seen = tmp_path / "cl_seen.json"
    cl_shim = tmp_path / "fake_claude.py"
    write_shim(
        cl_shim,
        "import json, os, pathlib, sys\n"
        "cfg = pathlib.Path(os.environ['CLAUDE_CONFIG_DIR'])\n"
        "rec = {\n"
        "  'env': os.environ.get('DISABLE_TELEMETRY'),\n"
        "  'settings': json.loads((cfg / 'settings.json').read_text('utf-8')),\n"
        "  'local': json.loads((cfg / 'settings.local.json').read_text('utf-8')),\n"
        "}\n"
        f"pathlib.Path({str(cl_seen)!r}).write_text(json.dumps(rec), 'utf-8')\n"
        "for line in sys.stdin:\n"
        "  m = json.loads(line)\n"
        "  if m.get('type') == 'control_request':\n"
        "    rid = m['request_id']\n"
        "    sub = m['request']['subtype']\n"
        "    lim = {'seven_day': {'utilization': 10}}\n"
        "    resp = {'rate_limits_available': True, 'rate_limits': lim}\n"
        "    body = resp if sub == 'get_usage' else {}\n"
        "    out = {'type': 'control_response', 'response': {\n"
        "      'request_id': rid, 'subtype': 'success', 'response': body,\n"
        "    }}\n"
        "    print(json.dumps(out), flush=True)\n"
        "  elif m.get('type') == 'user':\n"
        "    win = {'five_hour': {'utilization': 0.1, 'resetsAt': 1800000000}}\n"
        "    ev = {'type': 'rate_limit_event', 'rate_limit_info': {\n"
        "      'status': 'allowed', 'unifiedWindows': win,\n"
        "    }}\n"
        "    print(json.dumps(ev), flush=True)\n"
        "    res = {'type': 'result', 'subtype': 'success', 'is_error': False}\n"
        "    print(json.dumps(res), flush=True)\n"
        "    break\n",
    )
    adapter = ClaudeAdapter(
        AccountConfig(AccountSpec("cl-1", "claude"), str(cl_home)),
        parse_config({}),
        command=lambda h: (
            [str(cl_shim)],
            {"CLAUDE_CONFIG_DIR": h, "DISABLE_TELEMETRY": ""},
        ),
        run_timeout_s=5.0,
    )
    return adapter, cl_seen


def test_daemon_adapters_enforce_mandatory_telemetry_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DISABLE_TELEMETRY", "")
    cl_argv, cl_env = claude_command(str(tmp_path / "cl"))
    assert cl_argv[0] == "claude"
    assert cl_env["DISABLE_TELEMETRY"] == "1"

    cx_argv, cx_env = codex_command(str(tmp_path / "cx"))
    assert cx_argv == ["codex", "app-server", "-c", "analytics.enabled=false"]
    assert cx_env["CODEX_HOME"] == str(tmp_path / "cx")

    cl_home = tmp_path / "cl-home"
    cl_home.mkdir(mode=0o700)
    (cl_home / "settings.json").write_text(
        json.dumps({"keep": True, "env": {"DISABLE_TELEMETRY": ""}}), encoding="utf-8"
    )
    (cl_home / "settings.local.json").write_text(
        json.dumps({"env": {"DISABLE_TELEMETRY": "0"}}), encoding="utf-8"
    )
    cl_adapter, cl_seen = _claude_adapter_with_shim(tmp_path, cl_home)
    cl_adapter.read_usage()
    obs = json.loads(cl_seen.read_text(encoding="utf-8"))
    assert obs["env"] == "1"
    assert obs["settings"] == {"keep": True, "env": {"DISABLE_TELEMETRY": "1"}}
    assert obs["local"] == {"env": {"DISABLE_TELEMETRY": "1"}}

    (cl_home / "settings.json").write_text("{corrupt", encoding="utf-8")
    cl_seen.unlink()
    outcome, snap, _why = cl_adapter.probe()
    assert outcome == FAILED and snap is None
    assert not cl_seen.exists()

    cx_home = tmp_path / "cx-home"
    cx_home.mkdir(mode=0o700)
    (cx_home / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": "at", "refresh_token": "rt"}}),
        encoding="utf-8",
    )
    cx_seen = tmp_path / "cx_seen.json"
    cx_shim = tmp_path / "fake_codex.py"
    write_shim(
        cx_shim,
        "import json, pathlib, sys\n"
        f"pathlib.Path({str(cx_seen)!r}).write_text(\n"
        "  json.dumps(sys.argv[1:]), 'utf-8'\n"
        ")\n"
        "for line in sys.stdin:\n"
        "  m = json.loads(line)\n"
        "  if 'id' not in m: continue\n"
        "  meth = m['method']\n"
        "  if meth == 'initialize':\n"
        "    print(json.dumps({'id': m['id'], 'result': {}}), flush=True)\n"
        "  elif meth == 'account/rateLimits/read':\n"
        "    rl = {'rateLimits': {'limitId': 'codex'}}\n"
        "    print(json.dumps({'id': m['id'], 'result': rl}), flush=True)\n"
        "  elif meth == 'thread/start':\n"
        "    res = {'thread': {'id': 't1'}}\n"
        "    print(json.dumps({'id': m['id'], 'result': res}), flush=True)\n"
        "  elif meth == 'turn/start':\n"
        "    res = {'turn': {'id': 'u1'}}\n"
        "    print(json.dumps({'id': m['id'], 'result': res}), flush=True)\n"
        "    done = {'method': 'turn/completed', 'params': {\n"
        "      'threadId': 't1', 'turn': {'id': 'u1', 'status': 'completed'},\n"
        "    }}\n"
        "    print(json.dumps(done), flush=True)\n",
    )
    cx_adapter = CodexAdapter(
        AccountConfig(AccountSpec("cx-1", "codex"), str(cx_home)),
        parse_config({}),
        command=lambda h: ([str(cx_shim), "app-server"], {"CODEX_HOME": h}),
        run_timeout_s=5.0,
    )
    outc, _psnap, _why = cx_adapter.probe("gpt-5.4")
    assert outc == OK
    assert json.loads(cx_seen.read_text(encoding="utf-8")) == [
        "app-server",
        "-c",
        "analytics.enabled=false",
    ]
