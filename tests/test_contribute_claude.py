"""Tests for Claude OAuth contribution, scope narrowing, policy, and re-login."""

from __future__ import annotations

import io
import json
import logging
import sys
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from urllib.parse import parse_qs, urlsplit

import pytest
from _contribute_helpers import (
    MGMT_KEY,
    StubManagementServer,
    make_test_settings,
    scratch_dir,
    write_claude_login,
    write_pool_config,
)

from cliproxycli.config import load_config
from cliproxycli.contribute.claude import ClaudeLogin, _manual_login
from cliproxycli.contribute.claude_home import (
    CLAUDE_CLIENT_ID,
    CLAUDE_SCOPES,
    CLAUDE_SETTINGS_POLICY,
    clean_claude_home,
    prepare_claude,
    restrict_claude_home,
)
from cliproxycli.contribute.intake import Intake
from cliproxycli.contribute.registry import Registry
from cliproxycli.tokens import PLACEHOLDER_CLAUDE_REFRESH_TOKEN

STATE = "abcdefghijklmnop"
BASE_URL = (
    "https://claude.com/cai/oauth/authorize?"
    "redirect_uri=https%3A%2F%2Fplatform.claude.com%2Foauth%2Fcode%2Fcallback"
    f"&code_challenge_method=S256&state={STATE}"
)
FAKE_TOKEN = "sk-ant-oat01-FAKE-contribute-secret"
CHALLENGE = "x" * 43
BROWSER_URL = (
    "https://claude.com/cai/oauth/authorize?code=true&response_type=code"
    f"&client_id={CLAUDE_CLIENT_ID}&code_challenge={CHALLENGE}"
    "&redirect_uri=http%3A%2F%2Flocalhost%3A43210%2Fcallback"
    f"&code_challenge_method=S256&state={STATE}"
    "&scope=user:profile+user:inference+user:plugins"
)


def compact_login(root: Path, browser_url: str) -> ClaudeLogin:
    runner = (
        "import os, subprocess, sys\n"
        "assert os.environ['DISABLE_TELEMETRY'] == '1'\n"
        f"print('https://claude.ai/oauth/authorize?z-{CHALLENGE}', flush=True)\n"
        f"subprocess.run([os.environ['BROWSER'], {browser_url!r}], check=True)\n"
        "os.close(1)\n"
        f"assert sys.stdin.readline().strip() == 'sample#{STATE}'\n"
    )
    settings = make_test_settings(root, login_argv=(sys.executable, "-c", runner))
    return ClaudeLogin(settings, root / "pending/home")


def test_claude_compact_login(tmp_path: Path) -> None:
    login = compact_login(tmp_path, BROWSER_URL)
    try:
        link = urlsplit(login.authorize())
        assert link.netloc == "claude.com"
        assert link.path == "/cai/oauth/authorize"
        assert parse_qs(link.query) == {
            "code": ["true"],
            "response_type": ["code"],
            "client_id": [CLAUDE_CLIENT_ID],
            "code_challenge": [CHALLENGE],
            "redirect_uri": ["https://platform.claude.com/oauth/code/callback"],
            "code_challenge_method": ["S256"],
            "state": [STATE],
            "scope": ["user:profile user:inference"],
        }
        assert not login.accepts("sample#wrong")
        login.submit(f"sample#{STATE}")
    finally:
        login.stop()
    assert list(login.home.iterdir()) == [login.home / "settings.json"]


def test_claude_rejects_invalid_browser_url(tmp_path: Path) -> None:
    bad_urls = (
        BROWSER_URL.replace(CHALLENGE, "y" * 43),
        BROWSER_URL.replace(CLAUDE_CLIENT_ID, "unknown"),
        BROWSER_URL.replace("localhost", "example.invalid"),
        BROWSER_URL.replace("claude.com", "example.invalid"),
        BROWSER_URL.replace("S256", "plain"),
        BROWSER_URL.replace("user:profile", "user:other"),
        BROWSER_URL + f"&state={STATE}",
    )
    for url in bad_urls:
        with pytest.raises(ValueError):
            _manual_login(url.encode("ascii"), CHALLENGE)
    login = compact_login(tmp_path, bad_urls[0])
    with pytest.raises(RuntimeError):
        login.authorize()
    assert not login.url
    assert list(login.home.iterdir()) == [login.home / "settings.json"]


@pytest.mark.parametrize(
    ("suffix", "expected"),
    [
        (
            "&scope=user%3Aprofile%20user%3Ainference",
            "&scope=user%3Aprofile+user%3Ainference",
        ),
        (
            "&scope=org%3Acreate_api_key+user%3Aprofile+user%3Ainference",
            "&scope=user%3Aprofile+user%3Ainference",
        ),
        (
            "&sc%6Fpe=user%3Ainference+user%3Aprofile+user%3Amcp_servers",
            "&sc%6Fpe=user%3Aprofile+user%3Ainference",
        ),
        (
            "&scope=org%3Acreate_api_key+user%3Aprofile+user%3Ainference"
            "+user%3Asessions%3Aclaude_code+user%3Aplugins",
            "&scope=user%3Aprofile+user%3Ainference",
        ),
    ],
)
def test_claude_drain_narrows_scopes(
    tmp_path: Path, suffix: str, expected: str
) -> None:
    url = BASE_URL + suffix + "&extra=a%20b&blank="
    stream = io.FileIO(tmp_path / "stdout", "w+")
    try:
        stream.write((url + "\n").encode("utf-8"))
        stream.seek(0)
        login = ClaudeLogin.__new__(ClaudeLogin)
        login.ready = threading.Event()
        login.url = login.state = ""
        login.error = "login unavailable"
        login.process = cast(Any, SimpleNamespace(stdout=stream))
        login.drain()
        assert login.url == BASE_URL + expected + "&extra=a%20b&blank="
        assert login.state == STATE
        assert login.ready.is_set()
    finally:
        stream.close()


def test_claude_invalid_query_fails_authorize() -> None:
    for bad_url in (
        BASE_URL.replace("S256", "plain") + "&scope=user:profile+user:inference",
        BASE_URL.replace("platform.claude.com", "evil.invalid")
        + "&scope=user:profile+user:inference",
        BASE_URL.replace(STATE, "short") + "&scope=user:profile+user:inference",
    ):
        with pytest.raises(ValueError):
            _manual_login(bad_url.encode("ascii"), None)

    for suffix, error in (
        ("", "scope must contain"),
        ("&scope", "scope must contain"),
        ("&scope=", "scope must contain"),
        ("&scope=user:profile", "scope must contain"),
        ("&scope=user:inference", "scope must contain"),
        ("&scope=org:create_api_key", "scope must contain"),
        (
            "&scope=user:profile+user:inference&scope=user:profile+user:inference",
            "duplicate login parameter",
        ),
        (
            f"&scope=user:profile+user:inference&state={STATE}",
            "duplicate login parameter",
        ),
    ):
        with pytest.raises(ValueError, match=error):
            _manual_login((BASE_URL + suffix).encode("ascii"), None)

    with scratch_dir("cl-scope-") as name:
        root = Path(name)
        runner = f"import sys; print({BASE_URL!r}, flush=True); sys.stdin.readline()"
        settings = make_test_settings(root, login_argv=(sys.executable, "-c", runner))
        login = ClaudeLogin(settings, root / "pending/home")
        with pytest.raises(RuntimeError, match="scope must contain"):
            login.authorize()
        assert not login.url


def test_claude_settings_policy_and_telemetry_applied_before_subprocess() -> None:
    with scratch_dir("cl-pol-") as name:
        root = Path(name)
        home = root / "accounts/.pending-test/home"
        expected = {
            **CLAUDE_SETTINGS_POLICY,
            "env": {"DISABLE_TELEMETRY": "1"},
        }
        runner = (
            "import json, os, pathlib, sys\n"
            "p = pathlib.Path(os.environ['CLAUDE_CONFIG_DIR'])\n"
            f"assert json.loads((p / 'settings.json').read_text()) == {expected!r}\n"
            "assert os.environ['DISABLE_TELEMETRY'] == '1'\n"
            "assert sys.argv[1:] == "
            "['--setting-sources', 'user', 'auth', 'login', '--claudeai']\n"
            f"print({BASE_URL + '&scope=user:profile+user:inference'!r}, flush=True)\n"
            "sys.stdin.readline()\n"
        )
        settings = make_test_settings(root, login_argv=(sys.executable, "-c", runner))
        login = ClaudeLogin(settings, home)
        try:
            assert (
                login.authorize() == BASE_URL + "&scope=user%3Aprofile+user%3Ainference"
            )
            assert json.loads((home / "settings.json").read_bytes()) == expected
        finally:
            login.stop()

        bad_home = root / "accounts/.pending-bad/home"
        bad_home.mkdir(parents=True)
        (bad_home / "settings.json").write_text("bad json", encoding="utf-8")
        marker = root / "started"
        bad_runner = f"from pathlib import Path; Path({str(marker)!r}).touch()"
        bad_settings = make_test_settings(
            root, login_argv=(sys.executable, "-c", bad_runner)
        )
        with pytest.raises(ValueError, match="Claude settings unavailable"):
            ClaudeLogin(bad_settings, bad_home)
        assert not marker.exists()


def test_restrict_claude_home_and_adopt_protections(tmp_path: Path) -> None:
    home = tmp_path / "acct-home"
    write_claude_login(home, uuid="u-1", email="u@example.invalid", token="FAKE-1")
    restrict_claude_home(home)
    oauth = json.loads((home / ".credentials.json").read_bytes())["claudeAiOauth"]
    assert oauth["clientId"] == CLAUDE_CLIENT_ID
    assert oauth["scopes"] == list(CLAUDE_SCOPES)

    pool_cfg = write_pool_config(
        tmp_path / "config.toml",
        tmp_path / "pool",
        extra=(f'[[accounts]]\nid = "u"\nprovider = "claude"\n' f'home = "{home}"\n'),
    )

    other_acct = tmp_path / "other"
    write_claude_login(other_acct, uuid="u-2", email="other@example.invalid")
    with pytest.raises(ValueError, match="belongs to another account"):
        prepare_claude(home, other_acct)

    older = tmp_path / "older"
    write_claude_login(
        older,
        uuid="u-1",
        email="u@example.invalid",
        token="FAKE-old",
        expires_at=1_000_000_000_000,
    )
    with pytest.raises(ValueError, match="expires later"):
        prepare_claude(home, older)

    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / ".credentials.json").write_text("{", encoding="utf-8")
    assert b"FAKE-old" in prepare_claude(broken, older).credentials[1]

    dummy = tmp_path / "dummy"
    write_claude_login(dummy, uuid="u-1", email="u@example.invalid")
    cred_doc = json.loads((dummy / ".credentials.json").read_bytes())
    cred_doc["claudeAiOauth"]["refreshToken"] = PLACEHOLDER_CLAUDE_REFRESH_TOKEN
    (dummy / ".credentials.json").write_text(json.dumps(cred_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="missing login"):
        prepare_claude(home, dummy)

    registry = Registry(pool_cfg, tmp_path / "intake", lambda: None)
    newer = registry.accounts / ".pending-newer/home"
    write_claude_login(
        newer,
        uuid="u-1",
        email="u@example.invalid",
        token="FAKE-new",
        expires_at=2_500_000_000_000,
    )
    cred_existing = json.loads((home / ".credentials.json").read_bytes())
    cred_existing["mcpOAuth"] = {"kept": True}
    (home / ".credentials.json").write_text(json.dumps(cred_existing), encoding="utf-8")
    assert registry.save("g@example.invalid", "test.invalid", newer)[0] == "relogin"
    adopted = json.loads((home / ".credentials.json").read_bytes())
    assert adopted["mcpOAuth"] == {"kept": True}
    assert adopted["claudeAiOauth"]["accessToken"] == "FAKE-new-access"


def test_claude_new_save_enforces_telemetry_policy_and_rejects_symlink_home(
    tmp_path: Path,
) -> None:
    pool_cfg = write_pool_config(tmp_path / "config.toml", tmp_path / "pool")
    registry = Registry(pool_cfg, tmp_path / "intake", lambda: None)
    pending = registry.accounts / ".pending-new/home"
    write_claude_login(pending, uuid="u-pol", email="pol@example.invalid")
    # Simulate a login CLI overwriting settings.json with telemetry enabled.
    (pending / "settings.json").write_text(
        json.dumps({"disableRemoteControl": False, "env": {"DISABLE_TELEMETRY": "0"}}),
        encoding="utf-8",
    )
    (pending / "settings.local.json").write_text(
        json.dumps({"env": {"DISABLE_TELEMETRY": "0"}}),
        encoding="utf-8",
    )
    assert registry.save("g@example.invalid", "test.invalid", pending)[0] == "active"
    saved = registry.accounts / "pol/home"
    assert not (saved / "settings.local.json").exists()
    assert json.loads((saved / "settings.json").read_bytes()) == {
        **CLAUDE_SETTINGS_POLICY,
        "env": {"DISABLE_TELEMETRY": "1"},
    }
    assert (saved / "settings.json").stat().st_mode & 0o777 == 0o600

    # clean_claude_home and restrict_claude_home refuse symlinked homes.
    victim = tmp_path / "victim"
    write_claude_login(victim)
    stray = victim / "stray.txt"
    stray.write_text("keep", encoding="utf-8")
    before_creds = (victim / ".credentials.json").read_bytes()
    linked = tmp_path / "linked"
    linked.symlink_to(victim, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink home"):
        clean_claude_home(linked)
    with pytest.raises(ValueError, match="symlink home"):
        restrict_claude_home(linked)
    assert stray.is_file()
    assert (victim / ".credentials.json").read_bytes() == before_creds


def test_claude_end_to_end_add_relogin_and_secret_free_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with (
        closing(StubManagementServer()) as stub,
        scratch_dir("cl-e2e-") as name,
    ):
        root = Path(name)
        counter_file = root / "n.txt"
        counter_file.write_text("0", encoding="utf-8")
        script = root / "fake-claude.py"
        auth_line = BASE_URL + "&scope=user:profile+user:inference"
        script.write_text(
            "import json, os, pathlib, sys\n"
            "home = pathlib.Path(os.environ['CLAUDE_CONFIG_DIR'])\n"
            f"print({auth_line!r}, flush=True)\n"
            "line = sys.stdin.readline().strip()\n"
            "if line.startswith('bad-exchange#'):\n"
            "    sys.exit(1)\n"
            f"cf = pathlib.Path({str(counter_file)!r})\n"
            "n = int(cf.read_text()) + 1\n"
            "cf.write_text(str(n))\n"
            "if line.startswith('corrupt#'):\n"
            "    (home / '.claude.json').write_text("
            '\'{"oauthAccount":{"accountUuid":"u1","emailAddress":"u@example.invalid"}}\')\n'
            "    (home / '.credentials.json').write_bytes(\n"
            f'        b\'{{"claudeAiOauth":{{"accessToken":"{FAKE_TOKEN}"\' '
            "+ b'\\xff'\n"
            "    )\n"
            "    sys.exit(0)\n"
            "(home / '.credentials.json').write_text(json.dumps({\n"
            "    'claudeAiOauth': {\n"
            "        'accessToken': f'sk-ant-FAKE-tok-{n}',\n"
            "        'refreshToken': f'sk-ant-FAKE-ref-{n}',\n"
            "        'expiresAt': 2_000_000_000_000 + n * 1000,\n"
            "        'rateLimitTier': 'default_claude_max_20x',\n"
            "    }\n"
            "}))\n"
            "(home / '.claude.json').write_text(json.dumps({\n"
            "    'oauthAccount': {\n"
            "        'accountUuid': 'claude-uuid-1',\n"
            "        'emailAddress': 'alice@example.invalid',\n"
            "    }\n"
            "}))\n",
            encoding="utf-8",
        )
        settings = make_test_settings(
            root,
            login_argv=(sys.executable, str(script)),
            management_url=stub.base_url,
        )
        intake = Intake(settings)
        try:

            def _run(code: str) -> dict[str, str]:
                nonce = intake.issue("gate@example.invalid", "test.invalid")
                owner = (nonce, "gate@example.invalid", "test.invalid", ClaudeLogin)
                intake.start(*owner)
                return intake.submit(*owner, code)

            assert _run(f"ok#{STATE}") == {
                "result": "added",
                "email": "alice@example.invalid",
            }
            assert stub.calls[-1] == ("/v1/management/reload", f"Bearer {MGMT_KEY}")
            cfg = load_config(settings.config)
            assert [(a.spec.id, a.spec.provider) for a in cfg.accounts] == [
                ("alice", "claude")
            ]
            home = Path(cfg.accounts[0].home)
            oauth = json.loads((home / ".credentials.json").read_bytes())[
                "claudeAiOauth"
            ]
            assert oauth["scopes"] == list(CLAUDE_SCOPES)
            assert oauth["clientId"] == CLAUDE_CLIENT_ID

            assert _run(f"ok#{STATE}") == {
                "result": "logged in again",
                "email": "alice@example.invalid",
            }
            assert stub.calls[-1] == (
                "/v1/management/accounts/alice/refresh",
                f"Bearer {MGMT_KEY}",
            )
            assert (
                json.loads((home / ".credentials.json").read_bytes())["claudeAiOauth"][
                    "accessToken"
                ]
                == "sk-ant-FAKE-tok-2"
            )

            with caplog.at_level(logging.ERROR, "cliproxycli.contribute"):
                assert _run("ok#wrongstatewrongst") == {
                    "result": "failed",
                    "reason": "Code expired or wrong. Start again.",
                }
                assert _run(f"bad-exchange#{STATE}") == {
                    "result": "failed",
                    "reason": "Code expired or wrong. Start again.",
                }
                assert not caplog.records
                assert _run(f"corrupt#{STATE}") == {
                    "result": "failed",
                    "reason": "Login failed. Start again.",
                }
            assert [r.getMessage() for r in caplog.records] == [
                "add-account claude finish: UnicodeDecodeError"
            ]
            assert FAKE_TOKEN not in caplog.text
            assert b"sk-ant-FAKE" not in intake.registry.database.read_bytes()
        finally:
            intake.close()
