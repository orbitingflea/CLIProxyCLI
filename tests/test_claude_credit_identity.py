"""Claude balances, retries and worker lifetimes across login and config changes."""

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from _reset_credit_helpers import (
    NOW,
    account_usage,
    assert_claude_grant,
    claude_balance,
    claude_config,
    claude_daemon,
    claude_home,
    post_consume,
    seed_claude_home,
    write_claude_creds,
)

from cliproxycli.config import parse_config
from cliproxycli.providers.base import run_lock
from cliproxycli.providers.claude import ClaudeAdapter
from cliproxycli.providers.claude_credits import ClaudeCreditLogin


@pytest.mark.parametrize("operation", ["read", "implicit", "explicit"])
def test_replacement_during_credentials_keeps_its_own_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    calls: list[tuple[str, str | None]] = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        owner = "new" if token == "replacement" else "old"
        calls.append((owner, json.loads(body)["grant_id"] if body else None))
        if body is None:
            return 200, claude_balance([owner])
        if owner == "old":
            raise OSError("lost reply")
        return 200, '{"result":"reset"}'

    home = claude_home(tmp_path)
    cfg = claude_config(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
        engine.tick()
        replacement = tmp_path / "replacement"
        seed_claude_home(replacement, access_token="replacement")
        cfg["accounts"][0]["home"] = str(replacement)
        credentials = ClaudeAdapter.read_credit_credentials

        def replace(adapter: ClaudeAdapter) -> ClaudeCreditLogin:
            creds = credentials(adapter)
            if Path(adapter.home) == home:
                engine.reload(parse_config(cfg))
                engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
            return creds

        monkeypatch.setattr(ClaudeAdapter, "read_credit_credentials", replace)
        if operation == "read":
            engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        else:
            grant = "old" if operation == "explicit" else None
            assert not engine.consume_reset_credit("cl-1", credit_id=grant).ok
        assert_claude_grant(daemon, "new")
        assert engine.consume_reset_credit("cl-1").credit_id == "new"
        assert calls == [
            ("old", None),
            ("new", None),
            ("new", None),
            ("new", "new"),
            ("new", None),
        ]


@pytest.mark.parametrize("refresh", [True, False])
def test_changed_organization_cannot_reuse_balance_or_pending_claim(
    tmp_path: Path, refresh: bool
) -> None:
    claims: list[str] = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return (503, "") if claims else (200, claude_balance(["old"]))
        claims.append(json.loads(body)["grant_id"])
        raise OSError("lost reply")

    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
        engine.tick()
        assert engine.consume_reset_credit("cl-1").error == "unconfirmed"
        login = home / ".claude.json"
        login.write_text(login.read_text().replace("org-uuid-1", "other"))
        if refresh:
            engine.refresh_account("cl-1")
            assert account_usage(daemon, "cl-1")["reset_credits"] is None
        assert engine.consume_reset_credit("cl-1").error == "upstream_error"
        assert account_usage(daemon, "cl-1")["reset_credits"] is None
        assert claims == ["old"]


@pytest.mark.parametrize("unknown", [None, "invalid/org"])
def test_unknown_organization_preserves_request_for_confirmed_login(
    tmp_path: Path, unknown: str | None
) -> None:
    requests: list[str] = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["next" if requests else "weekly"])
        requests.append(json.loads(body)["request_id"])
        raise OSError("lost reply")

    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, _):
        engine.tick()
        assert engine.consume_reset_credit("cl-1").error == "unconfirmed"
        path = home / ".claude.json"
        original = path.read_bytes()
        path.write_text(json.dumps({"oauthAccount": {"organizationUuid": unknown}}))
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        result = engine.consume_reset_credit("cl-1", credit_id="weekly")
        assert result.error == "needs_login" and len(requests) == 1
        path.write_bytes(original)
        result = engine.consume_reset_credit("cl-1", credit_id="weekly")
        assert result.error == "unconfirmed" and len(requests) == 1


def test_post_claim_lock_failure_preserves_confirmed_spend(tmp_path: Path) -> None:
    claims = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["weekly"])
        claims.append(json.loads(body)["grant_id"])
        lock = home.with_suffix(".run.lock")
        lock.rename(home.with_suffix(".saved"))
        lock.mkdir()
        return 200, '{"result":"reset"}'

    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, _):
        engine.tick()
        result = engine.consume_reset_credit("cl-1")
        assert result.ok and result.outcome == "reset" and not result.refreshed
        assert claims == ["weekly"]


@pytest.mark.parametrize("change", ["disable", "close"])
def test_stop_during_credentials_prevents_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    calls: list[str] = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        calls.append(url)
        return 503, ""

    cfg = claude_config(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, _):
        credentials = ClaudeAdapter.read_credit_credentials
        reads = []

        def stop(adapter: ClaudeAdapter) -> ClaudeCreditLogin:
            reads.append(adapter.account_id)
            creds = credentials(adapter)
            if change == "close":
                engine.close()
            else:
                cfg["claude_reset_credits"]["enabled"] = False
                engine.reload(parse_config(cfg))
            return creds

        monkeypatch.setattr(ClaudeAdapter, "read_credit_credentials", stop)
        result = engine.consume_reset_credit("cl-1", credit_id="old")
        assert result.error == "claude_reset_credits_disabled"
        engine.reload(parse_config(cfg))
        engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
        assert reads == ["cl-1"]
        assert not calls


def _switch_claude_org(home: Path, *, access_token: str, org: str) -> None:
    with run_lock(str(home)):
        write_claude_creds(home, access_token=access_token)
        cfg_path = home / ".claude.json"
        cfg_path.write_text(
            cfg_path.read_text(encoding="utf-8").replace("org-uuid-1", org),
            encoding="utf-8",
        )


def _make_cross_org_sender(
    posts: list[str],
    in_flight: threading.Event,
    finish_claim: threading.Event,
):
    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["weekly" if token == "new-login" else "old"])
        assert "/other-org/" in url and token == "new-login"
        posts.append(json.loads(body)["request_id"])
        in_flight.set()
        assert finish_claim.wait(8)
        raise OSError("lost reply")

    return send


@pytest.mark.parametrize("stale_resumes", ["during_claim", "after_claim"])
def test_stale_org_refresh_preserves_new_org_pending_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stale_resumes: str
) -> None:
    posts: list[str] = []
    old_read, resume_old = threading.Event(), threading.Event()
    in_flight, finish_claim = threading.Event(), threading.Event()
    send = _make_cross_org_sender(posts, in_flight, finish_claim)
    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
        engine.tick()
        original = ClaudeAdapter.read_credit_credentials

        def delayed_old_read(adapter: ClaudeAdapter) -> ClaudeCreditLogin:
            creds = original(adapter)
            if creds.state.org == "org-uuid-1" and not old_read.is_set():
                old_read.set()
                assert resume_old.wait(8)
            return creds

        monkeypatch.setattr(ClaudeAdapter, "read_credit_credentials", delayed_old_read)
        with ThreadPoolExecutor(3) as pool:
            old = pool.submit(
                engine.reset_credits.refresh_claude_account,
                engine,
                "cl-1",
                force=True,
            )
            assert old_read.wait(5)
            _switch_claude_org(home, access_token="new-login", org="other-org")
            first = pool.submit(post_consume, daemon, "cl-1", "weekly")
            assert in_flight.wait(5)
            if stale_resumes == "during_claim":
                resume_old.set()
                old.result(timeout=5)
                finish_claim.set()
                assert first.result(timeout=5)[0] == 502
            else:
                finish_claim.set()
                assert first.result(timeout=5)[0] == 502
                resume_old.set()
                old.result(timeout=5)
            assert_claude_grant(daemon, "weekly")
            engine.refresh_account("cl-1")
            repeat = post_consume(daemon, "cl-1", "weekly")
            assert repeat == (502, {"error": "unconfirmed"})
            assert len(posts) == 1


def _losing_replies(grant: str) -> tuple[Callable[..., tuple[int, str]], list[str]]:
    """Return a sender that loses each claim's reply, and the request IDs it got."""
    requests: list[str] = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance([grant])
        requests.append(json.loads(body)["request_id"])
        raise OSError("lost reply")

    return send, requests


def test_user_switch_in_same_org_isolates_balances_and_retries(tmp_path: Path) -> None:
    send, requests = _losing_replies("weekly")
    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, _):
        path = home / ".claude.json"
        doc = json.loads(path.read_text())
        for user in ("alice", "bob", "alice"):
            doc["oauthAccount"]["accountUuid"] = user
            path.write_text(json.dumps(doc))
            engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
            assert engine.consume_reset_credit("cl-1").error == "unconfirmed"
        assert len(set(requests)) == len(requests) == 2


def test_pending_claim_survives_home_alias_reload(tmp_path: Path) -> None:
    send, requests = _losing_replies("weekly")
    home = claude_home(tmp_path)
    cfg = claude_config(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, _):
        first = engine.consume_reset_credit("cl-1", credit_id="weekly")
        assert first.error == "unconfirmed"
        alias = tmp_path / "alias"
        alias.symlink_to(home)
        cfg["accounts"][0]["home"] = str(alias)
        engine.reload(parse_config(cfg))
        first = engine.consume_reset_credit("cl-1", credit_id="weekly")
        assert first.error == "unconfirmed"
        assert len(requests) == 1


def test_invalid_org_discards_inflight_read(tmp_path: Path) -> None:
    started, release = threading.Event(), threading.Event()

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        started.set()
        assert release.wait(5)
        return 200, claude_balance(["stale"])

    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
        with ThreadPoolExecutor(1) as pool:
            read = pool.submit(
                engine.reset_credits.refresh_claude_account, engine, "cl-1", force=True
            )
            assert started.wait(5)
            (home / ".claude.json").write_text("{}")
            assert engine.consume_reset_credit("cl-1").error == "needs_login"
            release.set()
            assert read.result(timeout=5) is None
        assert account_usage(daemon, "cl-1")["reset_credits"] is None


@pytest.mark.parametrize("initial_uuid", [None, "alice"])
def test_retry_does_not_spend_again_when_uuid_availability_changes(
    tmp_path: Path, initial_uuid: str | None
) -> None:
    send, posts = _losing_replies("other")
    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, _):
        path = home / ".claude.json"
        doc = json.loads(path.read_text())
        for user in (initial_uuid, None if initial_uuid else "alice", initial_uuid):
            doc["oauthAccount"]["accountUuid"] = user
            path.write_text(json.dumps(doc))
            engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
            result = engine.consume_reset_credit("cl-1")
            expected = "unconfirmed" if user else "needs_login"
            assert result.error == expected
        assert len(posts) == 1


def test_cleared_login_cannot_send_queued_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded, release = threading.Event(), threading.Event()
    credentials = ClaudeAdapter.read_credit_credentials

    def delayed(adapter: ClaudeAdapter) -> ClaudeCreditLogin:
        login = credentials(adapter)
        loaded.set()
        assert release.wait(5)
        return login

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        pytest.fail("the previous login must not send")

    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, _):
        monkeypatch.setattr(ClaudeAdapter, "read_credit_credentials", delayed)
        with ThreadPoolExecutor(1) as pool:
            claim = pool.submit(engine.consume_reset_credit, "cl-1", credit_id="old")
            assert loaded.wait(5)
            (home / ".claude.json").write_text("{}")
            engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
            release.set()
            assert claim.result(timeout=5).error == "busy"


def test_concurrent_bind_does_not_drop_same_user_request(tmp_path: Path) -> None:
    posts = []
    entered, release = threading.Event(), threading.Event()

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["old"])
        posts.append(json.loads(body))
        entered.set()
        assert release.wait(5)
        raise OSError("lost reply")

    home = claude_home(tmp_path)
    with claude_daemon(tmp_path, [NOW], send) as (engine, _):
        path = home / ".claude.json"
        login = json.loads(path.read_text())
        login["oauthAccount"]["accountUuid"] = "alice"
        path.write_text(json.dumps(login))
        with ThreadPoolExecutor(1) as pool:
            claim = pool.submit(engine.consume_reset_credit, "cl-1", credit_id="old")
            assert entered.wait(5)
            login["oauthAccount"]["emailAddress"] = "updated@example.test"
            path.write_text(json.dumps(login))
            write_claude_creds(home, access_token="rotated", expires_at_s=NOW + 3600)
            engine.reset_credits.refresh_claude_account(engine, "cl-1", force=True)
            release.set()
            assert claim.result(timeout=5).error == "unconfirmed"
        assert engine.consume_reset_credit("cl-1").error == "unconfirmed"
        assert len(posts) == 1
