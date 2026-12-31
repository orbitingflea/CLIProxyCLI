"""Reset requests across restarts and missing records."""

from __future__ import annotations

import fcntl
import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from _reset_credit_helpers import (
    ADMIN_KEY,
    NOW,
    account_usage,
    claude_balance,
    claude_daemon,
    codex_credit,
    codex_daemon,
    codex_state,
    post_consume,
)

from cliproxycli.reset_claims import (
    FAILED,
    NEEDS_LOGIN,
    PROGRAM,
    RATE_LIMITED,
    UNKNOWN,
    Answer,
    Ask,
    ResetClaims,
)
from cliproxycli.reset_credits import ConsumeResult

RESET = Answer("used", "reset")
NO_CREDIT = Answer("failed", "no_credit")


class _Sent(list[str]):
    def __init__(self, *answers: Answer) -> None:
        super().__init__()
        self.answers = list(answers)

    def __call__(self, request_id: str) -> Answer:
        self.append(request_id)
        return self.answers.pop(0)


def _use(
    state_dir: Path,
    send: _Sent,
    credit: str | None = "g1",
    *,
    login: tuple[str, str] = ("claude", "me"),
) -> ConsumeResult:
    return ResetClaims(str(state_dir)).use(Ask("a", *login, credit), send)


def test_without_a_reply_no_later_click_sends(tmp_path: Path) -> None:
    send = _Sent(UNKNOWN, RESET)
    for credit in ("g1", "g1", "g2", None):
        held = _use(tmp_path, send, credit)
        assert held.error == "unconfirmed"
        assert held.used_by is None and not held.retryable
        ResetClaims(str(tmp_path)).heard(send[0])
    assert len(send) == 1


def test_confirmed_reset_is_given_again_until_its_caller_got_it(
    tmp_path: Path,
) -> None:
    send = _Sent(RESET, RESET)
    first = _use(tmp_path, send)
    assert first.outcome == "reset" and first.request_id == send[0]
    for _ in range(2):
        again = _use(tmp_path, send, "g2")
        assert (again.outcome, again.credit_id) == ("already_redeemed", None)
        assert (again.request_id, again.used_by) == (send[0], None)
        assert len(send) == 1
    ResetClaims(str(tmp_path)).heard(send[0])
    assert _use(tmp_path, send).outcome == "reset" and send[0] != send[1]


@pytest.mark.parametrize("reply", [FAILED, RATE_LIMITED, NEEDS_LOGIN, NO_CREDIT])
def test_a_clear_failure_allows_a_new_request(tmp_path: Path, reply: Answer) -> None:
    send = _Sent(reply, RESET)
    refused = _use(tmp_path, send)
    assert refused.request_id is None and refused.used_by is None
    assert _use(tmp_path, send).outcome == "reset" and send[0] != send[1]


def test_requests_of_other_logins_and_providers_stay_apart(tmp_path: Path) -> None:
    send = _Sent(UNKNOWN, UNKNOWN, UNKNOWN)
    for _ in range(2):
        for login in (("claude", "me"), ("claude", "you"), ("codex", "me")):
            held = _use(tmp_path, send, login=login)
            assert held.error == "unconfirmed"
    assert len(send) == 3


def test_nothing_is_sent_without_a_saved_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    send = _Sent()
    (tmp_path / "reset-claims").write_text("not a record\n")
    broken = _use(tmp_path, send)
    assert (broken.error, broken.http_status) == ("claims_unavailable", 503)
    monkeypatch.setenv(PROGRAM.env, str(tmp_path / "missing"))
    missing = _use(tmp_path / "new", send)
    assert (missing.error, missing.http_status) == ("claims_unavailable", 503)
    assert not send


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (RESET, (True, None, "me")),
        (FAILED, (False, "upstream_error", None)),
        (UNKNOWN, (False, "unconfirmed", None)),
    ],
)
def test_answer_that_cannot_be_saved_leaves_the_request_open(
    tmp_path: Path, answer: Answer, expected: tuple[bool, str | None, str | None]
) -> None:
    record, saved = tmp_path / "reset-claims", tmp_path / "saved"

    class _Break(_Sent):
        def __call__(self, request_id: str) -> Answer:
            record.replace(saved)
            record.mkdir()
            return super().__call__(request_id)

    send = _Break(answer)
    got = _use(tmp_path, send)
    assert (got.ok, got.error, got.used_by) == expected
    record.rmdir()
    saved.replace(record)
    assert _use(tmp_path, send).error == "unconfirmed" and len(send) == 1


def test_result_that_the_caller_did_not_get_is_kept(tmp_path: Path) -> None:
    posts, sent, gone = [], threading.Event(), threading.Event()

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["first", "second"][len(posts) :])
        posts.append(json.loads(body)["grant_id"])
        sent.set()
        assert gone.wait(5)
        return 200, '{"result":"reset"}'

    with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
        engine.tick()
        url = urlsplit(daemon.base_url)
        caller = http.client.HTTPConnection(url.hostname or "", url.port, timeout=5)
        path = "/v1/accounts/cl-1/reset-credits/consume"
        caller.request("POST", path, "{}", {"Authorization": f"Bearer {ADMIN_KEY}"})
        assert sent.wait(5)
        caller.close()
        time.sleep(0.2)
        gone.set()
        record = tmp_path / "state" / "reset-claims"
        end = time.monotonic() + 5
        while not record.read_text().endswith("\tused\n"):
            assert time.monotonic() < end
            time.sleep(0.01)
        code, res = post_consume(daemon, "cl-1")
        while code == 409:
            assert time.monotonic() < end
            code, res = post_consume(daemon, "cl-1")
        assert (res["outcome"], res["credit_id"]) == ("already_redeemed", None)
        assert posts == ["first"]
        assert post_consume(daemon, "cl-1")[1]["outcome"] == "reset"
        assert posts == ["first", "second"]


@pytest.mark.parametrize(
    ("reply", "status", "error"),
    [
        (OSError("offline"), 502, "upstream_error"),
        ((503, ""), 502, "upstream_error"),
        ((401, ""), 502, "needs_login"),
        ((429, ""), 429, "rate_limited"),
    ],
)
def test_claude_click_without_a_balance_sends_and_records_nothing(
    tmp_path: Path, reply: OSError | tuple[int, str], status: int, error: str
) -> None:
    record = tmp_path / "state" / "reset-claims"
    posts, reads = [], [reply]

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is not None:
            posts.append(body)
            assert begin_by > NOW + 5
            return 200, '{"result":"reset"}'
        assert posts or not record.exists()
        got = reads.pop() if reads else (200, claude_balance(["first"]))
        if isinstance(got, OSError):
            raise got
        return got

    with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
        code, res = post_consume(daemon, "cl-1")
        assert (code, res["error"]) == (status, error)
        assert ("retryable" in res) == (error != "needs_login")
        assert not posts and not record.exists()
        engine.tick()
        assert account_usage(daemon, "cl-1")["reset_credits"]["available_count"] == 1
        code, res = post_consume(daemon, "cl-1")
        assert (code, res["credit_id"], len(posts)) == (200, "first", 1)


def test_claude_click_after_daemon_restart_sends_nothing(tmp_path: Path) -> None:
    posts: list[str] = []

    def send(
        acct: str, url: str, token: str, body: str | None, begin_by: float
    ) -> tuple[int, str]:
        if body is None:
            return 200, claude_balance(["second"] if posts else ["first"])
        posts.append(body)
        raise OSError("lost reply")

    for _ in range(2):
        with claude_daemon(tmp_path, [NOW], send) as (engine, daemon):
            engine.tick()
            assert post_consume(daemon, "cl-1") == (502, {"error": "unconfirmed"})
    assert len(posts) == 1


def test_codex_click_after_daemon_restart_sends_nothing(tmp_path: Path) -> None:
    offered = [codex_credit("c1", NOW + 1e6), codex_credit("c2", NOW + 1e6)]
    calls = []
    for _ in range(2):
        with codex_daemon(tmp_path, [NOW], offered, "lost_reset") as (engine, daemon):
            engine.tick()
            assert post_consume(daemon, "cx-1") == (502, {"error": "unconfirmed"})
        calls += codex_state(tmp_path)["consume_calls"]
    assert len(calls) == 1


def test_helper_waits_for_external_flock_on_lock_file(tmp_path: Path) -> None:
    lock_file = tmp_path / "reset-claims.lock"
    finished = threading.Event()
    results: list[ConsumeResult] = []
    send = _Sent(RESET)

    with open(lock_file, "a+b") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        worker = threading.Thread(
            target=lambda: (
                results.append(_use(tmp_path, send)),
                finished.set(),
            )
        )
        worker.start()
        assert not finished.wait(0.15)
        assert not (tmp_path / "reset-claims").exists()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        assert finished.wait(5.0)
        worker.join(timeout=5.0)

    assert len(results) == 1 and results[0].outcome == "reset"
    assert len(send) == 1


def test_separate_reset_claims_instances_serialize_concurrent_begins(
    tmp_path: Path,
) -> None:
    sent: list[str] = []
    sent_lock = threading.Lock()
    barrier = threading.Barrier(4)

    def worker() -> ConsumeResult:
        claims = ResetClaims(str(tmp_path))

        def send(request_id: str) -> Answer:
            with sent_lock:
                sent.append(request_id)
            return UNKNOWN

        barrier.wait(timeout=5.0)
        return claims.use(Ask("a", "claude", "me", "g1"), send)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker) for _ in range(4)]
        results = [future.result(timeout=10.0) for future in futures]

    assert all(not r.ok and r.error == "unconfirmed" for r in results)
    assert len(sent) == 1
