"""Tests for daemon-side secret-free quota history recording, pruning, and HTTP."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
from _http_helpers import http_json
from _reset_credit_helpers import write_script

from cliproxycli.config import Config, HistoryConfig, parse_config
from cliproxycli.daemon.codec import parse_history_query
from cliproxycli.daemon.pool import PoolEngine
from cliproxycli.daemon.quota_history import (
    QUOTA_HISTORY_DIR,
    HistoryQuery,
    QuotaHistoryStore,
    _line_may_match,
)
from cliproxycli.daemon.server import CLIProxyDaemon, DaemonOptions
from cliproxycli.daemon.types import PoolOptions
from cliproxycli.model import QuotaWindows, UsageSnapshot, WindowUsage
from cliproxycli.providers.base import ProviderCommands, token_hash

NOW = 1_750_000_000.0
DAY = 86400.0
RUNNER_KEY = "runner-key-0123456789abcdef"
USAGE_KEY = "usage-key-0123456789abcdef0"
SCOPED_KEY = "scoped-key-" + "0" * 16
MGMT_KEY = "mgmt-key-" + "0" * 18


def _make_fake_cmds(tmp_path: Path) -> ProviderCommands:
    cl = write_script(
        tmp_path / "fake_claude.py",
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    req = msg.get("request", {})
    rid = msg.get("request_id")
    sub = req.get("subtype")
    if sub == "initialize":
        resp = {"account": {"email": "cl@secret.test", "subscriptionType": "max"}}
    else:
        resp = {
            "rate_limits_available": True,
            "rate_limits": {
                "five_hour": {"utilization": 25.0, "resets_at": "2026-06-15T15:00:00Z"},
                "seven_day": {"utilization": 40.0, "resets_at": "2026-06-20T00:00:00Z"},
                "model_scoped": [
                    {
                        "display_name": "Sonnet",
                        "utilization": 30.0,
                        "resets_at": "2026-06-20T00:00:00Z",
                    }
                ],
            },
        }
    print(json.dumps({
        "type": "control_response",
        "response": {"request_id": rid, "subtype": "success", "response": resp},
    }), flush=True)
""",
    )
    cx = write_script(
        tmp_path / "fake_codex.py",
        """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    m = msg["method"]
    if m == "initialize":
        res = {"userAgent": "codex/0.177"}
    elif m == "account/rateLimits/read":
        res = {
            "rateLimits": {
                "limitId": "codex",
                "planType": "pro",
                "primary": {
                    "usedPercent": 15,
                    "resetsAt": 1750018000,
                    "windowDurationMins": 300,
                },
                "secondary": {
                    "usedPercent": 35,
                    "resetsAt": 1750500000,
                    "windowDurationMins": 10080,
                },
            }
        }
    else:
        res = {}
    print(json.dumps({"id": msg["id"], "result": res}), flush=True)
""",
    )
    ag = write_script(
        tmp_path / "fake_agy.py",
        """
import json
print(json.dumps({
    "status": "SUCCESS",
    "command": {
        "name": "usage",
        "data": {
            "groups": [
                {
                    "name": "Gemini",
                    "buckets": [
                        {
                            "id": "gemini-5h",
                            "window": "5h",
                            "remaining_fraction": 0.75,
                            "reset_time": "2026-06-15T15:00:00Z",
                        },
                        {
                            "id": "3p-weekly",
                            "window": "weekly",
                            "remaining_fraction": 0.6,
                            "reset_time": "2026-06-20T00:00:00Z",
                        },
                    ],
                }
            ]
        },
    },
}), flush=True)
""",
    )
    return ProviderCommands(
        claude=lambda h: ([str(cl)], {"CLAUDE_CONFIG_DIR": h}),
        codex=lambda h: ([str(cx)], {"CODEX_HOME": h}),
        agy=lambda h: ([str(ag)], {"HOME": h}),
    )


def _seed_homes(state_dir: Path) -> None:
    cl_home = state_dir / "accounts" / "cl-1" / "home"
    cl_home.mkdir(parents=True, mode=0o700)
    (cl_home / ".credentials.json").write_text(
        json.dumps(
            {
                "claudeAiOauth": {
                    "accessToken": "fake-claude-at-history-secret",
                    "refreshToken": "fake-claude-rt-history-secret",
                    "expiresAt": int((NOW + 7200) * 1000),
                    "subscriptionType": "max",
                    "rateLimitTier": "default_claude_max_20x",
                }
            }
        ),
        encoding="utf-8",
    )
    (cl_home / ".claude.json").write_text(
        json.dumps(
            {
                "oauthAccount": {
                    "emailAddress": "alice-secret@example.test",
                    "organizationUuid": "org-secret-uuid-123",
                }
            }
        ),
        encoding="utf-8",
    )
    cx_home = state_dir / "accounts" / "cx-1" / "home"
    cx_home.mkdir(parents=True, mode=0o700)
    (cx_home / "auth.json").write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": "cx-secret-at",
                    "refresh_token": "cx-secret-rt",
                    "account_id": "acct-cx-1",
                }
            }
        ),
        encoding="utf-8",
    )
    ag_home = state_dir / "accounts" / "ag-1" / "home"
    ag_tok = ag_home / ".gemini" / "antigravity-cli" / "antigravity-oauth-token"
    ag_tok.parent.mkdir(parents=True, mode=0o700)
    ag_tok.write_text(
        json.dumps(
            {
                "token": {
                    "access_token": "ya29." + "SECRET-AGY",
                    "refresh_token": "1//SECRET-AGY",
                    "expiry": "2099-01-01T00:00:00Z",
                },
                "auth_method": "consumer",
                "id_token_email": "bob-secret@example.test",
            }
        ),
        encoding="utf-8",
    )
    os.chmod(ag_tok, 0o600)


def _base_config(state_dir: Path, **extra: Any) -> dict[str, Any]:
    return {
        "state_dir": str(state_dir),
        "probe_s": 0.0,
        "poll_interval_s": 15.0,
        "management": {"listen": "127.0.0.1", "key": MGMT_KEY},
        "clients": [
            {"name": "runner", "key": RUNNER_KEY, "role": "runner"},
            {"name": "usage", "key": USAGE_KEY, "role": "usage"},
            {
                "name": "scoped",
                "key": SCOPED_KEY,
                "role": "usage",
                "allowed_providers": ["codex", "agy"],
                "allowed_groups": ["team-b"],
            },
        ],
        "accounts": [
            {"id": "cl-1", "provider": "claude", "groups": ["team-a"]},
            {"id": "cx-1", "provider": "codex", "groups": ["team-b"]},
            {"id": "ag-1", "provider": "agy", "groups": ["team-b"]},
        ],
        **extra,
    }


def test_history_config_validation() -> None:
    cfg = parse_config({})
    assert cfg.history == HistoryConfig(
        enabled=True, interval_s=60.0, retention_days=14
    )
    cfg2 = parse_config(
        {"history": {"enabled": False, "interval_s": 120, "retention_days": 30}}
    )
    assert cfg2.history == HistoryConfig(
        enabled=False, interval_s=120.0, retention_days=30
    )
    for bad in (
        {"history": {"unknown": 1}},
        {"history": {"enabled": "yes"}},
        {"history": {"interval_s": 5.0}},
        {"history": {"interval_s": 9999.0}},
        {"history": {"retention_days": 6}},
        {"history": {"retention_days": 31}},
        {"history": {"retention_days": True}},
    ):
        with pytest.raises(ValueError):
            parse_config(bad)


def test_quota_history_recording_secret_free_pruning_and_downsample(
    tmp_path: Path,
) -> None:
    now = [NOW]
    state_dir = tmp_path / "state"
    _seed_homes(state_dir)
    cfg = parse_config(
        _base_config(
            state_dir,
            history={"enabled": True, "interval_s": 60.0, "retention_days": 7},
        )
    )
    engine = PoolEngine(
        cfg,
        options=PoolOptions(commands=_make_fake_cmds(tmp_path), clock=lambda: now[0]),
    )
    try:
        engine.tick()
        hist_dir = state_dir / QUOTA_HISTORY_DIR
        files = sorted(hist_dir.glob("*.jsonl"))
        assert len(files) == 1
        assert stat.S_IMODE(hist_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
        raw = files[0].read_text(encoding="utf-8")
        for secret in (
            "fake-claude-at",
            "fake-claude-rt",
            "alice-secret",
            "bob-secret",
            "org-secret",
            "cx-secret",
            "ya29.",
        ):
            assert secret not in raw

        # Throttled within interval_s
        now[0] += 30.0
        assert engine.quota_history.record(engine, now[0]) is False
        now[0] += 30.0
        assert engine.quota_history.record(engine, now[0]) is True

        # Append a corrupted trailing line and verify reader skips it gracefully
        with open(files[0], "a", encoding="utf-8") as stream:
            stream.write("{truncated\n")

        # Keep an unrelated file to verify pruning never deletes non-history files
        keep_file = hist_dir / "keep.txt"
        keep_file.write_text("ok", encoding="utf-8")

        # Advance 8 days (retention_days=7) so day-0 file is pruned
        now[0] = NOW + 8 * DAY
        assert engine.quota_history.record(engine, now[0]) is True
        remaining = sorted(p.name for p in hist_dir.glob("*.jsonl"))
        assert len(remaining) == 1
        assert files[0].name not in remaining
        assert keep_file.exists()

        # Verify step_s downsampling
        for _i in range(1, 6):
            now[0] += 60.0
            assert engine.quota_history.record(engine, now[0]) is True
        pts, trunc = engine.quota_history.query(
            HistoryQuery(since=NOW + 8 * DAY - 10, until=now[0] + 10, step_s=180.0)
        )
        assert not trunc
        assert 2 <= len(pts) <= 4
    finally:
        engine.close()


def test_quota_history_http_endpoints_and_client_scoping(tmp_path: Path) -> None:
    now = [NOW]
    state_dir = tmp_path / "state"
    _seed_homes(state_dir)
    cfg = parse_config(_base_config(state_dir))
    engine = PoolEngine(
        cfg,
        options=PoolOptions(commands=_make_fake_cmds(tmp_path), clock=lambda: now[0]),
    )
    daemon = CLIProxyDaemon(
        engine,
        options=DaemonOptions(
            listen="127.0.0.1",
            port=0,
            proxy_port=0,
            management_port=0,
            start_pool=False,
        ),
    )
    daemon.start()
    try:
        engine.tick()
        now[0] += 120.0
        engine.snapshots["codex_unused"] = UsageSnapshot(
            "codex_unused", "codex", "healthy", now[0], QuotaWindows(WindowUsage(0.5))
        )
        engine.quota_history.record(engine, now[0])

        # Control-plane usage role gets all 3 accounts
        code, data = http_json(
            daemon.base_url,
            "GET",
            f"/v1/usage/history?since={NOW - 60}&until={now[0] + 60}",
            USAGE_KEY,
        )
        assert code == 200
        assert data["interval_s"] == 60.0
        assert data["retention_days"] == 14
        assert data["truncated"] is False
        assert len(data["points"]) == 2
        first_accts = {a["id"]: a for a in data["points"][0]["accounts"]}
        assert set(first_accts) == {"cl-1", "cx-1", "ag-1"}
        assert "sonnet" in first_accts["cl-1"]["families"]
        assert "gemini" in first_accts["ag-1"]["families"]
        assert "3p" in first_accts["ag-1"]["families"]
        assert "email" not in first_accts["cl-1"]
        assert "org" not in first_accts["cl-1"]

        # Scoped client only sees codex + agy in team-b (never cl-1!)
        code, scoped = http_json(
            daemon.base_url,
            "GET",
            f"/v1/usage/history?since={NOW - 60}&until={now[0] + 60}",
            SCOPED_KEY,
        )
        assert code == 200
        for pt in scoped["points"]:
            assert {a["id"] for a in pt["accounts"]} == {"cx-1", "ag-1"}

        # Provider + account_id filter on management endpoint
        assert daemon.management_url is not None
        qs = f"provider=claude&account_id=cl-1&since={NOW - 10}&until={now[0] + 10}"
        code, mgmt = http_json(
            daemon.management_url,
            "GET",
            f"/v1/management/usage/history?{qs}",
            MGMT_KEY,
        )
        assert code == 200
        assert len(mgmt["points"]) == 2
        assert all(
            len(pt["accounts"]) == 1 and pt["accounts"][0]["id"] == "cl-1"
            for pt in mgmt["points"]
        )

        # Validation errors fail closed with 400
        for bad_qs in (
            "?bogus=1",
            "?provider=invalid",
            "?since=2000&until=1000",
            "?limit=0",
            "?limit=99999",
            "?step_s=-5",
        ):
            bad_code, _ = http_json(
                daemon.base_url, "GET", f"/v1/usage/history{bad_qs}", USAGE_KEY
            )
            assert bad_code == 400
    finally:
        daemon.stop()
        engine.close()


def test_history_filter_matches_configured_account_id(tmp_path: Path) -> None:
    cfg = parse_config({"accounts": [{"id": "team..prod", "provider": "codex"}]})
    aid = cfg.accounts[0].spec.id
    query = parse_history_query({"account_id": aid}, now=60)
    store = QuotaHistoryStore(tmp_path)
    directory = tmp_path / QUOTA_HISTORY_DIR
    directory.mkdir()
    account = {"id": aid, "p": "codex", "h": "healthy", "hk": "current"}
    rows = [
        account,
        dict(account, hk="old", h="unknown"),
        dict(account, p="claude"),
        dict(account, id="other"),
    ]
    (directory / "1970-01-01.jsonl").write_text(
        json.dumps({"ts": 1, "accounts": rows}), encoding="utf-8"
    )
    allowed = {(aid, "codex", "current"), ("other", "codex", "current")}
    points, _ = store.query(query, allowed_accounts=allowed)
    assert [(a["id"], a["health"]) for a in points[0]["accounts"]] == [(aid, "healthy")]
    assert store.query(query, allowed_accounts=set()) == ([], False)


def test_chart_parses_only_the_newest_usable_row_of_each_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / QUOTA_HISTORY_DIR
    directory.mkdir()
    accounts = [{"id": "a", "p": "codex", "h": "healthy", "hk": "x"}]
    for day in (0, 1):
        rows = [
            json.dumps({"ts": day * DAY + 60.0 * i, "accounts": accounts})
            for i in range(180)
        ]
        # The last append of the day was cut short.
        rows.append(rows[-1].replace("10740", "10770")[:-9])
        path = directory / f"1970-01-0{day + 1}.jsonl"
        path.write_text("\n".join(rows), encoding="utf-8")
    parsed: list[bytes] = []
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda raw: parsed.append(raw) or loads(raw))

    query = HistoryQuery(since=3600.0, until=2 * DAY, step_s=3600.0, limit=4)
    points, more = QuotaHistoryStore(tmp_path).query(query)

    newest = [10740.0, DAY + 3540.0, DAY + 7140.0, DAY + 10740.0]
    assert ([p["ts"] for p in points], more) == (newest, True)
    assert len(parsed) == len(newest) + 2 + 1  # two cut rows, one row past the limit

    parsed.clear()
    claude = HistoryQuery(since=0.0, until=2 * DAY, provider="claude")
    allowed = {("a", "codex", "x")}
    result = QuotaHistoryStore(tmp_path).query(claude, allowed_accounts=allowed)
    assert (result, parsed) == (([], False), [])


def test_history_reads_odd_rows_and_skips_corrupt_ones(tmp_path: Path) -> None:
    accounts = '"accounts":[{"id":"a","p":"codex","h":"healthy"}]'
    rows = [f'{{{accounts},"ts":60.0}}', f'{{"ts":1.2e2,{accounts}}}']
    rows += [f'{{"ts":1.2.3,{accounts}}}', '{"ts":180.']
    directory = tmp_path / QUOTA_HISTORY_DIR
    directory.mkdir()
    (directory / "1970-01-01.jsonl").write_text("\n".join(rows), encoding="utf-8")
    points, _ = QuotaHistoryStore(tmp_path).query(HistoryQuery(since=0, until=DAY))
    assert [p["ts"] for p in points] == [60.0, 120.0]


@pytest.mark.parametrize("aid", [".", "..", "a/b", "a\0b"])
def test_history_filter_rejects_invalid_account_id(aid: str) -> None:
    with pytest.raises(ValueError, match="account_id"):
        parse_history_query({"account_id": aid}, now=60)


def test_quota_history_disabled_writes_nothing(tmp_path: Path) -> None:
    cfg = parse_config(_base_config(tmp_path, history={"enabled": False}))
    engine = PoolEngine(cfg)
    try:
        assert engine.quota_history.record(engine, NOW) is False
    finally:
        engine.close()
    assert not (tmp_path / QUOTA_HISTORY_DIR).exists()


def test_history_row_keeps_usage_with_the_home_it_was_read_from(tmp_path: Path) -> None:
    """A reload at any point of a recording never mixes two homes in one row."""

    class ReloadsWhenFree:
        """The engine lock, with a config reload right after its next release."""

        def __init__(self, engine: PoolEngine) -> None:
            self.engine, self.lock = engine, engine.lock

        def __enter__(self) -> bool:
            return self.lock.__enter__()

        def __exit__(self, *exc: Any) -> None:
            self.lock.__exit__(*exc)
            self.engine.lock = self.lock
            self.engine.reload(config("new"))

    def config(home: str) -> Config:
        account = {"id": "cx-1", "provider": "codex", "home": str(tmp_path / home)}
        return parse_config(_base_config(tmp_path / "state", accounts=[account]))

    engine = PoolEngine(config("old"), options=PoolOptions(clock=lambda: NOW))
    try:
        engine.snapshots["cx-1"] = UsageSnapshot(
            "cx-1", "codex", "healthy", NOW, QuotaWindows(WindowUsage(0.5))
        )
        setattr(engine, "lock", ReloadsWhenFree(engine))  # noqa: B010
        assert engine.quota_history.record(engine, NOW)
        assert engine.accounts["cx-1"].home == str(tmp_path / "new")
        query = HistoryQuery(since=NOW - 1, until=NOW + 1)
        old = {("cx-1", "codex", token_hash(str(tmp_path / "old")))}
        points, _ = engine.quota_history.query(query, allowed_accounts=old)
        assert points[0]["accounts"][0]["windows"]["five_hour"]["used_fraction"] == 0.5
    finally:
        engine.close()


@pytest.mark.parametrize("raw", ["\u00b2", "\u0662", "-\u00b2"])
def test_history_query_rejects_non_ascii_integer_digits(raw: str) -> None:
    with pytest.raises(ValueError, match="limit must be an integer"):
        parse_history_query({"limit": raw}, now=60)


def test_history_skips_non_date_files_corrupt_rows_prune_errors_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hist_dir = tmp_path / QUOTA_HISTORY_DIR
    hist_dir.mkdir(mode=0o700)
    (hist_dir / "abcd-ef-gh.jsonl").write_text("not a date\n", encoding="utf-8")
    (hist_dir / "2026-99-99.jsonl").write_text("bad date\n", encoding="utf-8")
    good_row = json.dumps(
        {"ts": 60.0, "accounts": [{"id": "a", "p": "codex", "h": "healthy"}]}
    )
    corrupt_rows = [
        "[1, 2]",
        json.dumps({"accounts": []}),
        json.dumps({"ts": None, "accounts": []}),
        json.dumps({"ts": 70.0}),
        json.dumps({"ts": 80.0, "accounts": None}),
        json.dumps({"ts": 90.0, "accounts": [123]}),
        json.dumps({"ts": 100.0, "accounts": [{"id": "a"}]}),
        json.dumps(
            {
                "ts": 110.0,
                "accounts": [{"id": "a", "p": "codex", "h": "healthy", "f": 5}],
            }
        ),
        json.dumps(
            {
                "ts": 115.0,
                "accounts": [
                    {"id": "a", "p": "codex", "h": "healthy", "f": {"gemini": None}}
                ],
            }
        ),
        good_row,
    ]
    day_file = hist_dir / "1970-01-01.jsonl"
    day_file.write_text("\n".join(corrupt_rows) + "\n", encoding="utf-8")

    store = QuotaHistoryStore(tmp_path)
    points, trunc = store.query(HistoryQuery(since=0, until=DAY))
    assert trunc is False
    assert [p["ts"] for p in points] == [60.0]

    orig_unlink = Path.unlink

    def _fail_unlink(self: Path, *, missing_ok: bool = False) -> None:
        if self == day_file:
            raise PermissionError("read-only")
        orig_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", _fail_unlink)
    store._prune(10 * DAY)
    assert day_file.exists()

    target = tmp_path / "outside.txt"
    target.write_text("untouched", encoding="utf-8")
    link = hist_dir / "1970-01-02.jsonl"
    link.symlink_to(target)
    with pytest.raises(OSError):
        store._append("1970-01-02", good_row)
    assert target.read_text(encoding="utf-8") == "untouched"


def test_prefilter_handles_non_ascii_escaped_special_and_utf16_utf32_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hist_dir = tmp_path / QUOTA_HISTORY_DIR
    hist_dir.mkdir(mode=0o700)
    special_id = 'a"b\\c\nd\te'
    other = {"id": "other", "p": "claude", "h": "healthy", "hk": "hk-other"}
    rows = [
        # Non-ASCII ID written as raw UTF-8 (ensure_ascii=False, no \u in line)
        json.dumps(
            {
                "ts": 60.0,
                "accounts": [
                    {"id": "münchen", "p": "codex", "h": "healthy", "hk": "hk-mu"}
                ],
            },
            ensure_ascii=False,
        ).encode("utf-8"),
        # Non-ASCII ID written with \u escape (ensure_ascii=True)
        json.dumps(
            {
                "ts": 120.0,
                "accounts": [
                    {"id": "münchen", "p": "codex", "h": "healthy", "hk": "hk-mu"}
                ],
            },
            ensure_ascii=True,
        ).encode("utf-8"),
        # Special ASCII chars (quotes, backslash, newline, tab)
        json.dumps(
            {
                "ts": 180.0,
                "accounts": [
                    {"id": special_id, "p": "codex", "h": "healthy", "hk": "hk-sp"}
                ],
            }
        ).encode("utf-8"),
        # \u-escaped ASCII account_id, provider, and home_key
        (
            b'{"ts":240.0,"accounts":[{"id":"\\u0061cct-1",'
            b'"p":"\\u0063odex","h":"healthy","hk":"\\u0068k-1"}]}'
        ),
        # \/-escaped slash in account_id (valid RFC 8259 without \u)
        b'{"ts":300.0,"accounts":[{"id":"a\\/b","p":"codex","h":"healthy","hk":"hk-sl"}]}',
        # Non-matching filler row (pure ASCII, no \u or \x00)
        json.dumps({"ts": 360.0, "accounts": [other]}).encode("utf-8"),
    ]
    (hist_dir / "1970-01-01.jsonl").write_bytes(b"\n".join(rows) + b"\n")

    store = QuotaHistoryStore(tmp_path)

    # Non-ASCII ID matches both raw UTF-8 and \u-escaped rows
    pts, trunc = store.query(HistoryQuery(since=0, until=DAY, account_id="münchen"))
    assert trunc is False
    assert [p["ts"] for p in pts] == [60.0, 120.0]

    # Non-ASCII ID with ASCII provider matches both rows and skips claude-only row
    parsed: list[bytes] = []
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda raw: parsed.append(raw) or loads(raw))
    pts, _ = store.query(
        HistoryQuery(since=0, until=DAY, provider="codex", account_id="münchen")
    )
    assert [p["ts"] for p in pts] == [60.0, 120.0]
    assert all(b'"other"' not in raw for raw in parsed)

    # Special ID with quotes/backslashes/newlines/tabs skips non-matching rows
    parsed.clear()
    pts, _ = store.query(HistoryQuery(since=0, until=DAY, account_id=special_id))
    assert [p["ts"] for p in pts] == [180.0]
    assert all(b'"other"' not in raw for raw in parsed)

    # \u-escaped ASCII ID, provider, and single-hash allowed_accounts all match
    pts, _ = store.query(
        HistoryQuery(since=0, until=DAY, provider="codex", account_id="acct-1"),
        allowed_accounts={("acct-1", "codex", "hk-1")},
    )
    assert [p["ts"] for p in pts] == [240.0]

    # \/-escaped slash ID falls through safely
    pts, _ = store.query(HistoryQuery(since=0, until=DAY, account_id="a/b"))
    assert [p["ts"] for p in pts] == [300.0]

    # UTF-16 and UTF-32 rows (with/without BOM) work end-to-end and in prefilter
    monkeypatch.undo()
    utf_row = json.dumps(
        {
            "ts": 420.0,
            "accounts": [
                {"id": "utf-acct", "p": "codex", "h": "healthy", "hk": "hk-u"}
            ],
        }
    )
    for idx, encoding in enumerate(
        ("utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be")
    ):
        encoded = utf_row.encode(encoding)
        assert _line_may_match(encoded, (b'"utf-acct"', b'"codex"', b'"hk-u"')) is True
        enc_dir = tmp_path / f"enc_{idx}"
        (enc_dir / QUOTA_HISTORY_DIR).mkdir(parents=True)
        (enc_dir / QUOTA_HISTORY_DIR / "1970-01-01.jsonl").write_bytes(encoded)
        enc_pts, enc_trunc = QuotaHistoryStore(enc_dir).query(
            HistoryQuery(since=0, until=DAY, provider="codex", account_id="utf-acct"),
            allowed_accounts={("utf-acct", "codex", "hk-u")},
        )
        assert enc_trunc is False
        assert [p["ts"] for p in enc_pts] == [420.0]


def test_prefilter_allowed_accounts_single_vs_multi_hash_and_malformed_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hist_dir = tmp_path / QUOTA_HISTORY_DIR
    hist_dir.mkdir(mode=0o700)
    rows = [
        json.dumps(
            {
                "ts": 60.0,
                "accounts": [
                    {"id": "cx-1", "p": "codex", "h": "healthy", "hk": "hk-old"}
                ],
            }
        ),
        json.dumps(
            {
                "ts": 120.0,
                "accounts": [
                    {"id": "cx-1", "p": "codex", "h": "healthy", "hk": "hk-1"}
                ],
            }
        ),
        # Truncated JSON row with matching needle in same step bucket as ts=120
        '{"ts":150.0,"accounts":[{"id":"cx-1","p":"codex","hk":"hk-1"',
        # Non-list accounts with matching needle in same step bucket as ts=120
        json.dumps({"ts": 160.0, "accounts": "cx-1 codex hk-1"}),
        json.dumps(
            {
                "ts": 180.0,
                "accounts": [
                    {"id": "cx-2", "p": "codex", "h": "healthy", "hk": "hk-2"}
                ],
            }
        ),
        # Truncated JSON row without matching needle
        '{"ts":200.0,"accounts":[{"id":"other","p":"claude","hk":"hk-other"',
    ]
    (hist_dir / "1970-01-01.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    parsed: list[bytes] = []
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda raw: parsed.append(raw) or loads(raw))
    store = QuotaHistoryStore(tmp_path)

    # Single-hash allowed_accounts skips rows lacking hk-1
    pts, trunc = store.query(
        HistoryQuery(since=0, until=DAY, step_s=180.0),
        allowed_accounts={("cx-1", "codex", "hk-1")},
    )
    assert trunc is False
    assert [p["ts"] for p in pts] == [120.0]
    assert all(b'"hk-old"' not in raw and b'"hk-2"' not in raw for raw in parsed)
    assert all(b'"hk-other"' not in raw for raw in parsed)

    # Multi-hash allowed_accounts does not drop either home hash
    parsed.clear()
    pts, trunc = store.query(
        HistoryQuery(since=0, until=DAY),
        allowed_accounts={("cx-1", "codex", "hk-1"), ("cx-2", "codex", "hk-2")},
    )
    assert trunc is False
    assert [(p["ts"], p["accounts"][0]["id"]) for p in pts] == [
        (120.0, "cx-1"),
        (180.0, "cx-2"),
    ]

    # Multi-hash allowed_accounts narrowed by account_id skips old-home rows
    parsed.clear()
    pts, _ = store.query(
        HistoryQuery(since=0, until=DAY, account_id="cx-1"),
        allowed_accounts={("cx-1", "codex", "hk-1"), ("cx-2", "codex", "hk-2")},
    )
    assert [p["ts"] for p in pts] == [120.0]
    assert all(b'"hk-old"' not in raw for raw in parsed)


def test_prefilter_established_vs_sparse_and_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hist_dir = tmp_path / QUOTA_HISTORY_DIR
    hist_dir.mkdir(mode=0o700)
    base_accts = [
        {"id": "cl-1", "p": "claude", "h": "healthy", "hk": "hk-cl"},
        {"id": "cx-1", "p": "codex", "h": "healthy", "hk": "hk-cx"},
    ]
    for day in range(3):
        day_rows = []
        for i in range(60):
            accts = list(base_accts)
            if day == 2 and i >= 57:
                accts.append(
                    {"id": "ag-new", "p": "agy", "h": "healthy", "hk": "hk-ag"}
                )
            day_rows.append(
                json.dumps(
                    {"ts": day * DAY + 60.0 * i, "accounts": accts},
                    separators=(",", ":"),
                )
            )
        (hist_dir / f"1970-01-0{day + 1}.jsonl").write_text(
            "\n".join(day_rows) + "\n", encoding="utf-8"
        )

    parsed: list[bytes] = []
    loads = json.loads
    monkeypatch.setattr(json, "loads", lambda raw: parsed.append(raw) or loads(raw))
    store = QuotaHistoryStore(tmp_path)

    # Established account: step_s=3600 parses only 1 row per day (3 rows total)
    pts, trunc = store.query(
        HistoryQuery(since=0, until=4 * DAY, account_id="cx-1", step_s=3600.0)
    )
    assert trunc is False
    assert len(pts) == 3
    assert len(parsed) == 3

    # Sparse/new account: only the 3 matching rows are JSON-parsed out of 180 rows
    parsed.clear()
    pts, trunc = store.query(
        HistoryQuery(since=0, until=4 * DAY, account_id="ag-new", step_s=0.0)
    )
    assert trunc is False
    assert len(pts) == 3
    assert len(parsed) == 3

    # Single-provider sparse query with limit preserves truncation flag verbatim
    parsed.clear()
    pts, trunc = store.query(
        HistoryQuery(since=0, until=4 * DAY, provider="agy", step_s=0.0, limit=2)
    )
    assert trunc is True
    assert len(pts) == 2
    assert len(parsed) == 3  # 2 kept rows + 1 older row to detect truncation

    # Absent account parses zero rows across all 3 days
    parsed.clear()
    pts, trunc = store.query(
        HistoryQuery(since=0, until=4 * DAY, account_id="never-existed", step_s=3600.0)
    )
    assert (pts, trunc) == ([], False)
    assert len(parsed) == 0
