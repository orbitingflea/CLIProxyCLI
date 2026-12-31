import json
from contextlib import closing
from pathlib import Path

from test_daemon_pool import SIGN_KEY, FakeClock, _cfg, _install_fakes

from cliproxycli.config import parse_config
from cliproxycli.daemon import PoolEngine, PoolOptions
from cliproxycli.model import AcquireRequest

KEY = ("dr", "session")


def test_failed_attempts_log_one_candidate_list_per_provider(tmp_path: Path) -> None:
    clock = FakeClock()
    cfg = parse_config(_cfg(tmp_path))
    with closing(PoolEngine(cfg, options=PoolOptions(SIGN_KEY, clock=clock))) as pool:
        for fake in _install_fakes(pool, clock).values():
            fake.fail_issue = True
        request = AcquireRequest("claude", "long", "dr", alternate_providers=("codex",))
        assert pool.acquire(*KEY, request).no_account_reason == "all_unhealthy"
    attempts = json.loads((tmp_path / "state/events.jsonl").read_text())["attempts"]
    assert len(attempts) == len(cfg.accounts) + 2
    assert sum(len(a.get("candidates", ())) for a in attempts) == len(cfg.accounts)
    for attempt in attempts:
        if attempt.get("issue_failed"):
            assert attempt["account_id"] and "candidates" not in attempt
        else:
            assert attempt["no_account_reason"] == "all_unhealthy"
            assert all(c["status"] == "issue_failed" for c in attempt["candidates"])
