"""Unit tests for cliproxycli.model domain types and window resolution."""

from __future__ import annotations

import math

import pytest

from cliproxycli import model as m

NOW = 1_750_000_000.0
HOUR = 3600.0
FULL = m.RemainingFloor(0.0, 0.0)


def test_window_usage_headroom_edges() -> None:
    assert m.WindowUsage(0.25, NOW + HOUR).headroom(1.0, NOW) == pytest.approx(0.75)
    assert m.WindowUsage(0.0, NOW + HOUR).headroom(0.95, NOW) == 1.0
    assert m.WindowUsage(-0.1, NOW + HOUR).headroom(0.95, NOW) == 1.0
    assert m.WindowUsage(0.99, NOW - 1.0).headroom(0.95, NOW) == 1.0
    assert m.WindowUsage(0.99, NOW).headroom(0.95, NOW) == 1.0
    assert m.WindowUsage(0.95, NOW + HOUR).headroom(0.95, NOW) == 0.0
    assert m.WindowUsage(1.2, NOW + HOUR).headroom(0.95, NOW) == 0.0
    assert m.WindowUsage(math.nan, NOW + HOUR).headroom(0.95, NOW) == 0.0
    assert m.WindowUsage(math.inf, NOW + HOUR).headroom(0.95, NOW) == 0.0
    assert m.WindowUsage(0.1, NOW + HOUR).headroom(0.0, NOW) == 0.0


def test_resolve_quota_family_across_providers() -> None:
    assert m.resolve_quota_family("agy", "gemini-2.5-pro") == "gemini"
    assert m.resolve_quota_family("agy", "claude-sonnet-4-5") == "3p"
    assert m.resolve_quota_family("agy", "opus") == "3p"
    assert m.resolve_quota_family("agy", "sonnet") == "3p"
    assert m.resolve_quota_family("agy", "gpt-5") == "3p"
    assert m.resolve_quota_family("agy", "o3-mini") == "3p"
    assert m.resolve_quota_family("agy", "custom-model") == "custom-model"
    assert m.resolve_quota_family("agy", "   ") is None
    assert m.resolve_quota_family("agy", None) is None

    assert m.resolve_quota_family("claude", "claude-sonnet-4-5") == "sonnet"
    assert m.resolve_quota_family("claude", "claude-opus-4-1") == "opus"
    assert m.resolve_quota_family("claude", "claude-haiku-3-5") == "haiku"
    assert m.resolve_quota_family("claude", "claude-custom-1") == "claude-custom-1"
    assert m.resolve_quota_family("claude", None) is None

    assert m.resolve_quota_family("codex", "gpt-5-codex") == "gpt-5-codex"
    assert m.resolve_quota_family("codex", "") is None


def test_usage_snapshot_resolve_windows_claude_and_agy() -> None:
    cl = m.UsageSnapshot(
        "cl-1",
        "claude",
        "healthy",
        NOW - 5.0,
        m.QuotaWindows(
            m.WindowUsage(0.10, NOW + HOUR),
            m.WindowUsage(0.20, NOW + 48 * HOUR),
        ),
        families={
            "sonnet": m.QuotaWindows(None, m.WindowUsage(0.70, NOW + 12 * HOUR)),
            "tierx": m.QuotaWindows(None, m.WindowUsage(0.85, NOW + 6 * HOUR)),
        },
        family_limited_until={"sonnet": NOW + 300.0},
    )
    w5, w7, lim = cl.resolve_windows(None, NOW, FULL, FULL)
    assert w5 is not None and w5.used_fraction == pytest.approx(0.10)
    assert w7 is not None and w7.used_fraction == pytest.approx(0.20)
    assert lim is None

    _, w7_sonnet, lim_sonnet = cl.resolve_windows("sonnet", NOW, FULL, FULL)
    assert w7_sonnet is not None and w7_sonnet.used_fraction == pytest.approx(0.70)
    assert lim_sonnet == NOW + 300.0

    _, w7_sub, _ = cl.resolve_windows("claude-tierx-2", NOW, FULL, FULL)
    assert w7_sub is not None and w7_sub.used_fraction == pytest.approx(0.85)

    _, w7_opus, lim_opus = cl.resolve_windows("opus", NOW, FULL, FULL)
    assert w7_opus is not None and w7_opus.used_fraction == pytest.approx(0.20)
    assert lim_opus is None

    agy = m.UsageSnapshot(
        "g-1",
        "agy",
        "healthy",
        NOW - 5.0,
        families={
            "gemini": m.QuotaWindows(m.WindowUsage(1.0, NOW + 100.0)),
            "3p": m.QuotaWindows(m.WindowUsage(1.0, NOW + 7200.0)),
        },
        family_limited_until={"3p": NOW + 500.0},
    )
    w5_all, _, lim_all = agy.resolve_windows(None, NOW, FULL, FULL)
    assert w5_all is not None and w5_all.reset_at == NOW + 7200.0
    assert lim_all == NOW + 500.0

    w5_g, _, lim_g = agy.resolve_windows("gemini", NOW, FULL, FULL)
    assert w5_g is not None and w5_g.reset_at == NOW + 100.0
    assert lim_g is None

    unread = m.UsageSnapshot(
        "g-2",
        "agy",
        "unknown",
        family_limited_until={"3p": NOW + 300.0},
    )
    assert unread.resolve_windows("gemini", NOW, FULL, FULL) == (None, None, None)
    assert unread.resolve_windows("3p", NOW, FULL, FULL) == (None, None, NOW + 300.0)


def test_account_and_client_specs_scope_and_defaults() -> None:
    spec = m.AccountSpec(
        "a1",
        "claude",
        slug="alpha",
        groups=frozenset({"sandbox", "pro"}),
        allowed_clients=frozenset({"runner-1"}),
        allowed_cwd_prefixes=("/work/app", "/opt/repo"),
        has_five_hour=False,
        weight_7d=3.0,
    )
    assert spec.display_label == "alpha"
    assert m.AccountSpec("a2", "claude").display_label == "a2"
    assert spec.eff_w5 == pytest.approx(4.0)
    runner = m.ClientSpec("runner-1")
    for cwd in ("/work/app", "/work/app/sub", "/work/x/../app", "/opt/repo/"):
        assert runner.may_use(spec, cwd)
    for cwd in ("/work/app-other", "/work/app/..", "/", "", None):
        assert not runner.may_use(spec, cwd)
    assert not m.ClientSpec("runner-2").may_use(spec, "/work/app")

    root_spec = m.AccountSpec("a3", "codex", allowed_cwd_prefixes=("/",))
    assert root_spec.allows_cwd("/tmp") and root_spec.allows_cwd("/")
    assert not root_spec.allows_cwd(None)

    client = m.ClientSpec(
        "sbx",
        allowed_providers=frozenset({"claude", "codex"}),
        allowed_groups=frozenset({"sandbox"}),
    )
    assert client.allows_provider("claude") and not client.allows_provider("agy")
    sandbox = frozenset({"sandbox", "x"})
    assert client.may_see(m.AccountSpec("b1", "claude", groups=sandbox))
    assert not client.may_see(m.AccountSpec("b2", "agy", groups=sandbox))
    assert not client.may_see(m.AccountSpec("b3", "claude", groups=frozenset({"prod"})))
    assert not client.may_see(m.AccountSpec("b4", "claude"))
    assert not client.may_see(spec)
    assert m.ClientSpec("open").may_see(m.AccountSpec("b5", "agy"))
