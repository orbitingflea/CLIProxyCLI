"""Read-only, secret-free client preflight diagnostics (`cliproxycli-hook doctor`)."""

from __future__ import annotations

import os
import shutil
import socket
import ssl
import stat
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cliproxycli._forwarder_shared import forwarder_port, parse_base_url
from cliproxycli.hook.container import PROVIDERS
from cliproxycli.hook.http_client import HttpClient, HttpError
from cliproxycli.hook.lease_record import (
    opt_finite_float,
    opt_positive_timeout,
    opt_str,
)
from cliproxycli.hook.state import (
    DEFAULT_CLIENT_TIMEOUT_S,
    DEFAULT_SERVER_URL,
    EXIT_USAGE,
    HookError,
    ensure_linux,
    hook_config_path,
    lease_directory,
    read_hook_file,
    resolve_key_info,
    resolve_path,
    scan_leases,
)
from cliproxycli.hook.template_sync import check_templates
from cliproxycli.hook.terminal import BASHRC_SOURCE_LINE, SNIPPET_REL
from cliproxycli.model import (
    DEFAULT_FLOOR_5H,
    DEFAULT_FLOOR_7D,
    DEFAULT_FLOOR_STEP,
    FIVE_HOUR_S,
    NEAR_CUTOFF,
    SEVEN_DAY_S,
    RemainingFloor,
    WindowUsage,
)

_TCP_PROBE_MAX_TIMEOUT_S = 3.0
_AUTH_ERRORS = {
    401: ("unauthorized", "client key rejected by daemon"),
    403: ("forbidden", "client key is not permitted"),
}
_ACCOUNT_BUCKETS = (
    "total",
    "usable",
    "healthy",
    "unknown",
    "limited",
    "unhealthy",
    "disabled",
    "active_leases",
)
_BAD_SERVER_URL = (
    "invalid server URL (expected http://host[:port][/prefix] "
    "without credentials or query)"
)
_BAD_PROXY_URL = (
    "invalid proxy URL (expected http://host[:port] "
    "without credentials, query, or path, or local:PORT)"
)


@dataclass(slots=True)
class _ConfigState:
    host_home: str
    containers_dir: str
    server_url: str
    config_ok: bool
    hook_config_ok: bool
    proxy_url: str | None
    proxy_target: tuple[str, int] | tuple[str, dict[str, int]] | None
    timeout_s: float
    client_key: str = field(repr=False)


def _check(name: str, status: str, **fields: Any) -> dict[str, Any]:
    return {"name": name, "status": status, **fields}


def _fail(name: str, error: str, detail: str, **fields: Any) -> dict[str, Any]:
    return _check(name, "fail", error=error, detail=detail, **fields)


def _ms(t0: float) -> float:
    return round((time.monotonic() - t0) * 1000.0, 1)


def _issue(error: str, detail: str) -> dict[str, str]:
    return {"error": error, "detail": detail}


def _is_valid_client_key(key: str) -> bool:
    return key.isascii() and not any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in key)


def _resolve_timeout(
    opts: Mapping[str, str],
    env: Mapping[str, str],
    file_cfg: Mapping[str, Any],
    issues: list[dict[str, str]],
) -> float:
    for mapping, key, label in (
        (opts, "timeout_s", "--timeout-s"),
        (env, "CLIPROXYCLI_TIMEOUT_S", "CLIPROXYCLI_TIMEOUT_S"),
        (file_cfg, "timeout_s", "hook.json:timeout_s"),
    ):
        if key not in mapping:
            continue
        if (val := opt_positive_timeout(mapping[key])) is not None:
            return val
        issues.append(_issue("invalid_timeout_s", f"{label} must be > 0 and <= 86400"))
        return DEFAULT_CLIENT_TIMEOUT_S
    return DEFAULT_CLIENT_TIMEOUT_S


def _parse_proxy_target(
    proxy_url: str | None,
    providers: tuple[str, ...],
    issues: list[dict[str, str]],
) -> tuple[str, int] | tuple[str, dict[str, int]] | None:
    if not proxy_url:
        return None
    try:
        if proxy_url.startswith("local:"):
            base_str = proxy_url.removeprefix("local:")
            if not base_str.isdecimal() or len(base_str) > 5:
                raise ValueError
            base = int(base_str)
            return ("local", {p: forwarder_port(base, p) for p in providers})
        host, port, prefix = parse_base_url(proxy_url)
        if prefix:
            raise ValueError
        return (host, port)
    except ValueError:
        issues.append(_issue("invalid_proxy_url", _BAD_PROXY_URL))
        return None


def _inspect_key(
    opts: Mapping[str, str],
    env: Mapping[str, str],
    file_cfg: Mapping[str, Any],
    issues: list[dict[str, str]],
) -> tuple[str | None, str]:
    try:
        key_source, client_key = resolve_key_info(opts, env, file_cfg)
    except HookError as err:
        issues.append(_issue(err.error, str(err.details.get("detail") or err.error)))
        return None, ""
    if not client_key:
        detail = (
            f"empty client key from {key_source}"
            if key_source is not None
            else "configure key in hook.json, CLIPROXYCLI_KEY, or --key-file"
        )
        issues.append(_issue("missing_client_key", detail))
        return key_source, ""
    if not _is_valid_client_key(client_key):
        issues.append(
            _issue(
                "invalid_client_key",
                "client key must be printable ASCII without whitespace",
            )
        )
        return key_source, ""
    return key_source, client_key


def _inspect_config(
    opts: Mapping[str, str], env: Mapping[str, str], providers: tuple[str, ...]
) -> tuple[_ConfigState, dict[str, Any]]:
    home = resolve_path(
        opts.get("home")
        or env.get("CLIPROXYCLI_HOME")
        or env.get("HOME")
        or os.path.expanduser("~")
    )
    cfg_path, _ = hook_config_path(home, env)
    issues: list[dict[str, str]] = []
    file_cfg: dict[str, Any] = {}
    hook_config_ok = True
    try:
        file_cfg = read_hook_file(home, env)
    except HookError as err:
        hook_config_ok = False
        issues.append(_issue(err.error, str(err.details.get("detail") or err.error)))

    def pick(opt_key: str, env_key: str, file_key: str) -> str | None:
        return opts.get(opt_key) or env.get(env_key) or opt_str(file_cfg.get(file_key))

    server_url = pick("url", "CLIPROXYCLI_URL", "url") or DEFAULT_SERVER_URL
    server_url_valid = True
    try:
        parse_base_url(server_url)
    except ValueError:
        server_url_valid = False
        issues.append(_issue("invalid_server_url", _BAD_SERVER_URL))

    proxy_url = pick("proxy_url", "CLIPROXYCLI_PROXY_URL", "proxy_url")
    proxy_target = _parse_proxy_target(proxy_url, providers, issues)
    containers_dir = resolve_path(
        pick("containers_dir", "CLIPROXYCLI_CONTAINERS_DIR", "containers_dir")
        or os.path.join(home, ".agent-containers")
    )
    timeout_s = _resolve_timeout(opts, env, file_cfg, issues)
    key_source, client_key = _inspect_key(opts, env, file_cfg, issues)

    state = _ConfigState(
        home,
        containers_dir,
        server_url,
        not issues,
        hook_config_ok,
        proxy_url,
        proxy_target,
        timeout_s,
        client_key,
    )
    check = _check(
        "config",
        "fail" if issues else "ok",
        hook_config=cfg_path,
        hook_config_exists=os.path.lexists(cfg_path),
        server_url=server_url if (hook_config_ok and server_url_valid) else None,
        proxy_url=proxy_url if (hook_config_ok and proxy_target is not None) else None,
        containers_dir=containers_dir,
        timeout_s=timeout_s,
        key_source=key_source,
    )
    if issues:
        check.update(
            error=issues[0]["error"], detail=issues[0]["detail"], issues=issues
        )
    return state, check


def _parse_floor(raw: Any, default: RemainingFloor) -> RemainingFloor:
    if not isinstance(raw, dict):
        return default
    start = opt_finite_float(raw.get("start"))
    end = opt_finite_float(raw.get("end"))
    if start is None or end is None:
        return default
    step = opt_finite_float(raw.get("step"))
    return RemainingFloor(
        start, end, step if step is not None and step > 0.0 else DEFAULT_FLOOR_STEP
    )


def _windows_exhausted(
    raw: Any, f5: RemainingFloor, f7: RemainingFloor, now_ts: float
) -> tuple[bool, bool]:
    if not isinstance(raw, dict):
        return False, False
    has_win = False
    for key, floor, dur in (
        ("five_hour", f5, FIVE_HOUR_S),
        ("seven_day", f7, SEVEN_DAY_S),
    ):
        entry = raw.get(key)
        if not isinstance(entry, dict):
            continue
        used = opt_finite_float(entry.get("used_fraction"))
        if used is None:
            continue
        has_win = True
        win = WindowUsage(used, opt_finite_float(entry.get("reset_at")))
        if floor.headroom(win, now_ts, dur) == 0.0:
            return True, True
    return has_win, False


def _account_quota_exhausted(acc: Mapping[str, Any], now_ts: float) -> bool:
    margin = NEAR_CUTOFF if acc.get("leave_when_used_up") is True else 0.0
    f5 = _parse_floor(acc.get("remaining_floor_5h"), DEFAULT_FLOOR_5H).shifted(margin)
    f7 = _parse_floor(acc.get("remaining_floor_7d"), DEFAULT_FLOOR_7D).shifted(margin)
    has_top, top_exhausted = _windows_exhausted(acc.get("windows"), f5, f7, now_ts)
    if top_exhausted:
        return True
    families = acc.get("families")
    if has_top or not isinstance(families, dict) or not families:
        return False
    fam_limits = acc.get("family_limited_until")
    fam_map = fam_limits if isinstance(fam_limits, dict) else {}
    for fam, raw_wins in families.items():
        lim = opt_finite_float(fam_map.get(fam))
        if lim is not None and lim > now_ts:
            continue
        _, exhausted = _windows_exhausted(raw_wins, f5, f7, now_ts)
        if not exhausted:
            return False
    return True


def _classify_account(acc: Mapping[str, Any], now_ts: float) -> tuple[str, bool]:
    if acc.get("disabled") is True:
        return "disabled", False
    health = opt_str(acc.get("health")) or "unknown"
    lim = opt_finite_float(acc.get("limited_until"))
    cool = opt_finite_float(acc.get("cooldown_until"))
    if (
        health == "rate_limited"
        or (lim is not None and lim > now_ts)
        or (cool is not None and cool > now_ts)
    ):
        return "limited", False
    if health == "unknown" or opt_finite_float(acc.get("read_at")) is None:
        return "unknown", acc.get("leave_when_used_up") is not True
    if health != "healthy":
        return "unhealthy", False
    if _account_quota_exhausted(acc, now_ts):
        return "limited", False
    return "healthy", True


def _summarize_accounts(
    accounts: Sequence[Any], providers: tuple[str, ...], now_ts: float
) -> dict[str, dict[str, int]]:
    summary = {p: dict.fromkeys(_ACCOUNT_BUCKETS, 0) for p in providers}
    for acc in accounts:
        if not isinstance(acc, dict):
            continue
        prov = opt_str(acc.get("provider"))
        if prov is None or prov not in summary:
            continue
        b = summary[prov]
        b["total"] += 1
        active = acc.get("active_leases")
        if isinstance(active, int) and not isinstance(active, bool) and active > 0:
            b["active_leases"] += active
        bucket, usable = _classify_account(acc, now_ts)
        b[bucket] += 1
        if usable:
            b["usable"] += 1
    return summary


def _http_fail(
    name: str,
    status: int,
    latency_ms: float,
    *,
    error: str | None = None,
    detail: str | None = None,
) -> dict[str, Any]:
    code, msg = _AUTH_ERRORS.get(
        status,
        (error or f"http_{status:d}", detail or f"daemon returned HTTP {status:d}"),
    )
    return _fail(name, code, msg, http_status=status, latency_ms=latency_ms)


def _daemon_warn_detail(
    by_prov: Mapping[str, Mapping[str, int]], *, explicit_providers: bool
) -> str | None:
    if sum(b["total"] for b in by_prov.values()) == 0:
        return "no accounts visible to this client"
    notes: list[str] = []
    if explicit_providers:
        missing = [p for p, b in by_prov.items() if b["total"] == 0]
        if missing:
            notes.append(f"no visible accounts for: {', '.join(missing)}")
    exhausted = [p for p, b in by_prov.items() if b["total"] > 0 and b["usable"] == 0]
    if exhausted:
        notes.append(f"no immediately usable accounts for: {', '.join(exhausted)}")
    return "; ".join(notes) if notes else None


def _check_daemon(
    state: _ConfigState,
    providers: tuple[str, ...],
    *,
    offline: bool,
    explicit_providers: bool,
) -> tuple[HttpClient | None, dict[str, Any]]:
    if offline or not state.config_ok:
        reason = "skipped (--offline)" if offline else "skipped due to config failure"
        return None, _check("daemon", "skip", detail=reason)
    client = HttpClient(
        state.server_url, key=state.client_key, timeout_s=state.timeout_s
    )
    t0 = time.monotonic()
    try:
        status, resp = client.request_json("GET", "/v1/usage")
    except (HttpError, OSError) as err:
        return client, _fail(
            "daemon",
            "daemon_unreachable",
            str(err),
            url=state.server_url,
            latency_ms=_ms(t0),
        )
    ms = _ms(t0)
    if status != 200:
        return client, _http_fail(
            "daemon", status, ms, error=opt_str(resp.get("error"))
        )
    accounts = resp.get("accounts")
    if not isinstance(accounts, list):
        return client, _fail(
            "daemon",
            "invalid_daemon_response",
            "daemon /v1/usage response missing accounts list",
            latency_ms=ms,
        )
    client_role = opt_str(resp.get("client_role"))
    if client_role == "usage":
        return client, _fail(
            "daemon",
            "insufficient_role",
            "client key has role 'usage' and cannot acquire leases "
            "(requires 'runner' or 'admin')",
            url=state.server_url,
            client_role=client_role,
            latency_ms=ms,
        )
    by_prov = _summarize_accounts(
        accounts, providers, opt_finite_float(resp.get("now")) or time.time()
    )
    check = _check(
        "daemon",
        "ok",
        url=state.server_url,
        pool_id=opt_str(resp.get("pool_id")),
        visibility_scope=opt_str(resp.get("visibility_scope")),
        latency_ms=ms,
        accounts_by_provider=by_prov,
    )
    if client_role is not None:
        check["client_role"] = client_role
    if warn := _daemon_warn_detail(by_prov, explicit_providers=explicit_providers):
        check.update(status="warn", detail=warn)
    return client, check


def _is_valid_pem_cert(raw: bytes) -> bool:
    try:
        pem = raw.decode("ascii")
    except UnicodeDecodeError:
        return False
    if "PRIVATE KEY" in pem:
        return False
    try:
        der = ssl.PEM_cert_to_DER_cert(pem.strip())
    except ValueError:
        return False
    return bool(der)


def _check_proxy_ca(
    client: HttpClient | None, daemon_check: Mapping[str, Any], *, offline: bool
) -> dict[str, Any]:
    if offline or client is None or daemon_check["status"] == "fail":
        reason = (
            "skipped (--offline)"
            if offline
            else (
                "skipped due to config failure"
                if client is None
                else "skipped due to daemon check failure"
            )
        )
        return _check("proxy_ca", "skip", detail=reason)
    t0 = time.monotonic()
    try:
        status, raw = client.request_bytes(
            "GET", "/v1/ca.pem", accept="application/x-pem-file"
        )
    except (HttpError, OSError) as err:
        return _fail("proxy_ca", "daemon_unreachable", str(err), latency_ms=_ms(t0))
    ms = _ms(t0)
    if status != 200:
        return _http_fail(
            "proxy_ca",
            status,
            ms,
            error="proxy_unavailable" if status == 503 else None,
            detail=(
                "daemon transparent proxy is unavailable"
                if status == 503
                else f"daemon returned HTTP {status:d} for /v1/ca.pem"
            ),
        )
    if not _is_valid_pem_cert(raw):
        return _fail(
            "proxy_ca",
            "invalid_proxy_ca",
            "daemon returned an invalid public CA certificate",
            latency_ms=ms,
        )
    return _check("proxy_ca", "ok", bytes=len(raw), latency_ms=ms)


def _tcp_probe(
    host: str, port: int, timeout_s: float
) -> tuple[bool, float, str | None]:
    t0 = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True, _ms(t0), None
    except OSError as err:
        return False, _ms(t0), str(err)


def _probe_forwarder(
    proxy_url: str, targets: Mapping[str, int], timeout: float
) -> dict[str, Any]:
    ports: dict[str, dict[str, Any]] = {}
    unreachable: list[str] = []
    for p, port in targets.items():
        ok, ms, err = _tcp_probe("127.0.0.1", port, timeout)
        entry: dict[str, Any] = {"port": port, "reachable": ok, "latency_ms": ms}
        if err is not None:
            entry["detail"] = err
            unreachable.append(p)
        ports[p] = entry
    check = _check(
        "proxy", "fail" if unreachable else "ok", mode="local_forwarder", ports=ports
    )
    if unreachable:
        base = proxy_url.removeprefix("local:")
        check.update(
            error="forwarder_unreachable",
            detail=(
                f"unreachable forwarder ports for: {', '.join(unreachable)}; "
                f"start cliproxycli-forwarder --upstream <proxy-url> --port {base}"
            ),
        )
    return check


def _check_proxy(state: _ConfigState, *, offline: bool) -> dict[str, Any]:
    if offline:
        return _check("proxy", "skip", detail="skipped (--offline)")
    if not state.hook_config_ok:
        return _check("proxy", "skip", detail="skipped due to config failure")
    if state.proxy_url is None:
        return _check(
            "proxy",
            "skip",
            mode="daemon_advertised",
            detail="proxy address is provided by daemon on lease acquire",
        )
    if state.proxy_target is None:
        return _check("proxy", "skip", detail="skipped due to invalid proxy_url")
    timeout = min(state.timeout_s, _TCP_PROBE_MAX_TIMEOUT_S)
    kind_or_host, target = state.proxy_target
    if kind_or_host == "local" and isinstance(target, dict):
        return _probe_forwarder(state.proxy_url, target, timeout)
    assert isinstance(target, int)
    ok, ms, err = _tcp_probe(kind_or_host, target, timeout)
    check = _check(
        "proxy",
        "ok" if ok else "fail",
        mode="direct",
        host=kind_or_host,
        port=target,
        reachable=ok,
        latency_ms=ms,
    )
    if not ok:
        check.update(error="proxy_unreachable", detail=err or "connection failed")
    return check


def _check_binaries(
    providers: tuple[str, ...],
    env: Mapping[str, str],
    *,
    explicit_providers: bool,
) -> dict[str, Any]:
    path_env = env.get("PATH")
    found = {p: shutil.which(p, path=path_env) for p in providers}
    bwrap = shutil.which("bwrap", path=path_env) if "agy" in providers else None
    check = _check("binaries", "ok", providers=found)
    if "agy" in providers:
        check["bwrap"] = bwrap
    notes: list[str] = []
    missing = [p for p, path in found.items() if not path]
    if not any(found.values()):
        notes.append("no selected provider CLI found on PATH")
    elif explicit_providers and missing:
        notes.append(f"missing provider CLI on PATH: {', '.join(missing)}")
    if "agy" in providers and found.get("agy") and not bwrap:
        notes.append("bwrap not found (required for agy CLI mode)")
    if notes:
        check.update(status="warn", detail="; ".join(notes))
    return check


def _check_missing_containers(containers_dir: str) -> dict[str, Any]:
    if os.path.islink(containers_dir):
        return _fail(
            "containers",
            "invalid_containers_dir",
            "containers_dir is a broken symlink",
            path=containers_dir,
        )
    cur = containers_dir
    while not os.path.lexists(cur) and (parent := os.path.dirname(cur)) != cur:
        cur = parent
    base = {
        "path": containers_dir,
        "exists": False,
        "active_leases": 0,
        "stale_leases": 0,
    }
    if os.path.isdir(cur) and os.access(cur, os.W_OK | os.X_OK):
        return _check("containers", "ok", **base)
    return _fail(
        "containers",
        "containers_dir_unwritable",
        f"parent directory is not writable: {cur}",
        **base,
    )


def _check_containers(containers_dir: str) -> dict[str, Any]:
    try:
        info = os.stat(containers_dir)
    except FileNotFoundError:
        return _check_missing_containers(containers_dir)
    except OSError as err:
        return _fail(
            "containers", "containers_dir_unreadable", str(err), path=containers_dir
        )
    if not stat.S_ISDIR(info.st_mode):
        return _fail(
            "containers",
            "invalid_containers_dir",
            "containers_dir must be a directory",
            path=containers_dir,
        )
    if not os.access(containers_dir, os.R_OK | os.W_OK | os.X_OK):
        return _fail(
            "containers",
            "containers_dir_unwritable",
            "containers_dir is not readable and writable",
            path=containers_dir,
            exists=True,
        )
    try:
        with lease_directory(containers_dir) as directory:
            scan = scan_leases(directory, time.time())
    except OSError as err:
        return _fail(
            "containers",
            "leases_unreadable",
            str(err),
            path=containers_dir,
            exists=True,
        )
    check = _check(
        "containers",
        "ok",
        path=containers_dir,
        exists=True,
        active_leases=len(set(scan.owners.values())),
        stale_leases=len(scan.stale),
    )
    if info.st_mode & 0o077:
        check.update(status="warn", detail="containers_dir mode is broader than 0700")
    return check


def _check_templates(
    host_home: str,
    containers_dir: str,
    providers: tuple[str, ...],
    containers_check: Mapping[str, Any],
) -> dict[str, Any]:
    if containers_check["status"] == "fail":
        return _check("templates", "skip", detail="skipped due to containers failure")
    try:
        res = check_templates(host_home, containers_dir, providers=providers)
    except OSError as err:
        return _fail("templates", "templates_unreadable", str(err))
    drifts = res["drifts"]
    check = _check(
        "templates",
        "ok" if res["ok"] else "warn",
        checked=res["checked"],
        drift_count=len(drifts),
    )
    if drifts:
        check.update(
            drifts=drifts, detail="run `cliproxycli-hook templates sync` to reconcile"
        )
    return check


def _check_terminal(host_home: str) -> dict[str, Any]:
    home = Path(host_home)
    snippet, bashrc = home / SNIPPET_REL, home / ".bashrc"
    snippet_exists, bashrc_hooked = snippet.is_file(), False
    if bashrc.is_file():
        try:
            bashrc_hooked = any(
                row.rstrip(b"\r\n") == BASHRC_SOURCE_LINE
                for row in bashrc.read_bytes().splitlines()
            )
        except OSError:
            bashrc_hooked = False
    installed = snippet_exists and bashrc_hooked
    check = _check(
        "terminal",
        "ok" if installed else "skip",
        installed=installed,
        snippet_exists=snippet_exists,
        bashrc_hooked=bashrc_hooked,
    )
    if bashrc_hooked and not snippet_exists:
        check.update(
            status="warn",
            detail=(
                "~/.bashrc sources missing terminal snippet; "
                "run `cliproxycli-hook terminal install` or `uninstall`"
            ),
        )
    elif snippet_exists and not bashrc_hooked:
        check["detail"] = (
            "snippet exists but is not sourced from ~/.bashrc "
            "(if installed with --bashrc, verify that file)"
        )
    elif not installed:
        check["detail"] = (
            "not installed (optional; run `cliproxycli-hook terminal install`)"
        )
    return check


def run_doctor(
    overrides: Mapping[str, str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    providers: Sequence[str] | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Run read-only, secret-free client diagnostics and return a v1 report."""
    ensure_linux()
    explicit_providers = bool(providers)
    selected = tuple(dict.fromkeys(providers or PROVIDERS))
    if any(p not in PROVIDERS for p in selected):
        raise HookError(EXIT_USAGE, "invalid_provider", {"supported": list(PROVIDERS)})
    src_env = os.environ if env is None else env
    state, cfg_check = _inspect_config(overrides or {}, src_env, selected)
    client, daemon_check = _check_daemon(
        state, selected, offline=offline, explicit_providers=explicit_providers
    )
    containers_check = _check_containers(state.containers_dir)
    checks = [
        cfg_check,
        daemon_check,
        _check_proxy_ca(client, daemon_check, offline=offline),
        _check_proxy(state, offline=offline),
        _check_binaries(selected, src_env, explicit_providers=explicit_providers),
        containers_check,
        _check_templates(
            state.host_home, state.containers_dir, selected, containers_check
        ),
        _check_terminal(state.host_home),
    ]
    counts = {"ok": 0, "warn": 0, "fail": 0, "skip": 0}
    for item in checks:
        counts[item["status"]] += 1
    return {
        "v": 1,
        "ok": counts["fail"] == 0,
        "offline": offline,
        "providers": list(selected),
        "summary": counts,
        "checks": checks,
    }


def _describe(check: Mapping[str, Any]) -> str:
    name, status, detail = check["name"], check["status"], check.get("detail")
    suffix = f"; {detail}" if detail else ""
    desc: str | None = None
    if name == "config" and status == "ok":
        parts = [f"server={check['server_url']}", f"key={check['key_source']}"]
        if check.get("proxy_url"):
            parts.append(f"proxy={check['proxy_url']}")
        desc = " ".join(parts)
    elif name == "daemon" and "accounts_by_provider" in check:
        counts = " ".join(
            f"{p}={b['usable']}/{b['total']}"
            for p, b in check["accounts_by_provider"].items()
        )
        desc = f"{counts} ({check['latency_ms']}ms){suffix}"
    elif name == "proxy_ca" and status == "ok":
        desc = f"{check['bytes']} bytes ({check['latency_ms']}ms)"
    elif name == "proxy" and status == "ok":
        if check.get("mode") == "local_forwarder":
            ports = " ".join(f"{p}={i['port']}" for p, i in check["ports"].items())
            desc = f"local forwarder ({ports})"
        else:
            desc = f"{check['host']}:{check['port']} ({check['latency_ms']}ms)"
    elif name == "binaries":
        found = [p for p, path in check["providers"].items() if path]
        if check.get("bwrap"):
            found.append("bwrap")
        desc = (", ".join(found) or "none") + suffix
    elif name == "containers" and status in ("ok", "warn"):
        desc = (
            f"{check['path']} (active_leases={check['active_leases']}, "
            f"stale_leases={check['stale_leases']}){suffix}"
        )
    elif name == "templates" and status in ("ok", "warn"):
        desc = f"{check['checked']} checked, {check['drift_count']} drifts" + (
            f" ({detail})" if detail else ""
        )
    return desc or str(detail or check.get("error") or status)


def format_doctor_human(report: Mapping[str, Any]) -> str:
    """Render a `run_doctor` report as concise, secret-free plain text."""
    s = report["summary"]
    verdict = "OK" if report["ok"] else "FAILED"
    lines = [
        f"cliproxycli-hook doctor: {verdict} "
        f"({s['ok']} ok, {s['warn']} warn, {s['fail']} fail, {s['skip']} skip)"
    ]
    for check in report["checks"]:
        tag = f"[{str(check['status']).upper()}]".ljust(6)
        lines.append(f"  {tag} {check['name']:<10} {_describe(check)}")
    return "\n".join(lines) + "\n"
