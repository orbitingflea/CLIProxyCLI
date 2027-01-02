"""Read-only, secret-free preflight diagnostics (`cliproxycli-hook doctor`)."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import ssl
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, TextIO

from cliproxycli._forwarder_shared import parse_base_url
from cliproxycli._validate import is_key
from cliproxycli.hook.container import PROVIDERS
from cliproxycli.hook.container_gc import plan_gc_containers
from cliproxycli.hook.container_links import LEASES_DIR
from cliproxycli.hook.http_client import HttpClient, HttpError
from cliproxycli.hook.launch import resolve_proxy_host_port
from cliproxycli.hook.lease_record import opt_positive_timeout, opt_str
from cliproxycli.hook.state import (
    EXIT_USAGE,
    HookConfig,
    HookError,
    ensure_linux,
    resolve_hook_config,
    write_json_line,
)
from cliproxycli.hook.template_sync import plan_templates

_PROBE_TIMEOUT_S = 10.0
_TCP_TIMEOUT_S = 3.0
_PROVIDER_BINS: dict[str, tuple[str, ...]] = {
    "claude": ("claude",),
    "codex": ("codex",),
    "agy": ("agy", "antigravity"),
}


def _item(
    name: str,
    status: str,
    summary: str,
    *,
    details: dict[str, Any] | None = None,
    hint: str = "",
) -> dict[str, Any]:
    out: dict[str, Any] = {"name": name, "status": status, "summary": summary}
    if details:
        out["details"] = details
    if hint:
        out["hint"] = hint
    return out


def _resolve_proxy_targets(
    cfg: HookConfig, providers: tuple[str, ...]
) -> tuple[list[tuple[str, str, int]], str]:
    if not cfg.proxy_url:
        return [], ""
    if cfg.proxy_url.startswith("local:"):
        targets = [
            (prov, *resolve_proxy_host_port(cfg, {}, prov)) for prov in providers
        ]
        base = int(cfg.proxy_url.removeprefix("local:"))
        return (
            targets,
            f"start cliproxycli-forwarder --upstream <proxy-url> --port {base:d}",
        )
    host, port = resolve_proxy_host_port(cfg, {}, providers[0])
    return (
        [("proxy", host, port)],
        "verify the configured proxy_url host and port are reachable",
    )


def _url_origin(url: str) -> str:
    host, port, _ = parse_base_url(url)
    fmt_host = f"[{host}]" if ":" in host else host
    return f"http://{fmt_host}:{port:d}"


def _check_config(
    opts: Mapping[str, str],
    env: Mapping[str, str],
    providers: tuple[str, ...],
) -> tuple[dict[str, Any], HookConfig | None, list[tuple[str, str, int]], str]:
    try:
        cfg = resolve_hook_config(opts, env=env, require_key=True)
    except HookError as err:
        detail = (
            None
            if err.error in ("key_file_unreadable", "unsafe_file_mode")
            else opt_str(err.details.get("detail"))
        )
        msg = f"{err.error}: {detail}" if detail else err.error
        return (
            _item(
                "config",
                "fail",
                msg,
                details={"error": err.error},
                hint="check hook.json, CLIPROXYCLI_KEY, or --key-file",
            ),
            None,
            [],
            "",
        )
    issues: list[str] = []
    origin = ""
    try:
        origin = _url_origin(cfg.server_url)
    except ValueError:
        issues.append("invalid server URL")
    proxy_targets: list[tuple[str, str, int]] = []
    proxy_hint = ""
    if cfg.proxy_url is not None:
        try:
            proxy_targets, proxy_hint = _resolve_proxy_targets(cfg, providers)
        except HookError:
            issues.append("invalid proxy URL")
    if not is_key(cfg.client_key):
        issues.append("client key format invalid (16-4096 visible ASCII chars)")
    if issues:
        return _item("config", "fail", "; ".join(issues)), None, [], ""
    details: dict[str, Any] = {
        "server_origin": origin,
        "containers_root": cfg.containers_root,
        "timeout_s": cfg.timeout_s,
    }
    if cfg.proxy_url is not None:
        details["proxy_url"] = cfg.proxy_url
    return (
        _item("config", "ok", f"server={origin}", details=details),
        cfg,
        proxy_targets,
        proxy_hint,
    )


def _canonical_uuid(raw: Any) -> str | None:
    text = opt_str(raw)
    if text is None:
        return None
    try:
        return text if str(uuid.UUID(text)) == text else None
    except ValueError:
        return None


def _summarize_accounts(
    accounts: Sequence[Any], providers: tuple[str, ...]
) -> dict[str, dict[str, int]]:
    keys = (
        "total",
        "healthy",
        "rate_limited",
        "unknown",
        "unhealthy",
        "disabled",
        "active_leases",
    )
    counts = {p: dict.fromkeys(keys, 0) for p in providers}
    for acc in accounts:
        if not isinstance(acc, dict):
            continue
        prov = opt_str(acc.get("provider"))
        if prov is None or prov not in counts:
            continue
        row = counts[prov]
        row["total"] += 1
        leases = acc.get("active_leases")
        if isinstance(leases, int) and not isinstance(leases, bool) and leases > 0:
            row["active_leases"] += leases
        if acc.get("disabled") is True:
            row["disabled"] += 1
            continue
        health = opt_str(acc.get("health"))
        if health == "rate_limited":
            row["rate_limited"] += 1
        elif health not in ("healthy", "unknown"):
            row["unhealthy"] += 1
        elif acc.get("read_at") is None or health == "unknown":
            row["unknown"] += 1
        else:
            row["healthy"] += 1
    return counts


def _parse_usage_meta(doc: Mapping[str, Any]) -> dict[str, Any] | None:
    meta: dict[str, Any] = {}
    if "pool_id" in doc:
        pool_id = _canonical_uuid(doc["pool_id"])
        if pool_id is None:
            return None
        meta["pool_id"] = pool_id
    if "visibility_scope" in doc:
        scope = opt_str(doc["visibility_scope"])
        if scope not in ("full", "scoped"):
            return None
        meta["visibility_scope"] = scope
    return meta


def _evaluate_usage(
    doc: dict[str, Any], providers: tuple[str, ...], *, explicit_providers: bool
) -> dict[str, Any]:
    accounts = doc.get("accounts")
    meta = _parse_usage_meta(doc)
    if not isinstance(accounts, list) or meta is None:
        return _item("daemon", "fail", "daemon /v1/usage payload is malformed")
    counts = _summarize_accounts(accounts, providers)
    details: dict[str, Any] = {"providers": counts, **meta}
    totals = {
        k: sum(r[k] for r in counts.values())
        for k in (
            "total",
            "healthy",
            "rate_limited",
            "unknown",
            "unhealthy",
            "disabled",
        )
    }
    groups = counts if explicit_providers else {"selected providers": totals}
    if missing := [name for name, r in groups.items() if r["total"] == 0]:
        return _item(
            "daemon",
            "fail",
            f"0 visible accounts for {', '.join(missing)}",
            details=details,
            hint="check client provider/group visibility and account setup",
        )
    if down := [
        name
        for name, r in groups.items()
        if r["healthy"] + r["rate_limited"] + r["unknown"] == 0
    ]:
        bad_unhealthy = sum(groups[n]["unhealthy"] for n in down)
        bad_disabled = sum(groups[n]["disabled"] for n in down)
        return _item(
            "daemon",
            "fail",
            f"0 usable accounts for {', '.join(down)}"
            f" ({bad_unhealthy} unhealthy, {bad_disabled} disabled)",
            details=details,
            hint="re-authenticate or enable at least one account",
        )
    if degraded := [name for name, r in groups.items() if r["healthy"] == 0]:
        deg_limited = sum(groups[n]["rate_limited"] for n in degraded)
        deg_unknown = sum(groups[n]["unknown"] for n in degraded)
        return _item(
            "daemon",
            "warn",
            f"0 healthy accounts for {', '.join(degraded)}"
            f" ({deg_limited} rate-limited, {deg_unknown} unknown)",
            details=details,
        )
    summary = (
        f"{totals['healthy']} healthy, {totals['rate_limited']} rate-limited,"
        f" {totals['unknown']} unknown, {totals['unhealthy']} unhealthy,"
        f" {totals['disabled']} disabled across {totals['total']} account(s)"
    )
    return _item("daemon", "ok", summary, details=details)


def _check_daemon(
    client: HttpClient | None,
    server_url: str,
    providers: tuple[str, ...],
    skip_msg: str,
    *,
    explicit_providers: bool,
) -> dict[str, Any]:
    if client is None:
        return _item("daemon", "skip", skip_msg)
    try:
        status, raw = client.request_bytes(
            "GET", "/v1/usage", accept="application/json"
        )
    except HttpError as err:
        return _item(
            "daemon",
            "fail",
            f"daemon unreachable: {err}",
            hint=f"verify cliproxyclid is listening at {server_url}",
        )
    if status != 200:
        msg = {
            401: "daemon rejected client key (HTTP 401)",
            403: "client key cannot read /v1/usage (HTTP 403)",
        }.get(status, f"daemon returned HTTP {status:d}")
        hint = "verify your client key matches cliproxyclid" if status == 401 else ""
        return _item("daemon", "fail", msg, details={"http_status": status}, hint=hint)
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError:
        return _item("daemon", "fail", "daemon returned invalid JSON on /v1/usage")
    if not isinstance(doc, dict):
        return _item("daemon", "fail", "daemon /v1/usage payload is malformed")
    return _evaluate_usage(doc, providers, explicit_providers=explicit_providers)


def _check_proxy_ca(client: HttpClient | None, skip_msg: str) -> dict[str, Any]:
    if client is None:
        return _item("proxy_ca", "skip", skip_msg)
    try:
        status, data = client.request_bytes(
            "GET", "/v1/ca.pem", accept="application/x-pem-file, */*"
        )
    except HttpError as err:
        return _item("proxy_ca", "fail", f"proxy CA fetch failed: {err}")
    if status != 200:
        return _item(
            "proxy_ca",
            "warn" if status == 404 else "fail",
            f"proxy CA endpoint returned HTTP {status:d}",
            details={"http_status": status},
        )
    try:
        pem = data.decode("ascii")
        if "PRIVATE KEY" in pem:
            raise ValueError("private key in CA bundle")
        ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT).load_verify_locations(cadata=pem)
    except (ValueError, ssl.SSLError):
        return _item("proxy_ca", "fail", "daemon returned invalid PEM/X.509 CA cert")
    return _item("proxy_ca", "ok", "daemon proxy CA certificate is valid PEM/X.509")


def _check_proxy(
    cfg: HookConfig | None,
    targets: Sequence[tuple[str, str, int]],
    hint: str,
    skip_msg: str,
) -> dict[str, Any]:
    if skip_msg or cfg is None:
        return _item("proxy", "skip", skip_msg)
    if not targets:
        return _item("proxy", "skip", "no static proxy_url configured")
    failed: list[str] = []
    for label, host, port in targets:
        try:
            with socket.create_connection(
                (host, port), timeout=min(cfg.timeout_s, _TCP_TIMEOUT_S)
            ):
                pass
        except OSError:
            failed.append(f"{label}({host}:{port:d})")
    if failed:
        return _item(
            "proxy",
            "fail",
            f"unreachable proxy endpoint(s): {', '.join(failed)}",
            details={"unreachable": failed},
            hint=hint,
        )
    return _item("proxy", "ok", f"reachable ({cfg.proxy_url})")


def _check_binaries(
    providers: tuple[str, ...],
    env: Mapping[str, str],
    *,
    explicit_providers: bool,
) -> dict[str, Any]:
    path_env = env.get("PATH")
    found: dict[str, str | None] = {}
    missing: list[str] = []
    for prov in providers:
        found[prov] = next(
            (
                hit
                for name in _PROVIDER_BINS[prov]
                if (hit := shutil.which(name, path=path_env)) is not None
            ),
            None,
        )
        if found[prov] is None:
            missing.append(prov)
    if "agy" in providers:
        found["bwrap"] = shutil.which("bwrap", path=path_env)
        if found["bwrap"] is None and (explicit_providers or found["agy"] is not None):
            return _item(
                "binaries",
                "fail",
                "bwrap not found on PATH (required for agy host isolation)",
                details={"binaries": found},
                hint="install bubblewrap (bwrap)",
            )
    if missing:
        return _item(
            "binaries",
            "warn",
            f"missing CLI binary on PATH: {', '.join(missing)}",
            details={"binaries": found},
        )
    return _item(
        "binaries", "ok", f"found ({', '.join(found)})", details={"binaries": found}
    )


def _containers_path_error(root: str) -> dict[str, Any] | None:
    try:
        os.stat(root)
    except FileNotFoundError:
        if os.path.islink(root):
            return _item("containers", "fail", f"dangling symlink: {root}")
        parent = os.path.dirname(root) or "/"
        while parent != "/" and not os.path.lexists(parent):
            parent = os.path.dirname(parent) or "/"
        if not os.path.isdir(parent) or not os.access(parent, os.W_OK | os.X_OK):
            return _item("containers", "fail", f"cannot create under {parent}")
        return None
    except OSError as err:
        return _item(
            "containers",
            "fail",
            f"cannot inspect {root}: {err.strerror or type(err).__name__}",
        )
    leases = os.path.join(root, LEASES_DIR)
    bad = (
        root
        if not os.path.isdir(root) or not os.access(root, os.R_OK | os.W_OK | os.X_OK)
        else (
            leases
            if os.path.lexists(leases)
            and (
                os.path.islink(leases)
                or not os.path.isdir(leases)
                or not os.access(leases, os.R_OK | os.W_OK | os.X_OK)
            )
            else None
        )
    )
    return (
        _item("containers", "fail", f"directory not writable: {bad}") if bad else None
    )


def _container_hints(
    opts: Mapping[str, str],
    providers: tuple[str, ...],
    *,
    explicit_providers: bool,
    reclaimable: int,
    template_cmd: str | None,
) -> str:
    prefix = ["cliproxycli-hook"]
    if home := opts.get("home"):
        prefix.extend(("--home", shlex.quote(home)))
    if cdir := opts.get("containers_dir"):
        prefix.extend(("--containers-dir", shlex.quote(cdir)))
    base = " ".join(prefix)
    cmds: list[str] = []
    if reclaimable > 0:
        cmds.append(f"{base} gc")
    if template_cmd is not None:
        prov_args = (
            " " + " ".join(f"--provider {p}" for p in providers)
            if explicit_providers
            else ""
        )
        cmds.append(f"{base} templates {template_cmd}{prov_args}")
    return f"run {' and '.join(cmds)}" if cmds else ""


def _check_containers(
    cfg: HookConfig | None,
    opts: Mapping[str, str],
    providers: tuple[str, ...],
    *,
    explicit_providers: bool,
) -> dict[str, Any]:
    if cfg is None:
        return _item("containers", "skip", "skipped because config check failed")
    if err_item := _containers_path_error(cfg.containers_root):
        return err_item
    try:
        gc_plan, scan = plan_gc_containers(cfg.containers_root, now=time.time())
        active, stale = scan.active, len(scan.stale)
        reclaimable = (
            len(gc_plan["removed_leases"])
            + len(gc_plan["removed_containers"])
            + len(gc_plan["removed_links"])
        )
        ops = plan_templates(cfg.host_home, cfg.containers_root, providers)
        syncable = sum(op.action not in ("unchanged", "unreconciled") for op in ops)
        unreconciled = sum(op.action == "unreconciled" for op in ops)
        drifts = syncable + unreconciled
    except OSError as err:
        return _item(
            "containers",
            "fail",
            f"cannot inspect containers: {err.strerror or type(err).__name__}",
        )
    details = {
        "containers_root": cfg.containers_root,
        "exists": os.path.exists(cfg.containers_root),
        "active_leases": active,
        "stale_leases": stale,
        "reclaimable": reclaimable,
        "template_drifts": drifts,
    }
    template_cmd = "check" if unreconciled > 0 else ("sync" if syncable > 0 else None)
    hint = _container_hints(
        opts,
        providers,
        explicit_providers=explicit_providers,
        reclaimable=reclaimable,
        template_cmd=template_cmd,
    )
    summary = f"{active} active, {stale} stale lease(s), {drifts} template drift(s)"
    if reclaimable > 0:
        summary += f", {reclaimable} reclaimable"
    return _item(
        "containers", "warn" if hint else "ok", summary, details=details, hint=hint
    )


def run_doctor(
    overrides: Mapping[str, str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    providers: Sequence[str] | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Run read-only, secret-free preflight checks and return a structured report."""
    ensure_linux()
    opts = {} if overrides is None else overrides
    src_env = os.environ if env is None else env
    explicit_providers = bool(providers)
    selected = tuple(dict.fromkeys(providers or PROVIDERS))
    for prov in selected:
        if prov not in PROVIDERS:
            raise HookError(
                EXIT_USAGE, "invalid_provider", {"supported": list(PROVIDERS)}
            )
    if "timeout_s" in opts and opt_positive_timeout(opts["timeout_s"]) is None:
        raise HookError(EXIT_USAGE, "invalid_timeout_s")
    cfg_item, cfg, proxy_targets, proxy_hint = _check_config(opts, src_env, selected)
    skip_msg = (
        "skipped (--offline)"
        if offline
        else ("" if cfg is not None else "skipped because config check failed")
    )
    client = (
        HttpClient(
            cfg.server_url,
            key=cfg.client_key,
            timeout_s=min(cfg.timeout_s, _PROBE_TIMEOUT_S),
        )
        if cfg is not None and not offline
        else None
    )
    checks = [
        cfg_item,
        _check_daemon(
            client,
            _url_origin(cfg.server_url) if cfg else "",
            selected,
            skip_msg,
            explicit_providers=explicit_providers,
        ),
        _check_proxy_ca(client, skip_msg),
        _check_proxy(cfg, proxy_targets, proxy_hint, skip_msg),
        _check_binaries(selected, src_env, explicit_providers=explicit_providers),
        _check_containers(cfg, opts, selected, explicit_providers=explicit_providers),
    ]
    summary = {
        k: sum(1 for item in checks if item["status"] == k)
        for k in ("ok", "warn", "fail", "skip")
    }
    return {
        "v": 1,
        "ok": summary["fail"] == 0,
        "offline": offline,
        "providers": list(selected),
        "summary": summary,
        "checks": checks,
    }


def format_doctor_report(report: Mapping[str, Any]) -> str:
    """Render a `run_doctor` report as concise, scannable plain text."""
    s = report["summary"]
    status = "OK" if report["ok"] else "FAILED"
    lines = [
        f"cliproxycli-hook doctor: {status}"
        f" ({s['ok']} ok, {s['warn']} warn, {s['fail']} fail, {s['skip']} skip)"
    ]
    for item in report["checks"]:
        lines.append(f"  [{item['status']}] {item['name']:<10} {item['summary']}")
        if item.get("hint"):
            lines.append(f"       hint: {item['hint']}")
    return "\n".join(lines) + "\n"


def run_doctor_cli(
    opts: Mapping[str, str],
    rest: Sequence[str],
    out_stream: TextIO,
    env: Mapping[str, str] | None,
) -> int:
    """Parse `doctor` subcommand flags, run checks, and write output."""
    as_json, offline = False, False
    providers: list[str] = []
    idx = 0
    while idx < len(rest):
        arg = rest[idx]
        if arg == "--json":
            as_json = True
            idx += 1
        elif arg == "--offline":
            offline = True
            idx += 1
        elif arg == "--provider":
            if idx + 1 >= len(rest):
                raise HookError(EXIT_USAGE, "missing_flag_value", {"flag": arg})
            prov = rest[idx + 1]
            if prov not in PROVIDERS:
                raise HookError(
                    EXIT_USAGE, "invalid_provider", {"supported": list(PROVIDERS)}
                )
            providers.append(prov)
            idx += 2
        else:
            raise HookError(EXIT_USAGE, "unknown_flag")
    report = run_doctor(opts, env=env, providers=providers or None, offline=offline)
    if as_json:
        write_json_line(out_stream, report)
    else:
        out_stream.write(format_doctor_report(report))
        out_stream.flush()
    return 0 if report["ok"] else 1
