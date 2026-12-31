"""Daemon-side offline MITM wire invariant and Codex refresh A=B checker."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from cliproxycli.config import load_config
from cliproxycli.hook.claude_creds import write_claude_files
from cliproxycli.hook.claude_locks import ClaudeCredLocks
from cliproxycli.hook.container import (
    MACHINE_IDS_FILE,
    resolve_machine_ids,
    write_credentials,
)
from cliproxycli.hook.container_links import PROVIDER_SUBDIR
from cliproxycli.providers import make_adapter
from cliproxycli.providers.agy import TOKEN_FILE as AGY_TOKEN_FILE
from cliproxycli.providers.base import OK
from e2e.wire_fuzz_codec import endpoint_key
from e2e.wire_fuzz_credits import check_claude_reset_credits_parity
from e2e.wire_fuzz_diff import (
    DiffOpts,
    Finding,
    diff_request_streams,
    is_forbidden_telemetry_req,
)
from e2e.wire_fuzz_netns import NetnsConfig, NetnsLauncher
from e2e.wire_fuzz_norm import decoded_req_blob
from e2e.wire_fuzz_pki import (
    DAEMON_PRIVATE_IDS,
    FIXED_MACHINE_IDS,
    RUNNER_KEY,
    FuzzCA,
    make_agy_doc,
    make_claude_creds,
    make_codex_tokens,
)
from e2e.wire_fuzz_proxy import MitmCaptureProxy
from e2e.wire_fuzz_rpc import run_codex_native_refresh
from e2e.wire_fuzz_seed import write_file
from e2e.wire_fuzz_spec import WireFuzzSpec
from e2e.wire_fuzz_verify import verify_capture_integrity


def _read_strip(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _write_cx_auth(
    path: Path, now_int: int, *, exp_offset_s: int = 28800, jti_suffix: str = ""
) -> None:
    lr = now_int - 3600 if jti_suffix else now_int
    toks = make_codex_tokens(
        1, now_int, exp_offset_s=exp_offset_s, jti_suffix=jti_suffix
    )
    doc = {
        "auth_mode": "chatgpt",
        "OPENAI_API_KEY": None,
        "tokens": toks,
        "last_refresh": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(lr)),
    }
    write_file(path, json.dumps(doc))


def _seed_daemon_state(state_dir: Path, cfg_path: Path, now_int: int) -> None:
    cl_creds, cl_acct = make_claude_creds(1, now_int)
    cl_home = state_dir / "accounts" / "cl-1" / "home"
    write_file(cl_home / ".credentials.json", json.dumps({"claudeAiOauth": cl_creds}))
    cl_doc = {
        "userID": DAEMON_PRIVATE_IDS["claude_user_id"],
        "machineID": DAEMON_PRIVATE_IDS["claude_machine_id"],
        "oauthAccount": cl_acct,
        "hasCompletedOnboarding": True,
    }
    write_file(cl_home / ".claude.json", json.dumps(cl_doc))
    cx_home = state_dir / "accounts" / "cx-1" / "home"
    _write_cx_auth(cx_home / "auth.json", now_int)
    write_file(cx_home / "installation_id", DAEMON_PRIVATE_IDS["codex_installation_id"])
    ag_home = state_dir / "accounts" / "ag-1" / "home"
    write_file(
        ag_home / AGY_TOKEN_FILE,
        json.dumps(make_agy_doc(1, now_int), separators=(",", ":")),
    )
    write_file(
        ag_home / ".gemini/antigravity-cli/installation_id",
        DAEMON_PRIVATE_IDS["agy_installation_id"],
    )
    accts = (("cl-1", "claude"), ("cx-1", "codex"), ("ag-1", "agy"))
    cfg_lines = [
        f"state_dir = {json.dumps(str(state_dir), ensure_ascii=False)}\n"
        "probe_s = 0\npoll_interval_s = 3600\n"
        "refresh_margin_s = 3600",
        f'\n[[clients]]\nname = "fuzz-runner"\nkey = "{RUNNER_KEY}"\nrole = "runner"',
        *(
            f'\n[[accounts]]\nid = "{a}"\nprovider = "{p}"\nslug = "{a}"'
            for a, p in accts
        ),
    ]
    write_file(cfg_path, "\n".join(cfg_lines) + "\n", 0o600)


def _f(cat: str, loc: str, detail: str) -> Finding:
    return Finding(cat, loc, detail)


def _scan_leaks(
    label: str, provider: str, wire: dict[str, Any], state_dir: Path
) -> list[Finding]:
    out = [_f("proxy_error", label, str(e)) for e in wire.get("errors", [])]
    reqs = wire.get("requests", [])
    out.extend(verify_capture_integrity(label, provider, reqs))
    needles = (
        str(state_dir),
        "cliproxycli-state",
        "/accounts/cl-",
        "/accounts/cx-",
        "/accounts/ag-",
    )
    for req in reqs:
        blob, ep = decoded_req_blob(req), endpoint_key(req)
        if is_forbidden_telemetry_req(provider, req, source="daemon"):
            out.append(
                _f(
                    "telemetry_leak",
                    f"{label}:{ep}",
                    f"forbidden daemon telemetry request captured for {provider}",
                )
            )
        for needle in needles:
            if needle in blob:
                pos = blob.find(needle)
                snip = blob[max(0, pos - 50) : pos + 90]
                out.append(
                    _f("daemon_state_dir_leak", f"{label}:{ep}", f"{needle!r}: {snip}")
                )
                break
    return out


def _check_claude_daemon(
    wires: dict[str, dict[str, Any]], state_dir: Path, cids: dict[str, str]
) -> list[Finding]:
    usage_w, probe_w = wires["claude_usage"], wires["claude_probe"]
    out = _scan_leaks("daemon_claude_usage", "claude", usage_w, state_dir)
    out.extend(_scan_leaks("daemon_claude_probe", "claude", probe_w, state_dir))
    if not usage_w.get("requests"):
        out.append(_f("empty_wire_capture", "daemon_claude_usage", "0 requests"))
    if (
        cids["claude_user_id"] != DAEMON_PRIVATE_IDS["claude_user_id"]
        or cids["claude_machine_id"] != DAEMON_PRIVATE_IDS["claude_machine_id"]
    ):
        out.append(
            _f(
                "daemon_machine_id_split",
                "daemon_claude:container",
                "container Claude IDs differ from daemon private home",
            )
        )
    msgs = [r for r in probe_w.get("requests", []) if r.get("path") == "/v1/messages"]
    if not msgs:
        out.append(_f("daemon_probe_missing", "daemon_claude:/v1/messages", "none"))
    for req in msgs:
        body = req.get("body_json")
        meta = body.get("metadata") if isinstance(body, dict) else None
        uid = meta.get("user_id") if isinstance(meta, dict) else None
        if not isinstance(uid, str) or cids["claude_user_id"] not in uid:
            out.append(
                _f(
                    "daemon_machine_id_split",
                    "daemon_claude:/v1/messages",
                    f"daemon device_id missing or wrong ({str(uid)[:80]!r})",
                )
            )
            break
    return out


def _check_codex_daemon(
    wires: dict[str, dict[str, Any]], state_dir: Path, container_id: str
) -> list[Finding]:
    usage_w, probe_w = wires["codex_usage"], wires["codex_probe"]
    ref_w, nat_w = wires["codex_refresh"], wires["codex_native_refresh"]
    out = _scan_leaks("daemon_codex_usage", "codex", usage_w, state_dir)
    out.extend(_scan_leaks("daemon_codex_probe", "codex", probe_w, state_dir))
    out.extend(_scan_leaks("daemon_codex_refresh", "codex", ref_w, state_dir))
    out.extend(_scan_leaks("native_codex_refresh", "codex", nat_w, state_dir))
    for lbl, w in (
        ("daemon_codex_usage", usage_w),
        ("daemon_codex_probe", probe_w),
        ("daemon_codex_refresh", ref_w),
        ("native_codex_refresh", nat_w),
    ):
        if not w.get("requests"):
            out.append(_f("empty_wire_capture", lbl, "0 requests"))
    want_id = DAEMON_PRIVATE_IDS["codex_installation_id"]
    home_id = _read_strip(state_dir / "accounts/cx-1/home/installation_id")
    if container_id != want_id or home_id != want_id:
        out.append(
            _f(
                "daemon_machine_id_split",
                "daemon_codex:container",
                f"container={container_id} home={home_id} want={want_id}",
            )
        )
    stale = FIXED_MACHINE_IDS["codex_installation_id"]
    for label, wire in (("probe", probe_w), ("refresh", ref_w)):
        if any(stale in decoded_req_blob(r) for r in wire.get("requests", [])):
            out.append(_f("daemon_machine_id_split", f"daemon_codex:{label}", "stale"))
    spec = WireFuzzSpec(
        "daemon_codex_refresh_ab",
        0,
        "codex",
        "host",
        "app_server",
        token_state="near_expiry",
    )
    out.extend(
        diff_request_streams(
            spec,
            nat_w.get("requests", []),
            ref_w.get("requests", []),
            [],
            DiffOpts(False, "daemon_refresh_ab:"),
        )
    )
    has_tok = any(
        r.get("path") == "/oauth/token" and "openai" in str(r.get("host") or "")
        for r in ref_w.get("requests", [])
    )
    if not has_tok:
        out.append(_f("daemon_refresh_missing", "daemon_codex:/oauth/token", "none"))
    return out


def _check_agy_daemon(
    wire: dict[str, Any], state_dir: Path, container_id: str
) -> list[Finding]:
    out = _scan_leaks("daemon_agy_usage", "agy", wire, state_dir)
    if not wire.get("requests"):
        out.append(_f("empty_wire_capture", "daemon_agy_usage", "0 requests"))
    want_id = DAEMON_PRIVATE_IDS["agy_installation_id"]
    home_id = _read_strip(
        state_dir / "accounts/ag-1/home/.gemini/antigravity-cli/installation_id"
    )
    if container_id != want_id or home_id != want_id:
        out.append(
            _f(
                "daemon_machine_id_split",
                "daemon_agy:container",
                f"container={container_id} home={home_id} want={want_id}",
            )
        )
    stale = FIXED_MACHINE_IDS["agy_installation_id"]
    for req in wire.get("requests", []):
        blob, ep = decoded_req_blob(req), endpoint_key(req)
        if "Keyring error: load_stored" in blob:
            out.append(_f("daemon_agy_keyring_error", f"daemon_agy:{ep}", "load"))
        if req.get("host") == "play.googleapis.com" and stale in blob:
            out.append(_f("daemon_machine_id_split", f"daemon_agy:{ep}", "stale id"))
    return out


def _check_adapter_plans(adapters: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    for aid, want in (("cx-1", "pro"), ("ag-1", "consumer")):
        got = adapters[aid].metadata().plan
        if got != want:
            out.append(
                _f(
                    "daemon_plan_mismatch",
                    f"daemon_plan:{aid}",
                    f"got={got!r} want={want!r}",
                )
            )
    return out


def _check_proxy_placeholders(adapters: dict[str, Any]) -> list[Finding]:
    out: list[Finding] = []
    for aid, prov in (("cl-1", "claude"), ("cx-1", "codex"), ("ag-1", "agy")):
        cred = adapters[aid].issue_credential()
        blob = json.dumps(cred.payload)
        if cred.access_token and cred.access_token in blob:
            out.append(
                _f(
                    "proxy_secret_leak",
                    f"daemon_proxy:{prov}",
                    "real access_token present in proxy placeholder payload",
                )
            )
        if not cred.access_token:
            out.append(
                _f(
                    "daemon_proxy_metadata_missing",
                    f"daemon_proxy:{prov}",
                    "credential missing real in-memory access_token",
                )
            )
    return out


def _materialize_container_ids(croot: Path, issued: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for prov, cred in issued.items():
        hdir = croot / f"daemon-parity-{prov}" / PROVIDER_SUBDIR[prov]
        ids = resolve_machine_ids(str(croot), cred.machine_ids)
        if prov == "claude":
            hdir.mkdir(mode=0o700, parents=True, exist_ok=True)
            with ClaudeCredLocks(str(hdir)) as check:
                write_claude_files(str(hdir), cred.payload, ids, check)
            doc = json.loads(_read_strip(hdir / ".claude.json"))
            out["claude_user_id"] = str(doc.get("userID", ""))
            out["claude_machine_id"] = str(doc.get("machineID", ""))
            continue
        write_credentials(prov, str(hdir), cred.payload, ids)
        if prov == "codex":
            out["codex_installation_id"] = _read_strip(hdir / "installation_id")
        else:
            out["agy_installation_id"] = _read_strip(
                hdir / "antigravity-cli/installation_id"
            )
    return out


def _collect_daemon_wires(
    adapters: dict[str, Any],
    launcher: NetnsLauncher,
    proxy: MitmCaptureProxy,
    state_dir: Path,
    now_int: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], list[Finding]]:
    op_findings: list[Finding] = []

    def _capture_usage(aid: str, prov: str, *, force: bool = False) -> dict[str, Any]:
        proxy.reset()
        snap = adapters[aid].read_usage(force=force)
        wire = proxy.snapshot()
        if snap.health != "healthy":
            op_findings.append(
                _f(
                    "daemon_usage_failed",
                    f"daemon_{prov}:read_usage",
                    f"health={snap.health!r} detail={snap.error_detail!r}",
                )
            )
        return wire

    def _capture_probe(aid: str, prov: str, *args: str) -> dict[str, Any]:
        proxy.reset()
        outcome, _, why = adapters[aid].probe(*args)
        wire = proxy.snapshot()
        if outcome != OK:
            op_findings.append(
                _f(
                    "daemon_probe_failed",
                    f"daemon_{prov}:probe",
                    f"outcome={outcome!r} reason={why!r}",
                )
            )
        return wire

    cl_usage_wire = _capture_usage("cl-1", "claude")
    cl_wire = _capture_probe("cl-1", "claude")
    cl_cred = adapters["cl-1"].issue_credential()
    cx_usage_wire = _capture_usage("cx-1", "codex")
    cx_probe_wire = _capture_probe("cx-1", "codex", "gpt-5.4")

    native_cx = launcher.scratch / "native-codex-refresh-home"
    _write_cx_auth(native_cx / "auth.json", now_int, exp_offset_s=1800, jti_suffix="-m")
    write_file(
        native_cx / "installation_id", DAEMON_PRIVATE_IDS["codex_installation_id"]
    )
    proxy.reset()
    nat_res = run_codex_native_refresh(launcher, native_cx)
    cx_native_wire = proxy.snapshot()
    if nat_res.get("returncode") != 0 or nat_res.get("error"):
        op_findings.append(
            _f(
                "daemon_refresh_failed",
                "native_codex_refresh",
                f"rc={nat_res.get('returncode')!r} error={nat_res.get('error')!r}",
            )
        )

    _write_cx_auth(
        state_dir / "accounts/cx-1/home/auth.json",
        now_int,
        exp_offset_s=1800,
        jti_suffix="-m",
    )
    proxy.reset()
    cx_cred = adapters["cx-1"].issue_credential()
    cx_refresh_wire = proxy.snapshot()

    ag_wire = _capture_usage("ag-1", "agy", force=True)
    ag_cred = adapters["ag-1"].issue_credential()
    wires = {
        "claude_usage": cl_usage_wire,
        "claude_probe": cl_wire,
        "codex_usage": cx_usage_wire,
        "codex_probe": cx_probe_wire,
        "codex_refresh": cx_refresh_wire,
        "codex_native_refresh": cx_native_wire,
        "agy_usage": ag_wire,
    }
    return wires, {"claude": cl_cred, "codex": cx_cred, "agy": ag_cred}, op_findings


def run_daemon_invariants(ca_dir: Path, bin_dir: str | None = None) -> dict[str, Any]:
    """Run offline daemon usage/probe/refresh/proxy invariant checks."""
    t0 = time.monotonic()
    scratch = Path(tempfile.mkdtemp(prefix="cpxfuzz-daemon-"))
    now_int = int(time.time())
    state_dir, croot = scratch / "cliproxycli-state", scratch / "containers"
    ca = FuzzCA(ca_dir, scratch / "pki-cache")
    (scratch / "ipc").mkdir(parents=True, exist_ok=True)
    proxy = MitmCaptureProxy(str(scratch / "ipc" / "proxy.sock"), ca, now_int)
    proxy.start()
    try:
        write_file(croot / MACHINE_IDS_FILE, json.dumps(FIXED_MACHINE_IDS, indent=2))
        _seed_daemon_state(state_dir, scratch / "config.toml", now_int)
        launcher = NetnsLauncher(
            NetnsConfig(scratch, str(ca.ca_crt_path), proxy.sock_path, bin_dir=bin_dir)
        )
        cfg = load_config(scratch / "config.toml")
        adapters = {
            a.spec.id: make_adapter(
                a, cfg, commands=launcher.provider_commands(state_dir)
            )
            for a in cfg.accounts
        }
        wires, issued, op_findings = _collect_daemon_wires(
            adapters, launcher, proxy, state_dir, now_int
        )
        cids = _materialize_container_ids(croot, issued)
        cl_token, cl_org = issued["claude"].access_token, issued["claude"].org
        credits_findings, credits_skipped = (
            check_claude_reset_credits_parity(
                wires["claude_usage"],
                ca,
                bin_dir=bin_dir,
                token=cl_token,
                org=cl_org,
            )
            if cl_token and cl_org
            else ([], None)
        )
        if credits_skipped:
            print(f"[SKIP] daemon_claude_credits: {credits_skipped}", flush=True)
        findings = (
            op_findings
            + _check_claude_daemon(wires, state_dir, cids)
            + _check_codex_daemon(wires, state_dir, cids["codex_installation_id"])
            + _check_agy_daemon(
                wires["agy_usage"], state_dir, cids["agy_installation_id"]
            )
            + _check_adapter_plans(adapters)
            + _check_proxy_placeholders(adapters)
            + credits_findings
        )
        active_n = sum(1 for f in findings if f.allowlisted is None)
        out: dict[str, Any] = {
            "case_id": "daemon_invariants",
            "kind": "daemon",
            "passed": active_n == 0,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "findings": [f.to_dict() for f in findings],
            "active_count": active_n,
            "allowlisted_count": len(findings) - active_n,
            "counts": {k: len(w["requests"]) for k, w in wires.items()},
        }
        if credits_skipped:
            out["credits_skipped"] = credits_skipped
        return out
    finally:
        proxy.stop()
        shutil.rmtree(scratch, ignore_errors=True)
