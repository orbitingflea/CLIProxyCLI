"""Tests for fail-loud hook config diagnostics and HTTP client safety."""

from __future__ import annotations

import io
import json
import os
import socket
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from cliproxycli._forwarder_shared import parse_base_url
from cliproxycli.hook.cli import main as hook_cli_main
from cliproxycli.hook.http_client import HttpClient, HttpError
from cliproxycli.hook.state import (
    EXIT_USAGE,
    HookError,
    hook_config_path,
    read_hook_file,
    resolve_hook_config,
)


@contextmanager
def _raw_tcp_server(response: bytes) -> Generator[int]:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]

    def _serve() -> None:
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                conn.settimeout(2.0)
                try:
                    conn.recv(4096)
                    conn.sendall(response)
                except OSError:
                    pass

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        srv.close()
        thread.join(timeout=2.0)


def test_read_hook_file_missing_default_returns_empty(tmp_path: Path) -> None:
    path, explicit = hook_config_path(str(tmp_path), {})
    assert not explicit
    assert path.endswith("/.config/cliproxycli/hook.json")
    assert read_hook_file(str(tmp_path), {}) == {}


def test_read_hook_file_explicit_missing_and_dangling_symlink_fail_loud(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(HookError) as err:
        resolve_hook_config(
            env={"HOME": str(tmp_path), "CLIPROXYCLI_HOOK_CONFIG": str(missing)},
            require_key=False,
        )
    assert (err.value.exit_code, err.value.error) == (
        EXIT_USAGE,
        "hook_config_not_found",
    )
    assert err.value.details["path"] == str(missing)

    cfg_dir = tmp_path / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    dangling = cfg_dir / "hook.json"
    dangling.symlink_to(tmp_path / "gone.json")
    with pytest.raises(HookError) as sym_err:
        resolve_hook_config(env={"HOME": str(tmp_path)}, require_key=False)
    assert (sym_err.value.exit_code, sym_err.value.error) == (
        EXIT_USAGE,
        "hook_config_not_found",
    )
    assert sym_err.value.details["path"] == str(dangling)


def test_read_hook_file_invalid_json_and_non_object_do_not_leak_secrets(
    tmp_path: Path,
) -> None:
    secret = "super-secret-token-value-123456"
    cfg_dir = tmp_path / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    hook_json = cfg_dir / "hook.json"
    hook_json.write_text(f'{{"key": "{secret}",\n', encoding="utf-8")
    hook_json.chmod(0o600)

    out, err = io.StringIO(), io.StringIO()
    rc = hook_cli_main(
        ["gc", "--dry-run"],
        out_stream=out,
        err_stream=err,
        env={"HOME": str(tmp_path)},
    )
    assert rc == EXIT_USAGE
    payload = json.loads(err.getvalue())
    assert payload["error"] == "invalid_hook_config"
    assert payload["path"] == str(hook_json)
    assert "line" in payload["detail"]
    assert secret not in err.getvalue()

    hook_json.write_text("[]", encoding="utf-8")
    with pytest.raises(HookError) as non_obj:
        read_hook_file(str(tmp_path), {})
    assert non_obj.value.error == "invalid_hook_config"
    assert "JSON object" in non_obj.value.details["detail"]


def test_read_hook_file_and_key_file_invalid_utf8_and_unreadable(
    tmp_path: Path,
) -> None:
    cfg_dir = tmp_path / ".config" / "cliproxycli"
    cfg_dir.mkdir(parents=True)
    hook_json = cfg_dir / "hook.json"
    hook_json.write_bytes(b"\xff\xfe")
    with pytest.raises(HookError) as bad_cfg:
        read_hook_file(str(tmp_path), {})
    assert (bad_cfg.value.exit_code, bad_cfg.value.error) == (
        EXIT_USAGE,
        "hook_config_unreadable",
    )

    hook_json.unlink()
    bad_key = tmp_path / "bad.key"
    bad_key.write_bytes(b"\xff\xfe")
    bad_key.chmod(0o600)
    with pytest.raises(HookError) as key_err:
        resolve_hook_config(
            {"key_file": str(bad_key)},
            env={"HOME": str(tmp_path)},
        )
    assert (key_err.value.exit_code, key_err.value.error) == (
        EXIT_USAGE,
        "key_file_unreadable",
    )

    if os.geteuid() != 0:
        hook_json.write_text("{}", encoding="utf-8")
        hook_json.chmod(0o000)
        try:
            with pytest.raises(HookError) as perm_err:
                read_hook_file(str(tmp_path), {})
            assert perm_err.value.error == "hook_config_unreadable"
        finally:
            hook_json.chmod(0o600)


def test_parse_base_url_rejects_spaces_and_non_ascii() -> None:
    for bad in (
        "http://bad host:8731",
        "http://127.0.0.1:8731/bad path",
        "http://127.0.0.1:8731/caf\u00e9",
        "http://127.0.0.1:8731/a\r\nb",
    ):
        with pytest.raises(ValueError, match="printable ASCII"):
            parse_base_url(bad)


def test_http_client_request_bytes_and_non_json_status() -> None:
    pem = b"-----BEGIN CERTIFICATE-----\nTEST\n-----END CERTIFICATE-----\n"
    raw_ok = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/x-pem-file\r\n"
        + f"Content-Length: {len(pem)}\r\n\r\n".encode("ascii")
        + pem
    )
    with _raw_tcp_server(raw_ok) as port:
        client = HttpClient(f"http://127.0.0.1:{port}", timeout_s=2.0)
        status, body = client.request_bytes("GET", "/v1/ca.pem", accept="*/*")
        assert (status, body) == (200, pem)

    html = b"<html>502 Bad Gateway</html>"
    raw_502 = (
        b"HTTP/1.1 502 Bad Gateway\r\n"
        + f"Content-Length: {len(html)}\r\n\r\n".encode("ascii")
        + html
    )
    with _raw_tcp_server(raw_502) as port:
        client = HttpClient(f"http://127.0.0.1:{port}", timeout_s=2.0)
        with pytest.raises(HttpError) as err:
            client.request_json("GET", "/v1/usage")
        assert err.value.status == 502
        assert "HTTP 502" in str(err.value)


def test_http_client_sanitizes_protocol_errors_and_invalid_key() -> None:
    secret_key = "secret-bearer-token\r\nX-Injected: yes"
    client = HttpClient("http://127.0.0.1:1", key=secret_key, timeout_s=1.0)
    with pytest.raises(HttpError) as key_err:
        client.request_bytes("GET", "/v1/usage")
    assert "secret-bearer-token" not in str(key_err.value)
    assert "invalid HTTP header" in str(key_err.value)

    sse = client.open_sse("/v1/events")
    with pytest.raises(HttpError) as sse_err:
        sse.connect()
    assert "secret-bearer-token" not in str(sse_err.value)

    secret_line = b"SECRET-SERVER-TOKEN-XYZ\r\n"
    with _raw_tcp_server(secret_line) as port:
        bad_client = HttpClient(f"http://127.0.0.1:{port}", timeout_s=2.0)
        with pytest.raises(HttpError) as proto_err:
            bad_client.request_bytes("GET", "/v1/usage")
        assert "SECRET-SERVER-TOKEN-XYZ" not in str(proto_err.value)
        assert "BadStatusLine" in str(proto_err.value)
