"""End-to-end async HTTPS, SSE, WebSocket, and refresh-stub proxy tests."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import socket
from pathlib import Path
from urllib.parse import urlencode

import pytest
from _http_helpers import (
    RawRequestHead,
    StubLeaseResolver,
    read_request_head,
    read_response_head,
)
from _proxy_helpers import (
    HOST,
    Streams,
    credential,
    get,
    new_lease,
    open_tls,
    proxy_config,
    running_proxy,
    send,
    serve_leases,
    tls_upstream,
    wait_zero_active,
)

from cliproxycli.proxy.ca import CertificateAuthority
from cliproxycli.proxy.http_wire import validate_request_framing
from cliproxycli.proxy.limits import UpstreamObservation, cooldown_end
from cliproxycli.tokens import (
    PLACEHOLDER_AGY_REFRESH_TOKEN,
    PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
    PLACEHOLDER_CODEX_REFRESH_TOKEN,
)


def _leases() -> StubLeaseResolver:
    return serve_leases(
        new_lease("l-cl", token="real-claude-v1"),
        new_lease(
            "l-cx",
            provider="codex",
            account_id="cx-1",
            token="real-codex-v1",
            chatgpt_account_id="ws-acct-42",
            account_email="dev@example.test",
        ),
        new_lease("l-ag", provider="agy", account_id="ag-1", token="real-agy-v1"),
    )


def test_e2e_https_header_order_keepalive_and_cooldown(tmp_path: Path) -> None:
    async def _run() -> None:
        seen: list[tuple[RawRequestHead, bytes]] = []

        async def _echo(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            while (head := await read_request_head(reader)) is not None:
                length = validate_request_framing(head.headers)
                body = await reader.readexactly(length or 0)
                seen.append((head, body))
                if head.target == "/v1/rate-limit":
                    writer.write(
                        b"HTTP/1.1 429 Too Many Requests\r\n"
                        b"Retry-After: 90\r\nContent-Length: 4\r\n\r\nslow"
                    )
                else:
                    reply = b"upstream-ok:" + body
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(reply)
                        + reply
                    )
                await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        resolver = _leases()
        observed: list[UpstreamObservation] = []
        async with (
            tls_upstream(
                tmp_path / "up-state", {HOST: _echo, "chatgpt.com": _echo}
            ) as dial,
            running_proxy(
                proxy_config(),
                resolver,
                ca,
                upstream_dialer=dial,
                on_upstream_status=observed.append,
                take_ticket=lambda: f"after {len(seen)}",
            ) as (_, addr),
        ):
            r, w = await open_tls(addr, HOST, credential("l-cl"), ca)
            payload = b"\x00\x01binary-body\xff"
            head = await send(
                r,
                w,
                b"POST /v1/messages?beta=true HTTP/1.1\r\n"
                b"X-Order-A: 1\r\n"
                b"host: api.anthropic.com\r\n"
                b"Proxy-Authorization: Basic leak-me-not\r\n"
                b"Proxy-Connection: keep-alive\r\n"
                b"authorization: Bearer placeholder-token\r\n"
                b"X-Forwarded-For: 10.1.2.3\r\n"
                b"Via: 1.1 local\r\n"
                b"X-Order-B: 2\r\n"
                b"Content-Length: %d\r\n\r\n" % len(payload) + payload,
            )
            assert head.status_code == 200
            reply = b"upstream-ok:" + payload
            assert await r.readexactly(len(reply)) == reply

            resolver.leases["box-1", "l-cl", 1] = new_lease(
                "l-cl", token="real-claude-v2"
            )
            head = await send(
                r,
                w,
                b"GET /v1/rate-limit HTTP/1.1\r\n"
                b"Host: api.anthropic.com\r\n"
                b"Authorization: Bearer placeholder-token\r\n\r\n",
            )
            assert head.status_code == 429
            assert await r.readexactly(4) == b"slow"
            w.close()

            (first, body), (second, _) = seen
            assert body == payload
            assert [k for k, _ in first.headers] == [
                b"X-Order-A",
                b"host",
                b"authorization",
                b"X-Order-B",
                b"Content-Length",
            ]
            assert dict(first.headers)[b"authorization"] == b"Bearer real-claude-v1"
            assert dict(second.headers)[b"Authorization"] == b"Bearer real-claude-v2"
            (seen_429,) = observed
            assert (seen_429.retry_after_s, seen_429.ticket) == (90.0, "after 1")
            assert cooldown_end(seen_429, 60.0) == seen_429.observed_at + 90.0

            # A request without a token gets none.
            r, w = await open_tls(addr, "chatgpt.com", credential("l-cx"), ca)
            head = await send(
                r,
                w,
                b"POST /backend-api/public HTTP/1.1\r\n"
                b"Host: chatgpt.com\r\n"
                b"x-client-key: pub\r\n"
                b"Content-Length: 2\r\n\r\n{}",
            )
            assert head.status_code == 200
            assert await r.readexactly(14) == b"upstream-ok:{}"
            w.close()
            assert all(k.lower() != b"authorization" for k, _ in seen[-1][0].headers)

    asyncio.run(_run())


def test_e2e_offline_refresh_stubs_all_three_providers(tmp_path: Path) -> None:
    async def _run() -> None:
        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        async with running_proxy(proxy_config(), _leases(), ca) as (_, addr):
            cases = (
                (
                    "l-cl",
                    "platform.claude.com",
                    "/v1/oauth/token",
                    "application/json",
                    json.dumps(
                        {
                            "grant_type": "refresh_token",
                            "refresh_token": PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
                            "client_id": "claude-client",
                        }
                    ).encode("utf-8"),
                ),
                (
                    "l-cx",
                    "auth.openai.com",
                    "/oauth/token",
                    "application/json",
                    json.dumps(
                        {
                            "client_id": "codex-client",
                            "grant_type": "refresh_token",
                            "refresh_token": PLACEHOLDER_CODEX_REFRESH_TOKEN,
                        }
                    ).encode("utf-8"),
                ),
                (
                    "l-ag",
                    "oauth2.googleapis.com",
                    "/token",
                    "application/x-www-form-urlencoded",
                    urlencode(
                        {
                            "client_id": "agy-client",
                            "grant_type": "refresh_token",
                            "refresh_token": PLACEHOLDER_AGY_REFRESH_TOKEN,
                        }
                    ).encode("utf-8"),
                ),
            )
            for lease_id, host, path, content_type, req_body in cases:
                r, w = await open_tls(addr, host, credential(lease_id), ca)
                head = await send(
                    r,
                    w,
                    (
                        f"POST {path} HTTP/1.1\r\n"
                        f"Host: {host}\r\n"
                        f"Content-Type: {content_type}\r\n"
                        f"Content-Length: {len(req_body)}\r\n\r\n"
                    ).encode("ascii")
                    + req_body,
                )
                assert head.status_code == 200
                length = int(dict(head.headers)[b"Content-Length"])
                body = (await r.readexactly(length)).decode()
                assert "placeholder" in json.loads(body)["access_token"]
                assert "real-" not in body
                w.close()

            r, w = await open_tls(addr, "oauth2.googleapis.com", credential("l-ag"), ca)
            form = urlencode(
                {
                    "grant_type": "refresh_token",
                    "refresh_token": PLACEHOLDER_AGY_REFRESH_TOKEN,
                }
            ).encode("utf-8")
            head = await send(
                r,
                w,
                b"POST /token HTTP/1.1\r\n"
                b"Host: oauth2.googleapis.com\r\n"
                b"Content-Type: application/x-www-form-urlencoded; charset=utf-8\r\n"
                b"Transfer-Encoding: chunked\r\n\r\n"
                + f"{len(form):x}\r\n".encode("ascii")
                + form
                + b"\r\n0\r\n\r\n",
            )
            assert head.status_code == 200
            length = int(dict(head.headers)[b"Content-Length"])
            assert (
                "placeholder" in json.loads(await r.readexactly(length))["access_token"]
            )

            w.write(
                (
                    "POST /token HTTP/1.1\r\n"
                    "Host: oauth2.googleapis.com\r\n"
                    "Content-Type: application/x-www-form-urlencoded\r\n"
                    "Expect: 100-continue\r\n"
                    f"Content-Length: {len(form)}\r\n\r\n"
                ).encode("ascii")
            )
            await w.drain()
            h100 = await asyncio.wait_for(read_response_head(r), timeout=2.0)
            assert h100.status_code == 100
            w.write(form)
            await w.drain()
            h200 = await asyncio.wait_for(read_response_head(r), timeout=2.0)
            assert h200.status_code == 200
            length = int(dict(h200.headers)[b"Content-Length"])
            assert (
                "placeholder" in json.loads(await r.readexactly(length))["access_token"]
            )
            w.close()

    asyncio.run(_run())


def test_e2e_non_placeholder_refresh_rejected_fail_closed(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def _run() -> None:
        dial_calls: list[tuple[str, int]] = []

        async def _forbid_dial(host: str, port: int) -> Streams:
            dial_calls.append((host, port))
            raise AssertionError(f"unexpected upstream dial to {host}:{port}")

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        secrets = (
            "1//real-rclone-refresh-secret-999",
            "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8",
            "sk-ant-ort-real-claude-secret-777",
            "rt-real-codex-secret-666",
            "real-auth-code-secret-555",
        )
        rejected_cases = (
            (
                "l-ag",
                "oauth2.googleapis.com",
                "/token",
                "application/x-www-form-urlencoded",
                urlencode(
                    {
                        "client_id": "rclone-client",
                        "client_secret": secrets[1],
                        "grant_type": "refresh_token",
                        "refresh_token": secrets[0],
                    }
                ).encode("utf-8"),
            ),
            (
                "l-cl",
                "platform.claude.com",
                "/v1/oauth/token",
                "application/json",
                json.dumps(
                    {
                        "grant_type": "refresh_token",
                        "refresh_token": secrets[2],
                    }
                ).encode("utf-8"),
            ),
            (
                "l-cx",
                "auth.openai.com",
                "/oauth/token",
                "application/json",
                json.dumps(
                    {
                        "grant_type": "refresh_token",
                        "refresh_token": secrets[3],
                    }
                ).encode("utf-8"),
            ),
            (
                "l-ag",
                "oauth2.googleapis.com",
                "/token",
                "application/x-www-form-urlencoded",
                urlencode(
                    {
                        "grant_type": "refresh_token",
                        "refresh_token": PLACEHOLDER_CLAUDE_REFRESH_TOKEN,
                    }
                ).encode("utf-8"),
            ),
            (
                "l-ag",
                "oauth2.googleapis.com",
                "/token",
                "application/x-www-form-urlencoded",
                urlencode(
                    {
                        "grant_type": "authorization_code",
                        "code": secrets[4],
                    }
                ).encode("utf-8"),
            ),
            (
                "l-ag",
                "oauth2.googleapis.com",
                "/token",
                "application/x-www-form-urlencoded",
                (
                    f"grant_type=refresh_token&refresh_token={secrets[0]}"
                    f"&refresh_token={PLACEHOLDER_AGY_REFRESH_TOKEN}"
                ).encode(),
            ),
        )
        with caplog.at_level(logging.DEBUG, logger="cliproxycli"):
            async with running_proxy(
                proxy_config(), _leases(), ca, upstream_dialer=_forbid_dial
            ) as (proxy, addr):
                for lease_id, host, path, content_type, req_body in rejected_cases:
                    r, w = await open_tls(addr, host, credential(lease_id), ca)
                    head = await send(
                        r,
                        w,
                        (
                            f"POST {path} HTTP/1.1\r\n"
                            f"Host: {host}\r\n"
                            f"Content-Type: {content_type}\r\n"
                            f"Content-Length: {len(req_body)}\r\n\r\n"
                        ).encode("ascii")
                        + req_body,
                    )
                    assert head.status_code == 403
                    length = int(dict(head.headers)[b"Content-Length"])
                    err_body = json.loads(await r.readexactly(length))
                    assert err_body["error"] == "refresh_token_not_allowed"
                    assert "access_token" not in err_body
                    assert all(secret not in json.dumps(err_body) for secret in secrets)
                    w.close()

                chunk_body = urlencode(
                    {"grant_type": "refresh_token", "refresh_token": secrets[0]}
                ).encode("utf-8")
                r, w = await open_tls(
                    addr, "oauth2.googleapis.com", credential("l-ag"), ca
                )
                head = await send(
                    r,
                    w,
                    b"POST /token HTTP/1.1\r\n"
                    b"Host: oauth2.googleapis.com\r\n"
                    b"Content-Type: application/x-www-form-urlencoded\r\n"
                    b"Transfer-Encoding: chunked\r\n\r\n"
                    + f"{len(chunk_body):x}\r\n".encode("ascii")
                    + chunk_body
                    + b"\r\n0\r\n\r\n",
                )
                assert head.status_code == 403
                w.close()

                r, w = await open_tls(
                    addr, "oauth2.googleapis.com", credential("l-ag"), ca
                )
                w.write(
                    (
                        "POST /token HTTP/1.1\r\n"
                        "Host: oauth2.googleapis.com\r\n"
                        "Content-Type: application/x-www-form-urlencoded\r\n"
                        "Expect: 100-continue\r\n"
                        f"Content-Length: {len(chunk_body)}\r\n\r\n"
                    ).encode("ascii")
                )
                await w.drain()
                assert (
                    await asyncio.wait_for(read_response_head(r), timeout=2.0)
                ).status_code == 100
                w.write(chunk_body)
                await w.drain()
                assert (
                    await asyncio.wait_for(read_response_head(r), timeout=2.0)
                ).status_code == 403
                w.close()

                r, w = await open_tls(
                    addr, "oauth2.googleapis.com", credential("l-ag"), ca
                )
                head = await send(
                    r,
                    w,
                    b"POST /token HTTP/1.1\r\n"
                    b"Host: oauth2.googleapis.com\r\n"
                    b"Content-Type: application/x-www-form-urlencoded\r\n"
                    b"Content-Length: 70000\r\n\r\n",
                )
                assert head.status_code == 413
                w.close()

                await wait_zero_active(proxy)

        assert dial_calls == []
        messages = [rec.getMessage() for rec in caplog.records]
        assert any("code=refresh_token_not_allowed" in m for m in messages)
        for secret in secrets:
            assert all(secret not in m for m in messages)

    asyncio.run(_run())


def test_e2e_sse_live_streaming_and_codex_websocket(tmp_path: Path) -> None:
    async def _run() -> None:
        release_chunk2 = asyncio.Event()
        ws_headers: dict[bytes, bytes] = {}

        async def _sse(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            await read_request_head(reader)
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"transfer-encoding: chunked\r\n"
                b"X-Resp-Order: last\r\n\r\n"
                b"d\r\ndata: first\n\n\r\n"
            )
            await writer.drain()
            await release_chunk2.wait()
            writer.write(b"e\r\ndata: second\n\n\r\n0\r\n\r\n")
            await writer.drain()

        async def _ws(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            head = await read_request_head(reader)
            assert head is not None
            ws_headers.update(head.headers)
            writer.write(
                b"HTTP/1.1 101 Switching Protocols\r\n"
                b"Upgrade: websocket\r\n"
                b"Connection: Upgrade\r\n"
                b"Sec-WebSocket-Accept: dummy-accept\r\n\r\n"
            )
            writer.write(b"ECHO:" + await reader.readexactly(8))
            await writer.drain()

        ca = CertificateAuthority.ensure(tmp_path / "proxy-state")
        async with (
            tls_upstream(
                tmp_path / "up-state", {HOST: _sse, "chatgpt.com": _ws}
            ) as dial,
            running_proxy(proxy_config(), _leases(), ca, upstream_dialer=dial) as (
                _,
                addr,
            ),
        ):
            r, w = await open_tls(addr, HOST, credential("l-cl"), ca)
            head = await send(r, w, get("/v1/messages"))
            assert head.status_code == 200
            assert [k for k, _ in head.headers] == [
                b"Content-Type",
                b"transfer-encoding",
                b"X-Resp-Order",
            ]
            size = int(await asyncio.wait_for(r.readline(), timeout=2.0), 16)
            chunk = await asyncio.wait_for(r.readexactly(size + 2), timeout=2.0)
            assert chunk == b"data: first\n\n\r\n"
            release_chunk2.set()
            size = int(await asyncio.wait_for(r.readline(), timeout=2.0), 16)
            assert await r.readexactly(size + 2) == b"data: second\n\n\r\n"
            assert await r.readexactly(5) == b"0\r\n\r\n"
            w.close()

            r, w = await open_tls(addr, "chatgpt.com", credential("l-cx"), ca)
            ws_key = base64.b64encode(b"the sample nonce")
            ws_req = b"\r\n".join(
                [
                    b"GET /backend-api/codex/responses HTTP/1.1",
                    b"Host: chatgpt.com",
                    b"Upgrade: websocket",
                    b"Connection: Upgrade",
                    b"Sec-WebSocket-Key: " + ws_key,
                    b"Sec-WebSocket-Version: 13",
                    b"authorization: Bearer dummy-codex",
                    b"chatgpt-account-id: ws-acct-42",
                    b"",
                    b"",
                ]
            )
            head = await send(r, w, ws_req)
            assert head.status_code == 101
            assert ws_headers[b"authorization"] == b"Bearer real-codex-v1"
            assert ws_headers[b"chatgpt-account-id"] == b"ws-acct-42"
            frame = b"\x82\x06hello!"
            w.write(frame)
            assert await r.readexactly(5 + len(frame)) == b"ECHO:" + frame
            w.close()

    asyncio.run(_run())


def test_idle_upstream_bytes_cannot_answer_next_request(tmp_path: Path) -> None:
    async def _run() -> None:
        upstream: list[asyncio.StreamReader] = []
        peers: list[socket.socket] = []
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n"

        async def dial(_host: str, _port: int) -> Streams:
            sock, peer = socket.socketpair()
            peers.append(peer)
            reader, writer = await asyncio.open_connection(sock=sock)
            upstream.append(reader)
            reader.feed_data(head + b"ok")
            return reader, writer

        ca = CertificateAuthority.ensure(tmp_path)
        async with running_proxy(
            proxy_config(), _leases(), ca, upstream_dialer=dial
        ) as (_, addr):
            r, w = await open_tls(addr, HOST, credential("l-cl"), ca)
            for i in range(2):
                if i:
                    upstream[0].feed_data(head + b"no")
                assert (await send(r, w, get("/"))).status_code == 200
                assert await r.readexactly(2) == b"ok"
            assert len(upstream) == 2
            w.close()
        for peer in peers:
            peer.close()

    asyncio.run(_run())
