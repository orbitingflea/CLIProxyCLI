"""Independent checksum and length verification for Layer 2 captures."""

from __future__ import annotations

import base64
import json
import re
import struct
from typing import Any

from e2e.wire_fuzz_codec import endpoint_key
from e2e.wire_fuzz_norm import Finding
from e2e.wire_fuzz_pb import decode_clearcut_log
from e2e.wire_fuzz_replies import REPLY_TEXT

CLAUDE_CCH_SEED = 0x4D659218E32A3268
_CCH_EXTRACT_RE = re.compile(r"\bcch=([0-9a-f]{5})\b")
_CCH_TOKEN_RE = re.compile(r"\bcch=([^;\s\"\\]*)")
_CCH_VALID_RE = re.compile(r"^[0-9a-f]{5}$")

_P1 = 11400714785074694791
_P2 = 14029467366897019727
_P3 = 1609587929392839161
_P4 = 9650029242287828579
_P5 = 2870177450012600261
_M64 = (1 << 64) - 1


def _rotl64(val: int, bits: int) -> int:
    return ((val << bits) | (val >> (64 - bits))) & _M64


def xxh64(data: bytes, seed: int = 0) -> int:
    """Pure-Python xxHash64 matching reference test vectors."""
    n = len(data)
    pos = 0
    if n >= 32:
        v1 = (seed + _P1 + _P2) & _M64
        v2 = (seed + _P2) & _M64
        v3 = seed & _M64
        v4 = (seed - _P1) & _M64
        limit = n - 32
        while pos <= limit:
            k1, k2, k3, k4 = struct.unpack_from("<4Q", data, pos)
            pos += 32
            v1 = (_rotl64((v1 + ((k1 * _P2) & _M64)) & _M64, 31) * _P1) & _M64
            v2 = (_rotl64((v2 + ((k2 * _P2) & _M64)) & _M64, 31) * _P1) & _M64
            v3 = (_rotl64((v3 + ((k3 * _P2) & _M64)) & _M64, 31) * _P1) & _M64
            v4 = (_rotl64((v4 + ((k4 * _P2) & _M64)) & _M64, 31) * _P1) & _M64
        h = (_rotl64(v1, 1) + _rotl64(v2, 7) + _rotl64(v3, 12) + _rotl64(v4, 18)) & _M64
        for v in (v1, v2, v3, v4):
            m = (_rotl64((v * _P2) & _M64, 31) * _P1) & _M64
            h = ((((h ^ m) * _P1) & _M64) + _P4) & _M64
    else:
        h = (seed + _P5) & _M64
    h = (h + n) & _M64
    while pos + 8 <= n:
        k1 = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        k1 = (_rotl64((k1 * _P2) & _M64, 31) * _P1) & _M64
        h = (((_rotl64(h ^ k1, 27) * _P1) & _M64) + _P4) & _M64
    while pos + 4 <= n:
        k1 = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        h = (((_rotl64(h ^ ((k1 * _P1) & _M64), 23) * _P2) & _M64) + _P3) & _M64
    while pos < n:
        h = (_rotl64(h ^ ((data[pos] * _P5) & _M64), 11) * _P1) & _M64
        pos += 1
    h ^= h >> 33
    h = (h * _P2) & _M64
    h ^= h >> 29
    h = (h * _P3) & _M64
    h ^= h >> 32
    return h


def compute_claude_cch(body_text: str, seed: int = CLAUDE_CCH_SEED) -> str:
    """Recompute Claude `cch=<5hex>` digest from raw `/v1/messages` JSON body."""
    obj = json.loads(body_text)
    if "model" in obj:
        obj["model"] = ""
    for key in ("fallbacks", "max_tokens", "fallback_credit_token"):
        obj.pop(key, None)
    norm = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    norm = _CCH_EXTRACT_RE.sub("cch=00000", norm, count=1)
    return f"{xxh64(norm.encode('utf-8'), seed) & 0xFFFFF:05x}"


def _check_lengths_and_encoding(
    label: str, req: dict[str, Any], ep: str
) -> list[Finding]:
    out: list[Finding] = []
    dec_err = req.get("decompress_error")
    if dec_err:
        out.append(Finding("decompress_error", f"{label}:{ep}", str(dec_err)))
    errors: list[str] = []
    hdrs = req.get("headers") or {}
    cl_raw = hdrs.get("content-length")
    raw_len = req.get("body_raw_len")
    dec_len = req.get("body_decoded_len")
    ce = str(req.get("content_encoding") or "").lower().strip()
    if cl_raw is not None:
        try:
            cl_int = int(str(cl_raw))
        except ValueError:
            errors.append(f"invalid content-length header: {cl_raw!r}")
            cl_int = -1
        if cl_int >= 0 and isinstance(raw_len, int) and cl_int != raw_len:
            errors.append(f"content-length={cl_int} != body_raw_len={raw_len}")
    if (
        isinstance(raw_len, int)
        and isinstance(dec_len, int)
        and (not ce or ce == "identity")
        and raw_len != dec_len
    ):
        errors.append(f"identity body_raw_len={raw_len} != body_decoded_len={dec_len}")
    if isinstance(dec_len, int):
        if req.get("body_text") is not None:
            actual = len(str(req["body_text"]).encode("utf-8"))
        elif req.get("body_b64") is not None:
            actual = len(base64.b64decode(req["body_b64"]))
        else:
            actual = 0
        if actual != dec_len:
            errors.append(f"body_decoded_len={dec_len} != actual={actual}")
    out.extend(Finding("checksum_error", f"{label}:{ep}", msg) for msg in errors)
    return out


def _check_claude_cch(label: str, body_text: str, encoding: str) -> Finding | None:
    raw_match = _CCH_TOKEN_RE.search(body_text)
    if not raw_match:
        return None
    got = raw_match.group(1)
    if not _CCH_VALID_RE.fullmatch(got):
        return Finding(
            "checksum_error",
            f"{label}:POST /v1/messages",
            f"malformed cch value: {got!r}",
        )
    try:
        want = "00000" if encoding == "gzip" else compute_claude_cch(body_text)
    except ValueError as exc:
        return Finding(
            "checksum_error",
            f"{label}:POST /v1/messages",
            f"cch parse error: {exc}",
        )
    if got != want:
        return Finding(
            "checksum_error",
            f"{label}:POST /v1/messages",
            f"cch mismatch: got={got} recomputed={want}",
        )
    return None


def verify_capture_integrity(
    label: str, provider: str, reqs: list[dict[str, Any]]
) -> list[Finding]:
    """Independently verify lengths, decompression, protobufs, and `cch` digests."""
    out: list[Finding] = []
    for req in reqs:
        ep = endpoint_key(req)
        out.extend(_check_lengths_and_encoding(label, req, ep))
        if (
            req.get("host") == "play.googleapis.com"
            and req.get("path") == "/log"
            and req.get("body_b64")
        ):
            try:
                decode_clearcut_log(base64.b64decode(req["body_b64"]))
            except ValueError as exc:
                out.append(
                    Finding(
                        "protobuf_decode_error",
                        f"{label}:{ep}",
                        f"Clearcut protobuf decode failed: {exc}",
                    )
                )
        body_text = req.get("body_text")
        if (
            provider == "claude"
            and req.get("path") == "/v1/messages"
            and isinstance(body_text, str)
        ):
            err = _check_claude_cch(
                label, body_text, str(req.get("content_encoding") or "")
            )
            if err is not None:
                out.append(err)
    return out


def verify_reply_shown(label: str, provider: str, run: dict[str, Any]) -> list[Finding]:
    """Reject a run that exits 0 without printing the synthetic upstream reply."""
    want = REPLY_TEXT[provider]
    if run["returncode"] != 0 or want in run["stdout"]:
        return []
    return [Finding("reply_not_shown", f"{label}:{provider}", f"no {want} in stdout")]
