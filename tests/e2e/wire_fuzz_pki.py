"""Dynamic CA, decompression, and synthetic credentials for Layer 2 fuzzing."""

from __future__ import annotations

import base64
import gzip
import hashlib
import ipaddress
import json
import ssl
import subprocess
import threading
import time
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

RUNNER_KEY = "fuzz-runner-key-0123456789abcdef"
ADMIN_KEY = "fuzz-admin-key-0123456789abcdef0"

FIXED_MACHINE_IDS: dict[str, str] = {
    "claude_user_id": "11" * 32,
    "claude_machine_id": "22" * 32,
    "codex_installation_id": "33333333-3333-4333-8333-333333333333",
    "agy_installation_id": "44444444-4444-4444-8444-444444444444",
}

DAEMON_PRIVATE_IDS: dict[str, str] = {
    "claude_user_id": "aa" * 32,
    "claude_machine_id": "bb" * 32,
    "codex_installation_id": "55555555-5555-4555-8555-555555555555",
    "agy_installation_id": "66666666-6666-4666-8666-666666666666",
}

AGY_MODEL = "gemini-3-flash"
AGY_MODELS_RESP: dict[str, Any] = {
    "models": {
        AGY_MODEL: {
            "displayName": "Gemini 3 Flash",
            "model": "MODEL_PLACEHOLDER_M18",
            "maxTokens": 1048576,
            "recommended": True,
        }
    },
    "agentModelSorts": [{"groups": [{"modelIds": [AGY_MODEL]}]}],
    "defaultAgentModelId": AGY_MODEL,
}

_PEM = serialization.Encoding.PEM


def _key_usage(*, ca: bool) -> x509.KeyUsage:
    return x509.KeyUsage(
        digital_signature=not ca,
        content_commitment=False,
        key_encipherment=not ca,
        data_encipherment=False,
        key_agreement=False,
        key_cert_sign=ca,
        crl_sign=ca,
        encipher_only=False,
        decipher_only=False,
    )


def _sign_leaf(
    subject_cn: str,
    sans: list[x509.GeneralName],
    leaf_pub: ec.EllipticCurvePublicKey,
    ca_cert: x509.Certificate,
    ca_key: ec.EllipticCurvePrivateKey,
) -> x509.Certificate:
    now = datetime.now(UTC)
    ski = ca_cert.extensions.get_extension_for_class(x509.SubjectKeyIdentifier).value
    aki = x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ski)
    return (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject_cn)]))
        .issuer_name(ca_cert.subject)
        .public_key(leaf_pub)
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(_key_usage(ca=False), critical=True)
        .add_extension(
            x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False
        )
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .add_extension(aki, critical=False)
        .sign(ca_key, hashes.SHA256())
    )


def _key_pem(key: ec.EllipticCurvePrivateKey) -> bytes:
    return key.private_bytes(
        _PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )


def init_ca_dir(ca_dir: Path) -> Path:
    """Generate ECDSA CA cert/key and shared leaf key in `ca_dir`."""
    ca_dir.mkdir(parents=True, exist_ok=True)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    ca_sub = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, "CLIProxyCLI Wire Fuzz CA")]
    )
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_sub)
        .issuer_name(ca_sub)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(_key_usage(ca=True), critical=True)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()),
            critical=False,
        )
        .sign(ca_key, hashes.SHA256())
    )
    (ca_dir / "ca.key").write_bytes(_key_pem(ca_key))
    (ca_dir / "ca.crt").write_bytes(ca_cert.public_bytes(_PEM))
    (ca_dir / "leaf.key").write_bytes(_key_pem(leaf_key))
    return ca_dir


class FuzzCA:
    """Mints and caches per-host TLS contexts on demand."""

    def __init__(self, ca_dir: Path, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ca_crt_path = ca_dir / "ca.crt"
        self._leaf_key_path = ca_dir / "leaf.key"
        self._ca_cert = x509.load_pem_x509_certificate(self.ca_crt_path.read_bytes())
        ca_key = serialization.load_pem_private_key(
            (ca_dir / "ca.key").read_bytes(), password=None
        )
        leaf_key = serialization.load_pem_private_key(
            self._leaf_key_path.read_bytes(), password=None
        )
        assert isinstance(ca_key, ec.EllipticCurvePrivateKey)
        assert isinstance(leaf_key, ec.EllipticCurvePrivateKey)
        self._ca_key = ca_key
        self._leaf_key = leaf_key
        self._lock = threading.Lock()
        self._contexts: dict[str, ssl.SSLContext] = {}

    def _make_ctx(self, crt_path: Path) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(str(crt_path), str(self._leaf_key_path))
        ctx.set_alpn_protocols(["http/1.1"])
        return ctx

    def context_for_host(self, host: str) -> ssl.SSLContext:
        """Return server `SSLContext` valid for `host`."""
        with self._lock:
            ctx = self._contexts.get(host)
            if ctx is not None:
                return ctx
            ctx = self._mint_host_ctx(host)
            self._contexts[host] = ctx
            return ctx

    def _mint_host_ctx(self, host: str) -> ssl.SSLContext:
        digest = hashlib.sha256(host.encode("utf-8")).hexdigest()[:16]
        crt_path = self.cache_dir / f"leaf-{digest}.crt"
        san: x509.GeneralName
        try:
            san = x509.IPAddress(ipaddress.ip_address(host))
        except ValueError:
            san = x509.DNSName(host)
        cert = _sign_leaf(
            host[:64], [san], self._leaf_key.public_key(), self._ca_cert, self._ca_key
        )
        crt_path.write_bytes(cert.public_bytes(_PEM))
        return self._make_ctx(crt_path)


def decompress_body(raw: bytes, encoding: str) -> tuple[bytes, str | None]:
    """Decompress HTTP request body using stdlib gzip/zlib or `zstd -d`."""
    enc = encoding.lower().strip()
    if not raw or not enc or enc == "identity":
        return raw, None
    out: bytes = raw
    err: str | None = f"unsupported_encoding({enc})"
    try:
        if "gzip" in enc:
            out, err = gzip.decompress(raw), None
        elif "deflate" in enc:
            try:
                out, err = zlib.decompress(raw), None
            except zlib.error:
                out, err = zlib.decompress(raw, -zlib.MAX_WBITS), None
        elif "zstd" in enc:
            proc = subprocess.run(
                ["zstd", "-d", "-q", "--stdout"],
                input=raw,
                capture_output=True,
                timeout=10.0,
                check=True,
            )
            out, err = proc.stdout, None
    except (OSError, ValueError, zlib.error, subprocess.SubprocessError) as exc:
        return raw, f"decompress_error({enc}): {exc}"
    return out, err


def make_jwt(claims: dict[str, Any]) -> str:
    """Build an unsigned synthetic JWT (zero real credentials)."""

    def _enc(obj: dict[str, Any]) -> str:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    return f"{_enc({'alg': 'none', 'typ': 'JWT'})}.{_enc(claims)}.c2ln"


def make_claude_creds(
    acct_num: int, now_int: int, *, exp_offset_s: int = 28800, suffix: str = ""
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build synthetic Claude credentials and `oauthAccount` metadata."""
    creds = {
        "accessToken": f"sk-ant-oat-FAKE-fuzz-cl-{acct_num}{suffix}",
        "refreshToken": f"sk-ant-ort-FAKE-real-cl-{acct_num}",
        "expiresAt": (now_int + exp_offset_s) * 1000,
        "scopes": [
            "user:inference",
            "user:profile",
            "user:sessions:claude_code",
        ],
    }
    acct = {
        "accountUuid": f"acct-uuid-fuzz-cl-{acct_num}",
        "emailAddress": f"cl-{acct_num}@example.invalid",
        "organizationUuid": f"org-uuid-fuzz-cl-{acct_num}",
    }
    return creds, acct


def make_codex_tokens(
    acct_num: int,
    now_int: int,
    *,
    exp_offset_s: int = 28800,
    jti_suffix: str = "",
) -> dict[str, str]:
    """Build synthetic Codex JWT token bundle."""
    auth = {
        "chatgpt_account_id": f"acct-fuzz-cx-{acct_num}",
        "chatgpt_plan_type": "pro",
        "chatgpt_user_id": f"user-fuzz-cx-{acct_num}",
        "user_id": f"user-fuzz-cx-{acct_num}",
    }
    base = {"iat": now_int, "https://api.openai.com/auth": auth}
    return {
        "id_token": make_jwt(
            dict(
                base,
                email=f"cx-{acct_num}@example.invalid",
                exp=now_int + 36000,
            )
        ),
        "access_token": make_jwt(
            dict(
                base,
                exp=now_int + exp_offset_s,
                jti=f"fuzz-cx-{acct_num}{jti_suffix}",
            )
        ),
        "refresh_token": f"rt-real-fuzz-cx-{acct_num}",
        "account_id": f"acct-fuzz-cx-{acct_num}",
    }


def make_agy_doc(
    acct_num: int, now_int: int, *, exp_offset_s: int = 3600, suffix: str = ""
) -> dict[str, Any]:
    """Build synthetic Agy OAuth token document."""
    exp_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_int + exp_offset_s))
    return {
        "token": {
            "access_token": f"ya29.fuzz-ag-{acct_num}{suffix}",
            "token_type": "Bearer",
            "refresh_token": f"1//real-fuzz-ag-{acct_num}",
            "expiry": exp_iso,
            "expires_in": 3600,
        },
        "auth_method": "consumer",
        "id_token_email": f"ag-{acct_num}@example.invalid",
    }
