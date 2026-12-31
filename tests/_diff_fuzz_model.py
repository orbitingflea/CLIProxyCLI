"""Deterministic-seeded filesystem and mount model for Layer 1 diff fuzzing."""

from __future__ import annotations

import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from e2e.wire_fuzz_pki import make_jwt

from cliproxycli.hook.container import PROVIDERS
from cliproxycli.hook.container_links import (
    _PROVIDER_SPECS,
    PROVIDER_SUBDIR,
    TEMPLATES_DIR,
)
from cliproxycli.hook.link_check import is_under


@dataclass(frozen=True)
class FsFuzzCase:
    """One deterministic Layer 1 filesystem/mount differential fuzz case."""

    seed: int
    case_idx: int
    provider: str
    mode: str
    command_kind: str
    sandbox_alt_home: bool
    ext_hops: int
    include_loops: bool
    include_backrefs: bool
    include_reserved: bool
    extra_files: tuple[tuple[str, str], ...]


def generate_fs_cases(seed: int, count: int) -> list[FsFuzzCase]:
    """Generate `count` deterministic fuzz cases spanning all providers and modes."""
    rng = random.Random(seed)
    cases: list[FsFuzzCase] = []
    for idx in range(count):
        provider = (
            PROVIDERS[idx % len(PROVIDERS)] if idx < 12 else rng.choice(PROVIDERS)
        )
        mode = (
            ("host", "sandbox")[(idx // 3) % 2]
            if idx < 12
            else rng.choice(("host", "sandbox"))
        )
        cmd_kind = (
            ("cli", "acp")[(idx // 6) % 2 if idx < 12 else rng.getrandbits(1)]
            if provider == "agy"
            else "cli"
        )
        n_extra = rng.randint(1, 3)
        extras = tuple(
            (
                f"note_{idx}_{j}.md",
                f"seed={seed} idx={idx} item={j} tok={rng.randrange(10**6)}\n",
            )
            for j in range(n_extra)
        )
        cases.append(
            FsFuzzCase(
                seed=seed,
                case_idx=idx,
                provider=provider,
                mode=mode,
                command_kind=cmd_kind,
                sandbox_alt_home=bool(rng.getrandbits(1)),
                ext_hops=rng.randint(1, 3),
                include_loops=bool(rng.getrandbits(1)),
                include_backrefs=bool(rng.getrandbits(1)),
                include_reserved=bool(rng.getrandbits(1)),
                extra_files=extras,
            )
        )
    return cases


class SandboxView:
    """Virtual `--tmpfs /` mount-table resolver over `build_mounts_and_env`."""

    def __init__(self, mounts: Sequence[Mapping[str, Any]]) -> None:
        entries = [
            (
                os.path.normpath(str(m["dst"])),
                os.path.normpath(str(m["src"])),
                bool(m.get("rw", False)),
            )
            for m in mounts
        ]
        self._mounts = sorted(entries, key=lambda item: len(item[0]), reverse=True)

    def _lookup(self, guest_path: str) -> tuple[str, bool] | None:
        norm = os.path.normpath(guest_path)
        for dst, src, rw in self._mounts:
            if is_under(norm, dst):
                rel = os.path.relpath(norm, dst)
                host = src if rel == "." else os.path.join(src, rel)
                return host, rw
        return None

    def _is_mount_ancestor(self, guest_path: str) -> bool:
        norm = os.path.normpath(guest_path)
        return any(dst != norm and is_under(dst, norm) for dst, _, _ in self._mounts)

    def resolve(self, guest_path: str) -> tuple[str | None, bool]:
        """Resolve `guest_path` through mounts and symlinks."""
        pending = [p for p in os.path.normpath(guest_path).split(os.sep) if p]
        cur = os.sep
        hops = 0
        while pending:
            part = pending.pop(0)
            cur = os.path.normpath(os.path.join(cur, part))
            hit = self._lookup(cur)
            if hit is None:
                if pending and self._is_mount_ancestor(cur):
                    continue
                return None, False
            host, _ = hit
            if not os.path.lexists(host):
                return None, False
            if os.path.islink(host):
                hops += 1
                if hops > 16:
                    return None, False
                target = os.readlink(host)
                next_guest = (
                    os.path.normpath(target)
                    if os.path.isabs(target)
                    else os.path.normpath(os.path.join(os.path.dirname(cur), target))
                )
                pending = [p for p in next_guest.split(os.sep) if p] + pending
                cur = os.sep
        final_hit = self._lookup(cur)
        if final_hit is None:
            return None, False
        host, rw = final_hit
        if not os.path.exists(host):
            return None, False
        return host, rw

    def read_bytes(self, guest_path: str) -> bytes | None:
        """Read bytes of `guest_path` inside the virtual sandbox view."""
        host, _ = self.resolve(guest_path)
        if host is None or not os.path.isfile(host):
            return None
        return Path(host).read_bytes()

    def is_writable_dir(self, guest_path: str) -> bool:
        """Return whether `guest_path` resolves to a writable directory."""
        host, rw = self.resolve(guest_path)
        return rw and host is not None and os.path.isdir(host)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_symlink_chain(
    link_path: Path, real_target: Path, hops_dir: Path, hops: int
) -> None:
    hops_dir.mkdir(parents=True, exist_ok=True)
    cur_target = real_target
    for idx in range(max(1, hops) - 1):
        hop = hops_dir / f"hop_{idx}"
        os.symlink(str(cur_target), hop)
        cur_target = hop
    link_path.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(str(cur_target), link_path)


def reserved_entries(root: Path, provider: str) -> tuple[Path, list[str]]:
    """Return `(parent_dir, first_two_reserved_names)` for `provider` under `root`."""
    spec = _PROVIDER_SPECS[provider]
    if provider == "agy":
        return (
            root / "antigravity-cli",
            sorted(spec.descend["antigravity-cli"].reserved)[:2],
        )
    return root, sorted(spec.reserved)[:2]


def _seed_adversarial_entries(tpl: Path, mount_dst: Path, case: FsFuzzCase) -> None:
    if case.include_loops:
        os.symlink(tpl / "loop_b", tpl / "loop_a")
        os.symlink(tpl / "loop_a", tpl / "loop_b")
        os.symlink(tpl / "missing_target.txt", tpl / "dangling.txt")
    if case.include_backrefs:
        mount_dst.mkdir(parents=True, exist_ok=True)
        trap = mount_dst / "backref_trap.txt"
        _write_text(trap, "forbidden")
        os.symlink(trap, tpl / "backref.txt")
    if case.include_reserved:
        parent, reserved = reserved_entries(tpl, case.provider)
        for name in reserved:
            _write_text(parent / name, "should-never-link")


def seed_template_world(
    root: Path, croot: Path, mount_dst: Path, case: FsFuzzCase
) -> dict[str, bytes]:
    """Seed `_templates`, external chains, and return Case 1 expected files."""
    tpl = croot / TEMPLATES_DIR / PROVIDER_SUBDIR[case.provider]
    tpl.mkdir(parents=True, exist_ok=True)
    ext_root = root / "external_store"
    expected: dict[str, bytes] = {}

    for rel, content in case.extra_files:
        _write_text(tpl / rel, content)
        expected[rel] = content.encode("utf-8")

    ext_doc = ext_root / "docs" / f"rules_{case.case_idx}.md"
    ext_text = f"# external rules {case.seed}:{case.case_idx}\n"
    _write_text(ext_doc, ext_text)
    ext_name = {"claude": "CLAUDE.md", "codex": "AGENTS.md", "agy": "GEMINI.md"}[
        case.provider
    ]
    _make_symlink_chain(
        tpl / ext_name, ext_doc, ext_root / f"chain_{case.case_idx}", case.ext_hops
    )
    expected[ext_name] = ext_text.encode("utf-8")

    if case.provider == "claude":
        _write_text(tpl / "skills" / "local-s" / "SKILL.md", "local claude skill\n")
        expected["skills/local-s/SKILL.md"] = b"local claude skill\n"
    elif case.provider == "codex":
        ext_skill = ext_root / "codex_skills" / "ext-skill"
        _write_text(ext_skill / "SKILL.md", "ext codex skill\n")
        _make_symlink_chain(
            tpl / "skills" / "ext-skill",
            ext_skill,
            ext_root / f"cx_chain_{case.case_idx}",
            case.ext_hops,
        )
        expected["skills/ext-skill/SKILL.md"] = b"ext codex skill\n"
        _write_text(tpl / "config.toml", 'model = "gpt-5.4"\n')
        expected["config.toml"] = b'model = "gpt-5.4"\n'
    elif case.provider == "agy":
        _write_text(
            tpl / "antigravity-cli" / "settings.json",
            '{"telemetry":false}\n',
        )
        expected["antigravity-cli/settings.json"] = b'{"telemetry":false}\n'

    _seed_adversarial_entries(tpl, mount_dst, case)
    return expected


def make_cred_payload(provider: str, tag: str) -> dict[str, Any]:
    """Create synthetic credential payload for `write_credentials`."""
    if provider == "claude":
        return {
            "credentials": {
                "accessToken": f"sk-ant-oat-FAKE-fuzz-{tag}",
                "refreshToken": "",
                "expiresAt": 1_900_000_000_000,
            },
            "oauth_account": {
                "accountUuid": f"acct-uuid-fuzz-{tag}",
                "emailAddress": f"{tag}@example.invalid",
                "organizationUuid": f"org-uuid-fuzz-{tag}",
            },
        }
    if provider == "codex":
        claims = {
            "iat": 1_800_000_000,
            "exp": 1_900_000_000,
            "jti": f"fuzz-{tag}",
            "https://api.openai.com/auth": {
                "chatgpt_account_id": f"acct-fuzz-{tag}",
                "chatgpt_plan_type": "pro",
            },
        }
        return {
            "auth_mode": "chatgpt",
            "OPENAI_API_KEY": None,
            "tokens": {
                "id_token": make_jwt(claims),
                "access_token": make_jwt(claims),
                "refresh_token": f"rt-fuzz-{tag}",
                "account_id": f"acct-fuzz-{tag}",
            },
        }
    return {
        "token": {
            "access_token": f"ya29.fuzz-{tag}",
            "token_type": "Bearer",
            "refresh_token": f"1//fuzz-{tag}",
            "expiry": "2030-01-01T00:00:00Z",
            "expires_in": 3600,
        },
        "auth_method": "consumer",
        "id_token_email": f"{tag}@example.invalid",
    }
