"""Scenario specs and deterministic generator for Layer 2 wire fuzzing."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

VALID_PROVIDERS: tuple[str, ...] = ("claude", "codex", "agy")
CASE_TIMEOUT_S: float = 240.0


def validate_providers(providers: tuple[str, ...]) -> tuple[str, ...]:
    """Validate and return non-empty provider tuple; reject unknown names."""
    if not providers:
        raise ValueError("providers must not be empty")
    unknown = [p for p in providers if p not in VALID_PROVIDERS]
    if unknown:
        raise ValueError(
            f"unknown provider(s): {', '.join(unknown)} "
            f"(valid: {', '.join(VALID_PROVIDERS)})"
        )
    return providers


@dataclass(frozen=True)
class WireFuzzSpec:
    """One deterministic, JSON-serializable Layer 2 wire differential scenario."""

    case_id: str
    seed: int
    provider: str
    mode: str
    driver: str
    sandbox_alt_home: bool = False
    nested_ext_skills: bool = False
    agy_config_dir: bool = False
    codex_hooks: bool = False
    token_state: str = "fresh"
    pollute_caller_env: bool = False
    prompt: str = "ping"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this scenario into a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, doc: dict[str, Any]) -> WireFuzzSpec:
        """Deserialize a scenario dictionary back into a `WireFuzzSpec`."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in doc.items() if k in names})

    def category(self) -> str:
        """Return coverage category (`cat1_interactive`, `cat2_host_cli`, `cat3`)."""
        if self.mode == "sandbox":
            return "cat3_sandbox"
        if self.driver in ("stream_json", "app_server", "acp"):
            return "cat1_interactive"
        return "cat2_host_cli"


def _smoke_specs(seed: int) -> list[WireFuzzSpec]:
    return [
        WireFuzzSpec(
            case_id="smoke_cl_cat1_stream_json",
            seed=seed,
            provider="claude",
            mode="host",
            driver="stream_json",
            prompt=f"ping cl stream {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cl_host_oneshot",
            seed=seed,
            provider="claude",
            mode="host",
            driver="oneshot",
            prompt=f"ping cl host {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cl_sandbox_nested_symlinks",
            seed=seed,
            provider="claude",
            mode="sandbox",
            driver="oneshot",
            sandbox_alt_home=True,
            nested_ext_skills=True,
            prompt=f"ping cl sandbox {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cl_host_resume_switch",
            seed=seed,
            provider="claude",
            mode="host",
            driver="resume_switch",
            prompt=f"ping cl switch {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cl_host_hook_exec_env",
            seed=seed,
            provider="claude",
            mode="host",
            driver="hook_exec",
            pollute_caller_env=True,
            prompt=f"ping cl exec {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cx_cat1_app_server",
            seed=seed,
            provider="codex",
            mode="host",
            driver="app_server",
            prompt=f"ping cx appserver {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cx_host_oneshot",
            seed=seed,
            provider="codex",
            mode="host",
            driver="oneshot",
            prompt=f"ping cx host {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cx_sandbox_oneshot",
            seed=seed,
            provider="codex",
            mode="sandbox",
            driver="oneshot",
            sandbox_alt_home=True,
            prompt=f"ping cx sandbox {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cx_host_hooks_trust",
            seed=seed,
            provider="codex",
            mode="host",
            driver="oneshot",
            codex_hooks=True,
            prompt=f"ping cx hooks {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cx_host_near_expiry",
            seed=seed,
            provider="codex",
            mode="host",
            driver="oneshot",
            token_state="near_expiry",
            prompt=f"ping cx refresh {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_cx_host_hook_exec_env",
            seed=seed,
            provider="codex",
            mode="host",
            driver="hook_exec",
            pollute_caller_env=True,
            prompt=f"ping cx exec {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_ag_host_acp_cfgdir",
            seed=seed,
            provider="agy",
            mode="host",
            driver="acp",
            agy_config_dir=True,
            prompt=f"ping ag acp {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_ag_host_oneshot_cfgdir",
            seed=seed,
            provider="agy",
            mode="host",
            driver="oneshot",
            agy_config_dir=True,
            prompt=f"ping ag host {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_ag_sandbox_cli_cfgdir",
            seed=seed,
            provider="agy",
            mode="sandbox",
            driver="oneshot",
            sandbox_alt_home=True,
            agy_config_dir=True,
            prompt=f"ping ag sandbox {seed}",
        ),
        WireFuzzSpec(
            case_id="smoke_ag_host_acp_switch",
            seed=seed,
            provider="agy",
            mode="host",
            driver="resume_switch",
            prompt=f"ping ag switch {seed}",
        ),
    ]


def curated_smoke_specs(
    seed: int,
    providers: tuple[str, ...],
) -> list[WireFuzzSpec]:
    """Curated 3-category x 3-provider smoke matrix."""
    return [s for s in _smoke_specs(seed) if s.provider in providers]


def curated_aa_specs(seed: int, providers: tuple[str, ...]) -> list[WireFuzzSpec]:
    """A-vs-A self-check matrix spanning all 3 categories x 3 providers."""
    wanted = {
        "smoke_cl_cat1_stream_json",
        "smoke_cl_host_oneshot",
        "smoke_cl_sandbox_nested_symlinks",
        "smoke_cx_cat1_app_server",
        "smoke_cx_host_oneshot",
        "smoke_cx_sandbox_oneshot",
        "smoke_ag_host_acp_cfgdir",
        "smoke_ag_host_oneshot_cfgdir",
        "smoke_ag_sandbox_cli_cfgdir",
    }
    return [
        replace(s, case_id=f"aa_{s.case_id}")
        for s in _smoke_specs(seed)
        if s.case_id in wanted and s.provider in providers
    ]


def random_spec(
    rng: random.Random,
    seed: int,
    idx: int,
    providers: tuple[str, ...],
) -> WireFuzzSpec:
    """Generate one randomized fuzz case spanning all 3 categories x 3 CLIs."""
    prov = providers[idx % len(providers)]
    mode = rng.choice(("host", "host", "sandbox"))
    alt_home = bool(mode == "sandbox" and rng.getrandbits(1))
    if prov == "claude":
        driver = (
            rng.choice(("oneshot", "stream_json", "resume_switch", "hook_exec"))
            if mode == "host"
            else rng.choice(("oneshot", "stream_json"))
        )
        return WireFuzzSpec(
            case_id=f"fuzz_s{seed}_i{idx:05d}_cl_{mode}_{driver}",
            seed=seed,
            provider=prov,
            mode=mode,
            driver=driver,
            sandbox_alt_home=alt_home,
            nested_ext_skills=bool(rng.getrandbits(1)),
            pollute_caller_env=(driver == "hook_exec"),
            prompt=f"fuzz cl {seed} {idx} {rng.randrange(10**5)}",
        )
    if prov == "codex":
        driver = (
            rng.choice(("oneshot", "app_server", "hook_exec"))
            if mode == "host"
            else "oneshot"
        )
        tok_state = (
            rng.choice(("fresh", "near_expiry"))
            if driver in ("oneshot", "app_server")
            else "fresh"
        )
        return WireFuzzSpec(
            case_id=f"fuzz_s{seed}_i{idx:05d}_cx_{mode}_{driver}_{tok_state}",
            seed=seed,
            provider=prov,
            mode=mode,
            driver=driver,
            sandbox_alt_home=alt_home,
            codex_hooks=bool(rng.getrandbits(1)),
            token_state=tok_state,
            pollute_caller_env=(driver == "hook_exec"),
            prompt=f"fuzz cx {seed} {idx} {rng.randrange(10**5)}",
        )
    driver = (
        rng.choice(("acp", "oneshot", "resume_switch"))
        if mode == "host"
        else rng.choice(("acp", "oneshot"))
    )
    return WireFuzzSpec(
        case_id=f"fuzz_s{seed}_i{idx:05d}_ag_{mode}_{driver}",
        seed=seed,
        provider=prov,
        mode=mode,
        driver=driver,
        sandbox_alt_home=alt_home,
        agy_config_dir=bool(rng.getrandbits(1)),
        prompt=f"fuzz ag {seed} {idx} {rng.randrange(10**5)}",
    )


def build_suite(
    suite: str,
    seed: int,
    count: int,
    providers: tuple[str, ...] = VALID_PROVIDERS,
) -> list[WireFuzzSpec]:
    """Build deterministic scenario list for `aa`, `smoke`, `fuzz`, `full`, `daemon`."""
    validate_providers(providers)
    if suite == "daemon":
        return []
    if suite == "aa":
        return curated_aa_specs(seed, providers)
    rng = random.Random(seed)
    if suite == "smoke":
        return curated_smoke_specs(seed, providers)
    if suite == "fuzz":
        return [random_spec(rng, seed, i, providers) for i in range(count)]
    if suite == "full":
        return curated_smoke_specs(seed, providers) + [
            random_spec(rng, seed, i, providers) for i in range(count)
        ]
    raise ValueError(f"unknown suite: {suite}")
