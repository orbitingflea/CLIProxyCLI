"""Provider-specific identity, cleanup, and adoption hooks for `Registry`."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from cliproxycli.contribute import agy, claude_home, codex
from cliproxycli.contribute.common import AccountIdentity, LoginFiles
from cliproxycli.model import Provider


@dataclass(frozen=True, slots=True)
class ProviderHandler:
    """Provider-specific identity, cleanup, and adoption hooks for `Registry`."""

    provider: Provider
    read_identity: Callable[[Path], AccountIdentity]
    read_home_uuid: Callable[[str], str | None]
    prepare: Callable[[Path, Path], LoginFiles]
    clean_home: Callable[[Path], None]


PROVIDER_HANDLERS: Mapping[Provider, ProviderHandler] = MappingProxyType(
    {
        "claude": ProviderHandler(
            provider="claude",
            read_identity=claude_home.claude_identity,
            read_home_uuid=claude_home.claude_home_uuid,
            prepare=claude_home.prepare_claude,
            clean_home=claude_home.clean_claude_home,
        ),
        "codex": ProviderHandler(
            provider="codex",
            read_identity=codex.codex_identity,
            read_home_uuid=codex.codex_home_uuid,
            prepare=codex.prepare_codex,
            clean_home=codex.clean_codex_home,
        ),
        "agy": ProviderHandler(
            provider="agy",
            read_identity=agy.agy_identity,
            read_home_uuid=agy.agy_home_uuid,
            prepare=agy.prepare_agy,
            clean_home=agy.clean_agy_home,
        ),
    }
)
