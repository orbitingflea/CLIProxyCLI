"""Claude OAuth login subprocess driver and narrowed scope validation."""

from __future__ import annotations

import os
import re
import secrets
import select
import subprocess
from pathlib import Path
from typing import IO
from urllib.parse import quote_plus, unquote_plus, urlsplit

from cliproxycli.contribute.claude_home import (
    CLAUDE_CLIENT_ID,
    CLAUDE_SCOPES,
    merge_claude_settings,
)
from cliproxycli.contribute.common import CodeLogin, error_text
from cliproxycli.contribute.settings import Settings

CLAUDE_AUTH_URL = re.compile(
    rb'https://(?:claude\.com/cai|claude\.ai)/oauth/authorize\?[^\s\x00-\x20<>"\\]+'
)
_MANUAL_CALLBACK = "https://platform.claude.com/oauth/code/callback"
_COMPACT = re.compile(rb"https://claude\.ai/oauth/authorize\?z-([A-Za-z0-9_-]{43})")


def _manual_login(link: bytes, challenge: str | None) -> tuple[str, str]:
    if not CLAUDE_AUTH_URL.fullmatch(link):
        raise ValueError("invalid authorization URL")
    url = urlsplit(link.decode("ascii"))
    fields: dict[str, str] = {}
    replacements = {"scope": " ".join(CLAUDE_SCOPES), "redirect_uri": _MANUAL_CALLBACK}
    parts = url.query.split("&")
    for index, part in enumerate(parts):
        key, _, raw = part.partition("=")
        name = unquote_plus(key)
        if name in fields:
            raise ValueError("duplicate login parameter")
        fields[name] = unquote_plus(raw)
        if name in replacements:
            parts[index] = key + "=" + quote_plus(replacements[name])
    if not set(CLAUDE_SCOPES).issubset(fields.get("scope", "").split()):
        raise ValueError("login scope must contain profile and inference")
    state = fields.get("state", "")
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,256}", state):
        raise ValueError("invalid login state")
    if fields.get("code_challenge_method") != "S256":
        raise ValueError("invalid challenge method")
    redirect = fields.get("redirect_uri", "")
    if challenge is None:
        if redirect != _MANUAL_CALLBACK:
            raise ValueError("invalid login callback")
    elif (
        fields.get("code_challenge") != challenge
        or fields.get("client_id") != CLAUDE_CLIENT_ID
        or not re.fullmatch(r"http://localhost:[0-9]{1,5}/callback", redirect)
    ):
        raise ValueError("invalid browser login")
    return url._replace(query="&".join(parts)).geturl(), state


class ClaudeLogin(CodeLogin):
    """One disposable Claude home and `claude auth login --claudeai` subprocess."""

    provider = "claude"
    link = CLAUDE_AUTH_URL
    stderr = subprocess.DEVNULL
    browser: IO[bytes] | None = None

    def _command(
        self, settings: Settings, home: Path
    ) -> tuple[list[str], dict[str, str]]:
        merge_claude_settings(home)
        argv = [
            *settings.login_argv,
            "--setting-sources",
            "user",
            "auth",
            "login",
            "--claudeai",
        ]
        env = settings.claude_environment(home)
        browser, pipe = home / "browser", home / "browser.pipe"
        browser.write_text('#!/bin/sh\nprintf "%s\\n" "$1" > "$0.pipe"\n')
        browser.chmod(0o700)
        env["BROWSER"] = str(browser)
        os.mkfifo(pipe, 0o600)
        self.browser = os.fdopen(os.open(pipe, os.O_RDONLY | os.O_NONBLOCK), "rb")
        return argv, env

    def _cleanup_command(self) -> None:
        browser, self.browser = self.browser, None
        if browser is not None:
            browser.close()
        for name in ("browser", "browser.pipe"):
            (self.home / name).unlink(missing_ok=True)

    def stop(self) -> None:
        super().stop()
        self._cleanup_command()

    def _browser_link(self) -> bytes:
        assert self.process.stdout is not None
        assert self.browser is not None
        events = select.poll()
        events.register(self.browser, select.POLLIN)
        events.register(self.process.stdout, select.POLLHUP)
        events.poll()
        link = self.browser.readline(4096)
        if not link.endswith(b"\n"):
            raise ValueError("incomplete browser link")
        return link[:-1]

    def _use_link(self, link: bytes) -> bool:
        challenge = None
        try:
            if compact := _COMPACT.fullmatch(link):
                challenge = compact[1].decode("ascii")
                link = self._browser_link()
            self.url, self.state = _manual_login(link, challenge)
        except (ValueError, OSError) as err:
            self.error = error_text(err)
        return True

    def accepts(self, value: str) -> bool:
        """Return whether `value` is `<code>#<state>` matching this login."""
        code, _, state = value.partition("#")
        return bool(
            re.fullmatch(r"[A-Za-z0-9_.~-]{1,4096}", code)
        ) and secrets.compare_digest(state.encode(), self.state.encode())
