"""Bounded, expiring single-use transactions for write-only account contribution."""

from __future__ import annotations

import secrets
import shutil
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from cliproxycli.contribute.claude_home import restrict_claude_home
from cliproxycli.contribute.codex import CodexLogin
from cliproxycli.contribute.codex_browser import CodexBrowserLogin
from cliproxycli.contribute.common import (
    LOG,
    CodeLogin,
    ContributionPhase,
    LoginProcess,
    error_text,
)
from cliproxycli.contribute.registry import Registry
from cliproxycli.contribute.settings import Settings
from cliproxycli.model import Provider

LIFETIME = 600
CODEX_LIFETIME = 900
CODEX_EXIT_GRACE = 30
MAX_TRANSACTIONS = 256
MAX_RUNNING = 8


class CodexBrowserBusyError(RuntimeError):
    """Raised when another Codex browser login holds the shared callback port."""


def _expired(transaction: Transaction, now: float) -> bool:
    if isinstance(transaction.login, CodexLogin):
        grace = CODEX_EXIT_GRACE if transaction.login.exited() else 0
        return now - transaction.created > CODEX_LIFETIME + grace
    return now - transaction.created > LIFETIME


def _dead(transaction: Transaction) -> bool:
    """Return whether the login process ended before it got the user's code."""
    login = transaction.login
    return isinstance(login, CodeLogin) and login.exited()


def _result_for_phase(phase: ContributionPhase, email: str) -> dict[str, str]:
    if phase == "active":
        return {"result": "added", "email": email}
    if phase == "relogin":
        return {"result": "logged in again", "email": email}
    return {
        "result": "failed",
        "reason": "Login saved; manager unavailable. Try again later.",
    }


@dataclass
class Transaction:
    """In-memory state for one pending single-use contribution nonce."""

    email: str
    host: str
    created: float
    pending: Path | None = None
    provider: Provider = "claude"
    login: LoginProcess | None = None
    starting: bool = False

    def cleanup(self) -> None:
        if self.pending is not None:
            shutil.rmtree(self.pending, ignore_errors=True)


class Intake:
    """Coordinate single-use login transactions without any read or query API."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry = Registry(
            settings.config,
            settings.state,
            settings.reload,
            refresh_account=settings.refresh_account,
            validate_config=settings.validate_pool_config,
        )
        self.registry.recover()
        self.lock = threading.Lock()
        self.transactions: dict[str, Transaction] = {}
        self.codex_browser: tuple[str, Transaction] | None = None
        self.running = 0
        self.closed = threading.Event()
        self.reaper = threading.Thread(target=self.reap, daemon=True)
        self.reaper.start()

    def issue(self, email: str, host: str, provider: Provider = "claude") -> str:
        """Issue a fresh nonce bound to `(email, host, provider)`."""
        with self.lock:
            if len(self.transactions) >= MAX_TRANSACTIONS:
                raise RuntimeError("busy")
            nonce = secrets.token_urlsafe(32)
            self.transactions[nonce] = Transaction(
                email=email,
                host=host,
                created=time.monotonic(),
                provider=provider,
            )
            return nonce

    def _begin_start(
        self, nonce: str, email: str, host: str, driver: type[LoginProcess]
    ) -> Transaction:
        with self.lock:
            tx = self.lookup(nonce, email, host, driver.provider)
            browser = driver is CodexBrowserLogin
            previous = self.codex_browser if browser else None
            if tx.starting or (previous is None and self.running >= MAX_RUNNING):
                raise RuntimeError("busy")
            if previous is None:
                self.running += 1
            else:
                key, old = previous
                if key not in self.transactions or old.login is None:
                    raise CodexBrowserBusyError("browser login busy")
                if (old.email, old.host) != (email, host) and not old.login.exited():
                    raise CodexBrowserBusyError("browser login busy")
                del self.transactions[key]
            if browser:
                self.codex_browser = (nonce, tx)
            tx.starting = True
            tx.created = time.monotonic()
        if previous is not None:
            old = previous[1]
            assert old.login is not None
            old.login.stop()
            old.cleanup()
        return tx

    def start(
        self,
        nonce: str,
        email: str,
        host: str,
        driver: type[LoginProcess],
    ) -> LoginProcess:
        """Start a `driver` login for `nonce` and wait for its authorization URL."""
        tx = self._begin_start(nonce, email, host, driver)
        login = None
        try:
            tx.pending = self.registry.new_pending()
            login = driver(self.settings, tx.pending / "home")
            login.authorize()
            with self.lock:
                if self.closed.is_set() or self.transactions.get(nonce) is not tx:
                    raise RuntimeError("transaction closed")
                tx.login = login
            return login
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as err:
            if login is not None:
                login.stop()
            self.discard(nonce, tx)
            tx.cleanup()
            LOG.error("add-account %s start: %s", tx.provider, error_text(err))
            raise RuntimeError("login unavailable") from None
        except BaseException:
            if login is not None:
                login.stop()
            self.discard(nonce, tx)
            tx.cleanup()
            raise

    def lookup(
        self, nonce: str, email: str, host: str, provider: Provider
    ) -> Transaction:
        """Look up an active, unexpired transaction while holding `self.lock`."""
        transaction = self.transactions.get(nonce)
        if (
            transaction is None
            or transaction.email != email
            or transaction.host != host
            or transaction.provider != provider
            or _expired(transaction, time.monotonic())
        ):
            raise ValueError("invalid transaction")
        return transaction

    def _release_transaction(self, transaction: Transaction) -> None:
        transaction.cleanup()
        with self.lock:
            if transaction.starting:
                self.running -= 1
            if self.codex_browser is not None and self.codex_browser[1] is transaction:
                self.codex_browser = None

    def _register(
        self, tx: Transaction, login: LoginProcess, finish: Callable[[], None]
    ) -> dict[str, str]:
        try:
            try:
                finish()
            except (ValueError, RuntimeError):
                return {"result": "failed", "reason": login.failure}
            if tx.provider == "claude":
                restrict_claude_home(login.home)
            phase, email = self.registry.save(
                tx.email, tx.host, login.home, provider=tx.provider
            )
            return _result_for_phase(phase, email)
        except (
            OSError,
            RuntimeError,
            ValueError,
            sqlite3.Error,
            subprocess.SubprocessError,
        ) as err:
            LOG.error("add-account %s finish: %s", tx.provider, error_text(err))
            return {"result": "failed", "reason": "Login failed. Start again."}
        finally:
            self._release_transaction(tx)

    def submit(
        self, nonce: str, email: str, host: str, driver: type[CodeLogin], value: str
    ) -> dict[str, str]:
        """End a started `driver` login with the user's `value` and register it."""
        with self.lock:
            tx = self.lookup(nonce, email, host, driver.provider)
            login = tx.login
            if not isinstance(login, driver):
                raise ValueError("login not started")
            del self.transactions[nonce]
        return self._register(tx, login, lambda: login.submit(value))

    def poll_codex(self, nonce: str, email: str, host: str) -> dict[str, str]:
        """Poll a started Codex device-code login and register it once it exits."""
        with self.lock:
            tx = self.lookup(nonce, email, host, "codex")
            login = tx.login
            if not isinstance(login, CodexLogin):
                raise ValueError("login not started")
            if not login.exited():
                return {"status": "pending"}
            del self.transactions[nonce]
        return self._register(tx, login, login.finish)

    def discard(self, nonce: str, transaction: Transaction) -> None:
        """Claim `nonce`, stop its login process, and release resources."""
        with self.lock:
            if self.transactions.pop(nonce, None) is None:
                return
        if transaction.login is not None:
            transaction.login.stop()
        self._release_transaction(transaction)

    def reap(self) -> None:
        """Discard expired and dead transactions every 2 s until `close()`."""
        while not self.closed.wait(2):
            now = time.monotonic()
            with self.lock:
                expired = [
                    (k, v)
                    for k, v in self.transactions.items()
                    if _expired(v, now) or _dead(v)
                ]
            for nonce, transaction in expired:
                self.discard(nonce, transaction)

    def close(self) -> None:
        """Stop the background reaper and discard all open transactions."""
        self.closed.set()
        self.reaper.join()
        for nonce, transaction in list(self.transactions.items()):
            self.discard(nonce, transaction)
