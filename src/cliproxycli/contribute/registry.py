"""Durable private audit and serialized, recoverable CLIProxyCLI registration."""

from __future__ import annotations

import fcntl
import http.client
import os
import shutil
import sqlite3
import tempfile
import time
import tomllib
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from cliproxycli.config import AccountConfig, Config, load_config, parse_config
from cliproxycli.contribute.common import (
    LOG,
    AccountIdentity,
    ContributionPhase,
    account_id,
    account_stanza,
    error_text,
    expandable_accounts,
    private_dir,
)
from cliproxycli.contribute.handlers import PROVIDER_HANDLERS, ProviderHandler
from cliproxycli.files import atomic_write_bytes
from cliproxycli.model import Provider
from cliproxycli.providers.base import run_lock


@dataclass(frozen=True, slots=True)
class _RecordEntry:
    gate_email: str
    site_host: str
    pool_id: str
    phase: ContributionPhase
    identity: AccountIdentity
    home: Path


class Registry:
    """Write-only account registry backed by SQLite audit and atomic TOML updates."""

    def __init__(
        self,
        config: Path,
        state: Path,
        reload_pool: Callable[[], None],
        *,
        refresh_account: Callable[[str], None] | None = None,
        validate_config: Callable[[Config], None] | None = None,
    ) -> None:
        self.config = config
        self.state = state
        self.reload_pool = reload_pool
        self.refresh_account = refresh_account
        self.validate_config = validate_config
        private_dir(state)
        self.accounts = state / "accounts"
        private_dir(self.accounts)
        self.database = state / "contributions.sqlite"
        with self._db() as db:
            db.execute("pragma journal_mode=wal")
            db.execute(
                "create table if not exists contributions ("
                "record_id integer primary key, "
                "pool_id text not null, "
                "time_utc real not null, "
                "site_host text not null, "
                "gate_email text not null, "
                "account_email text not null, "
                "account_uuid text not null, "
                "plan_tier text not null, "
                "phase text not null, "
                "provider text not null)"
            )
            columns = [row[1] for row in db.execute("pragma table_info(contributions)")]
            if "home" not in columns:
                db.execute(
                    "alter table contributions add column home text not null default ''"
                )
        self.database.chmod(0o600)

    @contextmanager
    def _db(self) -> Generator[sqlite3.Connection, None, None]:
        conn = sqlite3.connect(self.database)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def set_phase(self, record_id: int, phase: ContributionPhase) -> None:
        """Record `phase` for contribution `record_id`."""
        with self._db() as db:
            db.execute(
                "update contributions set phase=? where record_id=?",
                (phase, record_id),
            )

    @contextmanager
    def locked(self) -> Generator[None, None, None]:
        """Serialize saves and recovery for a shared config."""
        with open(str(self.config) + ".contribute.lock", "a") as lock_file:
            os.fchmod(lock_file.fileno(), 0o600)
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            yield

    def new_pending(self) -> Path:
        """Create a private directory for one unfinished login."""
        return Path(tempfile.mkdtemp(prefix=".pending-", dir=self.accounts))

    def _config(self) -> Config:
        cfg = load_config(self.config)
        if self.validate_config is not None:
            self.validate_config(cfg)
        return cfg

    def save(
        self,
        email: str,
        host: str,
        home: Path,
        provider: Provider = "claude",
    ) -> tuple[ContributionPhase, str]:
        """Save a new pending login or adopt it as a re-login into an existing home."""
        handler = PROVIDER_HANDLERS[provider]
        if (
            home.name != "home"
            or home.parent.parent != self.accounts
            or not home.parent.name.startswith(".pending-")
            or home.parent.is_symlink()
            or home.is_symlink()
        ):
            raise ValueError("login must be pending")
        identity = handler.read_identity(home)
        metadata_error = None
        with self.locked():
            cfg = self._config()
            existing = self._find_existing(cfg, handler, identity)
            if existing is not None:
                pool_id = existing.spec.id
                target = Path(existing.home)
                if target.is_symlink():
                    raise ValueError("symlink directory")
                entry = _RecordEntry(
                    email, host, pool_id, "relogin-adopting", identity, target.resolve()
                )
                record_id, metadata_error = self._save_relogin_locked(
                    handler, entry, home
                )
            else:
                used = self._reserved_ids(cfg, handler.provider)
                pool_id = account_id(identity.name_seed, used, self.accounts)
                target = self.accounts.resolve() / pool_id / "home"
                entry = _RecordEntry(email, host, pool_id, "saved", identity, target)
                handler.clean_home(home)
                stage = home.parent
                try:
                    record_id = self._insert_record_locked(entry)
                    stage.rename(self.accounts / pool_id)
                except Exception:
                    shutil.rmtree(stage, ignore_errors=True)
                    raise
                self.append(pool_id, provider)
                self.set_phase(record_id, "configured")
        phase = self._notify(record_id, pool_id if existing is not None else None)
        if metadata_error is not None:
            raise metadata_error
        return phase, identity.account_email or pool_id

    def _save_relogin_locked(
        self, handler: ProviderHandler, entry: _RecordEntry, home: Path
    ) -> tuple[int, OSError | None]:
        target = entry.home
        with run_lock(str(target)):
            files = handler.prepare(target, home)
            private_dir(target)
            record_id = self._insert_record_locked(entry)
            atomic_write_bytes(*files.credentials, fsync=True)
            self.set_phase(record_id, "relogin-pending")
            if files.metadata:
                try:
                    atomic_write_bytes(*files.metadata, fsync=True)
                except OSError as err:
                    return record_id, err
        return record_id, None

    def _reserved_ids(self, cfg: Config, provider: Provider) -> list[str]:
        used = [a.spec.id for a in cfg.accounts]
        used.extend(
            a.spec.slug
            for a in cfg.accounts
            if a.spec.provider == provider and a.spec.slug
        )
        used.extend(cfg.email_slugs.values())
        return used

    def _find_existing(
        self, cfg: Config, handler: ProviderHandler, identity: AccountIdentity
    ) -> AccountConfig | None:
        """Return the configured account of `identity`, or None for a new login.

        A home without a readable login is identified by its audit history, if no
        other home has the login. History that has the account's ID but another home
        proves neither case, so it raises.
        """
        lost = []
        for account in cfg.accounts:
            if account.spec.provider != handler.provider:
                continue
            existing = handler.read_home_uuid(account.home)
            if not existing:
                lost.append(account)
            elif existing == identity.account_uuid:
                return account
        unconfirmed = None
        with self._db() as db:
            for account in lost:
                # Rows without a home predate the column; new accounts got this one.
                row = db.execute(
                    "select account_uuid, account_email, ? = case home when '' "
                    "then ? || '/' || pool_id || '/home' else home end "
                    "as same_home from contributions "
                    "where (same_home or pool_id=?) and provider=? "
                    "and phase not in ('relogin-adopting', 'failed') "
                    "order by same_home desc, record_id desc limit 1",
                    (
                        os.path.realpath(account.home),
                        os.path.realpath(self.accounts),
                        account.spec.id,
                        handler.provider,
                    ),
                ).fetchone()
                if row is None:
                    continue
                *who, same_home = row
                if identity.recorded_uuid(*who) == identity.account_uuid:
                    if same_home:
                        return account
                    unconfirmed = account.spec.id
        if unconfirmed is not None:
            raise ValueError(
                f"account {unconfirmed} may be this login, but its home has no "
                "readable login and is not the recorded home"
            )
        return None

    def _insert_record_locked(self, entry: _RecordEntry) -> int:
        with self._db() as db:
            cursor = db.execute(
                "insert into contributions ("
                "pool_id, time_utc, site_host, gate_email, account_email, "
                "account_uuid, plan_tier, phase, provider, home"
                ") values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.pool_id,
                    time.time(),
                    entry.site_host,
                    entry.gate_email,
                    entry.identity.account_email,
                    entry.identity.account_uuid,
                    entry.identity.plan_tier,
                    entry.phase,
                    entry.identity.provider,
                    str(entry.home),
                ),
            )
            record_id = cursor.lastrowid
        assert record_id is not None
        return record_id

    def recover(self) -> None:
        """Discard unfinished logins, then notify the daemon of committed ones."""
        with self.locked(), self._db() as db:
            homes = [Path(os.path.realpath(a.home)) for a in self._config().accounts]
            for stage in self.accounts.glob(".pending-*"):
                self._discard(stage, homes)
            for record_id, pool_id in db.execute(
                "select record_id, pool_id from contributions where phase='saved'"
            ).fetchall():
                stage = self.accounts / pool_id
                committed = (stage / "home").resolve() in homes
                if not committed:
                    self._discard(stage, homes)
                db.execute(
                    "update contributions set phase=? where record_id=?",
                    ("configured" if committed else "failed", record_id),
                )
            db.execute(
                "update contributions set phase='failed' where phase='relogin-adopting'"
            )
            unsent = db.execute(
                "select record_id, case when phase in "
                "('relogin-pending', 'refresh-failed') then pool_id end "
                "from contributions where phase in ('configured', 'restart-failed', "
                "'relogin-pending', 'refresh-failed') order by record_id"
            ).fetchall()
        for record_id, pool_id in unsent:
            self._notify(record_id, pool_id)

    def _discard(self, stage: Path, homes: list[Path]) -> None:
        root = stage.resolve()
        if not any(h.is_relative_to(root) or root.is_relative_to(h) for h in homes):
            shutil.rmtree(stage, ignore_errors=True)

    def _notify(self, record_id: int, pool_id: str | None = None) -> ContributionPhase:
        phase: ContributionPhase = "active" if pool_id is None else "relogin"
        try:
            if pool_id is None:
                self.reload_pool()
            elif self.refresh_account is not None:
                self.refresh_account(pool_id)
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as err:
            phase = "restart-failed" if pool_id is None else "refresh-failed"
            LOG.error("%s for record %d: %s", phase, record_id, error_text(err))
        self.set_phase(record_id, phase)
        return phase

    def append(self, pool_id: str, provider: Provider) -> None:
        """Atomically append one validated `[[accounts]]` stanza to `config.toml`."""
        original = self.config.read_bytes()
        updated = expandable_accounts(original)
        home = self.state / "accounts" / pool_id / "home"
        extra = account_stanza(pool_id, provider, home)
        rendered = updated + extra
        parse_config(tomllib.loads(rendered.decode("utf-8")))
        if self.config.is_symlink() or self.config.read_bytes() != original:
            raise RuntimeError("config changed")
        atomic_write_bytes(self.state / "config-before.toml", original, fsync=True)
        atomic_write_bytes(self.config, rendered, fsync=True)
