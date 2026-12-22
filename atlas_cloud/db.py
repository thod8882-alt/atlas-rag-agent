"""The cloud database is deliberately separate from the personal Atlas library."""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import uuid4

SCHEMA = """
CREATE TABLE IF NOT EXISTS orgs(
 id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE, created INTEGER NOT NULL,
 status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','suspended')),
 provider TEXT NOT NULL DEFAULT 'auto', context_limit INTEGER NOT NULL DEFAULT 4000);
CREATE TABLE IF NOT EXISTS users(
 id TEXT PRIMARY KEY, org_id TEXT REFERENCES orgs ON DELETE CASCADE, email TEXT NOT NULL COLLATE NOCASE UNIQUE,
 password TEXT NOT NULL, role TEXT NOT NULL, created INTEGER NOT NULL,
 CHECK((org_id IS NULL AND role='owner') OR (org_id IS NOT NULL AND role IN ('admin','member'))),
 UNIQUE(org_id,id));
CREATE UNIQUE INDEX IF NOT EXISTS one_owner ON users(role) WHERE role='owner';
CREATE TABLE IF NOT EXISTS sessions(
 token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users ON DELETE CASCADE,
 csrf TEXT NOT NULL, expires INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS api_keys(
 id TEXT PRIMARY KEY, org_id TEXT NOT NULL REFERENCES orgs ON DELETE CASCADE, name TEXT NOT NULL,
 token_hash TEXT NOT NULL UNIQUE, prefix TEXT NOT NULL, created INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS documents(
 id TEXT PRIMARY KEY, org_id TEXT NOT NULL REFERENCES orgs ON DELETE CASCADE, kb TEXT NOT NULL,
 name TEXT NOT NULL, body TEXT NOT NULL, bytes INTEGER NOT NULL, created INTEGER NOT NULL,
 UNIQUE(org_id,kb,name));
CREATE TABLE IF NOT EXISTS agents(
 id TEXT PRIMARY KEY, org_id TEXT NOT NULL REFERENCES orgs ON DELETE CASCADE,
 name TEXT NOT NULL, workflow TEXT NOT NULL, kb TEXT NOT NULL, created INTEGER NOT NULL,
 UNIQUE(org_id,id), UNIQUE(org_id,name));
CREATE TABLE IF NOT EXISTS chats(
 id TEXT PRIMARY KEY, org_id TEXT NOT NULL REFERENCES orgs ON DELETE CASCADE,
 actor TEXT NOT NULL, title TEXT NOT NULL, kb TEXT NOT NULL, agent_id TEXT,
 provider TEXT NOT NULL, created INTEGER NOT NULL, UNIQUE(org_id,id));
CREATE INDEX IF NOT EXISTS chats_actor ON chats(org_id,actor,created);
CREATE TABLE IF NOT EXISTS turns(
 seq INTEGER PRIMARY KEY, org_id TEXT NOT NULL, chat_id TEXT NOT NULL,
 question TEXT NOT NULL, answer TEXT NOT NULL, sources TEXT NOT NULL, request_id TEXT NOT NULL UNIQUE,
 provider TEXT NOT NULL, created INTEGER NOT NULL,
 FOREIGN KEY(org_id,chat_id) REFERENCES chats(org_id,id) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS turn_history ON turns(org_id,chat_id,seq);
CREATE TABLE IF NOT EXISTS audit(
 id INTEGER PRIMARY KEY, org_id TEXT REFERENCES orgs ON DELETE CASCADE, actor TEXT,
 action TEXT NOT NULL, at INTEGER NOT NULL, incident INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS org_audit ON audit(org_id,id);
"""


def uid() -> str:
    return uuid4().hex


def now() -> int:
    return int(time.time())


def audit(db, actor: dict | None, action: str, *, incident=False, org_id=None):
    actor = actor or {}
    db.execute(
        "INSERT INTO audit(org_id,actor,action,at,incident) VALUES(?,?,?,?,?)",
        (org_id or actor.get("org_id"), actor.get("id"), action, now(), int(incident)),
    )


def rows(db, query, params=()):
    return [dict(row) for row in db.execute(query, params)]


class Database:
    def __init__(self, path: Path):
        self._check = ContextVar("cloud_transaction_check", default=None)
        self.path = path.resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA secure_delete=ON")
        return connection

    @contextmanager
    def guarded(self, check):
        """The HTTP request context propagates into FastAPI's worker threads."""
        token = self._check.set(check)
        try:
            yield
        finally:
            self._check.reset(token)

    @contextmanager
    def __call__(self):
        db = self.connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            if check := self._check.get():
                check(db)
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def migrate(self, *parts: str):
        """Apply the initial schema as one migration. Reject foreign or newer files."""
        db = self.connect()
        try:
            identity = db.execute("PRAGMA application_id").fetchone()[0]
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if (identity, version) == (0x41544C43, 1):
                # v1 extensions are additive only. Reapply their idempotent DDL in one transaction.
                if parts:
                    db.executescript("BEGIN IMMEDIATE;\n" + "\n".join(parts) + "\nCOMMIT;")
                return
            if identity or version or db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                raise RuntimeError(
                    "Refusing to migrate a foreign database or unsupported Atlas Cloud version."
                )
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                "BEGIN IMMEDIATE;\n"
                + SCHEMA
                + "\n"
                + "\n".join(parts)
                + "\nPRAGMA application_id=0x41544C43;\nPRAGMA user_version=1;\nCOMMIT;"
            )
        finally:
            db.close()
