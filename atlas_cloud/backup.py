"""Create verified SQLite snapshots and restore a snapshot to a fresh offline path."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import stat
import tempfile
import time
from contextlib import closing
from pathlib import Path

_JOURNALS = ("-wal", "-shm", "-journal")
_CORE = {
    "orgs",
    "users",
    "sessions",
    "api_keys",
    "documents",
    "agents",
    "chats",
    "turns",
    "audit",
    "subscriptions",
    "credit_events",
    "usage_ledger",
    "compute_nodes",
    "compute_jobs",
}


def _path(path: Path) -> Path:
    """Reject symlinks, Windows junctions and other reparse points before resolving."""
    path = Path(path).absolute()
    if path.drive.startswith("\\\\"):
        raise ValueError("Use a local filesystem for snapshot operations.")
    for component in (*path.parents, path):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        ):
            raise ValueError("Use ordinary local paths without symlinks or reparse points.")
    return path.resolve()


def _adjacent(path: Path, suffix: str) -> Path:
    return _path(path.with_name(path.name + suffix))


def _input(path: Path, *, online: bool) -> Path:
    path = _path(path)
    if not path.is_file():
        raise ValueError("The source must be an existing regular database file.")
    for suffix in _JOURNALS:
        related = _adjacent(path, suffix)
        if related.exists() and (not online or not related.is_file()):
            raise ValueError("A snapshot must be a standalone database without an active journal.")
    return path


def _output(path: Path) -> Path:
    path = _path(path)
    if not path.parent.is_dir():
        raise ValueError("Prepare an access-controlled destination directory first.")
    if path.exists() or any(_adjacent(path, s).exists() for s in (*_JOURNALS, ".sha256")):
        raise FileExistsError("Choose a new destination without an existing file, journal or digest.")
    return path


def _read_only(path: Path, *, immutable=False) -> sqlite3.Connection:
    uri = path.as_uri() + "?mode=ro" + ("&immutable=1" if immutable else "")
    db = sqlite3.connect(uri, uri=True, timeout=10)
    db.execute("PRAGMA trusted_schema=OFF")
    return db


def _identity(db: sqlite3.Connection) -> None:
    if (
        db.execute("PRAGMA application_id").fetchone()[0] != 0x41544C43
        or db.execute("PRAGMA user_version").fetchone()[0] != 1
    ):
        raise ValueError("Unrecognised Atlas Cloud database or unsupported schema version.")
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    if not _CORE.issubset(tables):
        raise ValueError("The database is missing required Atlas Cloud tables.")


def _verify(snapshot: Path, expected: str | None = None) -> str:
    _input(snapshot, online=False)
    with snapshot.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("Snapshot digest mismatch.")
    with closing(_read_only(snapshot, immutable=True)) as db:
        _identity(db)
        if db.execute("PRAGMA integrity_check(1)").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed.")
        if db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("Database contains broken foreign keys.")
    return digest


def _publish(staged: Path, target: Path) -> None:
    with staged.open("rb+") as stream:
        os.fsync(stream.fileno())
    # Both operations below fail if the destination was claimed since preflight.
    if os.name == "nt":
        os.rename(staged, target)
    else:
        staged.chmod(0o600)
        os.link(staged, target)


def backup(source: Path, target: Path) -> str:
    """Copy committed data with SQLite's online backup API. Return the SHA-256 digest."""
    source = _input(source, online=True)
    target = _output(target)
    deadline = time.monotonic() + 300

    def progress(status, remaining, total):
        if time.monotonic() > deadline:
            raise TimeoutError("Backup timed out. Retry during a quiet period.")

    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".atlas-backup-") as scratch:
        staged = Path(scratch) / "snapshot.db"
        with closing(_read_only(source)) as original, closing(sqlite3.connect(staged)) as copy:
            _identity(original)
            original.backup(copy, pages=256, progress=progress, sleep=0.05)
        digest = _verify(staged)
        marker = Path(scratch) / "digest"
        marker.write_bytes((digest + "\n").encode("ascii"))
        _publish(marker, _adjacent(target, ".sha256"))
        _publish(staged, target)
        return digest


def restore(source: Path, target: Path) -> str:
    """Verify a snapshot and publish it under a new path. Never replace a running database."""
    source = _input(source, online=False)
    target = _output(target)
    marker = _adjacent(source, ".sha256")
    if not marker.is_file():
        raise ValueError("Missing snapshot digest.")
    with marker.open("rb") as stream:
        expected = stream.read(67)
    if not re.fullmatch(rb"[a-f0-9]{64}(?:\r?\n)?", expected):
        raise ValueError("Invalid snapshot digest.")
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".atlas-restore-") as scratch:
        staged = Path(scratch) / "snapshot.db"
        shutil.copyfile(source, staged)
        digest = _verify(staged, expected.decode("ascii").strip())
        _publish(staged, target)
        return digest
