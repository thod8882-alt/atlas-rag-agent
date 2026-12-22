"""Recovery drills use disposable databases only."""

import hashlib
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from atlas_cloud import compute, economics
from atlas_cloud.backup import backup, restore
from atlas_cloud.db import Database


class RecoveryTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.live = self.root / "active.db"
        self.image = self.root / "snapshot.db"
        self.digest = self.root / "snapshot.db.sha256"
        self.recovered = self.root / "restored.db"
        self.db = Database(self.live)
        self.db.migrate(economics.SCHEMA, compute.SCHEMA)

    def test_cli_restore_produces_a_usable_full_database(self):
        cli = Path(__file__).resolve().parents[2] / "cloud.py"
        source = self.root / "new cloud #1.db"
        commands = (
            (source, "migrate"),
            (source, "backup", self.image),
            (self.recovered, "restore", self.image),
        )
        for command in commands:
            outcome = subprocess.run(
                [sys.executable, "-B", str(cli), "--db", *map(str, command)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(outcome.returncode, 0, outcome.stderr)
        with Database(self.recovered)() as recovered:
            self.assertEqual(recovered.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            self.assertEqual(economics.overview(recovered)["active_organisations"], 0)
            self.assertEqual(recovered.execute("SELECT COUNT(*) FROM compute_nodes").fetchone()[0], 0)

    def test_partial_platform_schema_is_rejected(self):
        with self.db() as conn:
            conn.execute("DROP TABLE usage_ledger")
        with self.assertRaisesRegex(ValueError, "missing required"):
            backup(self.live, self.image)
        self.assertFalse(self.image.exists())

    def test_online_backup_includes_committed_wal_but_excludes_open_transaction(self):
        with closing(self.db.connect()) as writer:
            writer.execute("PRAGMA wal_autocheckpoint=0")
            writer.execute("INSERT INTO orgs(id,name,created) VALUES('a','Alpha',1)")
            economics.subscribe(writer, "a")
            economics.record(writer, "a", request_id="once", kind="ask", input_tokens=90)
            writer.execute("BEGIN IMMEDIATE")
            writer.execute("INSERT INTO orgs(id,name,created) VALUES('b','Beta',2)")
            self.assertTrue((self.root / "active.db-wal").exists())
            digest = backup(self.live, self.image)
            writer.commit()
            self.assertEqual(writer.execute("SELECT COUNT(*) FROM orgs").fetchone()[0], 2)
        self.assertEqual(digest, hashlib.sha256(self.image.read_bytes()).hexdigest())
        self.assertEqual(digest, self.digest.read_text().strip())
        self.assertEqual(restore(self.image, self.recovered), digest)
        self.assertEqual(self.image.read_bytes(), self.recovered.read_bytes())
        if os.name == "posix":
            self.assertEqual(self.recovered.stat().st_mode & 0o077, 0)
        with Database(self.recovered)() as restored:
            self.assertEqual(restored.execute("SELECT COUNT(*) FROM orgs").fetchone()[0], 1)
            self.assertEqual(economics.summary(restored, "a")["input_tokens"], 90)
            economics.record(restored, "a", request_id="next", kind="agent")
            self.assertEqual(economics.summary(restored, "a")["requests"], 2)

    def test_digest_is_mandatory_and_damaged_images_are_not_published(self):
        backup(self.live, self.image)
        self.digest.unlink()
        with self.assertRaises((ValueError, OSError)):
            restore(self.image, self.recovered)
        self.digest.write_text("0" * 64)
        with patch("atlas_cloud.backup._read_only") as reader:
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                restore(self.image, self.recovered)
            reader.assert_not_called()
        self.image.write_bytes(b"not a database")
        self.digest.write_text(hashlib.sha256(self.image.read_bytes()).hexdigest())
        with self.assertRaises((ValueError, sqlite3.Error)):
            restore(self.image, self.recovered)
        self.assertFalse(self.recovered.exists())

    def test_no_clobber_including_journal_sidecars(self):
        existing = b"keep this"
        self.digest.write_bytes(existing)
        with self.assertRaises((ValueError, OSError)):
            backup(self.live, self.image)
        self.assertFalse(self.image.exists())
        self.assertEqual(self.digest.read_bytes(), existing)
        self.digest.unlink()
        backup(self.live, self.image)
        before = self.image.read_bytes()
        with self.assertRaises((ValueError, OSError)):
            backup(self.live, self.image)
        self.assertEqual(self.image.read_bytes(), before)
        for suffix in ("", "-wal", "-shm", "-journal"):
            file = Path(str(self.recovered) + suffix)
            file.write_bytes(existing)
            with self.assertRaises((ValueError, OSError)):
                restore(self.image, self.recovered)
            self.assertEqual(file.read_bytes(), existing)
            file.unlink()

    def test_bad_schema_and_fk_violation_rejected(self):
        with closing(sqlite3.connect(self.live)) as db:
            db.execute("PRAGMA user_version=2")
            with self.assertRaises(ValueError):
                backup(self.live, self.image)
            db.execute("PRAGMA user_version=1")
            db.execute("PRAGMA foreign_keys=OFF")
            db.execute("INSERT INTO documents VALUES ('orphan','absent','kb','test','test',4,1)")
            db.commit()
            with self.assertRaises(ValueError):
                backup(self.live, self.image)
        self.assertFalse(self.image.exists())
        self.assertFalse(self.digest.exists())

    def test_rejects_symbolic_source_target_and_parent(self):
        link = self.root / "redirect"
        alias = self.root / "alias"
        try:
            link.symlink_to(self.live)
            alias.symlink_to(self.root, target_is_directory=True)
        except (NotImplementedError, OSError):
            # Standard Windows accounts can lack symbolic-link creation rights.
            # Exercise the actual guard against the lstat flags a junction returns.
            original = Path.lstat

            def lstat(path):
                if path in (link, alias):
                    return SimpleNamespace(
                        st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT
                    )
                return original(path)

            self.enterContext(patch.object(Path, "lstat", lstat))
        with self.assertRaises((ValueError, OSError)):
            backup(link, self.image)
        with self.assertRaises((ValueError, OSError)):
            backup(self.live, alias / self.image.name)
        with self.assertRaises((ValueError, OSError)):
            backup(self.live, link)
        self.assertFalse(self.image.exists())
        backup(self.live, self.image)
        with self.assertRaises((ValueError, OSError)):
            restore(self.image, link)
        with self.assertRaises((ValueError, OSError)):
            restore(alias / self.image.name, self.recovered)
        self.assertFalse(self.recovered.exists())
