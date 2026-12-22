"""Staged container builds only receive reviewed files."""

from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch

from deploy.cloud import stage


class StageTests(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.build = self.folder / "stage"
        self.enterContext(patch.object(stage, "PACKAGES", {}))
        self.enterContext(patch.object(stage, "STATIC", ""))
        self.enterContext(patch.object(stage, "FIXED", ("cloud.py",)))
        (self.folder / "deploy/cloud").mkdir(parents=True)
        (self.folder / "deploy/cloud/Dockerfile").write_bytes(b"FROM scratch")
        (self.folder / "deploy/cloud/logging.json").write_bytes(b"{}")
        (self.folder / "cloud.py").write_bytes(b"pass")
        (self.folder / "cloud.db").write_bytes(b"private")
        (self.folder / ".env").write_bytes(b"private")

    def test_private_files_are_excluded_and_unexpected_additions_preserved(self):
        digest = stage.stage(self.folder, self.build, check=False)
        self.assertEqual(stage.stage(self.folder, self.build, check=True), digest)
        self.assertEqual(
            {file.name for file in self.build.iterdir()},
            {"Dockerfile", "logging.json", "cloud.py", ".dockerignore", stage.MARKER},
        )
        self.assertEqual((self.build / ".dockerignore").read_text().splitlines()[0], "**")
        extra = self.build / "late.db"
        extra.write_bytes(b"keep")
        with self.assertRaises(ValueError):
            stage.stage(self.folder, self.build, check=False)
        self.assertEqual(extra.read_bytes(), b"keep")

    def test_reject_stale_contents_and_accidental_credentials(self):
        stage.stage(self.folder, self.build, check=False)
        (self.build / "cloud.py").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Stale"):
            stage.stage(self.folder, self.build, check=True)
        (self.folder / "cloud.py").write_bytes(b"atlas_node_" + b"x" * 43)
        with self.assertRaisesRegex(ValueError, "credentials"):
            stage.stage(self.folder, self.build, check=False)
        self.assertEqual((self.build / "cloud.py").read_bytes(), b"changed")
