import importlib.util
import tempfile
import unittest
from pathlib import Path

from rag_agent.web.demo import PUBLIC_SOURCES

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("atlas_build_bundle", ROOT / "deploy" / "build_bundle.py")
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class BundlePlanTests(unittest.TestCase):
    def test_plan_has_only_allowed_files(self):
        files = bundle.plan()
        self.assertFalse([path for path in files if bundle.denied(path)])
        for path in files:
            self.assertFalse(path.startswith(("tests/", "evals/", "output/", "data/Knowledge/")), path)
            self.assertNotIn("__pycache__", path)
            self.assertFalse(path.endswith((".sqlite3", ".env", ".onnx")), path)
        data = {path for path in files if path.startswith(("data/", "game_guides/"))}
        self.assertEqual(data, set(PUBLIC_SOURCES))
        for needed in ("Dockerfile", "README.md", "start.sh", "rag_agent/web/demo.py",
                       "rag_agent/web/static/index.html", "models/bge-reranker/atlas-threshold.json"):
            self.assertIn(needed, files)

    def test_denied_paths(self):
        for path in (".env", ".env.local", "output/library.sqlite3", "evals/test-v2.json", "x/key.pem",
                     "data/Knowledge/wiki.md", "tests/web/test_demo.py", "notes/app.log", "chats.db"):
            self.assertTrue(bundle.denied(path), path)
        for path in ("rag_agent/web/server.py", "game_guides/minecraft.md", "README.md"):
            self.assertFalse(bundle.denied(path), path)

    def test_secret_scan(self):
        self.assertIn("Google API key", bundle.scan("key = AIza" + "x" * 35))
        self.assertIn("Hugging Face token", bundle.scan("hf_" + "a" * 34))
        self.assertIn("private key", bundle.scan("-----BEGIN RSA PRIVATE KEY-----"))
        self.assertIn("e-mail address", bundle.scan("contact someone@university.edu.au"))
        self.assertIn("Windows user folder", bundle.scan(r"C:\Users\someone\secret"))
        self.assertEqual(bundle.scan("GEMINI_API_KEY is optional; see user@example.com"), [])

    def test_space_readme_front_matter(self):
        text = (ROOT / "deploy" / "space-README.md").read_text(encoding="utf-8")
        head = text.split("---")[1]
        fields = dict(line.split(":", 1) for line in head.strip().splitlines())
        self.assertEqual(fields["sdk"].strip(), "docker")
        self.assertEqual(fields["app_port"].strip(), "7860")
        self.assertLessEqual(len(fields["short_description"].strip()), 60)

    def test_dockerfile_is_non_root_and_demo(self):
        text = (ROOT / "deploy" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("USER user", text)
        self.assertIn("ATLAS_DEMO=1", text)
        self.assertIn("--model bge-m3", text)
        self.assertIn("--model bge-reranker", text)
        self.assertNotIn("qwen", text.lower())
        self.assertIn("HEALTHCHECK", text)


class BundleAssembleTests(unittest.TestCase):
    def test_assemble_copies_exactly_the_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "bundle"
            written = dict(bundle.assemble(target))
            on_disk = {path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file()}
            self.assertEqual(on_disk - {bundle.MARKER}, set(written))
            self.assertNotIn(b"\r\n", (target / "start.sh").read_bytes())
            self.assertTrue((target / "README.md").read_text(encoding="utf-8").startswith("---"))
            bundle.assemble(target)  # Rebuilding over its own output is allowed.

    def test_refuses_foreign_target_and_private_files(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            (target / "keep.txt").write_text("mine", encoding="utf-8")
            with self.assertRaises(ValueError):
                bundle.assemble(target)
            self.assertTrue((target / "keep.txt").is_file())
        problems = bundle.check({"secrets/.env": ".env.example"})
        self.assertTrue(any("not allowed" in problem for problem in problems))


if __name__ == "__main__":
    unittest.main()
