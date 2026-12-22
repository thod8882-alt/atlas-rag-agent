"""Streamed answers, startup warm-up and the installable app shell, offline and in process."""

import json
import os
import re
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from rag_agent.retrieval.library import Library
from rag_agent.web import server
from rag_agent.web.warmup import Warmup


def events(response) -> list[dict]:
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


class AppShellTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = Library(root / "test.sqlite3", root)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(server, "trained_ready", return_value=False))
        self.enterContext(patch("rag_agent.ranking.neural.readiness", return_value=(False, False)))
        self.client = self.enterContext(TestClient(server.create_app(self.store), base_url="http://localhost"))
        self.client.headers["X-CSRF-Token"] = self.client.get("/api/state").json()["csrf"]

    def test_streamed_answer_ends_with_the_same_reply_as_the_json_route(self) -> None:
        response = self.client.post(server.STREAM_PATH, json={"source": "general", "question": "2 + 2"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["content-type"], "application/x-ndjson")
        stream = events(response)
        self.assertEqual(stream[0], {"stage": "working"})
        self.assertEqual(stream[-1]["stage"], "done")
        reply = stream[-1]["result"]
        self.assertEqual(reply["answer"], "2 + 2 = 4")
        # The turn is saved exactly once, like a JSON request.
        self.assertEqual([m["content"] for m in self.store.history(reply["chat_id"])], ["2 + 2", "2 + 2 = 4"])
        self.assertIn("no-store", response.headers["cache-control"])

    def test_pipeline_errors_arrive_as_a_final_error_line_without_internals(self) -> None:
        with patch.object(server, "answer_question", side_effect=ValueError("Add a document first.")):
            stream = events(self.client.post(server.STREAM_PATH, json={"source": "local", "question": "x"}))
        self.assertEqual(stream[-1], {"stage": "error", "status": 400, "detail": "Add a document first."})
        with (patch.object(server, "answer_question", side_effect=RuntimeError(r"C:\secret\key=abc")),
              self.assertLogs("rag_agent.web.server", "ERROR")):
            stream = events(self.client.post(server.STREAM_PATH, json={"source": "local", "question": "x"}))
        self.assertEqual(stream[-1]["status"], 502)
        self.assertNotIn("secret", json.dumps(stream))

    def test_invalid_options_are_rejected_before_streaming_and_free_the_lock(self) -> None:
        bad = {"source": "general", "question": "2 + 2", "trained": True}
        self.assertEqual(self.client.post(server.STREAM_PATH, json=bad).status_code, 400)
        ok = self.client.post(server.STREAM_PATH, json={"source": "general", "question": "2 + 2"})
        self.assertEqual(events(ok)[-1]["stage"], "done")

    def test_a_running_streamed_question_blocks_other_writes_until_it_finishes(self) -> None:
        started, release = threading.Event(), threading.Event()

        def slow(*args, **kwargs):
            started.set()
            release.wait(10)
            return {"answer": "done", "sources": [], "chat_id": "c", "turn": 1}

        with patch.object(server, "answer_question", side_effect=slow):
            result: list = []
            worker = threading.Thread(target=lambda: result.append(self.client.post(
                server.STREAM_PATH, json={"source": "local", "question": "slow"})))
            worker.start()
            self.assertTrue(started.wait(10))
            busy = self.client.post("/api/ask", json={"source": "general", "question": "1 + 1"})
            self.assertEqual(busy.status_code, 409)
            busy_stream = self.client.post(server.STREAM_PATH, json={"source": "general", "question": "1 + 1"})
            self.assertEqual(busy_stream.status_code, 409)
            # Reads never wait for the running question.
            self.assertEqual(self.client.get("/health").status_code, 200)
            self.assertTrue(self.client.get("/api/state").json()["writing"])
            release.set()
            worker.join(10)
        self.assertEqual(events(result[0])[-1]["result"]["answer"], "done")
        self.assertFalse(self.client.get("/api/state").json()["writing"])
        after = self.client.post("/api/ask", json={"source": "general", "question": "1 + 1"})
        self.assertEqual(after.status_code, 200, after.text)

    def test_progress_is_forwarded_when_the_pipeline_reports_stages(self) -> None:
        def staged(*args, progress=None, **kwargs):
            progress("searching")
            progress("answering")
            return {"answer": "ok", "sources": [], "chat_id": "c", "turn": 1}

        with patch.object(server, "answer_question", staged):
            stream = events(self.client.post(server.STREAM_PATH, json={"source": "local", "question": "q"}))
        self.assertEqual([e["stage"] for e in stream], ["working", "searching", "answering", "done"])

    def test_health_and_state_report_warm_up_without_loading_models_in_tests(self) -> None:
        self.assertEqual(self.client.get("/health").json(), {"ok": True, "warm": "off"})
        self.assertEqual(self.client.get("/api/state").json()["warm"], {"state": "off"})

    def test_shell_uses_versioned_assets_that_are_cached_only_when_current(self) -> None:
        page = self.client.get("/")
        self.assertEqual(page.headers["cache-control"], "no-cache")
        versions = server.asset_versions()
        for name, version in versions.items():
            self.assertIn(f'/static/{name}?v={version}"', page.text)
            current = self.client.get(f"/static/{name}", params={"v": version})
            self.assertEqual(current.headers["cache-control"], "public, max-age=31536000, immutable")
            stale = self.client.get(f"/static/{name}", params={"v": "old"})
            self.assertEqual(stale.headers["cache-control"], "no-cache")
        # serve.py identifies Atlas by its title near the top of the page.
        self.assertIn(b"<title>Atlas ", page.content[:1024])
        self.assertEqual(self.client.get("/static/index.html").status_code, 404)

    def test_manifest_icons_and_worker_are_served_with_a_policy_that_allows_them(self) -> None:
        manifest = self.client.get("/manifest.webmanifest")
        self.assertEqual(manifest.headers["content-type"], "application/manifest+json")
        icons = manifest.json()["icons"]
        for icon in icons:
            self.assertEqual(self.client.get(icon["src"]).status_code, 200, icon["src"])
        self.assertTrue({"192x192", "512x512"} <= {icon["sizes"] for icon in icons})
        worker = self.client.get("/sw.js")
        self.assertIn("javascript", worker.headers["content-type"])
        self.assertIn("atlas-shell", worker.text)
        policy = worker.headers["content-security-policy"]
        self.assertIn("manifest-src 'self'", policy)
        self.assertIn("worker-src 'self'", policy)

    def test_worker_caches_only_the_shell_never_api_responses(self) -> None:
        script = (server.STATIC / "sw.js").read_text(encoding="utf-8")
        shell = set(re.findall(r"'(/[^']*)'", script.split("const SHELL", 1)[1].split(";", 1)[0]))
        self.assertTrue(shell)
        self.assertFalse({path for path in shell if path.startswith(("/api", "/health"))})
        self.assertIn("!SHELL.has(url.pathname)", script)
        # Other caches at this origin are neither read nor deleted.
        self.assertNotIn("caches.match", script)
        self.assertIn("name.startsWith(PREFIX)", script)


class WarmingAppTests(unittest.TestCase):
    """A real warm-up that is still running: only document questions wait for it."""

    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = Library(root / "test.sqlite3", root)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(server, "trained_ready", return_value=False))
        self.enterContext(patch("rag_agent.ranking.neural.readiness", return_value=(False, False)))
        self.release = threading.Event()
        self.addCleanup(self.release.set)

        def slow_run(warm: Warmup, *args) -> None:
            self.release.wait(10)
            warm.state = "ready"
            warm.done.set()

        self.enterContext(patch.object(Warmup, "run", slow_run))
        self.client = self.enterContext(TestClient(server.create_app(self.store, warm=True),
                                                   base_url="http://localhost"))
        self.client.headers["X-CSRF-Token"] = self.client.get("/api/state").json()["csrf"]

    def test_chat_and_commands_answer_while_document_models_load(self) -> None:
        self.assertEqual(self.client.get("/health").json()["warm"], "warming")
        chat = events(self.client.post(server.STREAM_PATH, json={"source": "general", "question": "2 + 2"}))
        self.assertEqual([e["stage"] for e in chat], ["working", "done"])
        plain = self.client.post("/api/ask", json={"source": "local", "question": "/help"})
        self.assertEqual(plain.status_code, 200, plain.text)

    def test_a_document_question_reports_warming_then_answers(self) -> None:
        reply = {"answer": "ok", "sources": [], "chat_id": "c", "turn": 1}
        with patch.object(server, "answer_question", return_value=reply):
            threading.Timer(0.3, self.release.set).start()
            stream = events(self.client.post(server.STREAM_PATH, json={"source": "local", "question": "q"}))
        self.assertEqual([e["stage"] for e in stream], ["warming", "working", "done"])
        self.assertEqual(self.client.get("/health").json()["warm"], "ready")


class PasswordShellTests(unittest.TestCase):
    def test_a_password_retires_the_offline_worker(self) -> None:
        with TemporaryDirectory() as root, patch.dict(os.environ, {"ATLAS_PASSWORD": "pw"}, clear=True):
            store = Library(Path(root) / "test.sqlite3", Path(root))
            with TestClient(server.create_app(store), base_url="http://localhost") as client:
                self.assertEqual(client.get("/sw.js").status_code, 401)
                worker = client.get("/sw.js", auth=("atlas", "pw"))
        self.assertIn("unregister()", worker.text)
        self.assertNotIn("atlas-shell-v", worker.text)
        # Only Atlas's own caches are removed.
        self.assertIn("name.startsWith('atlas-shell')", worker.text)


class WarmupTests(unittest.TestCase):
    def test_disabled_warm_up_never_blocks(self) -> None:
        warm = Warmup(False)
        self.assertTrue(warm.wait(0))
        self.assertEqual(warm.snapshot(), {"state": "off"})

    def test_failure_is_reported_and_releases_waiting_questions(self) -> None:
        warm = Warmup(True)
        self.assertFalse(warm.wait(0))
        store = Mock(documents=Mock(side_effect=OSError("disk")))
        with self.assertLogs("rag_agent.web.warmup", "ERROR"):
            warm.run(store, "local-tfidf")
        self.assertTrue(warm.wait(0))
        self.assertEqual(warm.snapshot()["state"], "failed")

    def test_warm_up_builds_the_default_index_and_reports_ready(self) -> None:
        with TemporaryDirectory() as root:
            (Path(root) / "notes.md").write_text("# Apples\nApples are red fruit.", encoding="utf-8")
            store = Library(Path(root) / "test.sqlite3", Path(root))
            warm = Warmup(True)
            with patch("rag_agent.retrieval.cross_encoder.enabled", return_value=False):
                warm.run(store, "local-tfidf")
            self.assertEqual(warm.snapshot()["state"], "ready")
            self.assertTrue((Path(root) / "test.local.npz").exists())

    def test_an_index_for_a_library_that_changed_during_warm_up_is_not_kept(self) -> None:
        with TemporaryDirectory() as root:
            note = Path(root) / "notes.md"
            note.write_text("# Apples\nApples are red fruit.", encoding="utf-8")
            store = Library(Path(root) / "test.sqlite3", Path(root))
            before = store.documents()
            note.write_text("# Pears\nPears are green fruit.", encoding="utf-8")
            after = store.documents()
            warm = Warmup(True)
            # The build sees the old library; the check afterwards sees it changed (a deletion).
            with (patch.object(store, "documents", side_effect=[before, after]),
                  patch("rag_agent.retrieval.cross_encoder.enabled", return_value=False)):
                warm.run(store, "local-tfidf")
            self.assertEqual(warm.snapshot()["state"], "ready")
            self.assertFalse((Path(root) / "test.local.npz").exists())


if __name__ == "__main__":
    unittest.main()
