"""Security regressions for the local web server (Security B lane)."""

import json
import os
import unittest
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_agent.retrieval.library import Library
from rag_agent.web import server


class FakePC:
    """Just enough of PCIndex for the web routes: tickets, status and a controllable ask()."""

    def __init__(self) -> None:
        self.roots: list[Any] = []
        self.status = {"state": "ready", "indexed": 0, "skipped": 0}
        self.stop = Event()
        self.started = Event()
        self.release = Event()
        self.release.set()

    def consume_ticket(self, supplied: str) -> bool:
        return supplied == "t" * 43

    def ask(self, question: str) -> dict[str, Any]:
        self.started.set()
        if not self.release.wait(timeout=10):
            raise TimeoutError("test did not release the PC question")
        return {"answer": "From this PC.", "sources": []}


class WebSecurityTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = Library(root / "test.sqlite3", root)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(server, "trained_ready", return_value=False))
        self.enterContext(patch("rag_agent.ranking.neural.readiness", return_value=(False, False)))
        self.pc = FakePC()

    def client(self, password: str | None = None) -> TestClient:
        env = {"ATLAS_PASSWORD": password} if password else {}
        with patch.dict(os.environ, env):
            app = server.create_app(self.store, pc=self.pc)
        client = self.enterContext(TestClient(app, base_url="http://localhost"))
        if password:
            client.headers["Authorization"] = "Basic " + b64encode(f"atlas:{password}".encode()).decode()
        client.headers["X-CSRF-Token"] = client.get("/api/state").json()["csrf"]
        return client

    def unlock(self, client: TestClient) -> str:
        response = client.post("/api/pc/unlock", json={}, headers={"X-Atlas-Ticket": "t" * 43})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["session"]

    def test_a_slow_pc_question_does_not_block_chat_or_uploads(self) -> None:
        client = self.client()
        session = self.unlock(client)
        self.pc.release.clear()
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(client.post, "/api/pc/ask", json={"question": "Where is my CV?"},
                                  headers={"X-Atlas-PC": session})
            try:
                self.assertTrue(self.pc.started.wait(timeout=10))
                chat = client.post("/api/ask", json={"source": "general", "question": "2 + 2"})
                self.assertEqual(chat.status_code, 200, chat.text)
                # PC questions still run one at a time.
                second = client.post("/api/pc/ask", json={"question": "Another?"},
                                     headers={"X-Atlas-PC": session})
                self.assertEqual(second.status_code, 409)
            finally:
                self.pc.release.set()
            self.assertEqual(pending.result().status_code, 200)

    def test_pc_sessions_expire_and_each_unlock_gets_its_own(self) -> None:
        client = self.client()
        clock = [1000.0]
        with patch.object(server, "monotonic", lambda: clock[0]):
            first = self.unlock(client)
            second = self.unlock(client)
            self.assertNotEqual(first, second)
            for session in (first, second):
                self.assertEqual(client.get("/api/pc/status", headers={"X-Atlas-PC": session}).status_code, 200)
            clock[0] += server.PC_SESSION_SECONDS + 1
            self.assertEqual(client.get("/api/pc/status", headers={"X-Atlas-PC": first}).status_code, 403)

    def test_error_details_never_reveal_absolute_paths(self) -> None:
        client = self.client()
        leaks = ("Cannot read C:\\Users\\someone\\Documents\\cv.md here",
                 "Cannot read /home/someone/notes/cv.md here",
                 "Cannot read \\\\someone-pc\\share\\cv.md here")
        for message in leaks:
            with self.subTest(message=message), \
                    patch.object(self.store, "document_text", side_effect=ValueError(message)):
                response = client.get("/api/source", params={"name": "cv.md"})
                self.assertEqual(response.status_code, 400)
                detail = response.json()["detail"]
                self.assertNotIn("someone", detail)
                self.assertIn("Cannot read", detail)

    def test_streamed_errors_never_reveal_absolute_paths(self) -> None:
        client = self.client()
        with patch.object(server, "answer_question",
                          side_effect=ValueError("Bad file C:\\Users\\someone\\x.md")):
            response = client.post(server.STREAM_PATH, json={"source": "general", "question": "hi"})
        events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        self.assertEqual(events[-1]["stage"], "error")
        self.assertNotIn("someone", events[-1]["detail"])

    def test_isolation_headers_are_sent(self) -> None:
        response = self.client().get("/")
        self.assertEqual(response.headers["Cross-Origin-Opener-Policy"], "same-origin")
        policy = response.headers["Permissions-Policy"]
        for feature in ("camera=()", "microphone=()", "geolocation=()"):
            self.assertIn(feature, policy)

    def test_repeated_wrong_passwords_are_throttled(self) -> None:
        client = self.client(password="correct horse")
        wrong = {"Authorization": "Basic " + b64encode(b"atlas:guess").decode()}
        statuses = [client.get("/api/state", headers=wrong).status_code
                    for _ in range(server.FAILED_SIGNINS_PER_MINUTE)]
        self.assertEqual(set(statuses), {401})
        blocked = client.get("/api/state", headers=wrong)
        self.assertEqual(blocked.status_code, 429)
        self.assertIn("Retry-After", blocked.headers)
        # The health check stays available for the launcher.
        self.assertEqual(client.get("/health").status_code, 200)


if __name__ == "__main__":
    unittest.main()
