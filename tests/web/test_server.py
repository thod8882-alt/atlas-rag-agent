"""Exercise the local API in process with a temporary, offline library."""

import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_agent.retrieval.library import Library
from rag_agent.web import server


class ServerTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = Library(root / "test.sqlite3", root)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(server, "trained_ready", return_value=False))
        self.enterContext(patch("rag_agent.ranking.neural.readiness", return_value=(False, False)))
        self.client = self.enterContext(TestClient(server.create_app(self.store), base_url="http://localhost"))
        self.client.headers["X-CSRF-Token"] = self.client.get("/api/state").json()["csrf"]

    def test_incompatible_search_options_never_start_a_chat(self) -> None:
        for options in ({"trained": False}, {"trained": True}, {"ranking": "advanced"}):
            with self.subTest(options=options):
                request = {"source": "general", "question": "2 + 2", **options}
                response = self.client.post("/api/ask", json=request)
                self.assertEqual(response.status_code, 400)
        self.assertEqual(self.store.list_chats(), [])

    def test_conflicting_search_modes_do_not_count_as_questions(self) -> None:
        with patch.object(server, "ASKS_PER_MINUTE", 1):
            invalid = {"source": "local", "question": "Find apples", "trained": False, "ranking": "neural"}
            self.assertEqual(self.client.post("/api/ask", json=invalid).status_code, 400)
            valid = self.client.post("/api/ask", json={"source": "general", "question": "2 + 2"})
            self.assertEqual(valid.status_code, 200, valid.text)
            self.assertEqual(valid.json()["answer"], "2 + 2 = 4")

    def test_feedback_turn_numbers_follow_saved_order_across_writers(self) -> None:
        first = self.client.post("/api/ask", json={"source": "general", "question": "/help"}).json()
        chat_id = first["chat_id"]
        # A second process can save to the same library outside the web app's write lock.
        history = self.store.history
        ready = Barrier(2, timeout=10)

        def simultaneous_history(key: str) -> list[dict]:
            messages = history(key)
            ready.wait()
            return messages

        with patch.object(self.store, "history", simultaneous_history), ThreadPoolExecutor(1) as pool:
            other = pool.submit(server.answer_question, self.store, "3 * 4", "general", chat_id)
            newest = self.client.post("/api/ask", json={
                "source": "general", "chat_id": chat_id, "question": "5 + 6",
            }).json()
            answers = [first, newest, other.result()]

        self.assertCountEqual([reply.get("turn") for reply in answers], [1, 2, 3])
        for reply in answers:
            params = {"chat_id": chat_id, "turn": reply["turn"]}
            [review] = self.client.get("/api/review", params=params).json()["items"]
            self.assertEqual(review["answer"], reply["answer"])
