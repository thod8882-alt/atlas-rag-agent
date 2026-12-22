"""Isolated browser API tests using only fictional documents and local SQLite."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_agent.retrieval.library import Library
from rag_agent.web.feedback import approved_examples, memory_context, register_feedback


class FeedbackTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.store = Library(root / "test.sqlite3", root)
        self.apple = self.store.upload("red.md", b"fruit apple")
        self.store.upload("yellow.md", b"fruit banana")
        self.chat = self.store.save_turn(None, "Apple?", "See yellow.md", ["yellow.md"])
        self.store.save_turn(self.chat, "What fruit?", "See red.md", ["red.md"])
        self.store.save_turn(self.chat, "Who?", "No supporting evidence.", [])
        app = FastAPI()
        register_feedback(app, self.store)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.feedback = {"chat_id": self.chat, "turn": 1, "rating": "down", "correction": "red.md"}

    def save(self, **changes: object) -> str:
        result = self.client.post("/api/feedback", json={**self.feedback, **changes})
        self.assertEqual(result.status_code, 200, result.text)
        return result.json()["id"]

    def approve(self, key: str) -> int:
        return self.client.post(f"/api/feedback/{key}/approve", json={}).status_code

    def test_queue_and_turn_selection(self) -> None:
        result = self.client.get("/api/review").json()
        self.assertEqual([x["reason"] for x in result["items"]],
                         ["No citation", "Close scores", "Unreviewed"])
        key = self.save()
        item = self.client.get("/api/review").json()["items"][0]
        self.assertEqual((item["reason"], item["id"]), ("Awaiting approval", key))
        params = {"chat_id": self.chat, "turn": 1}
        row = self.client.get("/api/review", params=params).json()["items"][0]
        self.assertEqual(row["answer"], "See yellow.md")
        self.assertEqual(row["correction"], "red.md")
        for change in ({"chat_id": "unknown"}, {"turn": 9}, {"turn": 0},
                       {"rating": "bad"}, {"correction": "../other.md"}, {"approved": True}):
            result = self.client.post("/api/feedback", json={**self.feedback, **change})
            self.assertIn(result.status_code, [400, 404, 422])

    def test_only_reviewed_corrections_and_cascade(self) -> None:
        self.assertEqual(self.approve(self.save(correction=None)), 400)
        key = self.save()
        self.assertEqual(approved_examples(self.store), [])
        self.assertEqual(self.approve(key), 200)
        [example] = approved_examples(self.store)
        self.assertEqual((example.question, example.relevant), ("Apple?", frozenset({"red.md"})))
        replacement = self.save(rating="unsure")
        self.assertEqual(self.approve(key), 404)
        self.assertEqual(approved_examples(self.store), [])
        self.assertEqual(self.approve(replacement), 200)
        self.assertEqual(self.client.delete("/api/feedback/" + replacement).status_code, 200)
        self.assertEqual(approved_examples(self.store), [])
        self.assertEqual(self.approve(self.save()), 200)
        self.store.delete_chat(self.chat)
        self.assertEqual(approved_examples(self.store), [])
        self.assertEqual(self.client.get("/api/review").json()["items"], [])

    def test_document_replacement_requires_approval_again(self) -> None:
        key = self.save()
        self.assertEqual(self.approve(key), 200)
        self.store.delete_document(self.apple["id"])
        self.store.upload("red.md", b"changed content")
        self.assertEqual(approved_examples(self.store), [])
        self.assertEqual(self.approve(key), 409)
        self.assertEqual(self.client.get("/api/review").json()["items"][0]["reason"], "Source changed")

    def test_legacy_preview_alias_cannot_replace_an_approved_training_source(self) -> None:
        key = self.save()
        self.assertEqual(self.approve(key), 200)
        self.store.delete_document(self.apple["id"])
        atlas = self.store.data_dir / "Atlas"
        atlas.mkdir()
        (atlas / "red.md").write_text("fruit apple", encoding="utf-8")

        # Historical citations can still be previewed, but the old label no longer exists.
        self.assertEqual(self.store.document_text("red.md"), "fruit apple")
        self.assertEqual(self.client.get("/api/review").json()["items"][0]["reason"], "Source changed")
        self.assertEqual(approved_examples(self.store), [])
        self.assertEqual(self.approve(key), 409)
        updated = self.save(correction="Atlas/red.md")
        self.assertEqual(self.approve(updated), 200)
        self.assertEqual(approved_examples(self.store)[0].relevant, frozenset({"Atlas/red.md"}))

    def test_unreadable_files_are_not_offered_for_corrections(self) -> None:
        (self.store.data_dir / "broken.pdf").write_bytes(b"not a PDF")
        params = {"chat_id": self.chat, "turn": 1}
        choices = self.client.get("/api/review", params=params).json()["choices"]["local"]
        self.assertNotIn("broken.pdf", choices)
        self.assertIn("red.md", choices)

    def test_web_and_conflicting_corrections_never_train(self) -> None:
        web = self.store.save_turn(None, "Agent?", "No answer", [], "web")
        url = self.client.get("/api/review").json()["choices"]["web"][0]
        self.assertEqual(self.approve(self.save(chat_id=web, correction=url)), 400)
        self.assertEqual(self.approve(self.save()), 200)
        other = self.store.save_turn(None, "APPLE!", "Another reply", [])
        self.assertEqual(self.approve(self.save(chat_id=other, correction="yellow.md")), 200)
        self.assertEqual(approved_examples(self.store), [])

    def test_notes_are_scoped_explicit_bounded_and_deletable(self) -> None:
        self.assertEqual(memory_context(self.store, "apple", "local"), [])
        note = {"source": "local", "text": "apple fruit"}
        key = self.client.post("/api/memory", json=note).json()["id"]
        self.assertEqual(self.client.post("/api/memory", json=note).status_code, 409)
        self.assertEqual(self.client.post("/api/memory", json={**note, "text": "x" * 401}).status_code, 422)
        self.assertEqual(memory_context(self.store, "apple", "web"), [])
        with patch("rag_agent.retrieval.search._encode", side_effect=ValueError("No embedding model")):
            self.assertEqual(memory_context(self.store, "apple", "local"), [note["text"]])
            self.assertEqual(memory_context(self.store, "unrelated", "local"), [])
        self.assertEqual(self.client.delete("/api/memory/" + key).status_code, 200)
        self.assertEqual(self.client.get("/api/memory").json(), {"notes": []})
        self.assertEqual(memory_context(self.store, "apple", "local"), [])
        for text in ("pear", "plum", "orange", "chair"):
            self.client.post("/api/memory", json={**note, "text": text})

        def encode(texts: list[str]) -> np.ndarray:
            return np.array([[0, 1] if text == "chair" else [1, 0] for text in texts], dtype=np.float32)

        with patch("rag_agent.retrieval.search._encode", side_effect=encode):
            notes = memory_context(self.store, "fruit", "local")
            self.assertEqual(len(notes), 2)
            self.assertNotIn("chair", notes)
