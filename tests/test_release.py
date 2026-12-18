"""Model release boundaries and isolated browser interactions."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_agent.config import DATA_DIR
from rag_agent.retrieval.library import Library
from rag_agent.ranking.benchmark_data import load_benchmark
from rag_agent.ranking.experiments import augment
from rag_agent.ranking.neural import (
    BUNDLED,
    active_checkpoint,
    file_for,
    make_checkpoint,
    read_checkpoint,
    readiness,
    select,
)
from rag_agent.ranking.ranker import save_json
from rag_agent.tools.calculator import calculate, derive_duration
from rag_agent.web import server


class ReleaseTests(TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.library = Library(self.root / "test.sqlite3", DATA_DIR)

    def test_version_validation_and_rollback(self) -> None:
        current = read_checkpoint(BUNDLED)

        def candidate(metrics: dict[str, Any]) -> str:
            item = make_checkpoint(current["model"], metrics, 3, current["benchmark"], 43)
            save_json(file_for(item["version"], self.root), item)
            return str(item["version"])

        version = candidate(current["validation"])
        select(version, self.root)
        self.assertEqual(active_checkpoint(self.root)["version"], version)
        failing = candidate({**current["validation"], "recall": 0.02})
        with self.assertRaises(ValueError):
            select(failing, self.root)
        self.assertEqual(active_checkpoint(self.root)["version"], version)
        self.assertEqual(select("", self.root, rollback=True), current["version"])
        with self.assertRaises(ValueError):
            file_for("../../secret", self.root)

    def test_reject_modified_weights(self) -> None:
        spec = read_checkpoint(BUNDLED)
        spec["model"]["threshold"] = -1
        f = self.root / "tampered.json"
        save_json(f, spec)
        with self.assertRaises(ValueError):
            read_checkpoint(f)

    def test_feedback_joins_training_only(self) -> None:
        docs, splits = load_benchmark()
        n = len(splits["train"])
        self.library.upload("parks.md", b"A fictional park contains three blue trails.")
        chat = self.library.save_turn(None, "How many blue trails are there?", "No match", [])
        with (patch.dict(os.environ, {"ATLAS_PASSWORD": ""}),
              TestClient(server.create_app(self.library), base_url="http://localhost") as client):
            client.headers["X-CSRF-Token"] = client.get("/api/state").json()["csrf"]
            form = {"chat_id": chat, "turn": 1, "rating": "down", "correction": "parks.md"}
            feedback = client.post("/api/feedback", json=form).json()
            self.assertEqual(augment(docs, splits, self.library), 0)
            self.assertTrue(client.post("/api/feedback/" + feedback["id"] + "/approve").is_success)
            self.assertEqual(augment(docs, splits, self.library), 1)
            self.assertEqual(len(splits["train"]), n + 1)
            self.assertEqual(len(splits["validation"]), 100)
            self.assertEqual(len(splits["test"]), 100)

    def test_sourced_math(self) -> None:
        self.assertEqual(calculate("What is 84 divided by 7, plus 5?"), "84 / 7 + 5 = 17")
        self.assertEqual(derive_duration("How many minutes?", "Open 09:00 to 16:00."), "420 minutes")
        self.assertEqual(derive_duration("15:30 còn bao nhiêu phút?", "09:00–16:00"), "30 minutes")
        self.assertIsNone(derive_duration("From 18:00 how many minutes?", "09:00–16:00"))
        self.assertEqual(derive_duration("in milliseconds?", "12 seconds"), "12 × 1000 = 12000 ms")
        self.assertIsNone(derive_duration("in milliseconds?", "12 seconds or 16 seconds"))

    def test_verified_chat(self) -> None:
        if not readiness()[0]:
            self.skipTest("Real encoder integration requires download_model.py")
        quote = "To craft a bed in Minecraft, put three wool blocks of the same color in one row and three wooden planks in the row below."

        def provider(text: str, *, system: str) -> str:
            request = json.loads(text)
            self.assertTrue(system)
            passages = request[0]["passages"]
            idx = next(i for i, s in enumerate(passages) if quote in s)
            return json.dumps([{"part": 1, "passage": idx, "quote": quote}])

        with (patch.dict(os.environ, {"ATLAS_PASSWORD": "", "GEMINI_API_KEY": "offline"}),
              patch("rag_agent.assistant.gemini.generate", side_effect=provider),
              TestClient(server.create_app(self.library), base_url="http://localhost") as client):
            info = client.get("/api/state").json()
            self.assertTrue(info["neural_ready"])
            client.headers["X-CSRF-Token"] = info["csrf"]
            for mode in ("advanced", "neural"):
                ask = {"source": "local", "question": "Làm sao để chế tạo giường trong Minecraft và ai là CEO?",
                       "ranking": mode}
                r = client.post("/api/ask", json=ask)
                self.assertEqual(r.status_code, 200)
                self.assertIn(quote, r.json()["answer"])
                self.assertIn("không đủ", r.json()["answer"])
                self.assertEqual(r.json()["sources"], ["minecraft.md"])
                self.assertEqual(r.json()["search"], "local-" + mode)
            self.assertEqual(client.get("/api/metrics").json()["requests"], 2)
