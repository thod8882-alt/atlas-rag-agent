"""Offline regression tests for labelled training and serving the saved weights."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from numpy.typing import NDArray

from rag_agent.config import TRAINING_DIR
from rag_agent.retrieval.library import Library
from rag_agent.retrieval.search import TRAINING_MODES, LocalIndex
from rag_agent.ranking.ranker import load_weights, save_json
from rag_agent.ranking.training import load_dataset, retrieval_metrics
from rag_agent.web import server
from train import train


def encode(texts: list[str]) -> NDArray[np.float32]:
    """A tiny deterministic vocabulary for tests that run without model files."""
    return np.array([["apple" in s or "fruit" in s, "train" in s] for s in texts], dtype=np.float32)


class TrainingTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "examples.json"
        self.model = self.root / "weights.json"
        self.report = self.root / "results.json"
        self.data: dict[str, Any] = {
            "extras": {"food.md": "apple", "travel.md": "train"},
            "examples": [
                {"split": "train", "question": "apple", "group": "a", "relevant": ["food.md"]},
                {"split": "train", "question": "train", "group": "b", "relevant": ["travel.md"]},
                {"split": "test", "question": "fruit", "group": "c", "relevant": ["food.md"]},
                {"split": "test", "question": "unknown", "group": "d", "relevant": []},
            ],
        }
        save_json(self.dataset, self.data)

    def fit(self) -> dict[str, Any]:
        with patch("rag_agent.retrieval.search._encode", side_effect=encode), redirect_stdout(io.StringIO()):
            return train(self.dataset, steps=5, weights_path=self.model, report_path=self.report)

    def test_bundled_dataset(self) -> None:
        data = load_dataset(TRAINING_DIR / "atlas.json")
        self.assertEqual((len(data.docs), len(data.train), len(data.test)), (11, 38, 26))
        self.assertFalse({x.group for x in data.train} & {x.group for x in data.test})
        self.assertEqual(sum(not x.relevant for x in data.test), 4)
        self.assertTrue(any(len(x.relevant) > 1 for x in data.train))

    def test_bad_labels_and_overlap_fail_before_training(self) -> None:
        cases: list[tuple[int, dict[str, Any]]] = [
            (2, {"group": "A"}), (2, {"question": "APPLE?"}), (0, {"relevant": []}),
            (0, {"relevant": ["food.md", "food.md"]}), (1, {"relevant": ["missing.md"]}),
        ]
        for i, change in cases:
            with self.subTest(change=change):
                data = json.loads(json.dumps(self.data))
                data["examples"][i].update(change)
                save_json(self.dataset, data)
                with self.assertRaises(ValueError):
                    load_dataset(self.dataset)
        save_json(self.dataset, {**self.data, "samples": ["../.env"]})
        with self.assertRaisesRegex(ValueError, "fictional sample"):
            load_dataset(self.dataset)

    def test_held_out_labels_do_not_change_fit(self) -> None:
        result = self.fit()
        self.assertEqual(json.loads(self.report.read_text(encoding="utf-8")), result)
        self.assertEqual(set(result["results"]), set(TRAINING_MODES))
        scores = result["results"]["local-trained"]
        self.assertEqual((scores["answerable"], scores["first_hits"]), (1, 1))
        self.assertEqual((scores["empty_for_no_answer"], scores["no_answer"]), (1, 1))
        weights = load_weights(self.model)
        self.data["examples"][2]["relevant"] = ["travel.md"]
        save_json(self.dataset, self.data)
        changed = self.fit()
        self.assertEqual(changed["results"]["local-trained"]["first_hits"], 0)
        np.testing.assert_array_equal(load_weights(self.model), weights)
        self.assertEqual(changed["loss_curve"], result["loss_curve"])

    def test_vector_cache_still_uses_new_weights(self) -> None:
        docs = load_dataset(self.dataset).docs
        cache = self.root / "test.npz"
        with (patch("rag_agent.retrieval.search._encode", side_effect=encode),
              patch("rag_agent.retrieval.search.load_weights", side_effect=[
                  np.array([1.0, 0, 0]), np.array([0, 0, 1.0]),
              ])):
            first = LocalIndex(docs, "local-trained", cache)
            self.assertEqual(first.rank("fruit"), [])
            second = LocalIndex(docs, "local-trained", cache)
            self.assertTrue(second.cache_hit)
            self.assertEqual(second.rank("fruit")[0][0].metadata["source"], "food.md")

    def test_bad_saved_weights(self) -> None:
        model = self.fit()["model"]
        for invalid in (
            {"format": 2}, {"features": ["bm25", "tfidf", "semantic"]},
            {"model_revision": "unknown"}, {"weights": [1, 2]}, {"weights": [0, 0, float("nan")]},
        ):
            with self.subTest(invalid=invalid):
                self.model.write_text(json.dumps({**model, **invalid}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_weights(self.model)

    def test_metrics(self) -> None:
        labels = frozenset({"b", "c"})
        self.assertEqual(retrieval_metrics(["a", "b", "c"], labels, 2), {
            "top1": 0, "precision_at_k": 0.5, "recall_at_k": 0.5, "reciprocal_rank": 0.5,
        })
        self.assertEqual(retrieval_metrics(["b"], labels, 4)["precision_at_k"], 0.25)
        self.assertEqual(retrieval_metrics(["a", "b"], labels, 1)["reciprocal_rank"], 0.5)
        self.assertFalse(any(retrieval_metrics([], labels, 3).values()))

    def test_browser_modes_and_unavailable_model(self) -> None:
        store = Library(self.root / "test.sqlite3", self.root)
        env = {"ATLAS_PASSWORD": "", "EMBEDDING_MODEL": "local-tfidf"}
        with (patch.dict(os.environ, env), patch.object(server, "trained_ready") as ready,
              patch.object(server, "answer_question", return_value={}) as answer,
              TestClient(server.create_app(store), base_url="http://127.0.0.1") as client):
            ready.return_value = True
            state = client.get("/api/state").json()
            self.assertTrue(state["trained_ready"])
            client.headers["X-CSRF-Token"] = state["csrf"]
            request = {"question": "fruit", "source": "local"}
            for choice, mode in [(True, "local-trained"), (False, "local-tfidf")]:
                response = client.post("/api/ask", json={**request, "trained": choice})
                self.assertEqual(response.status_code, 200)
                answer.assert_called_with(store, "fruit", "local", None, search_mode=mode)
            self.assertEqual(client.post("/api/ask", json=request).status_code, 200)
            answer.assert_called_with(store, "fruit", "local", None)
            ready.return_value = False
            response = client.post("/api/ask", json={**request, "trained": True})
            self.assertEqual(response.status_code, 400)
            self.assertEqual(answer.call_count, 3)
