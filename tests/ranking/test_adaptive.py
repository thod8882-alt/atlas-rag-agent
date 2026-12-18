"""Numerical checks and isolated routing experiments with fictional corrections."""
from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import lab3
from rag_agent.retrieval.library import Library
from rag_agent.ranking import adaptive, neural
from rag_agent.ranking.ranker import save_json
from rag_agent.ranking.training import Example
from rag_agent.ranking.transformer import HEADS, ROUTES
from rag_agent.web.feedback import register_feedback


class PolicyMathTests(TestCase):
    def test_bayesian_update_and_calibration(self) -> None:
        rewards = np.array([[1., 0., 1.], [0., 0., 1.]])
        result = adaptive.update_reliability(rewards)
        np.testing.assert_equal(result, [[2., 2.], [1., 3.], [3., 1.]])
        prior = adaptive.update_reliability(rewards[:1])
        np.testing.assert_equal(adaptive.update_reliability(rewards[1:], prior), result)
        with self.assertRaises(ValueError):
            adaptive.update_reliability(rewards * 2)
        report = adaptive.calibration(np.array([1., 0.5, 0.5]), np.array([1., 1., 0.]))
        self.assertEqual(report, {"brier": 1 / 6, "ece": 0.})

    def test_replay_counts_abstention_and_fallback(self) -> None:
        doc = Document(page_content="apples", metadata={"source": "red.md"})
        other = Document(page_content="bananas", metadata={"source": "yellow.md"})
        rows = [Example(q, frozenset(labels), q) for q, labels in [
            ("apple", ["red.md"]), ("blue", []), ("banana", ["yellow.md"]),
        ]]
        with patch.object(neural, "EnhancedStore") as store:
            retriever = store.return_value
            retriever.index.rank.return_value = [(doc, 1.0)]
            retriever.similarity_search.side_effect = [[], [], [other]]
            rewards = adaptive.replay([doc, other], rows, {"frozen": True})
        np.testing.assert_equal(rewards, [[1., 0., 1.], [0., 1., 0.], [0., 1., 1.]])

    def test_evolution_is_reproducible_and_keeps_best(self) -> None:
        logits = np.array([[3., 2., -2.], [-3., -3., -2.], [4., -1., -1.]])
        outcomes = np.array([[1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        prior = np.ones((3, 2))
        genes, history = adaptive.evolve(logits, outcomes, prior, seed=5)
        self.assertEqual(adaptive.evolve(logits, outcomes, prior, seed=5)[1], history)
        self.assertEqual(genes.tolist(), history[-1]["genes"])
        self.assertEqual(len(history), 6)
        fitness = [entry["fitness"] for entry in history]
        self.assertEqual(sorted(fitness), fitness)


class AdaptiveTests(TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.runs = self.root / "runs"

    def test_bundled_inspection_is_numeric_and_standalone(self) -> None:
        q = "When does the archive open?"
        with patch("rag_agent.retrieval.search._encode", side_effect=AssertionError("no encoder required")):
            report = adaptive.inspect(q, runs=self.runs)
            decision = adaptive.advice(q, runs=self.runs)
        heads = np.asarray(report["cls_attention"])
        self.assertEqual(heads.shape, (HEADS, len(report["tokens"])))
        np.testing.assert_allclose(heads.sum(axis=1), 1)
        self.assertNotIn("tokens", decision)
        self.assertIn(decision["route"], ROUTES)
        self.assertEqual(decision["confidence"], decision["probabilities"][decision["route"]])
        model = adaptive.status(runs=self.runs)
        self.assertEqual(model["feedback_examples"], 0)
        self.assertEqual(model["training_examples"], 300)
        self.assertEqual(model["validation"]["questions"], 100)
        self.assertFalse(self.runs.exists())

    def test_missing_or_invalid_model_never_breaks_search(self) -> None:
        q = "What is the archive code?"
        with patch.object(adaptive, "BUNDLED", self.root / "missing.json"):
            self.assertFalse(adaptive.advice(q, runs=self.runs)["available"])
        bad = json.loads(adaptive.BUNDLED.read_bytes())
        bad.pop("version")
        bad["weights"]["qkv"] = [[0.0]]
        key = neural.digest(bad)[:20]
        save_json(self.runs / f"{key}.json", {**bad, "version": key})
        for invalid in ("../untrusted", key):
            with self.assertRaises(ValueError):
                adaptive.select(invalid, runs=self.runs)
        self.assertEqual(adaptive.status(runs=self.runs)["active"], "bundled")
        save_json(self.runs / "selection.json", {"active": key, "previous": "bundled"})
        fallback = adaptive.advice(q, runs=self.runs)
        self.assertEqual((fallback["route"], fallback["confidence"]), ("both", 0.))
        adaptive.select(runs=self.runs)
        self.assertTrue(adaptive.advice(q, runs=self.runs)["available"])

    def test_validation_gate_guards_promotion(self) -> None:
        model = json.loads(adaptive.BUNDLED.read_bytes())
        model.pop("version")
        scores = model["validation"]
        boundary = {**scores, "overall": scores["overall"] - 0.025}
        self.assertTrue(adaptive.eligible({**model, "validation": boundary}, model))
        for change in ({"benchmark": "other"}, {"reference_neural": "other"},
                       {"validation": {**scores, "top1": 0.59}},
                       {"validation": {**scores, "abstention": 0.49}},
                       {"validation": {**scores, "overall": scores["overall"] - 0.026}}):
            candidate = {**model, **change}
            version = neural.digest(candidate)[:20]
            save_json(self.runs / f"{version}.json", {**candidate, "version": version})
            with self.assertRaisesRegex(ValueError, "failed validation"):
                adaptive.select(version, runs=self.runs)
            self.assertFalse((self.runs / "selection.json").exists())

    def test_exam_scores_only_frozen_weights_and_writes_one_report(self) -> None:
        rows = [Example("Color?", frozenset({"red.md"}), "color"),
                Example("Unknown?", frozenset(), "fruit")]
        with (patch.object(adaptive, "load_benchmark", return_value=([], {"test": rows})),
              patch.object(adaptive, "fit", side_effect=AssertionError("exam must not fit")),
              patch.object(adaptive, "evolve", side_effect=AssertionError("exam must not select")),
              patch.object(adaptive, "replay", return_value=np.array([[1., 1., 1.], [0., 1., 0.]]))):
            report = adaptive.exam(runs=self.runs)
        self.assertEqual(report["split"], "test")
        self.assertEqual(report["results"]["fixed_routes"], {"graph": 0.5, "neural": 1., "both": 0.5})
        path = self.runs / f"test-{report['version']}.json"
        self.assertEqual(list(self.runs.iterdir()), [path])
        self.assertEqual(json.loads(path.read_bytes()), report)

    def test_approved_feedback_cli_candidate_and_rollback(self) -> None:
        saved = adaptive.BUNDLED.read_bytes()
        library = Library(self.root / "store.sqlite", self.root / "empty")
        library.upload("orchard.md", b"Fictional canary pears grow in the garden.")
        chat = library.save_turn(None, "Where do canary pears grow?", "Unknown", [])
        app = FastAPI()
        register_feedback(app, library)
        with TestClient(app) as client:
            review = client.post("/api/feedback", json={
                "chat_id": chat, "turn": 1, "rating": "down", "correction": "orchard.md",
            }).json()["id"]
            with self.assertRaisesRegex(ValueError, "No new eligible"):
                adaptive.train_candidate(library=library, runs=self.runs)
            self.assertFalse(self.runs.exists())
            self.assertTrue(client.post(f"/api/feedback/{review}/approve").is_success)

        train = partial(adaptive.train_candidate, runs=self.runs)
        output = io.StringIO()
        # Exercise actual training without the optional local encoder. The mock
        # outcomes make this candidate pass the score gate deterministically.
        _, splits = adaptive.load_benchmark()
        with (patch("sys.argv", ["lab3.py", "train", "--feedback"]),
              patch.object(lab3, "Library", return_value=library),
              patch.object(adaptive, "train_candidate", side_effect=train),
              patch.object(adaptive, "replay", side_effect=[
                  np.ones((300, 3)), np.array([[0., 1., 0.]]), np.ones((100, 3)),
              ]) as replay, redirect_stdout(output)):
            lab3.main()
        demo, feedback, validation = replay.call_args_list
        self.assertEqual(demo.args[1], splits["train"])
        self.assertEqual([r.question for r in feedback.args[1]], ["Where do canary pears grow?"])
        self.assertEqual(validation.args[1], splits["validation"])
        self.assertEqual(demo.args[0], validation.args[0])
        result: dict[str, Any] = json.loads(output.getvalue())
        self.assertEqual(result["feedback_examples"], 1)
        self.assertEqual(result["training_examples"], 301)
        self.assertEqual(result["posterior"], [[301, 2], [302, 1], [301, 2]])
        self.assertTrue(result["eligible"])
        version = result["version"]
        raw = (self.runs / f"{version}.json").read_bytes()
        self.assertNotIn(b"canary", raw)
        self.assertNotIn(b"orchard", raw)
        self.assertEqual(adaptive.status(runs=self.runs)["active"], "bundled")
        adaptive.select(version, runs=self.runs)
        self.assertEqual(adaptive.advice("Apple?", runs=self.runs)["version"], version)
        adaptive.select(runs=self.runs)
        self.assertEqual(adaptive.status(runs=self.runs)["active"], "bundled")
        self.assertEqual(adaptive.BUNDLED.read_bytes(), saved)
