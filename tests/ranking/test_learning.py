"""Synthetic ranking and evidence tests, independent of the Atlas data and API."""

# pyright: reportPrivateUsage=false

import json
from copy import deepcopy
from typing import ClassVar
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rag_agent.ranking import learning as ml
from rag_agent.ranking.ranking_math import FloatArray


def _sample(n: int, docs: int, seed: int) -> tuple[FloatArray, FloatArray]:
    """A strong relevance feature, a noisy one, a constant and some unsupported queries."""
    rng = np.random.default_rng(seed)
    y = np.zeros((n, docs))
    y[np.arange(n), rng.integers(0, docs, n)] = 1
    y[1::5, 1] = 1
    y[::4] = 0
    x = rng.normal(0, 0.05, (n, docs, 3))
    x[:, :, 0] += y
    x[:, :, 2] = 7
    return x, y


class GradientTests(TestCase):
    def test_sigmoid_and_bce_handle_extreme_logits(self) -> None:
        logits = np.array([-1000.0, 0, 1000])
        assert_allclose(ml.sigmoid(logits), [0, 0.5, 1])
        self.assertEqual(ml.binary_cross_entropy(logits[[0, 2]], np.array([1.0, 0])), 1000)

    def test_hard_negative_is_the_best_incorrect_document_per_query(self) -> None:
        x = np.arange(12.0).reshape(3, 4, 1)
        y = np.array([[1.0, 0, 0, 1], [0, 0, 0, 0], [1, 1, 1, 1]])
        scores = np.array([[9.0, -2, 3, 1], [1, 0, 0, 0], [2, 1, 3, 4]])
        pairs = ml._hard_pairs(x, y, scores)
        assert_array_equal(pairs[:, :, 0], [[0, 2], [3, 2]])

    def test_dropout_shares_neurons_across_each_pair_and_preserves_expectation(self) -> None:
        mask = ml._dropout(np.random.default_rng(11), 10000, 0.2)
        self.assertEqual(mask.shape, (10000, 1, ml.HIDDEN))
        self.assertAlmostEqual(float(mask.mean()), 1.0, delta=0.01)
        assert_array_equal(np.unique(mask), [0, 1.25])

    def test_backprop_matches_central_differences_with_frozen_dropout(self) -> None:
        rng = np.random.default_rng(21)
        for task in ("gate", "linear", "sigmoid", "tanh", "relu"):
            with self.subTest(task=task):
                activation = "linear" if task == "gate" else task
                trial = ml._Trial(task, activation, l1=0.002, l2=0.04)
                p = ml._initialize(3, activation, rng)
                if activation == "linear":
                    p["w"][:] = [0.1, -0.2, 0.3]
                x = rng.normal(size=(4, 3) if task == "gate" else (4, 2, 3))
                y = np.array([0.0, 1, 0, 1]) if task == "gate" else np.ones(4)
                mask = None if activation == "linear" else ml._dropout(rng, 4, 0.25)
                grad = ml._gradient(x, y, p, trial, mask)

                def objective() -> float:
                    logits, _ = ml._forward(x, p, activation, mask)
                    if task != "gate":
                        logits = logits[:, 0] - logits[:, 1]
                    loss = ml.binary_cross_entropy(logits, y)
                    for key, values in p.items():
                        if key != "b":
                            loss += trial.l1 * float(np.abs(values).sum())
                            loss += trial.l2 * float((values**2).sum()) / 2
                    return loss

                eps = 1e-6
                for name, param in p.items():
                    numerical = np.zeros_like(param)
                    for index in np.ndindex(param.shape):
                        before = param[index]
                        param[index] = before + eps
                        plus = objective()
                        param[index] = before - eps
                        minus = objective()
                        param[index] = before
                        numerical[index] = (plus - minus) / (2 * eps)
                    assert_allclose(grad[name], numerical, atol=1e-7)

    def test_early_stopping_restores_the_best_weights(self) -> None:
        x = np.array([[-1.0], [1.0]])
        y = np.array([0.0, 1])
        # Validation contradicts the training labels, so every update makes it worse.
        p, history, summary = ml._run(ml._Trial("gate"), x, y, x, 1 - y, 42)
        self.assertEqual(summary["epoch"], 0)
        self.assertEqual(summary["epochs_run"], ml.PATIENCE)
        self.assertGreater(history[-1]["val_loss"], history[0]["val_loss"])
        assert_array_equal(p["w"], [0])

    def test_threshold_balances_both_classes(self) -> None:
        labels = np.array([0.0, 0, 0, 1])
        confidence = np.array([0.1, 0.3, 0.6, 0.8])
        self.assertAlmostEqual(ml._threshold(confidence, labels), 0.7)
        self.assertEqual(ml._threshold(confidence, np.ones(4)), 0.5)


class LearningTests(TestCase):
    result: ClassVar[ml.Record]

    @classmethod
    def setUpClass(cls) -> None:
        cls.result = ml.fit_model(*_sample(64, 5, 1), *_sample(32, 3, 2))

    def test_reproducible_training_and_json_round_trip(self) -> None:
        snapshot = json.dumps(self.result, allow_nan=False)
        again = ml.fit_model(*_sample(64, 5, 1), *_sample(32, 3, 2))
        self.assertEqual(json.loads(snapshot), again)
        model = json.loads(snapshot)["model"]
        x, y = _sample(40, 7, 3)
        scores, confidence = ml.infer(model, x)
        self.assertEqual(scores.shape, y.shape)
        self.assertEqual(confidence.shape, (40,))
        assert_array_equal(confidence >= model["threshold"], y.any(axis=1))
        hits = y[np.arange(len(y)), scores.argmax(axis=1)]
        self.assertTrue(hits[y.any(axis=1)].all())
        self.assertEqual(ml.infer(model, x[:1, :1])[0].shape, (1, 1))
        assert_array_equal(ml.infer(model, x)[0], scores)

    def test_only_training_data_sets_normalization_and_best_trials_are_kept(self) -> None:
        x, _ = _sample(64, 5, 1)
        ranker = self.result["model"]["ranker"]
        assert_allclose(ranker["mean"], x.mean(axis=(0, 1)))
        self.assertEqual(ranker["scale"][2], 1.0)
        records = self.result["experiments"]
        self.assertEqual({r["optimizer"] for r in records}, {"adam", "sgd"})
        self.assertEqual({r["schedule"] for r in records}, {"constant", "decay"})
        for task, curve in (("gate", "gate_history"), ("ranker", "history")):
            trials = [row for row in records if row["task"] == task]
            (best,) = [row for row in trials if row["selected"]]
            self.assertEqual(best["val_loss"], min(r["val_loss"] for r in trials))
            self.assertEqual(best["val_loss"], self.result[curve][best["epoch"]]["val_loss"])

    def test_no_pairs_or_missing_evidence_is_handled(self) -> None:
        x = np.ones((4, 1, 3))
        y = np.zeros((4, 1))
        result = ml.fit_model(x, y, x, y)
        self.assertFalse(result["validation"]["threshold_tuned"])
        scores, confidence = ml.infer(result["model"], x)
        self.assertTrue(np.isfinite(scores).all())
        self.assertTrue((confidence < 0.5).all())

    def test_invalid_training_inputs_and_saved_parameters_are_rejected(self) -> None:
        x, y = _sample(4, 3, 2)
        for invalid in (y + 0.5, y[:, 0], np.full_like(y, np.nan)):
            with self.assertRaises(ValueError):
                ml.fit_model(x, invalid, x, y)
        with self.assertRaises(ValueError):
            ml.fit_model(x, y, x[:, :, :2], y)
        with self.assertRaises(ValueError):
            ml.infer(self.result["model"], x[:, :, :2])
        for key, bad in (
            ("threshold", np.nan),
            ("threshold", -1),
            ("version", 0),
            ("gate", dict[str, object]()),
        ):
            with self.assertRaises(ValueError):
                ml.infer({**self.result["model"], key: bad}, x)
        for key, bad in (
            ("scale", [0, 1, 1]),
            ("w", list[float]()),
            ("activation", "unknown"),
            ("b", [np.inf]),
        ):
            model = deepcopy(self.result["model"])
            model["ranker"][key] = bad
            with self.assertRaises(ValueError):
                ml.infer(model, x)
