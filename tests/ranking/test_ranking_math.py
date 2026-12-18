"""Check the ranking formulas on small, synthetic examples."""

from math import log, log1p
from unittest import TestCase

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from rag_agent.ranking.ranking_math import BM25, cosine_similarity, fit_weights, loss_and_gradient, softmax


class RetrievalMathTests(TestCase):
    def test_bm25_matches_a_hand_calculation(self) -> None:
        model = BM25([["a", "a"], ["a", "b", "b"], ["b"]])
        # Both terms occur in two documents. The average document length is 2.
        idf = log1p(1.5 / 2.5)
        expected = [idf * 5 / 3.5, idf * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 3 / 2)), 0]
        scores = model.score(["a"])
        self.assertEqual(scores.dtype, np.float64)
        assert_allclose(scores, expected)
        assert_allclose(model.score(["a", "a", "absent"]), scores * 2)

    def test_bm25_prefers_shorter_matches_and_honors_length_setting(self) -> None:
        docs = [["a"], ["a", "b", "c"], []]
        short, long, empty = BM25(docs).score(["a"])
        self.assertGreater(short, long)
        self.assertGreater(long, empty)
        self.assertEqual(empty, 0)
        equal = BM25(docs, b=0).score(["a"])
        self.assertEqual(equal[0], equal[1])

    def test_bm25_empty_cases_and_validation(self) -> None:
        assert_array_equal(BM25([]).score(["a"]), np.zeros(0))
        assert_array_equal(BM25([[], []], b=1).score(["a"]), np.zeros(2))
        assert_array_equal(BM25([["a"]]).score([]), [0])
        for k1, b in ((0, 1), (-1, 0), (1, 1.1), (1, -0.5), (np.inf, 0), (1, np.nan)):
            with self.subTest(k1=k1, b=b), self.assertRaises(ValueError):
                BM25([], k1=k1, b=b)

    def test_cosine_zero_orthogonal_and_opposite_vectors(self) -> None:
        matrix = np.array([[6, 8], [4, -3], [-3, -4], [0, 0]])
        scores = cosine_similarity([3, 4], matrix)
        self.assertEqual(scores.dtype, np.float64)
        assert_allclose(scores, [1, 0, -1, 0], atol=1e-15)
        assert_array_equal(cosine_similarity([0, 0], matrix), np.zeros(4))
        assert_array_equal(cosine_similarity([1, 2], np.zeros((0, 2))), np.zeros(0))
        assert_array_equal(cosine_similarity([], np.zeros((3, 0))), np.zeros(3))

    def test_cosine_is_scale_invariant_and_checks_dimensions(self) -> None:
        scores = cosine_similarity([1e200, 0], [[1e-200, 0], [1e200, 1e200]])
        assert_allclose(scores, [1, 1 / np.sqrt(2)])
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [[1]])
        with self.assertRaises(ValueError):
            cosine_similarity([np.inf], [[1]])


class LearningToRankTests(TestCase):
    def test_softmax_normalizes_each_last_axis_stably(self) -> None:
        x = np.array([[[1000, 1000], [-1000, -1001]], [[0, 1], [-1000, 1000]]])
        p = softmax(x)
        self.assertEqual(p.dtype, np.float64)
        self.assertEqual(p.shape, x.shape)
        assert_allclose(p.sum(axis=-1), np.ones((2, 2)))
        assert_allclose(p[0, 0], [0.5, 0.5])
        assert_allclose(p[1, 1], [0, 1])
        assert_allclose(p, softmax(x + 10000))
        self.assertEqual(softmax(np.empty((2, 0))).shape, (2, 0))
        with self.assertRaises(ValueError):
            softmax([1, np.nan])

    def test_cross_entropy_stays_finite_for_an_unlikely_target(self) -> None:
        for weight in (1000, 1e200):
            loss, grad = loss_and_gradient([[[1], [-1]]], [[0, 1]], [weight])
            self.assertEqual(loss, 2 * weight)
            assert_array_equal(grad, [2])

    def test_gradient_matches_central_differences_with_multiple_relevant_docs(self) -> None:
        x = np.array([[[2, 1], [0, -1], [1, 3]], [[1, 1], [-3, 0], [2, -1]]])
        y = np.array([[0.5, 0, 0.5], [0, 1, 0]])
        w = np.array([0.3, -0.6])
        loss, grad = loss_and_gradient(x, y, w, l2=0.25)
        unregularized, _ = loss_and_gradient(x, y, w)
        self.assertAlmostEqual(loss - unregularized, 0.125 * float(w @ w))
        epsilon = 1e-6
        estimates: list[float] = []
        for direction in np.eye(w.size):
            plus, _ = loss_and_gradient(x, y, w + epsilon * direction, l2=0.25)
            minus, _ = loss_and_gradient(x, y, w - epsilon * direction, l2=0.25)
            estimates.append((plus - minus) / (2 * epsilon))
        assert_allclose(grad, estimates, atol=1e-8)

    def test_fit_learns_a_shared_feature_and_records_both_endpoints(self) -> None:
        x = np.array([[[1, 0], [0, 1], [0, 0]], [[0, 1], [1, 0], [0, 0]]])
        y = np.array([[1, 0, 0], [0, 1, 0]])
        initial, before = fit_weights(x, y, steps=0)
        assert_array_equal(initial, [0, 0])
        assert_allclose(before, [log(3)])
        w, losses = fit_weights(x, y)
        self.assertEqual(len(losses), 401)
        self.assertEqual(losses[0], before[0])
        self.assertLess(losses[-1], 0.15)
        final, grad = loss_and_gradient(x, y, w, l2=0.01)
        self.assertAlmostEqual(losses[-1], final)
        assert_allclose(grad, 0, atol=0.001)
        assert_array_equal((x @ w).argmax(axis=1), [0, 1])

    def test_invalid_shapes_targets_and_training_parameters(self) -> None:
        x = np.ones((1, 2, 1))
        y = np.array([[0, 1]])
        for bad in ([[0, 0]], [[-1, 2]], [[1, 1]], [[1]], [[np.nan, 1]]):
            with self.subTest(targets=bad), self.assertRaises(ValueError):
                loss_and_gradient(x, bad, [0])
        with self.assertRaises(ValueError):
            loss_and_gradient(x, y, [[0]])
        with self.assertRaises(ValueError):
            loss_and_gradient(np.empty((0, 2, 1)), np.empty((0, 2)), [0])
        with self.assertRaises(ValueError):
            fit_weights(x, y, steps=-1)
        with self.assertRaises(ValueError):
            fit_weights(x, y, learning_rate=0)
        with self.assertRaises(ValueError):
            fit_weights(x, y, l2=-1)
