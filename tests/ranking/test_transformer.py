"""Finite differences through the complete policy loss and both residual paths."""
from __future__ import annotations

from unittest import TestCase

import numpy as np

from rag_agent.ranking import transformer as tr


class TransformerTests(TestCase):
    def setUp(self) -> None:
        self.ids = tr.encode(["studio studio code", "phòng lưu trữ mở cửa lúc nào"])
        self.rewards = np.array([[1., 0., 1.], [0., 1., 0.]])
        self.p = tr.initialize(2)

    def test_masked_heads(self) -> None:
        logits, cache = tr.forward(self.ids, self.p)
        self.assertEqual(cache.attention.shape, (2, tr.HEADS, tr.LENGTH, tr.LENGTH))
        np.testing.assert_allclose(cache.attention.sum(axis=-1), 1)
        self.assertTrue((cache.attention[0, :, :, 4:] == 0).all())
        self.assertFalse(np.allclose(cache.attention[0, 0], cache.attention[0, 1]))
        self.p["token"][tr.PAD] += 100
        np.testing.assert_allclose(logits, tr.forward(self.ids, self.p)[0])

    def test_analytic_gradients(self) -> None:
        _, gradients = tr.objective(self.ids, self.rewards, self.p)
        self.assertEqual(gradients.keys(), self.p.keys())
        np.testing.assert_array_equal(gradients["token"][tr.PAD], 0)
        for name, g in gradients.items():
            # Probe a high-signal element of every projection, including Q, K and V.
            chunks = 3 if name == "qkv" else 1
            for offset, part in enumerate(np.split(g, chunks, axis=-1)):
                indexes = list(np.unravel_index(np.abs(part).argmax(), part.shape))
                indexes[-1] += offset * part.shape[-1]
                idx = tuple(indexes)
                self.assertGreater(abs(g[idx]), 1e-7, name)
                old = self.p[name][idx]
                self.p[name][idx] = old + 1e-6
                above = tr.objective(self.ids, self.rewards, self.p)[0]
                self.p[name][idx] = old - 1e-6
                below = tr.objective(self.ids, self.rewards, self.p)[0]
                self.p[name][idx] = old
                self.assertAlmostEqual(g[idx], (above - below) / 2e-6, places=6, msg=name)

    def test_learns_from_rewards(self) -> None:
        weights, history = tr.fit(self.ids, self.rewards, seed=2)
        self.assertLess(history[-1], history[0])
        self.assertFalse(np.allclose(weights["qkv"], self.p["qkv"]))
        np.testing.assert_array_equal(tr.forward(self.ids, weights)[0] > 0, self.rewards)
        with self.assertRaises(ValueError):
            tr.objective(self.ids, self.rewards + 1, self.p)
