"""Numerical properties of the search-adapter objective that training relies on (fixed seeds)."""
import unittest

import numpy as np

from rag_agent.ranking.finetuning import contrastive_loss, curvature_bound, train_adapter


def problem(seed, n=6, m=9, d=5, ignore_share=0.2):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, d))
    c = rng.normal(size=(m, d))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    pos = rng.integers(0, m, size=n)
    ignore = rng.random((n, m)) < ignore_share
    ignore[np.arange(n), pos] = False
    return rng, q, c, pos, ignore


def gradient(q, c, pos, change, t, penalty, ignore):
    return contrastive_loss(q, c, pos, change, t, penalty, ignore)[1]


def largest_hessian_eigenvalue(q, c, pos, at, t, penalty, ignore, rng, iterations=60, eps=1e-5):
    """Power iteration on finite-difference Hessian-vector products."""
    v = rng.normal(size=at.shape)
    v /= np.linalg.norm(v)
    value = 0.0
    for _ in range(iterations):
        hv = (gradient(q, c, pos, at + eps * v, t, penalty, ignore)
              - gradient(q, c, pos, at - eps * v, t, penalty, ignore)) / (2 * eps)
        value = float(np.sum(v * hv))
        v = hv / np.linalg.norm(hv)
    return value


class AdapterObjective(unittest.TestCase):
    def test_curvature_bound_is_never_exceeded(self):
        # 1/L is only a safe step if L bounds the Hessian everywhere, ignored candidates included.
        for seed in range(6):
            rng, q, c, pos, ignore = problem(seed)
            for t in (0.05, 0.2):
                bound = curvature_bound(q, c, t, 0.01)
                for at in (np.zeros((5, 5)), rng.normal(scale=0.5, size=(5, 5))):
                    for mask in (None, ignore):
                        measured = largest_hessian_eigenvalue(q, c, pos, at, t, 0.01, mask, rng)
                        with self.subTest(seed=seed, t=t):
                            self.assertLessEqual(measured, bound * (1 + 1e-6))
                            # The proof's sharper constant (1/2 instead of 1) also holds.
                            self.assertLessEqual(measured, 0.02 + (bound - 0.02) / 2 + 1e-6)

    def test_loss_is_stable_log_sum_exp_even_at_a_tiny_temperature(self):
        rng, q, c, pos, ignore = problem(1)
        change = rng.normal(scale=3.0, size=(5, 5))
        t = 0.002  # scores reach hundreds: a naive exp() would overflow
        loss, grad = contrastive_loss(q, c, pos, change, t, 0.0, ignore)
        scores = np.where(ignore, -np.inf, (q @ c.T + q @ change.T @ c.T) / t)
        want = np.mean([np.logaddexp.reduce(row) - row[p] for row, p in zip(scores, pos)])
        self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all())
        self.assertAlmostEqual(loss, want, delta=1e-9 * max(1.0, abs(want)))

    def test_objective_is_strongly_convex_with_ignored_candidates(self):
        # <g(A) - g(B), A - B> >= 2 * penalty * |A - B|^2 holds for every pair if and only if the
        # loss is convex and the penalty makes it 2*penalty-strongly convex: a unique minimum.
        rng, q, c, pos, ignore = problem(2)
        penalty, t = 0.03, 0.05
        for _ in range(200):
            a, b = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
            gap = np.sum((gradient(q, c, pos, a, t, penalty, ignore)
                          - gradient(q, c, pos, b, t, penalty, ignore)) * (a - b))
            self.assertGreaterEqual(gap, 2 * penalty * np.sum((a - b) ** 2) * (1 - 1e-9))

    def test_training_reaches_the_minimum_and_is_deterministic(self):
        rng, q, c, pos, ignore = problem(3, n=8, m=12, d=6)
        skip = [set(np.flatnonzero(row)) for row in ignore]
        first, losses = train_adapter(q.astype(np.float32), c.astype(np.float32), pos,
                                      penalty=0.05, steps=3000, ignore=skip)
        again, _ = train_adapter(q.astype(np.float32), c.astype(np.float32), pos,
                                 penalty=0.05, steps=3000, ignore=skip)
        self.assertEqual(first.tobytes(), again.tobytes())
        # Converged: twice the steps barely lowers the (float64) objective. This tiny, badly conditioned
        # problem is slow; at Atlas's real sizes 500 steps come within 5e-9 even at penalty 0.01.
        final, longer = train_adapter(q.astype(np.float32), c.astype(np.float32), pos,
                                      penalty=0.05, steps=6000, ignore=skip)
        self.assertLess(losses[-1] - longer[-1], 1e-6)
        self.assertLess(losses[-1], losses[0])
        # At the minimum the gradient vanishes up to the float32 export: rounding W by dW moves
        # the gradient by at most L * |dW|_F, with |dW|_F <= 2^-24 * |W|_F.
        q32, c32 = q.astype(np.float32).astype(np.float64), c.astype(np.float32).astype(np.float64)
        change = final.astype(np.float64) - np.eye(6)
        grad = contrastive_loss(q32, c32, pos, change, 0.05, 0.05, ignore)[1]
        tolerance = curvature_bound(q32, c32, 0.05, 0.05) * 2.0 ** -24 * np.linalg.norm(final) + 1e-6
        self.assertLess(np.linalg.norm(grad), tolerance)


if __name__ == "__main__":
    unittest.main()
