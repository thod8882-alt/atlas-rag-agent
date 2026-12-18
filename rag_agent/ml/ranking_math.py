"""Small NumPy examples of lexical retrieval and learning to rank documents."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from math import isfinite, log1p

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def _check_tokens(tokens: Sequence[object]) -> None:
    if isinstance(tokens, str) or any(not isinstance(token, str) for token in tokens):
        raise ValueError("Pass a list of string tokens, not raw text.")


class BM25:
    """Score tokenized documents by term rarity, frequency and document length."""

    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        if not isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and 0 <= b <= 1.")
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for index, tokens in enumerate(documents):
            _check_tokens(tokens)
            for term, frequency in Counter(tokens).items():
                self._postings.setdefault(term, []).append((index, frequency))

        # The fallback length is only used when no document contains any term.
        lengths = np.array([len(doc) for doc in documents], dtype=np.float64)
        average = float(lengths.mean()) if lengths.size and lengths.sum() else 1.0
        self._penalty = k1 * (1 - b + b * lengths / average)
        self._k1 = k1

    def score(self, terms: list[str]) -> FloatArray:
        """Return raw BM25 sums in document order. Repeated query terms count again."""
        _check_tokens(terms)
        n = len(self._penalty)
        scores = np.zeros(n, dtype=np.float64)
        for term in terms:
            matches = self._postings.get(term, [])
            df = len(matches)  # Number of documents containing this term.
            idf = log1p((n - df + 0.5) / (df + 0.5))
            for i, tf in matches:
                saturation = (self._k1 + 1) / (tf + self._penalty[i])
                scores[i] += idf * tf * saturation
        return scores


def _array(values: ArrayLike, name: str) -> FloatArray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "biuf" or not np.isfinite(raw).all():
        raise ValueError(f"{name} must contain finite real numbers.")
    return np.asarray(raw, dtype=np.float64)


def _unit_rows(values: FloatArray) -> FloatArray:
    # Rescale before squaring so even very large or tiny vectors keep their direction.
    scale = np.max(np.abs(values), axis=-1, keepdims=True, initial=0.0)
    scaled = values / np.where(scale > 0, scale, 1.0)
    lengths = np.sqrt(np.sum(scaled * scaled, axis=-1, keepdims=True))
    return scaled / np.where(lengths > 0, lengths, 1.0)


def cosine_similarity(query: ArrayLike, matrix: ArrayLike) -> FloatArray:
    """Dot the unit query with each unit row. A zero vector scores zero."""
    q = _array(query, "query")
    rows = _array(matrix, "matrix")
    if q.ndim != 1 or rows.ndim != 2 or rows.shape[1] != q.size:
        raise ValueError("Expected query shape (features,) and matrix shape (rows, features).")
    return np.clip(_unit_rows(rows) @ _unit_rows(q), -1.0, 1.0)


def _log_softmax(logits: FloatArray) -> FloatArray:
    # Subtracting the largest score leaves the probabilities unchanged and exp(x) <= 1.
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def softmax(logits: ArrayLike) -> FloatArray:
    """Convert each last-axis group of scores to probabilities, preserving shape."""
    scores = _array(logits, "logits")
    if scores.ndim == 0:
        raise ValueError("Logits need at least one axis.")
    if scores.size == 0:
        return np.empty_like(scores)
    return np.exp(_log_softmax(scores))


def loss_and_gradient(
    features: ArrayLike, targets: ArrayLike, weights: ArrayLike, l2: float = 0.0
) -> tuple[float, FloatArray]:
    """Return mean query cross-entropy plus (l2 / 2) * ||weights||² and its gradient.

    Features have shape (queries, documents, features). Each target row assigns
    total probability one across the documents, possibly split among several.
    """
    x = _array(features, "features")
    y = _array(targets, "targets")
    w = _array(weights, "weights")
    if x.ndim != 3 or not x.size or y.shape != x.shape[:2] or w.shape != (x.shape[2],):
        raise ValueError("Expected nonempty shapes (queries, docs, features), (queries, docs), (features,).")
    if (y < 0).any() or not np.allclose(y.sum(axis=1), 1.0, rtol=1e-7):
        raise ValueError("Target probabilities must be nonnegative and sum to one per query.")
    if not isfinite(l2) or l2 < 0:
        raise ValueError("l2 must be finite and nonnegative.")

    # Use log probabilities directly so even a very unlikely correct answer has finite loss.
    log_probs = _log_softmax(x @ w)
    loss = -float((y * log_probs).sum(axis=1).mean())
    if l2:
        loss += 0.5 * l2 * float(w @ w)
    # Each document contributes (predicted probability - target) times its feature vector.
    error = np.exp(log_probs) - y
    per_query = np.sum(error[:, :, None] * x, axis=1)
    gradient = np.mean(per_query, axis=0) + l2 * w
    return loss, gradient


def fit_weights(
    features: ArrayLike, targets: ArrayLike, *, steps: int = 400, learning_rate: float = 0.5, l2: float = 0.01
) -> tuple[FloatArray, list[float]]:
    """Run full-batch gradient descent from zero and record loss before and after each step."""
    if type(steps) is not int or steps < 0:
        raise ValueError("steps must be a nonnegative integer.")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    x = _array(features, "features")
    if x.ndim != 3:
        raise ValueError("Expected features with shape (queries, docs, features).")
    weights = np.zeros(x.shape[2], dtype=np.float64)
    loss, gradient = loss_and_gradient(x, targets, weights, l2)
    losses = [loss]
    for _ in range(steps):
        weights -= learning_rate * gradient
        loss, gradient = loss_and_gradient(x, targets, weights, l2)
        losses.append(loss)
    return weights, losses
