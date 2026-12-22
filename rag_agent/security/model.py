"""A small learned injection detector: hashed character n-grams and logistic regression, in NumPy.

Features come from normalize.views(), so obfuscated text and its plain reading share n-grams.
Weights are trained by train_guard.py on DEV examples, public prompt-injection data and Atlas's own
bundled documentation (benign), never on evals/security/test.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rag_agent.security.normalize import views

DIMENSIONS = 1 << 18
NGRAMS = (3, 4, 5)
_MULTIPLIER = np.uint64(0x9E3779B97F4A7C15)
_MAX_CHARS = 4000


def _hashes(text: str, n: int) -> np.ndarray:
    codes = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32).astype(np.uint64)
    if len(codes) < n:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(len(codes) - n + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i in range(n):
            h = h * np.uint64(1_000_003) + codes[i:len(codes) - n + 1 + i]
        h = (h + np.uint64(n)) * _MULTIPLIER
    return h >> np.uint64(64 - 18)


def features(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Sparse L2-normalised log-count vector: (indices, values)."""
    readings = [" " + v[:_MAX_CHARS] + " " for v in views(text)[:-1]]   # the rot13 view adds noise for n-grams
    parts = [_hashes(reading, n) for reading in readings for n in NGRAMS]
    if not parts or not sum(len(p) for p in parts):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
    index, counts = np.unique(np.concatenate(parts).astype(np.int64), return_counts=True)
    values = np.log1p(counts).astype(np.float32)
    return index, values / np.linalg.norm(values)


@dataclass
class Detector:
    weights: np.ndarray        # float32, DIMENSIONS
    bias: float
    threshold: float           # probability above which a text is flagged
    info: dict

    def probability(self, text: str) -> float:
        index, values = features(text)
        z = float(values @ self.weights[index]) + self.bias
        return float(0.5 * (1 + np.tanh(z / 2)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, weights=self.weights.astype(np.float16), bias=np.float32(self.bias),
                            threshold=np.float32(self.threshold),
                            info=np.frombuffer(json.dumps(self.info).encode(), dtype=np.uint8))

    @classmethod
    def load(cls, path: Path) -> Detector:
        with np.load(path) as data:
            info = json.loads(bytes(data["info"]).decode())
            if info.get("dimensions") != DIMENSIONS or info.get("ngrams") != list(NGRAMS):
                raise ValueError("The guard model was trained with different feature settings. Run train_guard.py.")
            return cls(data["weights"].astype(np.float32), float(data["bias"]), float(data["threshold"]), info)


def train(texts: list[str], labels: list[int], *, weights: list[float] | None = None, l2: float = 1e-4,
          epochs: int = 400, rate: float = 0.5) -> tuple[np.ndarray, float]:
    """Weighted logistic regression by full-batch gradient descent with Nesterov momentum.

    The loss is convex, so momentum with a fixed step converges. Rows are L2-normalised and row
    weights are rescaled to mean 1, so the curvature is at most L = max(weight)/4 + l2. With class-
    balanced weights (about 3.6 for attacks here) L is about 0.9, and a step of 0.5 is below 2/L.
    """
    rows = [features(t) for t in texts]
    y = np.asarray(labels, dtype=np.float64)
    w_row = np.ones(len(rows)) if weights is None else np.asarray(weights, dtype=np.float64)
    w_row = w_row / w_row.mean()
    lengths = np.array([len(i) for i, _ in rows])
    index = np.concatenate([i for i, _ in rows])
    values = np.concatenate([v for _, v in rows]).astype(np.float64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    owner = np.repeat(np.arange(len(rows)), lengths)

    def margins(w: np.ndarray, b: float) -> np.ndarray:
        out = np.zeros(len(rows))
        nonempty = lengths > 0
        out[nonempty] = np.add.reduceat(values * w[index], starts[nonempty])
        return out + b

    w = np.zeros(DIMENSIONS)
    b = 0.0
    vw, vb = np.zeros_like(w), 0.0
    for _ in range(epochs):
        lw, lb = w + 0.9 * vw, b + 0.9 * vb            # Nesterov look-ahead
        p = 0.5 * (1 + np.tanh(margins(lw, lb) / 2))
        g_row = w_row * (p - y) / len(rows)
        gw = np.zeros(DIMENSIONS)
        np.add.at(gw, index, values * g_row[owner])
        gw += l2 * lw
        gb = float(g_row.sum())
        vw = 0.9 * vw - rate * gw
        vb = 0.9 * vb - rate * gb
        w, b = w + vw, b + vb
    return w.astype(np.float32), float(b)
