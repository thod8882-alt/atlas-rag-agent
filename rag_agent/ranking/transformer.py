"""A one-block, bidirectional Transformer for a three-action retrieval bandit.

All projections, embeddings and reverse derivatives are NumPy operations.
Each training question can be replayed against *every* route, so the policy
gradient can sum over actions exactly instead of sampling a noisy estimate.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import blake2s
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rag_agent.retrieval.advanced_search import bilingual_terms
from rag_agent.ranking.learning import Params, binary_cross_entropy, sigmoid
from rag_agent.ranking.ranking_math import FloatArray

TokenIds = NDArray[np.int64]
ROUTES = ("graph", "neural", "both")
HEADS, WIDTH, LENGTH = 3, 12, 12
DEPTH = WIDTH // HEADS
PAD, CLS, BUCKETS = 0, 1, 512
SHAPES = {
    "token": (BUCKETS + 2, WIDTH), "position": (LENGTH, WIDTH),
    "qkv": (WIDTH, 3 * WIDTH), "output": (WIDTH, WIDTH),
    "expand": (WIDTH, WIDTH * 2), "contract": (WIDTH * 2, WIDTH),
    "readout": (WIDTH, len(ROUTES)), "bias": (len(ROUTES),),
}


def tokens(question: str) -> list[str]:
    return ["[CLS]", *bilingual_terms(question)[:LENGTH - 1]]


def encode(questions: Sequence[str]) -> TokenIds:
    """Fixed buckets avoid serializing a vocabulary of private corrections."""
    ids = np.full((len(questions), LENGTH), PAD, dtype=np.int64)
    ids[:, 0] = CLS
    for i, question in enumerate(questions):
        for j, term in enumerate(tokens(question)[1:], 1):
            key = blake2s(term.encode(), digest_size=4).digest()
            ids[i, j] = 2 + int.from_bytes(key, "little") % BUCKETS
    return ids


def initialize(seed: int) -> Params:
    rng = np.random.default_rng(seed)
    weights: Params = {}
    for name, shape in SHAPES.items():
        scale = 0.15 if name in ("token", "position") else WIDTH ** -0.5
        weights[name] = rng.normal(0, scale, shape)
    weights["bias"].fill(0)
    return weights


def parse_weights(raw: dict[str, Any]) -> Params:
    if raw.keys() != SHAPES.keys():
        raise ValueError("Missing or unknown Transformer weights.")
    weights: Params = {}
    for name, shape in SHAPES.items():
        array = np.asarray(raw[name])
        if (array.shape != shape or array.dtype.kind not in "fiu"
                or not np.isfinite(array).all() or np.abs(array).max() > 100):
            raise ValueError("Invalid Transformer weights.")
        weights[name] = array.astype(np.float64)
    return weights


def _softmax(x: FloatArray) -> FloatArray:
    values = np.exp(x - x.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def _normalize(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    centered = x - x.mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
    return centered * inv, inv


def _norm_grad(d: FloatArray, normalized: FloatArray, inv: FloatArray) -> FloatArray:
    along = (d * normalized).mean(axis=-1, keepdims=True)
    return inv * (d - d.mean(axis=-1, keepdims=True) - normalized * along)


@dataclass
class Cache:
    x: FloatArray
    q: FloatArray
    k: FloatArray
    v: FloatArray
    attention: FloatArray
    joined: FloatArray
    first: FloatArray
    inv1: FloatArray
    hidden: FloatArray
    last: FloatArray
    inv2: FloatArray


def forward(ids: TokenIds, p: Params) -> tuple[FloatArray, Cache]:
    """Project to (batch, head, position, depth), mask padded keys, then join heads."""
    x = p["token"][ids] + p["position"]
    qkv = (x @ p["qkv"]).reshape(len(ids), LENGTH, 3, HEADS, DEPTH)
    q, k, v = qkv.transpose(2, 0, 3, 1, 4)
    scores = q @ k.swapaxes(-2, -1) / np.sqrt(DEPTH)
    attention = _softmax(np.where(ids[:, None, None, :] != PAD, scores, -np.inf))
    joined = (attention @ v).transpose(0, 2, 1, 3).reshape(x.shape)
    first, inv1 = _normalize(x + joined @ p["output"])
    hidden = np.tanh(first @ p["expand"])
    last, inv2 = _normalize(first + hidden @ p["contract"])
    logits = last[:, 0] @ p["readout"] + p["bias"]
    return logits, Cache(x, q, k, v, attention, joined, first, inv1, hidden, last, inv2)


def _project_grad(x: FloatArray, d: FloatArray) -> FloatArray:
    return x.reshape(-1, x.shape[-1]).T @ d.reshape(-1, d.shape[-1])


def _backward(ids: TokenIds, p: Params, c: Cache, delta: FloatArray) -> Params:
    g: Params = {"readout": c.last[:, 0].T @ delta, "bias": delta.sum(axis=0)}
    d = np.zeros_like(c.last)
    d[:, 0] = delta @ p["readout"].T
    d = _norm_grad(d, c.last, c.inv2)
    g["contract"] = _project_grad(c.hidden, d)
    dh = (d @ p["contract"].T) * (1 - c.hidden**2)
    g["expand"] = _project_grad(c.first, dh)
    dx = _norm_grad(d + dh @ p["expand"].T, c.first, c.inv1)
    g["output"] = _project_grad(c.joined, dx)

    heads = (dx @ p["output"].T).reshape(len(ids), LENGTH, HEADS, DEPTH)
    heads = heads.transpose(0, 2, 1, 3)
    dv = c.attention.swapaxes(-2, -1) @ heads
    da = heads @ c.v.swapaxes(-2, -1)
    # Softmax Jacobian-vector product, followed by the scaled dot product.
    ds = c.attention * (da - (da * c.attention).sum(axis=-1, keepdims=True)) / np.sqrt(DEPTH)
    dq = ds @ c.k
    dk = ds.swapaxes(-2, -1) @ c.q
    dqkv = np.stack((dq, dk, dv), axis=2).transpose(0, 3, 2, 1, 4)
    dqkv = dqkv.reshape(len(ids), LENGTH, 3 * WIDTH)
    g["qkv"] = _project_grad(c.x, dqkv)
    dx += dqkv @ p["qkv"].T
    g["position"] = dx.sum(axis=0)
    g["token"] = np.zeros_like(p["token"])
    np.add.at(g["token"], ids, dx)
    return g


def objective(ids: TokenIds, rewards: FloatArray, p: Params) -> tuple[float, Params]:
    """Minimize expected failure plus a binary success loss for each action."""
    if not len(ids) or rewards.shape != (len(ids), len(ROUTES)) or not np.isin(rewards, [0, 1]).all():
        raise ValueError("Each question needs one binary reward per route.")
    logits, cache = forward(ids, p)
    policy = _softmax(logits)
    expected = (policy * rewards).sum(axis=1, keepdims=True)
    advantage = rewards - expected
    loss = binary_cross_entropy(logits, rewards) + 1 - float(expected.mean())
    delta = (sigmoid(logits) - rewards) / rewards.size - policy * advantage / len(ids)
    return loss, _backward(ids, p, cache, delta)


def fit(ids: TokenIds, rewards: FloatArray, seed: int) -> tuple[Params, list[float]]:
    """Mini-batch Adam with deterministic shuffles. Validation is never backpropagated."""
    p = initialize(seed)
    rng = np.random.default_rng(seed)
    first = {k: np.zeros_like(v) for k, v in p.items()}
    second = {k: np.zeros_like(v) for k, v in p.items()}
    history = [objective(ids, rewards, p)[0]]
    step = 0
    for _ in range(12):
        order = rng.permutation(len(ids))
        for start in range(0, len(ids), 32):
            batch = order[start:start + 32]
            _, gradient = objective(ids[batch], rewards[batch], p)
            step += 1
            for k, grad in gradient.items():
                first[k] = 0.9 * first[k] + 0.1 * grad
                second[k] = 0.999 * second[k] + 0.001 * grad**2
                m = first[k] / (1 - 0.9**step)
                v = second[k] / (1 - 0.999**step)
                p[k] -= 0.008 * m / (np.sqrt(v) + 1e-8)
        history.append(objective(ids, rewards, p)[0])
    return p, history
