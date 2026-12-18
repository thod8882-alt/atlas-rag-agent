"""NumPy models for two questions: which document wins, and is there evidence?"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from rag_agent.ranking.ranking_math import FloatArray

Params = dict[str, FloatArray]
Record = dict[str, Any]
HIDDEN = 8
BATCH_SIZE = 32
MAX_EPOCHS = 60
PATIENCE = 8


@dataclass(frozen=True)
class _Trial:
    name: str
    activation: str = "linear"
    optimizer: str = "adam"
    schedule: str = "decay"
    rate: float = 0.02
    l1: float = 0.0
    l2: float = 0.01
    dropout: float = 0.0


def sigmoid(logits: FloatArray) -> FloatArray:
    """Stable logistic probabilities, even for very negative scores."""
    return np.exp(-np.logaddexp(0.0, -logits))


def binary_cross_entropy(logits: FloatArray, labels: FloatArray) -> float:
    """Mean binary cross-entropy from logits, avoiding log of a rounded probability."""
    return float(np.logaddexp(0.0, np.where(labels == 1, -logits, logits)).mean())


def _numbers(values: ArrayLike) -> FloatArray:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or not np.isfinite(raw).all():
        raise ValueError("Expected finite real numbers.")
    return np.asarray(raw, dtype=np.float64)


def _features(values: ArrayLike) -> FloatArray:
    x = _numbers(values)
    if x.ndim != 3 or x.size == 0:
        raise ValueError("Expected a nonempty (questions, documents, features) tensor.")
    return x


def _labels(values: ArrayLike, x: FloatArray) -> FloatArray:
    y = np.asarray(values)
    if y.dtype.kind not in "biuf" or y.shape != x.shape[:2] or not np.isin(y, [0, 1]).all():
        raise ValueError("Each question and document needs one binary label.")
    return np.asarray(y, dtype=np.float64)


def _standardizer(train: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Only training examples contribute to the normalization statistics."""
    rows = train.reshape(-1, train.shape[-1])
    scale = rows.std(axis=0)
    return rows.mean(axis=0), np.where(scale > 1e-10, scale, 1.0)


def _pool(x: FloatArray) -> FloatArray:
    # Absolute support and how far the strongest match stands out in each feature.
    peak = x.max(axis=1)
    return np.concatenate((peak, peak - x.mean(axis=1)), axis=1)


def _initialize(width: int, activation: str, rng: np.random.Generator) -> Params:
    if activation == "linear":
        return {"w": np.zeros(width), "b": np.zeros(1)}
    return {
        "w": rng.normal(0, np.sqrt(2 / width), (width, HIDDEN)),
        "b": np.zeros(HIDDEN),
        "v": rng.normal(0, np.sqrt(1 / HIDDEN), HIDDEN),
    }


def _forward(
    x: FloatArray, p: Params, activation: str, mask: FloatArray | None = None
) -> tuple[FloatArray, FloatArray]:
    """A single linear neuron or a hidden layer followed by a linear readout."""
    z = x @ p["w"] + p["b"]
    if activation == "linear":
        return z, x
    if activation == "relu":
        hidden = np.maximum(z, 0)
    elif activation == "sigmoid":
        hidden = sigmoid(z)
    else:
        hidden = np.tanh(z)
    used = hidden if mask is None else hidden * mask
    return used @ p["v"], hidden


def _dropout(rng: np.random.Generator, size: int, rate: float) -> FloatArray:
    """Both members of a pair see the same neurons. Scale surviving units during training."""
    return (rng.random((size, 1, HIDDEN)) >= rate) / (1.0 - rate)


def _gradient(
    x: FloatArray, y: FloatArray, p: Params, trial: _Trial, mask: FloatArray | None = None
) -> Params:
    """Backpropagate BCE through a gate batch or a batch of (positive, negative) pairs."""
    z, hidden = _forward(x, p, trial.activation, mask)
    paired = x.ndim == 3
    logits = z[:, 0] - z[:, 1] if paired else z
    delta = (sigmoid(logits) - y) / y.size
    if paired:
        # Raising the negative score has exactly the opposite effect on the margin.
        delta = np.stack((delta, -delta), axis=1)
    flat = x.reshape(-1, x.shape[-1])
    if trial.activation == "linear":
        grad = {"w": flat.T @ delta.ravel(), "b": np.array([delta.sum()])}
    else:
        if trial.activation == "relu":
            slope = hidden > 0
        elif trial.activation == "sigmoid":
            slope = hidden * (1 - hidden)
        else:
            slope = 1 - hidden**2
        upstream = delta[..., None] * (mask if mask is not None else 1.0)
        dz = (upstream * p["v"] * slope).reshape(-1, HIDDEN)
        grad = {
            "w": flat.T @ dz,
            "b": dz.sum(axis=0),
            "v": (upstream * hidden).reshape(-1, HIDDEN).sum(axis=0),
        }
    for name in grad:
        if name != "b":
            grad[name] += trial.l1 * np.sign(p[name]) + trial.l2 * p[name]
    return grad


def _hard_pairs(x: FloatArray, y: FloatArray, scores: FloatArray) -> FloatArray:
    """Match every positive to the highest-scoring incorrect document for its query."""
    negative = np.where(y == 0, scores, -np.inf).argmax(axis=1)
    q, positive = np.nonzero((y == 1) & (y == 0).any(axis=1, keepdims=True))
    return np.stack((x[q, positive], x[q, negative[q]]), axis=1)


def _metrics(x: FloatArray, y: FloatArray, p: Params, activation: str) -> tuple[float, float]:
    scores, _ = _forward(x, p, activation)
    if x.ndim == 2:
        return binary_cross_entropy(scores, y), float(((scores >= 0) == y).mean())
    hardest = np.where(y == 0, scores, -np.inf).max(axis=1, keepdims=True)
    margins = (scores - hardest)[(y == 1) & np.isfinite(hardest)]
    loss = binary_cross_entropy(margins, np.ones_like(margins)) if margins.size else 0.0
    answerable = y.any(axis=1)
    hits = y[np.arange(len(y)), scores.argmax(axis=1)]
    return loss, float(hits[answerable].mean()) if answerable.any() else 0.0


def _run(
    trial: _Trial, x: FloatArray, y: FloatArray, vx: FloatArray, vy: FloatArray, seed: int
) -> tuple[Params, list[Record], Record]:
    rng = np.random.default_rng(seed)
    p = _initialize(x.shape[-1], trial.activation, rng)
    first = {name: np.zeros_like(a) for name, a in p.items()}
    second = {name: np.zeros_like(a) for name, a in p.items()}
    step = 0
    history: list[Record] = []
    best: Params = {}
    best_epoch = 0
    # If the validation split has no rankable pairs, training loss is the only signal.
    validate = x.ndim == 2 or bool((vy.any(axis=1) & (vy == 0).any(axis=1)).any())
    monitor = "val_loss" if validate else "loss"
    for epoch in range(MAX_EPOCHS + 1):
        rate = trial.rate / np.sqrt(1 + epoch / 15) if trial.schedule == "decay" else trial.rate
        loss, acc = _metrics(x, y, p, trial.activation)
        val_loss, val_acc = _metrics(vx, vy, p, trial.activation)
        history.append({
            "epoch": epoch, "learning_rate": float(rate), "loss": loss, "accuracy": acc,
            "val_loss": val_loss, "val_accuracy": val_acc,
        })
        if not best or history[-1][monitor] < history[best_epoch][monitor] - 1e-6:
            best = {key: value.copy() for key, value in p.items()}
            best_epoch = epoch
        if epoch == MAX_EPOCHS or epoch - best_epoch >= PATIENCE:
            break

        batch_x, batch_y = x, y
        if x.ndim == 3:
            scores, _ = _forward(x, p, trial.activation)
            batch_x = _hard_pairs(x, y, scores)
            if not len(batch_x):
                break
            batch_y = np.ones(len(batch_x))
        order = rng.permutation(len(batch_x))
        for start in range(0, len(order), BATCH_SIZE):
            index = order[start : start + BATCH_SIZE]
            mask = _dropout(rng, len(index), trial.dropout) if trial.dropout else None
            grad = _gradient(batch_x[index], batch_y[index], p, trial, mask)
            step += 1
            for name, g in grad.items():
                if trial.optimizer == "adam":
                    first[name] = 0.9 * first[name] + 0.1 * g
                    second[name] = 0.999 * second[name] + 0.001 * g**2
                    m = first[name] / (1 - 0.9**step)
                    v = second[name] / (1 - 0.999**step)
                    g = m / (np.sqrt(v) + 1e-8)
                p[name] -= rate * g
    summary = {
        **asdict(trial), **history[best_epoch], "task": "ranker" if x.ndim == 3 else "gate",
        "epochs_run": len(history) - 1, "monitor": monitor,
    }
    return best, history, summary


def _select(
    trials: list[_Trial], x: FloatArray, y: FloatArray, vx: FloatArray, vy: FloatArray, seed: int,
    experiments: list[Record],
) -> tuple[Record, list[Record], FloatArray]:
    mean, scale = _standardizer(x)
    train, valid = (x - mean) / scale, (vx - mean) / scale
    results = [_run(trial, train, y, valid, vy, seed) for trial in trials]
    p, history, best = min(results, key=lambda run: run[2][run[2]["monitor"]])
    for _, _, record in results:
        record["selected"] = record is best
        experiments.append(record)
    layer = {
        "mean": mean.tolist(), "scale": scale.tolist(), "activation": best["activation"],
        **{name: value.tolist() for name, value in p.items()},
    }
    logits, _ = _forward(valid, p, best["activation"])
    return layer, history, logits


def _threshold(confidence: FloatArray, labels: FloatArray) -> float:
    """Maximize validation balanced accuracy. Break ties in favor of fewer false accepts."""
    yes = labels == 1
    if not yes.any() or yes.all():
        return 0.5
    values = np.unique(confidence)
    candidates = np.r_[0.0, 0.5, 1.0, (values[1:] + values[:-1]) / 2]
    accepted = confidence[:, None] >= candidates
    tp = accepted[yes].sum(axis=0)
    fp = accepted[~yes].sum(axis=0)
    # Integer form of (true positive rate - false positive rate) avoids rounding ties.
    quality = tp * (~yes).sum() - fp * yes.sum()
    order = np.lexsort((abs(candidates - 0.5), fp, -quality))
    return float(candidates[order[0]])


def calibrated_threshold(confidence: FloatArray, supported: FloatArray, labels: FloatArray) -> float:
    """Tune the complete policy. A failed evidence check is always a rejection."""
    if confidence.shape != labels.shape or supported.shape != labels.shape:
        raise ValueError("Provide one score and support decision per example.")
    # A shape check already rejected these questions. Tune only for the queries
    # reaching the classifier, and retain its neutral cutoff if a class is absent.
    remaining = supported.astype(bool)
    return _threshold(confidence[remaining], labels[remaining])


def fit_model(x: ArrayLike, y: ArrayLike, vx: ArrayLike, vy: ArrayLike, *, seed: int = 42,
              neural_only: bool = False) -> Record:
    """Train and select a reranker and a separate logistic evidence gate.

    x and vx have shape (questions, documents, features). Their document counts
    may differ. Binary labels allow zero or several positives per query.
    Validation selects checkpoints and the evidence threshold. Without any
    validation pairs, the ranking experiment reports training loss as its monitor.
    Returns JSON-safe parameters, experiment summaries and both training curves.
    """
    train, valid = _features(x), _features(vx)
    labels, vlabels = _labels(y, train), _labels(vy, valid)
    if train.shape[-1] != valid.shape[-1]:
        raise ValueError("Training and validation feature counts must match.")
    if type(seed) is not int or seed < 0:
        raise ValueError("Use a nonnegative integer seed.")
    experiments: list[Record] = []
    rankers = [
        _Trial("linear"), _Trial("relu", "relu"), _Trial("sigmoid", "sigmoid"),
        _Trial("tanh", "tanh"), _Trial("tanh_dropout", "tanh", dropout=0.2),
    ]
    if neural_only:
        rankers = [trial for trial in rankers if trial.activation != "linear"]
    if not (labels.any(axis=1) & (labels == 0).any(axis=1)).any():
        # With no trainable pairs, the zero-initialized layer keeps all scores tied.
        rankers = [_Trial("linear")]
    ranker, history, _ = _select(rankers, train, labels, valid, vlabels, seed, experiments)
    gates = [
        _Trial("logistic_l2"), _Trial("logistic_l1", l1=0.01, l2=0),
        _Trial("unregularized", l2=0), _Trial("constant", schedule="constant"),
        _Trial("sgd", optimizer="sgd", rate=0.1),
    ]
    has_answer = vlabels.max(axis=1)
    gate, gate_history, logits = _select(
        gates, _pool(train), labels.max(axis=1), _pool(valid), has_answer, seed, experiments
    )
    confidence = sigmoid(logits)
    threshold = _threshold(confidence, has_answer)
    model = {"version": 1, "ranker": ranker, "gate": gate, "threshold": threshold}
    return {
        "model": model, "history": history, "gate_history": gate_history, "experiments": experiments,
        "validation": {
            "gate_accuracy": float(((confidence >= threshold) == has_answer).mean()),
            "threshold_tuned": bool(np.unique(has_answer).size == 2),
        },
    }


def _predict(layer: Record, x: FloatArray, *, gate: bool) -> FloatArray:
    width = x.shape[-1]
    mean, scale = _numbers(layer["mean"]), _numbers(layer["scale"])
    if mean.shape != (width,) or scale.shape != (width,) or (scale <= 0).any():
        raise ValueError("Invalid feature standardization.")
    activation = layer["activation"]
    shapes = {"w": (width,), "b": (1,)}
    if not gate and activation in ("relu", "sigmoid", "tanh"):
        shapes = {"w": (width, HIDDEN), "b": (HIDDEN,), "v": (HIDDEN,)}
    elif activation != "linear" or "v" in layer:
        raise ValueError("Invalid layer activation.")
    p = {key: _numbers(layer[key]) for key in shapes}
    if any(p[key].shape != shape for key, shape in shapes.items()):
        raise ValueError("Model weights do not match feature dimensions.")
    logits, _ = _forward((x - mean) / scale, p, activation)
    if not np.isfinite(logits).all():
        raise ValueError("Invalid model scores.")
    return logits


def infer(model: Record, x: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Return document logits (questions, docs) and evidence probabilities (questions,).

    Accept a query when its confidence is at least model["threshold"]. The
    threshold is checked here so malformed saved models cannot bypass the gate.
    """
    samples = _features(x)
    try:
        threshold = model["threshold"]
        if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
            raise ValueError("Invalid evidence threshold.")
        if type(model["version"]) is not int or model["version"] != 1:
            raise ValueError("Incompatible learning model version.")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scores = _predict(model["ranker"], samples, gate=False)
            confidence = sigmoid(_predict(model["gate"], _pool(samples), gate=True))
        return scores, confidence
    except (KeyError, TypeError, OverflowError, FloatingPointError) as exc:
        raise ValueError("Incomplete or invalid learning model.") from exc
