"""Offline policy training, calibration and safe selection for Atlas retrieval.

Reward is one for a relevant first source or a correct abstention. It measures
retrieval on a fixed corpus, never whether an answer is true. The three actions
are graph, neural and neural with graph fallback on an empty result.
"""
from __future__ import annotations

import json
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document
from numpy.typing import NDArray

from rag_agent.config import ROOT, TRAINING_DIR
from rag_agent.retrieval.library import Library
from rag_agent.ranking import neural
from rag_agent.ranking.benchmark_data import BENCHMARK_PATH, load_benchmark
from rag_agent.ranking.experiments import augment
from rag_agent.ranking.learning import sigmoid
from rag_agent.ranking.ranker import save_json
from rag_agent.ranking.ranking_math import FloatArray
from rag_agent.ranking.training import Example
from rag_agent.ranking.transformer import ROUTES, encode, fit, forward, parse_weights, tokens

RUNS = ROOT / "output" / "adaptive"
BUNDLED = TRAINING_DIR / "adaptive.json"
FORMAT = 1
Record = dict[str, Any]


def replay(docs: list[Document], rows: list[Example], reference: Record) -> FloatArray:
    """Use the frozen demo reranker even if a different local candidate is active."""
    store = neural.EnhancedStore(docs, "local-neural", checkpoint=reference)
    rewards = np.empty((len(rows), len(ROUTES)))
    for i, row in enumerate(rows):
        graph = [d for d, _ in store.index.rank(row.question, k=1)]
        learned = store.similarity_search(row.question, k=1)
        for j, hits in enumerate((graph, learned, learned or graph)):
            rewards[i, j] = hits[0].metadata["source"] in row.relevant if hits else not row.relevant
    return rewards


def update_reliability(rewards: FloatArray, prior: FloatArray | None = None) -> FloatArray:
    """Independent Beta-Bernoulli updates. Columns store alpha and beta."""
    if prior is None:
        prior = np.ones((len(ROUTES), 2))
    if (prior.shape != (len(ROUTES), 2) or not np.isfinite(prior).all() or (prior <= 0).any()
            or rewards.ndim != 2 or rewards.shape[1] != len(ROUTES)
            or not np.isin(rewards, [0, 1]).all()):
        raise ValueError("Supply positive priors and one binary reward per route.")
    successes = rewards.sum(axis=0)
    return prior + np.column_stack((successes, len(rewards) - successes))


def _means(posterior: FloatArray) -> FloatArray:
    return posterior[:, 0] / posterior.sum(axis=1)


def calibration(confidence: FloatArray, actual: FloatArray) -> dict[str, float]:
    """Brier score and expected calibration error with ten equal-width bins."""
    bins = np.minimum((confidence * 10).astype(int), 9)
    errors = np.bincount(bins, weights=confidence - actual, minlength=10)
    return {"brier": float(((confidence - actual)**2).mean()),
            "ece": float(np.abs(errors).sum() / len(confidence))}


# Keep at least half the weight on the question, since the unconditional route
# average is identical for every query. A cost can discourage a second lookup.
GENES = ("temperature", "posterior_weight", "fallback_cost")
LOW = np.array([0.5, 0.0, 0.0])
HIGH = np.array([4.0, 0.5, 0.15])


def _decide(logits: FloatArray, posterior: FloatArray,
            genes: FloatArray) -> tuple[FloatArray, NDArray[np.intp]]:
    temperature, shrinkage, fallback_cost = genes
    estimates = (1 - shrinkage) * sigmoid(logits / temperature) + shrinkage * _means(posterior)
    utility = estimates - np.array([0, 0, fallback_cost])
    return estimates, np.argmax(utility, axis=1)


def evolve(logits: FloatArray, rewards: FloatArray, posterior: FloatArray,
           seed: int) -> tuple[FloatArray, list[Record]]:
    """Search validation utility using elite selection, crossover and mutation."""
    rng = np.random.default_rng(seed)
    population = rng.uniform(LOW, HIGH, (12, len(LOW)))
    population[0] = [1, 0, 0]  # include the uncalibrated policy
    history: list[Record] = []
    rows = np.arange(len(logits))
    for generation in range(6):
        scores: list[float] = []
        for genes in population:
            estimates, choice = _decide(logits, posterior, genes)
            earned = rewards[rows, choice]
            brier = ((estimates[rows, choice] - earned)**2).mean()
            scores.append(float(earned.mean() - 0.1 * brier))
        order = np.argsort(-np.asarray(scores), kind="stable")
        elite = population[order[:4]]
        history.append({"generation": generation, "fitness": scores[order[0]],
                        "genes": elite[0].tolist()})
        parents = elite[rng.integers(len(elite), size=(2, 8))]
        mask = rng.uniform(0.0, 1.0, (8, len(LOW))) < 0.5
        children: FloatArray = parents[1].copy()
        children[mask] = parents[0][mask]
        children += rng.normal(0.0, 1.0, (8, len(LOW))) * (HIGH - LOW) * 0.1
        population = np.vstack((elite, np.clip(children, LOW, HIGH)))
    return population[0], history


def _metrics(rows: list[Example], logits: FloatArray, rewards: FloatArray,
             posterior: FloatArray, genes: FloatArray) -> Record:
    estimates, choice = _decide(logits, posterior, genes)
    picked = np.arange(len(rows)), choice
    earned = rewards[picked]
    answerable = np.array([bool(row.relevant) for row in rows])
    unknown = int((~answerable).sum())
    return {
        "questions": len(rows), "unknown": unknown,
        "top1": float(earned[answerable].mean()),
        "abstention": float(earned[~answerable].mean()) if unknown else None,
        "overall": float(earned.mean()),
        "fixed_routes": dict(zip(ROUTES, rewards.mean(axis=0).tolist(), strict=True)),
        "route_counts": {name: int((choice == i).sum()) for i, name in enumerate(ROUTES)},
        # Same selected routes, with and without temperature and Bayesian shrinkage.
        "raw": calibration(sigmoid(logits[picked]), earned),
        "calibrated": calibration(estimates[picked], earned),
    }


def build(*, seed: int = 42, library: Library | None = None) -> Record:
    docs, splits = load_benchmark()
    train, validation = splits["train"], splits["validation"]
    count = len(train)
    reference = neural.read_checkpoint(neural.BUNDLED)
    benchmark = neural.digest({
        "documents": [(d.metadata["source"], d.page_content) for d in docs],
        "rows": [[(r.question, sorted(r.relevant)) for r in group] for group in (train, validation)],
    })
    approved = 0
    train_docs = docs.copy()
    if library is not None:
        # augment excludes benchmark overlaps, edits, duplicates and conflicting labels.
        approved = augment(train_docs, splits, library)
        if not approved:
            raise ValueError("No new eligible approved corrections. No model was changed.")

    rewards = replay(docs, train[:count], reference)
    posterior = update_reliability(rewards)
    if approved:
        extra = replay(train_docs, train[count:], reference)
        posterior = update_reliability(extra, posterior)
        rewards = np.vstack((rewards, extra))
    weights, losses = fit(encode([r.question for r in train]), rewards, seed)
    logits, _ = forward(encode([r.question for r in validation]), weights)
    outcomes = replay(docs, validation, reference)
    genes, search = evolve(logits, outcomes, posterior, seed)
    payload: Record = {
        "format": FORMAT, "seed": seed, "routes": list(ROUTES), "benchmark": benchmark,
        "reference_neural": reference["version"], "training_examples": len(train),
        "feedback_examples": approved, "loss": losses, "evolution": search,
        "posterior": posterior.tolist(), "gene_names": list(GENES), "genes": genes.tolist(),
        "validation": _metrics(validation, logits, outcomes, posterior, genes),
        "weights": {name: value.tolist() for name, value in weights.items()},
    }
    return {**payload, "version": neural.digest(payload)[:20]}


def _path(version: str, runs: Path) -> Path:
    if version == "bundled":
        return BUNDLED
    if not re.fullmatch("[0-9a-f]{20}", version):
        raise ValueError("Unknown adaptive model version.")
    return runs / f"{version}.json"


def _read(version: str, runs: Path) -> Record:
    """Validate integrity, compatibility and numeric bounds before any inference."""
    path = _path(version, runs)
    try:
        if path.stat().st_size > 1_000_000:
            raise ValueError("Oversized checkpoint.")
        data: Record = json.loads(path.read_bytes())
        key = data.pop("version")
        if (key != neural.digest(data)[:20] or version not in ("bundled", key)
                or data["format"] != FORMAT or data["routes"] != list(ROUTES)
                or data["gene_names"] != list(GENES)):
            raise ValueError("Incompatible checkpoint.")
        if version == "bundled" and data["feedback_examples"] != 0:
            raise ValueError("Bundled policy contains feedback.")
        genes = np.asarray(data["genes"], dtype=np.float64)
        posterior = np.asarray(data["posterior"], dtype=np.float64)
        if (genes.shape != LOW.shape or not ((LOW <= genes) & (genes <= HIGH)).all()
                or posterior.shape != (len(ROUTES), 2) or not (posterior >= 1).all()
                or not (posterior.sum(axis=1) == data["training_examples"] + 2).all()):
            raise ValueError("Invalid policy parameters.")
        data["weights"] = parse_weights(data["weights"])
        return {**data, "version": key}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError("Missing or invalid adaptive checkpoint.") from exc


def train_candidate(*, seed: int = 42, library: Library | None = None,
                    runs: Path = RUNS) -> Record:
    """The training CLI only publishes candidates under output, never to ranking_models/."""
    data = build(seed=seed, library=library)
    save_json(_path(data["version"], runs), data)
    _read(data["version"], runs)
    report = {k: v for k, v in data.items() if k != "weights"}
    report["eligible"] = eligible(data, _read("bundled", runs))
    return report


def _selection(runs: Path) -> dict[str, str]:
    path = runs / "selection.json"
    if not path.exists():
        return {"active": "bundled", "previous": ""}
    try:
        choices = json.loads(path.read_bytes())
        return {k: str(choices[k]) for k in ("active", "previous")}
    except (ValueError, KeyError, OSError, TypeError, RecursionError) as exc:
        raise ValueError("Invalid adaptive selection.") from exc


def eligible(candidate: Record, bundled: Record) -> bool:
    """Use only like-for-like validation results. Never read an exam report here."""
    try:
        scores, baseline = candidate["validation"], bundled["validation"]
        return bool(
            candidate["benchmark"] == bundled["benchmark"]
            and candidate["reference_neural"] == bundled["reference_neural"]
            and scores["questions"] == baseline["questions"]
            and scores["unknown"] == baseline["unknown"]
            and 0.60 <= scores["top1"] <= 1
            and 0.50 <= scores["abstention"] <= 1
            and baseline["overall"] - 0.025 <= scores["overall"] <= 1
        )
    except (KeyError, TypeError):
        return False


def select(version: str | None = None, *, runs: Path = RUNS) -> str:
    """Switch a single atomic pointer, or restore the previous choice."""
    state = _selection(runs)
    old = state["active"]
    rollback = version is None
    if version is None:
        version = state["previous"]
        if not version:
            raise ValueError("No previous adaptive model.")
    model = _read(version, runs)
    if not rollback and version != "bundled" and not eligible(model, _read("bundled", runs)):
        raise ValueError("Adaptive candidate failed validation. Active policy unchanged.")
    if version != old:
        save_json(runs / "selection.json", {"active": version, "previous": old})
    return str(model["version"])


def status(*, runs: Path = RUNS) -> Record:
    state = _selection(runs)
    model = _read(state["active"], runs)
    return {**state, **{k: v for k, v in model.items() if k != "weights"}}


def exam(*, runs: Path = RUNS) -> Record:
    """Measure the active, frozen policy and fixed routes without any selection or fit."""
    model = _read(_selection(runs)["active"], runs)
    reference = neural.read_checkpoint(neural.BUNDLED)
    if (model["reference_neural"] != reference["version"]
            or reference["benchmark"] != sha256(BENCHMARK_PATH.read_bytes()).hexdigest()
            or model["benchmark"] != _read("bundled", runs)["benchmark"]):
        raise ValueError("Benchmark or reference model changed. Cannot compare frozen policies.")
    docs, splits = load_benchmark()
    rows = splits["test"]
    logits, _ = forward(encode([r.question for r in rows]), model["weights"])
    rewards = replay(docs, rows, reference)
    scores = _metrics(rows, logits, rewards, np.asarray(model["posterior"]), np.asarray(model["genes"]))
    report = {"version": model["version"], "split": "test", "results": scores}
    save_json(runs / f"test-{model['version']}.json", report)
    return report


def inspect(question: str, *, runs: Path = RUNS) -> Record:
    """Return numeric CLS attention per head for the supplied query, excluding pads."""
    if not question.strip():
        raise ValueError("Enter a nonempty question.")
    model = _read(_selection(runs)["active"], runs)
    posterior = np.asarray(model["posterior"])
    logits, cache = forward(encode([question]), model["weights"])
    estimates, choice = _decide(logits, posterior, np.asarray(model["genes"]))
    terms = tokens(question)
    return {
        "available": True, "version": model["version"], "route": ROUTES[choice[0]],
        "reference_neural": model["reference_neural"],
        "confidence": float(estimates[0, choice[0]]),
        "probabilities": dict(zip(ROUTES, estimates[0].tolist(), strict=True)),
        "reliability": dict(zip(ROUTES, _means(posterior).tolist(), strict=True)),
        "tokens": terms, "cls_attention": cache.attention[0, :, 0, :len(terms)].tolist(),
    }


def advice(question: str, *, runs: Path = RUNS) -> Record:
    """Keep the normal search fallback available if an optional policy is absent."""
    try:
        result = inspect(question, runs=runs)
        return {k: v for k, v in result.items() if k not in ("tokens", "cls_attention")}
    except ValueError:
        return {"available": False, "version": None, "route": "both", "confidence": 0.0,
                "reliability": {}, "probabilities": {}}
