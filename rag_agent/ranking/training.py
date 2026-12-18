"""Train and evaluate a linear document ranker on explicit, labelled examples."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

from rag_agent.config import CHUNK_SIZE, FIXTURES_DIR, TOP_K
from rag_agent.retrieval.search import LocalIndex
from rag_agent.ranking.ranking_math import FloatArray, fit_weights

# Do not read the user's library or silently pick up newly added data files.
SAMPLES = {
    "api.md": "9895aed9ce75e4454c9a1f48d56805052b25ad50d159fe7f51ed9ad28a98f514",
    "atlas_lab.md": "a831207714a958e99a2c165c3b095cbd741871f892b10252ad43ee363f637fe1",
    "policy.md": "d67e19ed2e13faba99812f75826c85b77c1a21b77d06be740cc0997c2a04af97",
}


@dataclass(frozen=True)
class Example:
    question: str
    relevant: frozenset[str]
    group: str


@dataclass
class Dataset:
    docs: list[Document]
    train: list[Example]
    test: list[Example]


class _Label(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, hide_input_in_errors=True)
    question: str = Field(min_length=1)
    group: str = Field(min_length=1)
    split: Literal["train", "test"]
    relevant: list[str]


class _DatasetFile(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    samples: list[str] = Field(default_factory=list)
    extras: dict[str, str] = Field(default_factory=dict)
    examples: list[_Label]


def load_dataset(path: Path) -> Dataset:
    """Only explicitly listed, short passages are eligible for this benchmark."""
    raw = _DatasetFile.model_validate_json(path.read_bytes())
    corpus: dict[str, str] = {}
    for name in raw.samples:
        if name not in SAMPLES or name in corpus:
            raise ValueError("Choose distinct names from the three fictional sample files.")
        source = FIXTURES_DIR / name
        if source.is_symlink():
            raise ValueError("Sample files cannot be symlinks.")
        text = source.read_text(encoding="utf-8")
        if hashlib.sha256(text.encode()).hexdigest() != SAMPLES[name]:
            raise ValueError(f"Original sample {name} changed. Use extras for custom examples.")
        corpus[name] = text
    for name, text in raw.extras.items():
        if not re.fullmatch(r"[\w-]+\.md", name) or name in corpus:
            raise ValueError("Use distinct short .md labels for extra passages.")
        if not text.strip() or len(text) > CHUNK_SIZE:
            raise ValueError(f"Each extra passage needs 1–{CHUNK_SIZE} characters.")
        corpus[name] = text
    if len(corpus) < 2:
        raise ValueError("Ranking requires at least two documents.")
    docs = [Document(page_content=text, metadata={"source": name}) for name, text in corpus.items()]

    groups: dict[str, str] = {}
    questions: set[str] = set()
    splits: dict[str, list[Example]] = {"train": [], "test": []}
    for i, row in enumerate(raw.examples, 1):
        q, group, split = row.question, row.group.casefold(), row.split
        canonical = " ".join(re.findall(r"\w+", q.casefold()))
        if not canonical or canonical in questions:
            raise ValueError(f"Duplicate or empty question at example {i}.")
        questions.add(canonical)
        if groups.setdefault(group, split) != split:
            raise ValueError(f"Group {group} spans both training and test sets.")
        labels = row.relevant
        if any(n not in corpus for n in labels):
            raise ValueError(f"Example {i} has invalid relevant document names.")
        if len(labels) != len(set(labels)) or (not labels and split == "train"):
            raise ValueError(f"Example {i} needs distinct labels. Only tests may have no answer.")
        splits[split].append(Example(q, frozenset(labels), group))
    if not splits["train"] or not any(row.relevant for row in splits["test"]):
        raise ValueError("Include training examples and at least one answerable test question.")
    return Dataset(docs, splits["train"], splits["test"])


def train_weights(
    docs: list[Document], examples: list[Example], *,
    steps: int, learning_rate: float, l2: float,
) -> tuple[FloatArray, list[float]]:
    # Feature extraction uses the same vectorizer as live trained search.
    index = LocalIndex(docs, "local-hybrid")
    features = np.stack([index.feature_matrix(row.question) for row in examples])
    # A two-source question gives each supporting document half the target mass.
    targets = np.array([[doc.metadata["source"] in row.relevant for doc in docs]
                        for row in examples], dtype=np.float64)
    targets /= targets.sum(axis=1, keepdims=True)
    return fit_weights(features, targets, steps=steps, learning_rate=learning_rate, l2=l2)


def retrieval_metrics(
    ranked: list[str], relevant: frozenset[str], k: int,
) -> dict[str, float]:
    """Precision uses k slots even when fewer hits survive filtering. RR uses the full list."""
    if not relevant or k < 1:
        raise ValueError("Use an answerable query and a positive k.")
    hits = len(relevant.intersection(ranked[:k]))
    rr = next((1.0 / rank for rank, name in enumerate(ranked, 1) if name in relevant), 0.0)
    return {"top1": float(rr == 1), "precision_at_k": hits / k,
            "recall_at_k": hits / len(relevant), "reciprocal_rank": rr}


def evaluate_index(index: LocalIndex, examples: list[Example], k: int = TOP_K) -> dict[str, Any]:
    """Macro-average answerable queries. Measure empty retrieval separately."""
    rows: list[dict[str, Any]] = []
    metrics: list[dict[str, float]] = []
    empty = 0
    for example in examples:
        ranked = index.rank(example.question, k=len(index.docs))
        names = [doc.metadata["source"] for doc, _ in ranked]
        row: dict[str, Any] = {"question": example.question, "group": example.group,
                               "relevant": sorted(example.relevant), "returned": names[:k]}
        if example.relevant:
            scores = retrieval_metrics(names, example.relevant, k)
            metrics.append(scores)
            row.update(scores)
        else:
            empty += int(not names)
        rows.append(row)
    n = len(metrics)
    if not n:
        raise ValueError("At least one answerable example is needed to compute metrics.")
    return {
        "answerable": n, "first_hits": int(sum(x["top1"] for x in metrics)),
        "precision_at_k": sum(x["precision_at_k"] for x in metrics) / n,
        "recall_at_k": sum(x["recall_at_k"] for x in metrics) / n,
        "mrr": sum(x["reciprocal_rank"] for x in metrics) / n,
        "no_answer": len(rows) - n, "empty_for_no_answer": empty, "cases": rows,
    }
