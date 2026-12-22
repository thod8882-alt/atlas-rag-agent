"""Scoring helpers for evaluate.py: retrieval metrics, answer checks and latency.

Answer checks read Atlas's cited answer format, one block per quote:
"<quote> (<source>, <source>)", optionally followed by " → <derived value>".
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from rag_agent.assistant import NO_EVIDENCE_EN, NO_EVIDENCE_VI

# The fixed replies respond() gives when no passage supports an answer.
ABSTAIN = (NO_EVIDENCE_EN, NO_EVIDENCE_VI)
_WORDS = re.compile(r"\w+", re.UNICODE)
_NUMBERS = re.compile(r"[-+−]?\d+(?:[.,:]\d+)*%?")
_LIST_MARKER = re.compile(r"^\d+\.\s+")
_NEGATED = re.compile(r"\b(?:no|not|never|cannot|không|chưa|chẳng)\b|n['’]t\b", re.I)


@contextmanager
def candidate_model(directory: Path) -> Iterator[None]:
    """Use trial weights for one isolated CLI run, clearing cached weights on both sides."""
    from unittest.mock import patch
    from rag_agent import config
    from rag_agent.retrieval import custom

    custom.reset()
    try:
        with patch.object(config, "MY_MODEL_DIR", directory), patch.object(custom, "MY_MODEL_DIR", directory):
            yield
    finally:
        custom.reset()


def _squash(text: str) -> str:
    return " ".join(text.split())


def refused(result: dict[str, Any]) -> bool:
    """Only an explicit refusal earns credit on a negative question."""
    answer = str(result.get("answer", "")).strip()
    parts = [_LIST_MARKER.sub("", line).strip() for line in answer.split("\n\n") if line.strip()]
    return bool(parts) and all(part in ABSTAIN for part in parts)


def abstained(result: dict[str, Any]) -> bool:
    """An answerable question requires a cited answer."""
    return not result.get("sources") or refused(result)


def quotes(answer: str, sources: Iterable[str]) -> list[tuple[str, list[str]]] | None:
    """Split a cited answer into (quote, cited sources). None if a block cannot be read."""
    # A filename can itself contain parentheses or ", ". Match the names
    # returned by the coordinator, taking the longest complete name first.
    known = sorted(set(sources), key=len, reverse=True)
    endings = tuple(prefix + name + ")" for name in known for prefix in (" (", ", "))
    found: list[tuple[str, list[str]]] = []
    for block in (b.strip() for b in answer.split("\n\n")):
        if not block:
            continue
        cited = _LIST_MARKER.sub("", block)
        if cited.strip() in ABSTAIN:
            continue  # A multi-part answer can decline one part and cite the others.
        # An arrow can also occur in the source material. Derived results
        # follow a complete citation, and a final citation takes precedence.
        if not cited.endswith(endings):
            prefix, marker, value = cited.rpartition(") → ")
            if not marker or not value.strip():
                return None
            cited = prefix + ")"
        if not cited.endswith(endings):
            return None
        remaining = cited[:-1]
        refs: list[str] = []
        while True:
            ref = next((name for name in known if remaining.endswith((" (" + name, ", " + name))), None)
            if not ref:
                return None
            refs.append(ref)
            remaining = remaining[:-len(ref)]
            if remaining.endswith(" ("):
                break
            remaining = remaining[:-2]
        text = remaining[:-2].strip()
        if not text:
            return None
        found.append((text, refs[::-1]))
    return found or None


def faithful(answer: str, sources: Sequence[str], texts: dict[str, str]) -> bool | None:
    """Every quote occurs word for word (ignoring whitespace) in each document it cites.

    Returns None when the answer cannot be split into quotes, so it is reported, not guessed.
    """
    found = quotes(answer, sources)
    if found is None:
        return None
    return bool(found) and all(_squash(text) in _squash(texts.get(ref, "")) for text, refs in found for ref in refs)


def overlap(expected: str, answer: str) -> float:
    """Share of the expected answer's words that appear in the answer."""
    want = [w.casefold() for w in _WORDS.findall(expected)]
    have = {w.casefold() for w in _WORDS.findall(answer)}
    return sum(w in have for w in want) / len(want) if want else 0.0


def contains_expected(expected: str, answer: str, threshold: float = 0.6) -> bool:
    """Approximate coverage of one quote. Keep literal values and basic polarity."""
    if not expected.strip() or _NUMBERS.findall(expected) != _NUMBERS.findall(answer):
        return False
    if bool(_NEGATED.search(expected)) != bool(_NEGATED.search(answer)):
        return False
    return _squash(expected) in _squash(answer) or overlap(expected, answer) >= threshold


def latency(milliseconds: Sequence[float]) -> dict[str, float]:
    if not milliseconds:
        return {"p50_ms": 0.0, "p95_ms": 0.0}
    return {"p50_ms": round(float(np.percentile(milliseconds, 50)), 1),
            "p95_ms": round(float(np.percentile(milliseconds, 95)), 1)}


def retrieval_scores(order: Sequence[int], gold: set[int], k: int = 4) -> dict[str, float]:
    """Hit@1, Hit@k (answer anywhere in the top k), Recall@k, Precision@k and reciprocal rank for one question over chunk indices."""
    top = list(order[:k])
    hits = len(gold.intersection(top))
    rank = next((n for n, index in enumerate(order, 1) if index in gold), 0)
    return {"hit_at_1": float(rank == 1), "hit_at_k": float(hits > 0),
            "recall_at_k": hits / len(gold) if gold else 0.0,
            "precision_at_k": hits / k, "reciprocal_rank": 1 / rank if rank else 0.0}


def mean(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: round(float(np.mean([row[key] for row in rows])), 4) for key in rows[0]}

def intervals(rows: Sequence[dict[str, float]], *, clusters: Sequence[Any] | None = None,
              confidence: float = 0.95, seed: int = 0) -> dict[str, dict[str, Any]]:
    """95% intervals for each metric in `rows` (add-only; the means above are unchanged).

    0/1 metrics get a Wilson interval, or an entry-clustered bootstrap when
    `clusters` says which questions share a library entry. Graded metrics
    (reciprocal rank, recall, precision) always get a bootstrap interval.
    """
    from rag_agent.ranking import stats

    if not rows:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key in rows[0]:
        values = [float(row[key]) for row in rows]
        binary = all(v in (0.0, 1.0) for v in values)
        if binary and clusters is None:
            r = stats.rate(int(sum(values)), len(values), confidence)
            out[key] = {"low": round(r.low, 4), "high": round(r.high, 4), "method": "wilson", "n": len(values)}
        else:
            iv = stats.bootstrap_mean(values, clusters=clusters, confidence=confidence, seed=seed)
            out[key] = {"low": round(iv.low, 4), "high": round(iv.high, 4), "n": len(values),
                        "method": "cluster-bootstrap" if clusters is not None else "bootstrap"}
    return out


def rate_interval(fraction: float, n: int, confidence: float = 0.95) -> dict[str, Any]:
    """Wilson interval for a rate a report already stores as a rounded fraction of n."""
    from rag_agent.ranking import stats

    r = stats.rate_from(fraction, n, confidence)
    return {"low": round(r.low, 4), "high": round(r.high, 4), "method": "wilson", "n": n,
            "successes": r.successes}
