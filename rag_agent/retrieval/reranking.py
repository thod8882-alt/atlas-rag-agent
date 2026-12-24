"""Second-stage passage selection for live queries, independent of model training."""
from __future__ import annotations

import os
from math import log2

from langchain_core.documents import Document

from rag_agent.retrieval import cross_encoder
from rag_agent.retrieval.advanced_search import bilingual_terms
from rag_agent.retrieval.critique import concepts, relevance, sentences
from rag_agent.retrieval.evidence import Passage, safe_text


# Retrieved passages the cross-encoder rescores, at about 80 ms each on a CPU. A wide pool
# recovers misses of keyword search; dense search already ranks the answer in its top 4, and
# on the training questions a wider pool only let in distractors. ATLAS_CROSS_CANDIDATES overrides.
CROSS_CANDIDATES = 16
DENSE_CROSS_CANDIDATES = 4
DENSE_SEARCH = {"bge-m3", "my-model"}


def cross_candidates(k: int, mode: str | None = None) -> int:
    """How many retrieved passages to rescore, for the search mode that retrieved them."""
    configured = os.getenv("ATLAS_CROSS_CANDIDATES", "").strip()
    if configured.isdigit() and int(configured) > 0:
        return max(k, int(configured))
    dense = (mode or os.getenv("EMBEDDING_MODEL", "")).strip() in DENSE_SEARCH
    return max(k, DENSE_CROSS_CANDIDATES if dense else CROSS_CANDIDATES)


def enabled() -> bool:
    return os.getenv("ATLAS_RERANK", "true").strip().lower() not in {"0", "false", "off", "no"}


def candidate_limit(k: int) -> int:
    """Widen retrieval once, limiting extra work on large collections."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer.")
    return max(k, min(4 * k, 24)) if enabled() else k


def _pairs(text: str) -> set[tuple[str, str]]:
    terms = bilingual_terms(text)
    return set(zip(terms, terms[1:]))


def _support(
    query: str, requested: frozenset[str], pairs: set[tuple[str, str]], passage: Passage,
) -> float:
    # Both signals must come from a single sentence. Scattered keyword matches
    # across unrelated paragraphs should not look like a direct answer.
    best = 0.0
    for sentence in sentences(passage):
        match = relevance(query, sentence)
        if match <= 0:
            continue
        # A single shared keyword is weak support for a multi-concept query.
        coverage = len(requested & concepts(sentence.text)) / max(1, len(requested))
        phrase = len(pairs & _pairs(sentence.text)) / len(pairs) if pairs else 0.0
        best = max(best, 0.55 * match * coverage + 0.10 * phrase)
    return best


def _select(ranked: list[Document], k: int) -> list[Document]:
    """Dartboard-style greedy coverage over a small, already reranked pool.

    Treat reciprocal rank as the query weight of each possible target. Jaccard
    similarity measures how well a selected passage covers each target. Keep the
    best passage first, then maximize the incremental weighted coverage.
    """
    if os.getenv("ATLAS_DARTBOARD") != "1" or len(ranked) <= k:
        return ranked[:k]
    terms = [concepts(d.page_content) for d in ranked]
    similarities = [
        [1.0 if i == j else len(left & right) / max(1, len(left | right))
         for j, right in enumerate(terms)]
        for i, left in enumerate(terms)
    ]
    chosen = [0]
    covered = similarities[0]
    remaining = list(range(1, len(ranked)))
    while len(chosen) < k:
        def gain(i: int) -> float:
            return sum(max(0.0, score - covered[j]) / (j + 1)
                       for j, score in enumerate(similarities[i]))

        best = max(remaining, key=gain)
        remaining.remove(best)
        chosen.append(best)
        covered = [max(old, new) for old, new in zip(covered, similarities[best])]
    return [ranked[i] for i in chosen]


def rerank(query: str, docs: list[Document], k: int, mode: str | None = None) -> list[Document]:
    """Keep the original documents and provenance. Scores are ordering hints only."""
    if not query.strip():
        raise ValueError("Query must not be blank.")
    limit = candidate_limit(k)
    if not enabled():
        return docs[:k]

    seen: set[tuple[str, str]] = set()
    kept: list[tuple[int, Document]] = []
    for rank, doc in enumerate(docs[:limit], start=1):
        source = doc.metadata.get("source")
        if not isinstance(source, str) or not source.strip():
            continue
        text = doc.page_content.strip()
        key = (source, " ".join(text.split()))
        if not text or key in seen or not safe_text(source) or not safe_text(text):
            continue
        seen.add(key)
        kept.append((rank, doc))
    if cross_encoder.enabled() and kept:
        try:
            # The cross-encoder reads question and passage together; ties keep retrieval order.
            # Only the first retrieved passages are rescored: each pair costs about 80 ms on a CPU.
            pool = [doc for _, doc in kept[:cross_candidates(k, mode)]]
            relevance_scores = cross_encoder.score(query, [doc.page_content.strip() for doc in pool])
            order = sorted(range(len(pool)), key=lambda i: -float(relevance_scores[i]))
            return _select([pool[i] for i in order], k)
        except ValueError:
            pass  # A missing or damaged model falls back to the lexical reranker below.
    # Defer sentence extraction until the lexical path is actually needed.
    requested, pairs = concepts(query), _pairs(query)
    scored: list[tuple[float, Document]] = []
    for rank, doc in kept:
        prior = 0.35 / log2(rank + 1)
        passage = Passage(doc.metadata["source"], doc.page_content.strip())
        scored.append((prior + _support(query, requested, pairs, passage), doc))
    scored.sort(key=lambda pair: -pair[0])
    return _select([doc for _, doc in scored], k)
