"""Second-stage passage selection for live queries, independent of model training."""
from __future__ import annotations

import os
from math import log2

from langchain_core.documents import Document

from rag_agent.knowledge.advanced_search import bilingual_terms
from rag_agent.knowledge.critique import concepts, relevance, sentences
from rag_agent.knowledge.evidence import Passage, safe_text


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


def rerank(query: str, docs: list[Document], k: int) -> list[Document]:
    """Keep the original documents and provenance. Scores are ordering hints only."""
    if not query.strip():
        raise ValueError("Query must not be blank.")
    limit = candidate_limit(k)
    if not enabled():
        return docs[:k]

    requested, pairs = concepts(query), _pairs(query)
    seen: set[tuple[str, str]] = set()
    scored: list[tuple[float, Document]] = []
    for rank, doc in enumerate(docs[:limit], start=1):
        source = str(doc.metadata.get("source", ""))
        text = doc.page_content.strip()
        key = (source, " ".join(text.split()))
        if not text or key in seen or not safe_text(source) or not safe_text(text):
            continue
        seen.add(key)
        # A rank prior works with keyword scores, graph scores and neural logits
        # without assuming they share a scale. Preserve order when evidence ties.
        prior = 0.35 / log2(rank + 1)
        scored.append((prior + _support(query, requested, pairs, Passage(source, text)), doc))
    scored.sort(key=lambda pair: -pair[0])
    return [doc for _, doc in scored[:k]]
