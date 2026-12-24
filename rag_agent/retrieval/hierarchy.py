"""An immutable parent table and a child index scoped to one document snapshot."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from heapq import nlargest

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_agent.ranking.neural import EnhancedStore
from rag_agent.ranking.ranking_math import BM25
from rag_agent.retrieval.advanced_search import bilingual_terms, reciprocal_rank_fusion
from rag_agent.retrieval.search import LocalIndex

# The original Atlas splitter already bounds sections at 1,000 characters.
_CHILD_SIZE = 360


def hierarchy(chunks: list[Document]) -> tuple[list[Document], list[Document]]:
    """Keep FAQ entries and Markdown sections separate. Never cite a cut child."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=_CHILD_SIZE, chunk_overlap=60)
    parents: list[Document] = []
    children: list[Document] = []
    for chunk in chunks:
        for text in re.split(r"(?m)(?=^#{1,3}[ \t]+)", chunk.page_content):
            if not text.strip():
                continue
            key = len(parents)
            parents.append(Document(page_content=text.strip(), metadata=chunk.metadata))
            for piece in splitter.split_text(text):
                children.append(Document(page_content=piece, metadata={**chunk.metadata, "_parent": key}))
    return parents, children


@dataclass(frozen=True)
class AgentSource:
    """Load an interactive collection once, only after the question is clear."""
    load: Callable[[], AgentIndex]


@dataclass(frozen=True)
class AgentIndex:
    parents: list[Document]
    index: LocalIndex | EnhancedStore

    def search(self, query: str, k: int, *, graph: bool = False) -> tuple[list[Document], float | None]:
        if graph and isinstance(self.index, EnhancedStore):
            return [doc for doc, _ in self.index.index.rank(query, k=k, graph=True)], None
        return self.index.search_with_confidence(query, k)

    @cached_property
    def parent_keywords(self) -> BM25:
        """Build the keyword fallback only on demand, scoped to this snapshot."""
        return BM25([bilingual_terms(doc.page_content) for doc in self.parents])

    def fused_parents(self, hits: list[Document], question: str, seen: set[int], k: int) -> list[Document]:
        """Join rewritten child hits and original-question BM25 hits by parent ID."""
        primary = [d.metadata["_parent"] for d in hits if d.metadata["_parent"] not in seen]
        scores = self.parent_keywords.score(bilingual_terms(question))
        keywords = nlargest(k, (i for i, score in enumerate(scores) if score > 0 and i not in seen),
                            key=scores.__getitem__)
        keys = list(reciprocal_rank_fusion([primary, keywords]))[:k]
        seen.update(keys)
        return [self.parents[i] for i in keys]

    def open_parents(self, hits: list[Document], seen: set[int]) -> list[Document]:
        """Only IDs originating from this index can be expanded. No path or URL tools."""
        result = []
        for child in hits:
            key = child.metadata["_parent"]
            if key not in seen:
                seen.add(key)
                result.append(self.parents[key])
        return result

    def search_with_confidence(self, query: str, k: int = 4) -> tuple[list[Document], float | None]:
        hits, score = self.search(query, k)
        return self.open_parents(hits, set()), score
