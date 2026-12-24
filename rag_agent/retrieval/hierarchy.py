"""An immutable parent table and a child index scoped to one document snapshot."""
from __future__ import annotations

import os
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

from rag_agent.retrieval.context import HEADING, child_size, questions, search_units


def hierarchy(chunks: list[Document], *, propositions: bool | None = None,
              augment: bool | None = None) -> tuple[list[Document], list[Document]]:
    """Keep FAQ entries and Markdown sections separate. Never cite a cut child."""
    size = child_size()
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=min(60, size // 4))
    if propositions is None:
        propositions = os.getenv("ATLAS_PROPOSITIONS") == "1"
    if augment is None:
        augment = os.getenv("ATLAS_QUESTION_INDEX") == "1"
    parents: list[Document] = []
    children: list[Document] = []
    for chunk in chunks:
        blocks = ([chunk.page_content] if chunk.metadata.get("_csv")
                  else re.split(r"(?m)(?=^#{1,6}[ \t]+)", chunk.page_content))
        for text in blocks:
            text = text.strip()
            if not text:
                continue
            key = len(parents)
            heading = HEADING.match(text)
            title = heading[1].strip()[:180] if heading else chunk.metadata.get("_heading", "")
            metadata = {**chunk.metadata, "_heading": title}
            parents.append(Document(page_content=text, metadata=metadata))
            child = {**metadata, "_parent": key}
            for piece in search_units(text, title, splitter, propositions=propositions):
                children.append(Document(page_content=piece, metadata=child))
            if augment and not metadata.get("_csv"):
                for prompt in questions(text, title):
                    children.append(Document(page_content=prompt, metadata={**child, "_question": True}))
    if not children:
        raise ValueError("No searchable statements in the selected documents.")
    return parents, children


@dataclass(frozen=True)
class AgentSource:
    """Load an interactive collection once, only after the question is clear."""
    load: Callable[[], AgentIndex]
    cache_scope: str = ""
    hypothetical: bool = False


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
        return BM25([bilingual_terms(doc.metadata.get("_heading", "") + " " + doc.page_content)
                     for doc in self.parents])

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
