"""Retrieve and rerank passages for command-line search."""

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from rag_agent.config import TOP_K
from rag_agent.knowledge.reranking import candidate_limit, rerank


def retrieve(vector_store: VectorStore, query: str, k: int = TOP_K) -> list[Document]:
    """Return up to k passages while preserving their source metadata."""
    query = query.strip()
    if not query:
        raise ValueError("Query must not be blank.")
    candidates = vector_store.similarity_search(query, k=candidate_limit(k))
    return rerank(query, candidates, k)
