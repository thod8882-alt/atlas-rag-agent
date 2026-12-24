"""Load Markdown documents, split them into passages and index them locally."""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING

import requests
from langchain_core.documents import Document

from rag_agent.config import CHUNK_OVERLAP, CHUNK_SIZE, DOC_PATHS, DOCS_BASE, LOCAL_EMBEDDING_MODEL
from rag_agent.retrieval.search import LOCAL_MODELS, LocalIndex
from rag_agent.ranking.neural import MODES, EnhancedStore

if TYPE_CHECKING:
    from rag_agent.retrieval.hierarchy import AgentIndex

logger = logging.getLogger(__name__)


def load_local_docs(directory: Path) -> list[Document]:
    """Read every searchable source type in a folder and keep its name and type."""
    from rag_agent.retrieval.library import Library

    docs = Library.read_folder(directory)
    if not docs:
        raise ValueError(f"No readable documents found in {directory}.")
    return docs


def _article_text(markdown: str) -> str:
    """Strip front matter and the repeated documentation index."""
    text = markdown.replace("\r\n", "\n")
    text = re.sub(r"\A---\n.*?\n---\n+", "", text, flags=re.DOTALL)
    return re.sub(r"\A> ## Documentation Index\n(?:>[^\n]*\n)+\n*", "", text)


def load_web_docs() -> list[Document]:
    """Fetch only the configured public LangChain guides."""
    docs: list[Document] = []
    for path in DOC_PATHS:
        source = f"{DOCS_BASE.rstrip('/')}/{path.lstrip('/')}"
        try:
            response = requests.get(source + ".md", timeout=10, allow_redirects=False)
            response.raise_for_status()
            if response.is_redirect:
                continue
            response.encoding = "utf-8"
        except requests.RequestException as exc:
            logger.warning("Failed to load %s: %s", source, exc)
            continue

        content = _article_text(response.text)
        if not content.strip():
            logger.warning("Failed to load %s: empty response", source)
            continue
        if content.lstrip().lower().startswith(("<!doctype html", "<html")):
            logger.warning("Failed to load %s: received HTML instead of Markdown", source)
            continue
        docs.append(Document(page_content=content, metadata={"source": source}))

    if not docs:
        raise ValueError("No Markdown pages could be loaded from the configured URLs.")
    return docs


def split_docs(docs: list[Document]) -> list[Document]:
    """Split documents while preserving source metadata."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    sections = []
    for doc in docs:
        # Never let overlap put two training entries in the same passage.
        if doc.metadata.get("kind") in {"FAQ", "Glossary", "Records"}:
            preamble, *entries = re.split(r"(?m)^## ", doc.page_content)
            if preamble.strip():
                sections.append(Document(page_content=preamble.strip(), metadata=doc.metadata))
            for entry in entries:
                heading = entry.partition("\n")[0].strip()
                key = f"{doc.metadata.get('source')}#{heading}"
                sections.append(Document(page_content="## " + entry, metadata={**doc.metadata, "entry": key}))
            continue
        # Keep bilingual descriptions together without embedding their URLs.
        if (str(doc.metadata.get("source", "")).startswith("Knowledge/")
                and re.match(r"^# .+ · Wikidata \(CC0\)\n", doc.page_content)):
            parts = re.split(r"(?m)^## https://www\.wikidata\.org/wiki/Q\d+$", doc.page_content)
            if len(parts) > 1:
                sections.extend(Document(page_content=part.strip(), metadata=doc.metadata)
                                for part in parts[1:] if part.strip())
                continue
        sections.append(doc)
    return splitter.split_documents(sections)


def agent_chunks(docs: list[Document], model: str) -> list[Document]:
    """Keep section context across both standard and semantic parent boundaries."""
    from rag_agent.retrieval.context import sections
    from rag_agent.retrieval.advanced_search import semantic_chunk
    context = sections(docs)
    return semantic_chunk(context) if model in MODES else split_docs(context)


def build_vector_store(
    chunks: list[Document], *, cache_file: Path | None = None, model: str | None = None,
    agentic: bool = False,
) -> LocalIndex | EnhancedStore | AgentIndex:
    """Build a local search index for the selected retrieval mode."""
    if not chunks or any(not chunk.page_content.strip() for chunk in chunks):
        raise ValueError("Indexing requires non-empty text in every chunk.")

    model = model or os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    if agentic:
        from rag_agent.retrieval.hierarchy import AgentIndex, hierarchy
        parents, chunks = hierarchy(chunks)
    if model in MODES:
        index = EnhancedStore(chunks, model)
    elif model in LOCAL_MODELS:
        index = LocalIndex(chunks, model, cache_file)
    else:
        raise ValueError("Unknown EMBEDDING_MODEL. Use local-tfidf for local search.")
    return AgentIndex(parents, index) if agentic else index
