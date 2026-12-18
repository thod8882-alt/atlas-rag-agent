"""Load Markdown documents, split them into passages and index them locally."""

import logging
import os
import re
from pathlib import Path

import requests
from langchain_core.documents import Document

from rag_agent.config import CHUNK_OVERLAP, CHUNK_SIZE, DOC_PATHS, DOCS_BASE, LOCAL_EMBEDDING_MODEL
from rag_agent.retrieval.search import LOCAL_MODELS, LocalIndex
from rag_agent.ranking.neural import MODES, EnhancedStore

logger = logging.getLogger(__name__)


def load_local_docs(directory: Path) -> list[Document]:
    """Read each .md file and preserve its source in metadata."""
    docs: list[Document] = []
    for path in sorted(directory.glob("*.md")):
        if not path.is_file():
            continue
        content = path.read_text(encoding="utf-8")
        if content.strip():
            docs.append(Document(page_content=content, metadata={"source": path.name}))
    if not docs:
        raise ValueError(f"No non-empty Markdown files found in {directory}.")
    return docs


def _article_text(markdown: str) -> str:
    """Remove author metadata and code blocks from the Bedrock tutorials."""
    text = markdown.replace("\r\n", "\n")
    text = re.sub(r"\A---\n.*?\n---\n+", "", text, flags=re.DOTALL)
    return re.sub(r"^```.*?^```[ \t]*$", "", text, flags=re.MULTILINE | re.DOTALL)


def load_web_docs() -> list[Document]:
    """Fetch only the configured Minecraft Bedrock creator guides."""
    docs: list[Document] = []
    for path in DOC_PATHS:
        source = f"{DOCS_BASE.rstrip('/')}/{path.lstrip('/')}"
        try:
            response = requests.get(source, timeout=10, allow_redirects=False)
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
    # Each chunk inherits its parent document's source for later citations.
    return splitter.split_documents(docs)


def build_vector_store(
    chunks: list[Document], *, cache_file: Path | None = None, model: str | None = None,
) -> LocalIndex | EnhancedStore:
    """Build a local search index for the selected retrieval mode."""
    if not chunks or any(not chunk.page_content.strip() for chunk in chunks):
        raise ValueError("Indexing requires non-empty text in every chunk.")

    model = model or os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    if model in MODES:
        return EnhancedStore(chunks, model)
    if model in LOCAL_MODELS:
        return LocalIndex(chunks, model, cache_file)
    raise ValueError("Unknown EMBEDDING_MODEL. Use local-tfidf for local search.")
