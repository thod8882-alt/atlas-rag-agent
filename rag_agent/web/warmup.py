"""Load the search models once at startup, so the first question is not the slow one."""
from __future__ import annotations

import logging
from hashlib import sha256
from threading import Event, Lock
from time import perf_counter
from typing import Any

from rag_agent.retrieval.library import Library

logger = logging.getLogger(__name__)


def _fingerprint(docs: list[Any]) -> str:
    digest = sha256()
    for doc in docs:
        for part in (str(doc.metadata.get("source", "")), doc.page_content):
            digest.update(part.encode("utf-8", "surrogatepass"))
            digest.update(b"\x00")
    return digest.hexdigest()


def needs_models(source: str, question: str) -> bool:
    """Only document questions use the search models; Chat and /commands never wait for them."""
    return source != "general" and not question.lstrip().startswith("/")


def _warm_local_llm() -> None:
    """Preload the on-device quote selector when it answers documents and offers a warm()."""
    from rag_agent.assistant import gemini

    if gemini.document_model() != "qwen":
        return
    from rag_agent.llm import local

    warm = getattr(local, "warm", None)
    if callable(warm):
        warm()


class Warmup:
    """Readiness of the startup load. Questions wait for it instead of loading twice."""

    def __init__(self, enabled: bool) -> None:
        self.state = "warming" if enabled else "off"
        self.seconds: float | None = None
        self.done = Event()
        self._lock = Lock()
        if not enabled:
            self.done.set()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"state": self.state, **({"seconds": self.seconds} if self.seconds is not None else {})}

    def wait(self, timeout: float = 600.0) -> bool:
        return self.done.wait(timeout)

    def run(self, store: Library, model: str) -> None:
        """Build or load the My files index, its query encoder and the cross-encoder."""
        from rag_agent.assistant.chat import index_path
        from rag_agent.ranking.neural import MODES
        from rag_agent.retrieval import cross_encoder, open_library
        from rag_agent.retrieval.indexing import agent_chunks, build_vector_store

        start = perf_counter()
        state = "ready"
        try:
            docs = open_library.candidates(store)
            # Graph and neural modes build their own index on first use; warm the default only.
            if docs and model not in MODES:
                cache = index_path(store, "local")
                index = build_vector_store(agent_chunks(docs, model), cache_file=cache, model=model, agentic=True)
                # Warm-up runs outside the write lock. If a document was added or deleted during
                # the build, the cache just written describes the old library: remove it, so a
                # deleted document's vectors never stay on disk. The next question rebuilds it.
                if _fingerprint(open_library.candidates(store)) != _fingerprint(docs):
                    cache.unlink(missing_ok=True)
                index.search_with_confidence("warm up", 1)
            if cross_encoder.enabled():
                cross_encoder.score("warm up", ["warm up"])
            _warm_local_llm()
        except Exception:
            # A failed warm-up only means the first question loads the models itself.
            logger.exception("Startup warm-up failed. The first question will load the models.")
            state = "failed"
        finally:
            with self._lock:
                self.state = state
                self.seconds = round(perf_counter() - start, 1)
            self.done.set()
