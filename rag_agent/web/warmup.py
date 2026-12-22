"""Load the search models once at startup, so the first question is not the slow one."""
from __future__ import annotations

import logging
from threading import Event, Lock
from time import perf_counter
from typing import Any

from rag_agent.retrieval.library import Library

logger = logging.getLogger(__name__)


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
        from rag_agent.retrieval import cross_encoder
        from rag_agent.retrieval.indexing import build_vector_store, split_docs

        start = perf_counter()
        state = "ready"
        try:
            docs = store.documents()
            # Graph and neural modes build their own index on first use; warm the default only.
            if docs and model not in MODES:
                index = build_vector_store(split_docs(docs), cache_file=index_path(store, "local"), model=model)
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
