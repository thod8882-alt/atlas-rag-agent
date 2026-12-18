"""Answer one question against the selected document collection."""

import os
from pathlib import Path
from time import perf_counter
from typing import Any

from rag_agent.assistant import gemini
from rag_agent.assistant.coordinator import respond
from rag_agent.config import LOCAL_EMBEDDING_MODEL
from rag_agent.retrieval.advanced_search import semantic_chunk
from rag_agent.retrieval.evidence import contains_secret
from rag_agent.retrieval.games import game_guides
from rag_agent.retrieval.indexing import build_vector_store, load_web_docs, split_docs
from rag_agent.retrieval.library import Library
from rag_agent.ranking.neural import MODES
from rag_agent.web.feedback import memory_context


def index_path(library: Library, source: str) -> Path:
    if source not in {"local", "web"}:
        raise ValueError("Choose local documents or web guides.")
    return library.db_path.with_suffix(f".{source}.npz")


def invalidate_local_index(library: Library) -> None:
    index_path(library, "local").unlink(missing_ok=True)


def answer_question(
    library: Library, question: str, source: str, chat_id: str | None = None,
    *, search_mode: str | None = None,
) -> dict[str, Any]:
    start = perf_counter()
    path = index_path(library, source)
    question = question.strip()
    if not 1 <= len(question) <= 2000:
        raise ValueError("Enter a question of 1–2,000 characters.")
    if contains_secret(question):
        raise ValueError("Remove credentials from the question before sending it.")
    model = search_mode or os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    if chat_id is not None and not any(
        item["id"] == chat_id and item["source"] == source for item in library.list_chats()
    ):
        raise ValueError("Chat not found for this source. Start a new chat.")

    if question.startswith("/"):
        from rag_agent.assistant.commands import command_reply
        command = command_reply(question, source, library)
        if command:
            saved_id = library.save_turn(chat_id, question, command["answer"], command["sources"], source=source)
            return {**command, "chat_id": saved_id, "elapsed": round(perf_counter() - start, 3),
                    "search": "local-command"}
    history = library.history(chat_id) if chat_id else []
    # Commands are separate from ordinary game questions.
    history = [msg for i in range(0, len(history) - 1, 2)
               if not history[i]["content"].startswith("/") for msg in history[i:i + 2]]
    docs = library.documents() if source == "local" else load_web_docs()
    docs = game_guides(docs)
    if not docs:
        raise ValueError("Add a video game guide with a Game guide heading.")
    advanced = model in MODES
    chunks = semantic_chunk(docs) if advanced else split_docs(docs)
    store = build_vector_store(chunks, cache_file=path, model=model)
    notes = memory_context(library, question, source) if advanced else []
    reply = respond(store, question, history=history, notes=notes, game_chat=True, offline=not gemini.configured())
    saved_id = library.save_turn(chat_id, question, reply["answer"], reply["sources"], source=source)
    return {**reply, "chat_id": saved_id, "elapsed": round(perf_counter() - start, 3), "search": model}
