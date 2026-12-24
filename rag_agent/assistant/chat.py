"""Route general conversation and document questions to separate answer paths."""

import logging
import os
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

from rag_agent.assistant import gemini
from rag_agent.assistant.coordinator import respond
from rag_agent.assistant.followup import small_talk
from rag_agent.config import LOCAL_EMBEDDING_MODEL
from rag_agent.harness.context import turns
from rag_agent.retrieval.advanced_search import semantic_chunk
from rag_agent.retrieval.evidence import contains_secret
from rag_agent.retrieval.hierarchy import AgentIndex, AgentSource
from rag_agent.retrieval.indexing import build_vector_store, load_web_docs, split_docs
from rag_agent.retrieval.library import Library
from rag_agent.ranking.neural import MODES
from rag_agent.tools.calculator import calculate
from rag_agent.web.feedback import memory_context


def index_path(library: Library, source: str) -> Path:
    if source not in {"local", "web"}:
        raise ValueError("Choose local documents or web guides.")
    return library.db_path.with_suffix(f".{source}.npz")


def invalidate_local_index(library: Library) -> None:
    index_path(library, "local").unlink(missing_ok=True)


# Dates, phone numbers and IDs look like arithmetic but are not: 12/25/2026, 2026-12-25, 0412-345-678.
_NOT_ARITHMETIC = re.compile(r"\d{1,4}([/-])\d{1,2}\1\d{1,4}|\d+(?:-\d+){2,}|0\d+-\d+")
_VIETNAMESE = re.compile(r"[àáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ]", re.I)
SMALL_TALK = {
    "greeting": ("Hi! Ask a question and I'll answer from the selected documents with the file each quote came from.",
                 "Xin chào! Hãy đặt câu hỏi, tôi sẽ trả lời từ tài liệu đã chọn và ghi rõ nguồn của từng trích dẫn."),
    "thanks": ("You're welcome. Ask a follow-up whenever you like.",
               "Không có gì. Bạn cứ hỏi tiếp nhé."),
    "identity": ("I'm Atlas, an assistant that runs on this computer. In My files and LangChain I answer only from "
                 "documents and cite each quote's file; Chat talks with Gemini.",
                 "Tôi là Atlas, trợ lý chạy trên máy tính này. Ở My files và LangChain tôi chỉ trả lời từ tài liệu "
                 "và ghi nguồn cho từng trích dẫn; Chat trò chuyện qua Gemini."),
    "capabilities": ("Ask about your documents in English or Vietnamese, ask follow-ups such as \"does it work offline?\", "
                     "or type /help for research, forecasting and tutoring commands.",
                     "Hãy hỏi về tài liệu bằng tiếng Việt hoặc tiếng Anh, hỏi tiếp như \"nó có chạy offline không?\", "
                     "hoặc gõ /help để xem các lệnh nghiên cứu, dự báo và luyện tập."),
    "bye": ("Goodbye!", "Tạm biệt!"),
    "ack": ("Ask a follow-up whenever you're ready.", "Bạn cứ hỏi tiếp khi sẵn sàng nhé."),
}


def arithmetic(question: str) -> str | None:
    """Calculate only clear arithmetic, never a date, phone number or ID."""
    if _NOT_ARITHMETIC.search(question):
        return None
    return calculate(question)


def small_talk_reply(question: str) -> dict[str, Any] | None:
    """A short local reply to greetings, thanks and "who are you", which no document answers."""
    kind = small_talk(question)
    if kind is None:
        return None
    english, vietnamese = SMALL_TALK[kind]
    return {"answer": vietnamese if _VIETNAMESE.search(question) else english, "sources": [], "mode": "smalltalk"}


def general_reply(question: str, history: list[dict[str, Any]], library: Library | None = None,
                  progress: Callable[[str], None] | None = None, chat_id: str | None = None) -> dict[str, Any]:
    """Tools need the library from a real chat. One-off callers always get the plain conversation."""
    result = arithmetic(question)
    if result is not None:
        return {"answer": result, "sources": [], "mode": "calculator"}
    if not gemini.general_configured():
        raise ValueError("Chat needs GEMINI_API_KEY in .env and a server restart. "
                         "Choose My files for offline document search.")
    from rag_agent.harness import loop
    from rag_agent.harness.model import ToolsUnsupported

    reply: dict[str, Any] | None = None
    try:
        if library is not None and loop.enabled():
            try:
                reply = loop.run(question, history, library, progress=progress, chat_id=chat_id)
            except ToolsUnsupported:
                logging.getLogger(__name__).warning("Gemini rejected the tool request. Using the plain conversation.")
        if reply is None:
            # Answers that quoted files stay out of the plain conversation, which has no file access.
            plain = [item for user, answer in turns(history, files=False) for item in (user, answer)]
            reply = {"answer": gemini.converse(question, plain), "sources": [], "mode": "general"}
    except RuntimeError as exc:
        raise ValueError("Gemini could not answer. Try again or choose My files for document search.") from exc
    if contains_secret(reply["answer"]):
        raise ValueError("This reply may contain a credential. Ask for an explanation without secret values.")
    return reply


def document_reply(
    library: Library, prompt: str, source: str, model: str, *, history: list[dict[str, Any]] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Answer from one collection with checked quotes. Nothing is saved."""
    path = index_path(library, source)
    advanced = model in MODES

    def load() -> AgentIndex:
        docs = library.documents() if source == "local" else load_web_docs()
        if not docs:
            raise ValueError("Add a document before asking a question.")
        chunks = semantic_chunk(docs) if advanced else split_docs(docs)
        index = build_vector_store(chunks, cache_file=path, model=model, agentic=True)
        assert isinstance(index, AgentIndex)
        return index

    notes = memory_context(library, prompt, source) if advanced else []
    reply = respond(AgentSource(load), prompt, history=history or [], notes=notes,
                    offline=not gemini.configured(), progress=progress)
    return reply


def answer_question(
    library: Library, question: str, source: str, chat_id: str | None = None,
    *, search_mode: str | None = None, progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    start = perf_counter()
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

    def save_reply(reply: dict[str, Any], search: str) -> dict[str, Any]:
        saved_id, turn = library.save_numbered_turn(chat_id, question, reply["answer"], reply["sources"], source)
        if "proposals" in reply:
            from rag_agent.harness import actions
            # Proposals belong to a saved turn, so deleting the chat removes them.
            reply = {k: v for k, v in reply.items() if k != "proposals"} | {
                "actions": actions.store(library, saved_id, turn, reply["proposals"])}
        return {**reply, "chat_id": saved_id, "turn": turn, "elapsed": round(perf_counter() - start, 3),
                "search": search}

    if question.startswith("/"):
        from rag_agent.assistant.commands import command_reply
        command = command_reply(question, source, library)
        if command:
            return save_reply(command, "local-command")
    # Chat with Gemini answers small talk itself; document modes, and Chat without a key, reply locally.
    if source != "general" or not gemini.general_configured():
        if greeting := small_talk_reply(question):
            return save_reply(greeting, "none")
    history = library.history(chat_id) if chat_id else []
    # Keep local-only tutoring and data analysis out of later provider requests.
    history = [msg for i in range(0, len(history) - 1, 2)
               if not history[i]["content"].startswith("/") for msg in history[i:i + 2]]
    if source == "general":
        reply = general_reply(question, history, library, progress, chat_id)
        model = "none"
    else:
        reply = document_reply(library, question, source, model, history=history, progress=progress)
    return save_reply(reply, model)
