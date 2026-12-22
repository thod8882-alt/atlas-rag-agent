"""Text-only commands for the existing Atlas conversation and terminal."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from rag_agent.assistant.research import report
from rag_agent.config import DATA_DIR
from rag_agent.retrieval.advanced_search import semantic_chunk
from rag_agent.retrieval.indexing import load_local_docs, load_web_docs
from rag_agent.retrieval.library import Library
from rag_agent.ranking.neural import EnhancedStore, readiness
from rag_agent.tools.insights import analyze

HELP = """Atlas · Document tools
/research How do I check API health? What is the timeout?
/debate When is the archive room open?
/conflicts How many vacation days do employees receive?
/confidence When is the archive open?
/forecast 10,12,14,16,18,20 steps=3
/simulate stock=100 inflow=20 outflow=15 change=+5 target=outflow steps=4
/tutor linear algebra
/tutor status

Research checks the selected collection. Use My files for CSV data and personalized practice."""
_RESEARCH = {"research", "debate", "conflicts", "confidence"}


def _text(body: str, mode: str, sources: list[str] | None = None) -> dict[str, Any]:
    return {"answer": body, "sources": sources or [], "mode": mode}


def command_reply(question: str, source: str, library: Library | None = None) -> dict[str, Any] | None:
    if not question.startswith("/"):
        return None
    if source == "general":
        return _text("Ask a question in English or Vietnamese. Switch to My files for document search, "
                     "analysis and tutoring, or LangChain for public guides.", "help")
    if source not in {"local", "web"}:
        raise ValueError("Select the local library or public web guides.")
    tokens = question.split(maxsplit=1)
    name = tokens[0][1:].casefold()
    arg = tokens[1].strip() if len(tokens) == 2 else ""
    if name in {"help", "atlas"}:
        return _text(HELP, "help")
    if name in {"forecast", "simulate", "tutor"}:
        if source != "local":
            return _text("Choose My files for analysis or tutoring.", "help")
        if name == "tutor":
            from rag_agent.tools.tutor import teach
            return _text(teach(question, library) or HELP, name)
        answer = analyze(question, library) or HELP
        sources = []
        if library and ".csv" in arg.casefold() and "Step |" in answer:
            header = unicodedata.normalize("NFKC", answer).casefold()
            sources = [item["name"] for item in library.list_documents()
                       if item["name"].casefold().endswith(".csv")
                       and header.startswith(unicodedata.normalize("NFKC", item["name"]).casefold() + " • ")]
        return _text(answer, name, sources)
    if name not in _RESEARCH:
        # Preserve path-like questions such as "/status" in regular RAG.
        return None
    if not arg:
        return _text(HELP, "help")
    if re.search(r"https?://", arg, re.I):
        # URLs are question text only. No user-supplied URL is ever fetched.
        arg = re.sub(r"https?://\S+", "", arg, flags=re.I).strip()
        if not arg:
            return _text("Ask a question about the selected sources. Arbitrary URLs are not opened.", name)
    advanced, neural = readiness()
    if not advanced:
        return _text("Install requirements-ml.txt and run download_model.py to use research.", name)
    if source == "web":
        docs = load_web_docs()
    else:
        docs = library.documents() if library else load_local_docs(DATA_DIR)
    if not docs:
        return _text("Choose a collection containing text documents.", name)
    store = EnhancedStore(semantic_chunk(docs), "local-neural" if neural else "local-advanced")
    return report(store, arg, name)
