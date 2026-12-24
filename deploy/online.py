"""Stateless, read-only Atlas reference and game guide service for the public deployment."""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

from rag_agent.assistant.coordinator import decompose, respond
from rag_agent.retrieval.evidence import safe_text
from rag_agent.retrieval.hierarchy import AgentIndex, hierarchy
from rag_agent.retrieval.indexing import agent_chunks
from rag_agent.retrieval.search import LocalIndex
from rag_agent.retrieval.game_checks import asks_location, check_game_answer
from rag_agent.retrieval.reference import public_index

UI = Path(__file__).resolve().parent / "play"
GUIDES = {d["source"]: d["text"] for d in json.loads((UI / "guides.json").read_text("utf-8"))}
ASSETS = {"index.html", "app.js", "style.css", "retrieval.js", "guides.json"}
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
_window = 0
_counts: dict[int, int] = {}
_lock = Lock()


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=750)
    answer: str = Field(max_length=750)


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=750)
    scope: str = Field(default="", max_length=32)
    history: list[Turn] = Field(default_factory=list, max_length=3)


def allowed(request: Request) -> bool:
    """Best-effort burst limit on each warm instance. No persistent visitor identifiers."""
    global _window
    peer = request.client.host if request.client else ""
    key = hash(request.headers.get("x-vercel-forwarded-for", peer))
    with _lock:
        minute = int(time.monotonic() / 60)
        if minute != _window:
            _window = minute
            _counts.clear()
        if len(_counts) >= 4096 or _counts.get(key, 0) >= 30:
            return False
        _counts[key] = _counts.get(key, 0) + 1
        return True


@app.middleware("http")
async def boundaries(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isascii() or not size.isdigit() or len(size) > 5 or int(size) > 24000:
            return JSONResponse({"detail": "Invalid request size."}, status_code=413)
        if request.headers.get("content-type", "").partition(";")[0].lower() != "application/json":
            return JSONResponse({"detail": "Use JSON."}, status_code=415)
        if not allowed(request):
            return JSONResponse({"detail": "Please wait a minute."}, status_code=429)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; object-src 'none'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, error: RequestValidationError):
    return JSONResponse({"detail": "Check the question and selected topic."}, status_code=422)


@lru_cache(maxsize=5)
def guide_index(scope: str):
    docs = [Document(page_content=text, metadata={"source": name}) for name, text in GUIDES.items()
            if not scope or scope == name]
    parents, children = hierarchy(agent_chunks(docs, "local-tfidf"), propositions=True, augment=True)
    return AgentIndex(parents, LocalIndex(children, "local-tfidf"))


@app.get("/api/health")
def health():
    index = public_index()
    return {"status": "ok", "engine": "Atlas LangGraph", "guides": list(GUIDES), "external_models": False,
            "references": len(index.docs), "total": len(GUIDES) + len(index.docs), **index.counts}


TORCH_PROMPT = "Which game do you mean, Minecraft or Terraria?"
GAME_NAMES = {name: re.compile(r"\b" + (r"Stardew(?: Valley)?" if name == "Stardew Valley"
                                       else re.escape(name)) + r"\b", re.I) for name in GUIDES}


def clarify(message: str) -> dict:
    trace = {"part": 1, "steps": ["scope", "clarify"], "searches": 0, "parents": 0,
             "retained": 0, "grades": {"relevant": 0, "partial": 0, "unrelated": 0}}
    return {"answer": message, "sources": [], "agent": {"model_calls": 0, "parts": [trace]}}


def guided(question: str, scope: str, history: list[dict[str, str]]) -> dict:
    """A named game constrains the index, even when another game has a closer recipe."""
    parts = decompose(question)
    games = [name for name, pattern in GAME_NAMES.items() if pattern.search(question)]
    if scope and any(game != scope for game in games):
        return clarify(f"You’re searching {scope}. Switch to All guides or select the other game.")
    # The coordinator may merge identical quotes. Grade a location independently
    # so a valid recipe in the next part cannot also answer "where?".
    if len(games) > 1 or (len(parts) > 1 and any(asks_location(part) for part in parts)):
        if len(parts) == 1:
            return clarify("Please ask a separate question for each game.")
        part_scope = games[0] if len(games) == 1 else scope
        replies = [guided(part, part_scope, []) for part in parts]
        trace = [dict(reply["agent"]["parts"][0], part=i) for i, reply in enumerate(replies, 1)]
        return {"answer": "\n\n".join(f"{i}. {r['answer']}" for i, r in enumerate(replies, 1)),
                "sources": list(dict.fromkeys(s for r in replies for s in r["sources"])),
                "agent": {"model_calls": 0, "parts": trace}}
    if games:
        scope = games[0]
        if (history and history[-1]["content"] == TORCH_PROMPT and scope in {"Minecraft", "Terraria"}
                and GAME_NAMES[scope].fullmatch(question.strip(" ?!."))):
            question = history[-2]["content"]
            history = []
        # A game qualifier is a filter. Its absence in a quoted sentence is expected.
        game = GAME_NAMES[scope].pattern
        question = re.sub(r"\b(?:in|for|on)\s+" + game + r"[,:]?\s*", " ", question, flags=re.I).strip()
    if (not scope and re.search(r"\btorch(?:es)?\b", question, re.I)
            and not re.search(r"\b(?:npc|housing)\b", question, re.I)):
        return clarify(TORCH_PROMPT)
    result = respond(guide_index(scope), question, history=history, offline=True)
    result = check_game_answer(question, result)
    if scope:
        for part in result["agent"]["parts"]:
            part["steps"].insert(0, "scope")
    return {key: result[key] for key in ("answer", "sources", "agent")}


@app.get("/api/library")
def library(q: str = Query(default="", max_length=160), scope: str = Query(default="", max_length=32),
            offset: int = Query(default=0, ge=0, le=10000), limit: int = Query(default=20, ge=1, le=40)):
    index = public_index()
    if scope and scope not in index.scopes:
        raise HTTPException(400, "Choose a listed reference topic.")
    return index.browse(q, scope, offset, limit)


def route(question: str, scope: str, history: list[dict[str, str]]) -> dict:
    """Use the selected collection first. Never search a different collection to force an answer."""
    if scope in GUIDES:
        return guided(question, scope, history)
    index = public_index()
    if scope and scope not in index.scopes:
        raise HTTPException(400, "Choose a listed game or reference topic.")
    parts = decompose(question)
    if (not scope and history and history[-1]["content"] == TORCH_PROMPT
            and question.strip(" ?!.").casefold() in {"minecraft", "terraria"}):
        return guided(question, "", history)

    references = [bool(scope) or index.handles(part) for part in parts]
    if not any(references):
        return guided(question, "", history)
    answers = [index.answer(part, scope) if use_reference else guided(part, "", [])
               for part, use_reference in zip(parts, references)]
    if len(answers) == 1:
        return answers[0]
    return {"answer": "\n\n".join(f"{i}. {a['answer']}" for i, a in enumerate(answers, 1)),
            "sources": list(dict.fromkeys(url for a in answers for url in a["sources"])),
            "citations": [entry for a in answers for entry in a.get("citations", [])],
            "agent": {"model_calls": 0, "parts": [dict(a["agent"]["parts"][0], part=i)
                                                   for i, a in enumerate(answers, 1)]}}


@app.post("/api/ask")
def ask(data: Ask):
    if data.question.startswith("/") or not safe_text(data.question):
        raise HTTPException(400, "Ask a question without commands or credentials.")
    history = []
    for previous in data.history:
        if safe_text(previous.question) and safe_text(previous.answer):
            history.extend([{"role": "user", "content": previous.question},
                            {"role": "assistant", "content": previous.answer}])
    try:
        return route(data.question, data.scope, history)
    except ValueError:
        raise HTTPException(400, "Ask one to four short questions about the guides.") from None


@app.get("/")
@app.get("/{asset}")
def page(asset: str = "index.html"):
    if asset not in ASSETS:
        raise HTTPException(404)
    if asset == "index.html":
        page_html = (UI / asset).read_text("utf-8")
        return HTMLResponse(page_html.replace('data-backend="local"', 'data-backend="api"'))
    return FileResponse(UI / asset)
