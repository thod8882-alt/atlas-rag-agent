"""Loopback-only FastAPI interface for one local Atlas workspace."""

import os
import re
import secrets
from base64 import b64encode
from collections import deque
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware.base import RequestResponseEndpoint

from rag_agent.assistant import gemini
from rag_agent.assistant.chat import answer_question, invalidate_local_index
from rag_agent.config import LOCAL_EMBEDDING_MODEL
from rag_agent.retrieval.library import MAX_UPLOAD_BYTES, Library
from rag_agent.ranking.ranker import trained_ready
from rag_agent.web.feedback import register_feedback
from rag_agent.web.monitor import Monitor

STATIC = Path(__file__).with_name("static")
ASKS_PER_MINUTE = 10
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    ),
    "Cross-Origin-Resource-Policy": "same-origin",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
}


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)
    chat_id: str | None = Field(default=None, min_length=1, max_length=64)
    source: Literal["local", "web"]
    trained: bool | None = None
    ranking: Literal["advanced", "neural"] | None = None


def _standard_search() -> str:
    model = os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    return LOCAL_EMBEDDING_MODEL if model in {"local-trained", "local-advanced", "local-neural"} else model


def _error(status: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status)


def _check_request(request: Request, credentials: bytes, csrf: str) -> Response | None:
    headers = request.headers
    host = headers.get("host", "").lower()
    if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", host):
        return _error(400, "Use localhost or 127.0.0.1.")
    origin = f"{request.scope['scheme']}://{host}"
    if headers.get("origin", origin) != origin or headers.get("sec-fetch-site") in {
        "cross-site",
        "same-site",
    }:
        return _error(403, "Only same-origin requests are allowed.")

    if credentials and not (request.method == "GET" and request.url.path == "/health"):
        scheme, _, token = headers.get("authorization", "").partition(" ")
        if scheme.lower() != "basic" or not secrets.compare_digest(token.encode(), credentials):
            response = _error(401, "Sign in to Atlas.")
            response.headers["WWW-Authenticate"] = 'Basic realm="Atlas", charset="UTF-8"'
            return response

    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        if not secrets.compare_digest(headers.get("x-csrf-token", "").encode(), csrf.encode()):
            return _error(403, "Refresh this page before trying again.")
        # Require HTTP framing with a known length before any multipart or JSON parsing.
        length = headers.get("content-length", "0" if request.method == "DELETE" else "")
        if "transfer-encoding" in headers or not re.fullmatch("[0-9]{1,12}", length):
            return _error(411, "A valid Content-Length is required.")
        if request.url.path == "/api/documents":
            if int(length) > MAX_UPLOAD_BYTES + 64 * 1024:
                return _error(413, "Files must be at most 5 MiB.")
        elif int(length) > 32 * 1024:
            return _error(413, "Request too large. Questions must be at most 2,000 characters.")
    return None


def create_app(library: Library | None = None) -> FastAPI:
    app = FastAPI(version="3.0.0", openapi_url=None, docs_url=None, redoc_url=None, redirect_slashes=False)
    store = library if library is not None else Library()
    csrf = secrets.token_urlsafe(32)
    password = os.getenv("ATLAS_PASSWORD")
    credentials = b64encode(f"atlas:{password}".encode()) if password else b""
    writing = Lock()
    recent: deque[float] = deque()
    monitor = Monitor()
    register_feedback(app, store)

    @app.middleware("http")
    async def protect(request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = _check_request(request, credentials, csrf)
        if response is None:
            # All writes share one lock, keeping the library stable during a chat turn.
            write = request.method in {"POST", "DELETE"}
            if write and not writing.acquire(blocking=False):
                response = _error(409, "A request is already running. Try again when it finishes.")
            else:
                try:
                    response = await call_next(request)
                except Exception:
                    # Avoid returning provider messages, paths, stack traces or API keys.
                    response = _error(
                        502, "The request failed. Check the server configuration and try again."
                    )
                finally:
                    if write:
                        writing.release()
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path == "/api/ask":
            return _error(400, "Enter a question of 1–2,000 characters and choose a local or web source.")
        return _error(400, "Missing or invalid request parameters.")

    @app.exception_handler(ValueError)
    async def invalid_input(request: Request, exc: ValueError) -> JSONResponse:
        return _error(400, str(exc))

    @app.get("/health")
    async def health() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/static/{filename}")
    def asset(filename: str) -> FileResponse:
        if filename not in {"app.js", "style.css"}:
            raise HTTPException(404, "File not found.")
        return FileResponse(STATIC / filename)

    @app.get("/api/metrics")
    def metrics() -> dict[str, Any]:
        from rag_agent.ranking.neural import benchmark_summary
        return {**monitor.snapshot(), "benchmark": benchmark_summary()}

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        from rag_agent.ranking.neural import readiness
        advanced, neural = readiness()
        return {
            "csrf": csrf,
            "ready": gemini.configured(),
            "model": gemini.model_name(),
            "trained_ready": trained_ready(),
            "advanced_ready": advanced,
            "neural_ready": neural,
            "version": app.version,
            "default_search": _standard_search(),
            "documents": store.list_documents(),
            "chats": store.list_chats(),
        }

    @app.get("/api/chats/{chat_id}")
    def chat(chat_id: str) -> dict[str, Any]:
        for row in store.list_chats():
            if row["id"] == chat_id:
                return {"source": row["source"], "messages": store.history(chat_id)}
        raise HTTPException(404, "Chat not found.")

    @app.delete("/api/chats/{chat_id}")
    def delete_chat(chat_id: str) -> dict[str, bool]:
        if not store.delete_chat(chat_id):
            raise HTTPException(404, "Chat not found.")
        return {"ok": True}

    @app.get("/api/source")
    def source(name: str) -> dict[str, str]:
        return {"text": store.document_text(name)}

    @app.post("/api/documents")
    async def upload(request: Request) -> dict[str, bool]:
        if request.headers.get("content-type", "").split(";")[0].lower() != "multipart/form-data":
            raise HTTPException(400, "Expected one file in a multipart form.")
        async with request.form(max_files=1, max_fields=0) as form:
            file = form.get("file")
            if not isinstance(file, UploadFile) or not file.filename:
                raise HTTPException(400, "Choose one file to upload.")
            body = await file.read(MAX_UPLOAD_BYTES + 1)
            if len(body) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "Files must be at most 5 MiB.")
            await run_in_threadpool(store.upload, file.filename, body)
        await run_in_threadpool(invalidate_local_index, store)
        return {"ok": True}

    @app.delete("/api/documents/{document_id}")
    def remove(document_id: str) -> dict[str, bool]:
        if not store.delete_document(document_id):
            raise HTTPException(404, "Uploaded document not found.")
        invalidate_local_index(store)
        return {"ok": True}

    @app.post("/api/ask")
    def ask(data: Question) -> dict[str, Any]:
        now = monotonic()
        while recent and recent[0] <= now - 60:
            recent.popleft()
        if len(recent) >= ASKS_PER_MINUTE:
            raise HTTPException(
                429, "Please wait a minute before asking again.", headers={"Retry-After": "60"}
            )
        recent.append(now)
        with monitor.measure():
            return run_turn(data)

    def run_turn(data: Question) -> dict[str, Any]:
        if data.ranking is not None:
            from rag_agent.ranking.neural import readiness
            advanced, neural = readiness()
            if data.trained is not None:
                raise HTTPException(400, "Choose one search mode.")
            if not advanced or (data.ranking == "neural" and not neural):
                raise HTTPException(400, "Install the encoder and select a validated model first.")
            return answer_question(store, data.question, data.source, data.chat_id,
                                   search_mode="local-" + data.ranking)
        if data.trained is not None:
            if data.trained and not trained_ready():
                raise HTTPException(400, "Install requirements-ml.txt and run download_model.py for trained search.")
            mode = "local-trained" if data.trained else _standard_search()
            return answer_question(store, data.question, data.source, data.chat_id, search_mode=mode)
        return answer_question(store, data.question, data.source, data.chat_id)

    return app
