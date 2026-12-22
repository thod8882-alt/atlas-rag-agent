"""Loopback-only FastAPI interface for one local Atlas workspace."""

import asyncio
import inspect
import json
import logging
import os
import re
import secrets
from base64 import b64encode
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from hashlib import sha256
from pathlib import Path
from threading import Lock, Thread
from time import monotonic, time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.middleware.base import RequestResponseEndpoint

from rag_agent.assistant import gemini
from rag_agent.assistant.chat import answer_question, invalidate_local_index
from rag_agent.config import LOCAL_EMBEDDING_MODEL
from rag_agent.retrieval.library import MAX_UPLOAD_BYTES, Library
from rag_agent.retrieval.knowledge import sync
from rag_agent.retrieval.pc import PCIndex, configured_roots
from rag_agent.ranking.ranker import trained_ready
from rag_agent.web.feedback import register_feedback
from rag_agent.web.monitor import Monitor
from rag_agent.web.warmup import Warmup

STATIC = Path(__file__).with_name("static")
ASKS_PER_MINUTE = 10
# The app shell. Versioned assets are cached for a year; everything else stays no-store.
ASSETS = {"app.js", "style.css", "icon.svg", "icon-192.png", "icon-512.png"}
VERSIONED = ("app.js", "style.css")
STREAM_PATH = "/api/ask/stream"
RETIRE_WORKER = (
    "self.addEventListener('install', () => self.skipWaiting());\n"
    "self.addEventListener('activate', event => event.waitUntil((async () => {\n"
    "  for (const name of await caches.keys()) if (name.startsWith('atlas-shell')) await caches.delete(name);\n"
    "  await self.registration.unregister();\n"
    "})()));\n"
)
SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
        "connect-src 'self'; manifest-src 'self'; worker-src 'self'; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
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
    source: Literal["general", "local", "web"]
    trained: bool | None = None
    ranking: Literal["advanced", "neural"] | None = None


class PCQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=2000)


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


def asset_versions() -> dict[str, str]:
    """Content hashes for the shell's script and stylesheet. Read per request, so edits show at once."""
    return {name: sha256((STATIC / name).read_bytes()).hexdigest()[:12] for name in VERSIONED}


def shell_html(versions: dict[str, str]) -> str:
    """index.html with cache-busting asset URLs."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for name, version in versions.items():
        html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={version}"')
    return html


def create_app(library: Library | None = None, *, pc: PCIndex | None = None,
               warm: bool | None = None) -> FastAPI:
    """Atlas's web app. warm loads the search models at startup; it defaults to on only
    for the real library, so tests with an injected library never load models."""
    knowledge: dict[str, Any] = {"status": "checking" if library is None else "disabled"}
    if library is None and pc is None and (roots := configured_roots()):
        pc = PCIndex(roots)
    pc_token = secrets.token_urlsafe(32)

    async def index_pc(index: PCIndex) -> None:
        while not index.stop.is_set():
            try:
                await asyncio.to_thread(index.scan)
            except Exception:
                index.status["state"] = "failed"
                logging.getLogger(__name__).error("PC indexing failed. Retrying in five minutes.")
            await asyncio.sleep(300)

    async def refresh_knowledge() -> None:
        nonlocal knowledge
        while True:
            delay = 60.0
            try:
                report = await asyncio.to_thread(sync)
                fields = ("status", "updated", "items", "topics", "refresh_minutes", "next_refresh")
                knowledge = {key: report[key] for key in fields if key in report}
                if "next_refresh" in report:
                    delay = max(0.1, min(delay, report["next_refresh"] - time()))
            except Exception:
                logging.getLogger(__name__).exception("Knowledge refresh failed. Keeping local documents.")
                knowledge = {**knowledge, "status": "failed", "next_refresh": time() + delay}
            await asyncio.sleep(delay)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Injected libraries (including tests) never start network jobs.
        tasks = []
        if library is None:
            tasks.append(asyncio.create_task(refresh_knowledge()))
            if pc:
                tasks.append(asyncio.create_task(index_pc(pc)))
        if warmup.state == "warming":
            # A daemon thread: a slow model load never delays startup or shutdown.
            Thread(target=warmup.run, args=(store, _standard_search()), name="atlas-warmup",
                   daemon=True).start()
        try:
            yield
        finally:
            if pc:
                pc.stop.set()
            for task in tasks:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(version="3.0.0", openapi_url=None, docs_url=None, redoc_url=None,
                  redirect_slashes=False, lifespan=lifespan)
    store = library if library is not None else Library()
    csrf = secrets.token_urlsafe(32)
    password = os.getenv("ATLAS_PASSWORD")
    credentials = b64encode(f"atlas:{password}".encode()) if password else b""
    writing = Lock()
    recent: deque[float] = deque()
    monitor = Monitor()
    warmup = Warmup(library is None if warm is None else warm)
    register_feedback(app, store)

    @app.middleware("http")
    async def protect(request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = _check_request(request, credentials, csrf)
        if response is None:
            # All writes share one lock, keeping the library stable during a chat turn.
            # A streamed question holds the lock itself until its worker finishes.
            write = request.method in {"POST", "DELETE"} and request.url.path != STREAM_PATH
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
        for name, value in SECURITY_HEADERS.items():
            # Routes may relax caching for versioned assets; every other header is fixed.
            if name == "Cache-Control":
                response.headers.setdefault(name, value)
            else:
                response.headers[name] = value
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path == "/api/ask":
            return _error(400, "Enter a question of 1–2,000 characters and choose a valid chat mode.")
        return _error(400, "Missing or invalid request parameters.")

    @app.exception_handler(ValueError)
    async def invalid_input(request: Request, exc: ValueError) -> JSONResponse:
        return _error(400, str(exc))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        # No credentials needed here, so report only whether the models are loaded.
        return {"ok": True, "warm": warmup.snapshot()["state"]}

    @app.get("/")
    def home() -> HTMLResponse:
        return HTMLResponse(shell_html(asset_versions()), headers={"Cache-Control": "no-cache"})

    @app.get("/static/{filename}")
    def asset(filename: str, v: str | None = None) -> FileResponse:
        if filename not in ASSETS:
            raise HTTPException(404, "File not found.")
        # A matching version is immutable; an old or missing one must revalidate.
        current = asset_versions().get(filename)
        cache = "public, max-age=31536000, immutable" if v and v == current else "no-cache"
        return FileResponse(STATIC / filename, headers={"Cache-Control": cache})

    @app.get("/manifest.webmanifest")
    def manifest() -> FileResponse:
        return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/sw.js")
    def service_worker() -> Response:
        # Served from the root so it may control the whole app. Always revalidated.
        headers = {"Cache-Control": "no-cache"}
        if credentials:
            # With a password, a cached page could hide the sign-in prompt: remove any old worker.
            return Response(RETIRE_WORKER, media_type="text/javascript", headers=headers)
        return FileResponse(STATIC / "sw.js", media_type="text/javascript", headers=headers)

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
            "ready": gemini.general_configured(),
            "document_model": gemini.document_model(),
            "model": gemini.model_name(),
            "trained_ready": trained_ready(),
            "advanced_ready": advanced,
            "neural_ready": neural,
            "version": app.version,
            "default_search": _standard_search(),
            "knowledge": knowledge,
            "pc_enabled": pc is not None,
            "warm": warmup.snapshot(),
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

    def check_rate() -> None:
        now = monotonic()
        while recent and recent[0] <= now - 60:
            recent.popleft()
        if len(recent) >= ASKS_PER_MINUTE:
            raise HTTPException(
                429, "Please wait a minute before asking again.", headers={"Retry-After": "60"}
            )
        recent.append(now)

    @app.post("/api/pc/unlock")
    def unlock_pc(request: Request) -> dict[str, str]:
        if pc is None or not pc.consume_ticket(request.headers.get("x-atlas-ticket", "")):
            raise HTTPException(403, "Open Atlas PC from your Windows account.")
        return {"session": pc_token}

    def authorized_pc(request: Request) -> PCIndex:
        supplied = request.headers.get("x-atlas-pc", "")
        if pc is None or not secrets.compare_digest(supplied.encode(), pc_token.encode()):
            raise HTTPException(403, "Use Open Atlas PC.cmd to unlock this tab.")
        return pc

    @app.get("/api/pc/status")
    def pc_status(request: Request) -> dict[str, Any]:
        index = authorized_pc(request)
        return {**index.status, "drives": [root.drive for root in index.roots]}

    @app.post("/api/pc/ask")
    def ask_pc(request: Request, data: PCQuestion) -> dict[str, Any]:
        index = authorized_pc(request)
        check_rate()
        return index.ask(data.question)

    def check_question(data: Question) -> None:
        if data.ranking is not None and data.trained is not None:
            raise HTTPException(400, "Choose one search mode.")
        if data.source == "general" and (data.ranking is not None or data.trained is not None):
            raise HTTPException(400, "Search options apply only to My files and LangChain.")
        check_rate()

    @app.post("/api/ask")
    def ask(data: Question) -> dict[str, Any]:
        check_question(data)
        warmup.wait()
        with monitor.measure():
            return run_turn(data)

    @app.post(STREAM_PATH)
    async def ask_stream(data: Question) -> Response:
        """The same answer as /api/ask, as NDJSON progress lines ending in "done" or "error"."""
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        # Same order as the JSON route: a busy server answers 409 before counting the question.
        if not writing.acquire(blocking=False):
            raise HTTPException(409, "A request is already running. Try again when it finishes.")
        try:
            check_question(data)
        except BaseException:
            writing.release()
            raise

        def emit(event: dict[str, Any] | None) -> None:
            with suppress(RuntimeError):  # The server is shutting down.
                loop.call_soon_threadsafe(events.put_nowait, event)

        def work() -> None:
            # Runs to completion even if the browser stops reading, then frees the lock.
            try:
                if not warmup.done.is_set():
                    emit({"stage": "warming"})
                    warmup.wait()
                emit({"stage": "working"})
                with monitor.measure():
                    reply = run_turn(data, progress=lambda stage: emit({"stage": str(stage)[:32]}))
                emit({"stage": "done", "result": jsonable_encoder(reply)})
            except HTTPException as exc:
                emit({"stage": "error", "status": exc.status_code, "detail": str(exc.detail)})
            except ValueError as exc:
                emit({"stage": "error", "status": 400, "detail": str(exc)})
            except Exception:
                # Avoid returning provider messages, paths, stack traces or API keys.
                logging.getLogger(__name__).exception("A streamed question failed.")
                emit({"stage": "error", "status": 502,
                      "detail": "The request failed. Check the server configuration and try again."})
            finally:
                writing.release()
                emit(None)

        try:
            Thread(target=work, name="atlas-question", daemon=True).start()
        except BaseException:
            writing.release()
            raise

        async def lines() -> AsyncIterator[str]:
            while (event := await events.get()) is not None:
                yield json.dumps(event, ensure_ascii=False) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    def run_turn(data: Question, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
        # Pass stage updates only to a pipeline that accepts them.
        extra: dict[str, Any] = {"progress": progress} if progress and _takes_progress() else {}
        if data.ranking is not None:
            from rag_agent.ranking.neural import readiness
            advanced, neural = readiness()
            if not advanced or (data.ranking == "neural" and not neural):
                raise HTTPException(400, "Install the encoder and select a validated model first.")
            return answer_question(store, data.question, data.source, data.chat_id,
                                   search_mode="local-" + data.ranking, **extra)
        if data.trained is not None:
            if data.trained and not trained_ready():
                raise HTTPException(400, "Install requirements-ml.txt and run download_model.py for trained search.")
            mode = "local-trained" if data.trained else _standard_search()
            return answer_question(store, data.question, data.source, data.chat_id, search_mode=mode, **extra)
        return answer_question(store, data.question, data.source, data.chat_id, **extra)

    return app


def _takes_progress() -> bool:
    return "progress" in inspect.signature(answer_question).parameters
