"""Atlas AI Cloud ASGI entrypoint. No private app, PC index, demo routes or dotenv loading."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from rag_agent.retrieval.evidence import CACHE_EVIDENCE

from . import compute, economics, inference
from .auth import Identity
from .db import Database, audit, uid
from .workspace import install

STATIC = Path(__file__).parent / "static"
LOG = logging.getLogger("atlas.cloud")
MAX_BODY = 2 * 1024 * 1024 + 65536


def db_path():
    return Path(os.getenv("ATLAS_CLOUD_DB") or STATIC.parents[1] / "output" / "cloud" / "cloud.db")


def create_app(path: Path) -> FastAPI:
    app = FastAPI(title="Atlas AI Cloud", version="0.1.0", docs_url=None, redoc_url=None, openapi_url=None)
    db = Database(Path(path))
    db.migrate(economics.SCHEMA, compute.SCHEMA)
    app.state.database = db
    identity = Identity(db)
    owner = identity.allowed("owner")
    member = identity.allowed("member", "admin")
    identity.install(app, inference.available)
    install(app, db, identity, owner, member)
    economics.install(app, db, owner, member)
    compute.install(app, db, owner)

    @app.get("/health")
    def health():
        return {"ok": True}

    @app.get("/ready")
    def ready():
        with db() as conn:
            conn.execute("SELECT 1 FROM orgs LIMIT 1")
        return {"ok": True, "storage": "sqlite", "payments": False}

    @app.get("/v1/openapi.json", dependencies=[])
    def api_spec(request: Request):
        identity.resolve(request)
        if request.state.actor["role"] == "key":
            raise HTTPException(403, "Sign in to view the API contract.")
        return app.openapi()

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        # Pydantic's default validation response may echo passwords or uploaded data.
        return JSONResponse({"detail": "Invalid request. Check the required fields, types and lengths."}, 422)

    @app.exception_handler(sqlite3.IntegrityError)
    async def conflict(request, exc):
        return JSONResponse({"detail": "Item exists or its parent was removed."}, 409)

    @app.middleware("http")
    async def protect(request: Request, call_next):
        started = time.perf_counter()
        request.state.request_id = uid()
        write = request.method not in {"GET", "HEAD"}
        path = request.url.path
        try:
            if write:
                origin = request.headers.get("origin")
                if origin and origin != str(request.base_url).rstrip("/"):
                    raise HTTPException(403, "Cross-origin write refused.")
                if "transfer-encoding" in request.headers:
                    raise HTTPException(411, "Send the body with a known length.")
                size = request.headers.get("content-length", "0" if request.method == "DELETE" else "")
                if not size.isdigit() or len(size) > 9:
                    raise HTTPException(411, "Send the body with a known length.")
                if int(size) > (MAX_BODY if path == "/v1/documents" else 65536):
                    raise HTTPException(413, "Request body too large.")
                if int(size) > 0 and path != "/v1/documents":
                    if request.headers.get("content-type", "").split(";")[0] != "application/json":
                        raise HTTPException(415, "Use application/json.")
                identity.limit.check(("writes", request.client.host if request.client else "unknown"), 240)
            token = CACHE_EVIDENCE.set(False)
            try:
                with db.guarded(lambda conn: identity.revalidate(conn, request)):
                    response = await call_next(request)
            finally:
                CACHE_EVIDENCE.reset(token)
        except HTTPException as error:
            response = JSONResponse({"detail": error.detail}, error.status_code, headers=error.headers)
        except Exception as error:
            LOG.error(
                json.dumps(
                    {"event": "request_error", "id": request.state.request_id, "type": type(error).__name__}
                )
            )
            response = JSONResponse({"detail": "Request failed. Use the request ID for support."}, 500)
        route = getattr(request.scope.get("route"), "path", "unmatched")
        code = response.status_code
        actor = getattr(request.state, "actor", None)
        incident = code in (401, 403, 429)
        if incident or (write and route.startswith("/v1/owner/")):
            try:
                with db() as conn:
                    audit(conn, actor, f"{request.method} {route} {code}", incident=incident)
            except sqlite3.Error:
                LOG.error('{"event":"audit_write_failed"}')
        if path.startswith("/v1/"):
            LOG.info(
                json.dumps(
                    {
                        "request_id": request.state.request_id,
                        "route": route,
                        "method": request.method,
                        "status": code,
                        "ms": round((time.perf_counter() - started) * 1000, 1),
                    }
                )
            )
        response.headers.update(
            {
                "X-Request-ID": request.state.request_id,
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
                "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; "
                "font-src 'self'; connect-src 'self'; frame-ancestors 'none'; "
                "form-action 'self'; base-uri 'none'",
            }
        )
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    return app


def factory():
    return create_app(db_path())
