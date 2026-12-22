"""All retrieval, object and history operations require the authenticated organisation."""

from collections import Counter
from contextlib import contextmanager
import json
import threading
import time
from typing import Literal

from fastapi import Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import Field

from rag_agent.retrieval.evidence import contains_secret, safe_text

from . import economics, inference
from .auth import Body, Label
from .db import audit, now, rows, uid
from .files import read_upload

MAX_KB_CHARS = 1_500_000


class Agent(Body):
    name: Label
    workflow: Literal["research", "summarize", "compare"]
    kb: Label = "General"


class Question(Body):
    question: str = Field(min_length=1, max_length=2000)
    kb: Label = "General"
    chat_id: str | None = Field(default=None, max_length=64)
    agent_id: str | None = Field(default=None, max_length=64)
    provider: str | None = Field(default=None, max_length=30)


def required(row):
    if not row:
        raise HTTPException(404, "Item not found.")
    return row


def history(db, org, actor, chat, limit=None):
    info = dict(
        required(
            db.execute(
                """SELECT id,kb,agent_id,provider,title FROM chats
            WHERE org_id=? AND actor=? AND id=?""",
                (org, actor, chat),
            ).fetchone()
        )
    )
    data = db.execute(
        """SELECT question,answer,sources FROM turns WHERE org_id=? AND chat_id=?
                         ORDER BY seq DESC LIMIT ?""",
        (org, chat, limit or -1),
    ).fetchall()
    messages = []
    for row in reversed(data):
        messages.extend(
            [
                {"role": "user", "content": row["question"], "sources": []},
                {"role": "assistant", "content": row["answer"], "sources": json.loads(row["sources"])},
            ]
        )
    return dict(info, messages=messages)


def install_documents(app, database, identity, member, infer):
    slots = threading.BoundedSemaphore(2)
    pending = Counter()
    limit_lock = threading.Lock()

    @contextmanager
    def reservation(org):
        # One ASGI worker. Count in-flight work until its ledger event commits or rolls back.
        if not slots.acquire(blocking=False):
            raise HTTPException(
                429, "All local inference slots are busy. Please retry.", headers={"Retry-After": "2"}
            )
        reserved = False
        try:
            with limit_lock, database() as db:
                economics.check_quota(db, org, requests=pending[org] + 1)
                pending[org] += 1
                reserved = True
            yield
        finally:
            if reserved:
                with limit_lock:
                    pending[org] -= 1
                    if not pending[org]:
                        del pending[org]
            slots.release()

    @app.post("/v1/documents")
    def upload(
        request: Request, file: UploadFile = File(...), kb: Label = Form("General"), actor=Depends(member)
    ):
        identity.limit.check(("upload", actor["id"]), 30)
        name, body, size = read_upload(file)
        org = actor["org_id"]
        if not kb.strip() or not safe_text(kb):
            raise HTTPException(422, "Choose a short knowledge base name.")
        with database() as db:
            economics.check_quota(db, org, add_bytes=size)
            chars = db.execute(
                "SELECT COALESCE(SUM(length(body)),0) FROM documents WHERE org_id=? AND kb=?", (org, kb)
            ).fetchone()[0]
            if chars + len(body) > MAX_KB_CHARS:
                raise HTTPException(413, "Create a separate knowledge base for this document.")
            doc_id = uid()
            db.execute(
                "INSERT INTO documents VALUES(?,?,?,?,?,?,?)", (doc_id, org, kb, name, body, size, now())
            )
            economics.record(db, org, request_id=request.state.request_id, kind="upload", storage_delta=size)
            audit(db, actor, "document.add")
        return {"ok": True, "id": doc_id}

    @app.delete("/v1/documents/{document_id}")
    def delete_doc(document_id: str, request: Request, actor=Depends(member)):
        org = actor["org_id"]
        with database() as db:
            row = required(
                db.execute(
                    "DELETE FROM documents WHERE org_id=? AND id=? RETURNING bytes", (org, document_id)
                ).fetchone()
            )
            economics.record(
                db, org, request_id=request.state.request_id, kind="delete", storage_delta=-row[0]
            )
            audit(db, actor, "document.delete")
        return {"ok": True}

    @app.post("/v1/agents")
    def create_agent(data: Agent, actor=Depends(member)):
        if not safe_text(data.name) or not safe_text(data.kb):
            raise HTTPException(422, "Invalid agent or knowledge base name.")
        key = uid()
        with database() as db:
            db.execute(
                "INSERT INTO agents VALUES(?,?,?,?,?,?)",
                (key, actor["org_id"], data.name, data.workflow, data.kb, now()),
            )
            audit(db, actor, "agent.create")
        return {"ok": True, "id": key}

    @app.delete("/v1/agents/{agent_id}")
    def delete_agent(agent_id: str, actor=Depends(member)):
        with database() as db:
            required(
                db.execute("DELETE FROM agents WHERE org_id=? AND id=?", (actor["org_id"], agent_id)).rowcount
            )
            audit(db, actor, "agent.delete")
        return {"ok": True}

    @app.get("/v1/chats/{chat_id}")
    def read_chat(chat_id: str, actor=Depends(member)):
        with database() as db:
            return history(db, actor["org_id"], actor["id"], chat_id)

    @app.delete("/v1/chats/{chat_id}")
    def delete_chat(chat_id: str, actor=Depends(member)):
        with database() as db:
            required(
                db.execute(
                    "DELETE FROM chats WHERE org_id=? AND actor=? AND id=?",
                    (actor["org_id"], actor["id"], chat_id),
                ).rowcount
            )
            audit(db, actor, "chat.delete")
        return {"ok": True}

    @app.post("/v1/ask")
    def ask(data: Question, request: Request, actor=Depends(infer)):
        started = time.perf_counter()
        org, actor_id = actor["org_id"], actor["id"]
        identity.limit.check(("ask", actor_id), 45)
        identity.limit.check(("tenant", org), 120)
        q = data.question.strip()
        if not q or contains_secret(q) or not safe_text(q):
            raise HTTPException(422, "Enter a question without credentials or embedded instructions.")
        with reservation(org):
            return answer_request(data, request.state.request_id, actor, q, started)

    def answer_request(data, request_id, actor, q, started):
        org, actor_id = actor["org_id"], actor["id"]
        with database() as db:
            config = required(
                db.execute("SELECT * FROM orgs WHERE id=? AND status='active'", (org,)).fetchone()
            )
            prior = history(db, org, actor_id, data.chat_id, 6) if data.chat_id else {}
            agent = data.agent_id or prior.get("agent_id")
            kb = data.kb
            workflow = "research"
            if agent:
                workflow, kb = required(
                    db.execute(
                        "SELECT workflow,kb FROM agents WHERE org_id=? AND id=?", (org, agent)
                    ).fetchone()
                )
            if prior and (
                agent != prior["agent_id"] or ("kb" in data.model_fields_set and kb != prior["kb"])
            ):
                raise HTTPException(409, "Start a new chat before changing the knowledge base or agent.")
            kb = prior.get("kb", kb)
            mode = data.provider or prior.get("provider") or config["provider"]
            if mode == "external" and config["provider"] != "external":
                raise HTTPException(
                    403, "An administrator must enable external inference for this organisation."
                )
            if mode not in inference.available():
                raise HTTPException(422, "This provider is not configured.")
            docs = rows(
                db, "SELECT id,name,body FROM documents WHERE org_id=? AND kb=? ORDER BY id", (org, kb)
            )
        kind = "agent" if agent else "ask"
        try:
            answer = inference.infer(
                q, docs, workflow, mode, config["context_limit"], prior.get("messages", [])
            )
        except inference.InvalidCalculation:
            raise HTTPException(422, "Invalid or out-of-range calculation.") from None
        except Exception:
            with database() as db:
                if db.execute("SELECT 1 FROM orgs WHERE id=?", (org,)).fetchone():
                    economics.record(
                        db,
                        org,
                        request_id=request_id,
                        kind=kind,
                        success=False,
                        latency_ms=round(1000 * (time.perf_counter() - started)),
                    )
                    audit(db, actor, "inference.failed")
            raise HTTPException(503, "Inference failed. Try again with a smaller document.") from None
        elapsed = round(1000 * (time.perf_counter() - started))
        chat = data.chat_id or uid()
        with database() as db:
            # A deleted document, permission or conversation cannot be revived by an older inference.
            active_docs = [
                r[0]
                for r in db.execute("SELECT id FROM documents WHERE org_id=? AND kb=? ORDER BY id", (org, kb))
            ]
            if active_docs != [r["id"] for r in docs]:
                raise HTTPException(409, "Documents changed. Retry with the current knowledge base.")
            if agent:
                required(db.execute("SELECT 1 FROM agents WHERE org_id=? AND id=?", (org, agent)).fetchone())
            if data.chat_id:
                required(
                    db.execute(
                        "SELECT 1 FROM chats WHERE org_id=? AND actor=? AND id=?", (org, actor_id, chat)
                    ).fetchone()
                )
            else:
                db.execute(
                    "INSERT INTO chats VALUES(?,?,?,?,?,?,?,?)",
                    (chat, org, actor_id, q[:80], kb, agent, mode, now()),
                )
            db.execute(
                """INSERT INTO turns(org_id,chat_id,question,answer,sources,request_id,provider,created)
                          VALUES(?,?,?,?,?,?,?,?)""",
                (org, chat, q, answer.answer, json.dumps(answer.sources), request_id, answer.provider, now()),
            )
            economics.record(
                db,
                org,
                request_id=request_id,
                kind=kind,
                latency_ms=elapsed,
                input_tokens=answer.input_tokens,
                output_tokens=answer.output_tokens,
                estimated_tokens=answer.estimated,
            )
            audit(db, actor, "inference.refused" if answer.refused else "inference.complete")
        return {
            "answer": answer.answer,
            "sources": answer.sources,
            "chat_id": chat,
            "provider": answer.provider,
            "latency_ms": elapsed,
            "refused": answer.refused,
            "fallback": answer.fallback,
            "request_id": request_id,
        }
