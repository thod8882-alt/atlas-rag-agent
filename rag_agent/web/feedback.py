"""Local review queue, explicitly approved training labels and user-authored memory."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from hashlib import sha256
from typing import Any, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

from rag_agent.config import DOC_PATHS, DOCS_BASE
from rag_agent.retrieval.library import Library
from rag_agent.retrieval.search import STOP_WORDS, LocalIndex
from rag_agent.ranking.training import Example


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    chat_id: str = Field(min_length=1, max_length=64)
    turn: int = Field(ge=1, le=1_000_000, strict=True)
    rating: Literal["up", "down", "unsure"]
    correction: str | None = Field(default=None, min_length=1, max_length=512)


class Note(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    source: Literal["general", "local", "web"]
    text: str = Field(min_length=1, max_length=400)


@contextmanager
def _db(store: Library) -> Generator[sqlite3.Connection, None, None]:
    # The CLI can read memory and training labels without ever launching FastAPI.
    with closing(sqlite3.connect(store.db_path, timeout=10)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS turn_feedback (
                id TEXT PRIMARY KEY,
                turn_id INTEGER UNIQUE NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
                rating TEXT NOT NULL, correction TEXT, digest TEXT,
                approved INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS memory_notes (
                id TEXT PRIMARY KEY, source TEXT NOT NULL, text TEXT NOT NULL,
                UNIQUE(source, text)
            );
        """)
        with conn:
            yield conn


def save_note(db: sqlite3.Connection, source: str, text: str) -> str:
    """Add one note inside the caller's transaction."""
    count = db.execute("SELECT count(*) FROM memory_notes WHERE source=?", (source,))
    if count.fetchone()[0] >= 50:
        raise HTTPException(400, "Remove a note first. Each collection supports 50 notes.")
    key = uuid4().hex
    try:
        db.execute("INSERT INTO memory_notes VALUES (?, ?, ?)", (key, source, text))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "This note is already saved.") from None
    return key


def _local_choices(store: Library) -> list[str]:
    """Only current, searchable source labels can be used for training."""
    return [
        doc["name"] for doc in store.list_documents()
        if doc["kind"] != "Unreadable" and not doc["name"].casefold().endswith(".csv")
    ]


def _choices(store: Library) -> dict[str, list[str]]:
    return {
        "general": [],
        "local": _local_choices(store),
        "web": [f"{DOCS_BASE.rstrip('/')}/{path.lstrip('/')}" for path in DOC_PATHS],
    }


def _digest(store: Library, name: str) -> str | None:
    try:
        return sha256(store.document_text(name).encode()).hexdigest()
    except (OSError, ValueError):
        return None


def _current_digests(store: Library, names: set[str], choices: list[str]) -> dict[str, str | None]:
    # Preview supports legacy aliases. Only hash exact labels, once per source per request.
    return {name: _digest(store, name) for name in names.intersection(choices)}


def approved_examples(store: Library) -> list[Example]:
    """Never train here. Only return approved local corrections for unchanged documents."""
    with _db(store) as db:
        rows = db.execute("""
            SELECT t.question, f.correction, f.digest
            FROM turn_feedback f JOIN turns t ON f.turn_id=t.id JOIN chats c ON c.id=t.chat_id
            WHERE f.approved=1 AND c.source='local' AND f.correction IS NOT NULL
            ORDER BY t.id
        """).fetchall()
    if not rows:
        return []
    digests = _current_digests(store, {row["correction"] for row in rows}, _local_choices(store))
    # Deduplicate repeat questions. Omit conflicting labels until a reviewer resolves them.
    examples: dict[str, Example] = {}
    conflicts: set[str] = set()
    for row in rows:
        name = row["correction"]
        if not row["digest"] or digests.get(name) != row["digest"]:
            continue
        key = " ".join(re.findall(r"\w+", row["question"].casefold()))
        if key and key not in examples:
            group = "feedback-" + sha256(key.encode()).hexdigest()[:16]
            examples[key] = Example(row["question"], frozenset({name}), group)
        elif key and name not in examples[key].relevant:
            conflicts.add(key)
    return [row for key, row in examples.items() if key not in conflicts]


def memory_context(store: Library, question: str, source: str) -> list[str]:
    """At most two explicitly saved, relevant notes from the selected scope. No disk index."""
    terms = set(re.findall(r"\w{3,}", question.casefold())) - STOP_WORDS - {
        "about", "can", "could", "how", "please", "show", "tell", "would", "you", "your",
    }
    if source not in {"local", "web"} or not terms:
        return []
    with _db(store) as db:
        notes = db.execute(
            "SELECT text FROM memory_notes WHERE source=? ORDER BY rowid DESC LIMIT 50", (source,)
        ).fetchall()
    if not notes:
        return []
    docs = [Document(page_content=row["text"]) for row in notes]
    try:
        matches = LocalIndex(docs, "local-semantic").rank(question, k=2)
        # A loose top-k search would inject unrelated private notes on every turn.
        return [doc.page_content for doc, score in matches if score >= 0.65]
    except (ValueError, OSError, ImportError):
        # Without the optional local embedding model, require explicit term overlap.
        matches = LocalIndex(docs, "local-tfidf").rank(" ".join(sorted(terms)), k=2)
        return [doc.page_content for doc, score in matches if score >= 0.45]


def _uncertainty(question: str, tfidf: LocalIndex, bm25: LocalIndex) -> str | None:
    first = tfidf.rank(question, k=2)
    second = bm25.rank(question, k=1)
    if not first or not second:
        return "No local match"
    if first[0][0].metadata["source"] != second[0][0].metadata["source"]:
        return "Rankers disagree"
    if len(first) > 1 and first[0][1] - first[1][1] < 0.1:
        return "Close scores"
    return None


def _review(store: Library, chat_id: str | None, turn: int | None, offset: int) -> dict[str, Any]:
    choices = _choices(store)
    with _db(store) as db:
        rows = db.execute("""
            WITH ordered AS (
                SELECT t.id AS turn_id, t.chat_id, c.source, t.question, t.sources,
                       ROW_NUMBER() OVER (PARTITION BY t.chat_id ORDER BY t.id) AS turn
                FROM turns t JOIN chats c ON c.id=t.chat_id
                WHERE (? IS NULL OR c.id=?)
            )
            SELECT o.*, f.id, f.rating, f.correction, f.approved, f.digest
            FROM ordered o LEFT JOIN turn_feedback f ON f.turn_id=o.turn_id
            WHERE (? IS NULL OR o.turn=?)
            ORDER BY o.turn_id DESC
        """, (chat_id, chat_id, turn, turn)).fetchall()
        # Include full answer text only for an explicit per-turn review.
        if chat_id and turn and rows:
            answer = db.execute("SELECT answer FROM turns WHERE id=?", (rows[0]["turn_id"],)).fetchone()
        else:
            answer = None

    labels = {row["correction"] for row in rows if row["source"] == "local" and row["correction"]}
    digests = _current_digests(store, labels, choices["local"])
    items: list[dict[str, Any]] = []
    indexes = None
    # Compare current local rankings for recent unanswered review requests only.
    # Never fetch public web pages just to populate this queue.
    for i, row in enumerate(rows):
        item = dict(row)
        item.pop("turn_id")
        digest = item.pop("digest")
        item["sources"] = json.loads(row["sources"])
        item["approved"] = bool(row["approved"])
        if answer:
            item["answer"] = answer["answer"]
        if row["correction"] and row["source"] == "local" and (
            not digest or digest != digests.get(row["correction"])
        ):
            priority, reason = 0, "Source changed"
        elif item["approved"]:
            priority, reason = 5, "Approved"
        elif row["correction"] and row["source"] == "local":
            priority, reason = 0, "Awaiting approval"
        elif row["rating"]:
            priority = 4 if row["rating"] == "up" else 1
            reason = {"down": "Disputed", "unsure": "Unsure", "up": "Helpful"}[row["rating"]]
        elif row["source"] == "general":
            priority, reason = 3, "Unreviewed"
        elif not item["sources"]:
            priority, reason = 1, "No citation"
        else:
            priority, reason = 3, "Unreviewed"
            if row["source"] == "local" and i < 100 and not chat_id:
                if indexes is None:
                    docs = store.documents()
                    indexes = (LocalIndex(docs, "local-tfidf"), LocalIndex(docs, "local-bm25")) if docs else ()
                if indexes:
                    uncertainty = _uncertainty(row["question"], *indexes)
                    if uncertainty:
                        priority, reason = 2, uncertainty
        items.append({**item, "priority": priority, "reason": reason})
    items.sort(key=lambda row: row["priority"])
    return {"items": items[offset:offset + 20], "total": len(items), "choices": choices}


def register_feedback(app: FastAPI, store: Library) -> None:
    """Use Atlas' existing authentication, same-origin checks, CSRF and write lock."""

    @app.get("/api/review")
    def review(chat_id: str | None = None, turn: int | None = Query(None, ge=1),
               offset: int = Query(0, ge=0)) -> dict[str, Any]:
        if turn is not None and not chat_id:
            raise HTTPException(400, "Choose a conversation.")
        return _review(store, chat_id, turn, offset)

    @app.post("/api/feedback")
    def save_feedback(data: Feedback) -> dict[str, str]:
        with _db(store) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT t.id, c.source FROM turns t JOIN chats c ON c.id=t.chat_id
                WHERE t.chat_id=? ORDER BY t.id LIMIT 1 OFFSET ?
            """, (data.chat_id, data.turn - 1)).fetchone()
            if not row:
                raise HTTPException(404, "Chat turn not found.")
            digest = None
            if data.correction:
                if data.correction not in _choices(store)[row["source"]]:
                    raise HTTPException(400, "Choose a source from this collection.")
                if row["source"] == "local":
                    digest = _digest(store, data.correction)
                    if not digest:
                        raise HTTPException(400, "The selected document is unavailable.")
            # Editing replaces the previous review token, invalidating any pending approval.
            key = uuid4().hex
            db.execute("""
                INSERT INTO turn_feedback(id, turn_id, rating, correction, digest)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(turn_id) DO UPDATE SET id=excluded.id, rating=excluded.rating,
                    correction=excluded.correction, digest=excluded.digest, approved=0
            """, (key, row["id"], data.rating, data.correction, digest))
            return {"id": key}

    @app.post("/api/feedback/{key}/approve")
    def approve(key: str) -> dict[str, bool]:
        with _db(store) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT f.correction, f.digest, c.source FROM turn_feedback f
                JOIN turns t ON f.turn_id=t.id JOIN chats c ON c.id=t.chat_id WHERE f.id=?
            """, (key,)).fetchone()
            if not row:
                raise HTTPException(404, "Feedback changed or was deleted. Review it again.")
            if row["source"] != "local" or not row["correction"]:
                raise HTTPException(400, "Only local source corrections can be approved.")
            if (
                not row["digest"]
                or row["correction"] not in _local_choices(store)
                or _digest(store, row["correction"]) != row["digest"]
            ):
                raise HTTPException(409, "The document changed. Review and save the correction again.")
            db.execute("UPDATE turn_feedback SET approved=1 WHERE id=?", (key,))
            return {"ok": True}

    @app.delete("/api/feedback/{key}")
    def remove_feedback(key: str) -> dict[str, bool]:
        with _db(store) as db:
            if not db.execute("DELETE FROM turn_feedback WHERE id=?", (key,)).rowcount:
                raise HTTPException(404, "Feedback not found.")
            return {"ok": True}

    @app.get("/api/memory")
    def memory() -> dict[str, Any]:
        with _db(store) as db:
            rows = db.execute("SELECT id, source, text FROM memory_notes ORDER BY rowid DESC")
            return {"notes": [dict(row) for row in rows]}

    @app.post("/api/memory")
    def remember(note: Note) -> dict[str, str]:
        if "\x00" in note.text:
            raise HTTPException(400, "Enter a text note.")
        with _db(store) as db:
            db.execute("BEGIN IMMEDIATE")
            return {"id": save_note(db, note.source, note.text)}

    @app.delete("/api/memory/{key}")
    def forget(key: str) -> dict[str, bool]:
        with _db(store) as db:
            if not db.execute("DELETE FROM memory_notes WHERE id=?", (key,)).rowcount:
                raise HTTPException(404, "Note not found.")
            return {"ok": True}
