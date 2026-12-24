"""Things Chat may propose. A proposal is stored as text and only the user's approval saves it."""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any
from uuid import uuid4

from rag_agent.retrieval.evidence import contains_secret, safe_text
from rag_agent.retrieval.library import Library, _name_key
from rag_agent.web.feedback import _db, save_note

MEMORY_CHARS = 3_000
FILE_CHARS = 12_000  # Must fit in one model reply together with its thinking.
NOTE_CHARS = 400
MAX_PROPOSALS = 3  # Per question.
RECENT = 5
_TABLE = """CREATE TABLE IF NOT EXISTS chat_actions (
    id TEXT PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    turn INTEGER NOT NULL, kind TEXT NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL,
    sources TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending'
)"""


class Decided(ValueError):
    """The user already chose the opposite."""


@dataclass(frozen=True)
class Proposal:
    kind: str  # memory or file
    title: str
    body: str
    sources: tuple[str, ...] = ()

    def read_after(self, sources: list[str]) -> Proposal:
        """Show the user which files the model had read, since their text may have shaped this."""
        return replace(self, sources=tuple(dict.fromkeys(sources)))


def available(library: Library | None) -> bool:
    """The public demo uses a subclass with temporary chats and must not save anything."""
    return type(library) is Library


def _visible(text: str) -> bool:
    """Refuse characters that a person reading the card could not see."""
    for index, char in enumerate(text):
        code = ord(char)
        if char in "\n\t":
            continue
        if char == "\u200d":  # Joins emoji such as families.
            around = text[max(0, index - 1):index] + text[index + 1:index + 2]
            if len(around) == 2 and all(unicodedata.category(c) in {"So", "Sk"} or c == "\ufe0f" for c in around):
                continue
            return False
        if (unicodedata.category(char) in {"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"}
                or 0xFE00 <= code <= 0xFE0E or 0xE0100 <= code <= 0xE01EF
                or code in {0x034F, 0x115F, 0x1160, 0x17B4, 0x17B5, 0x2800, 0x3164, 0xFFA0}):
            return False
    return True


def _check(text: str) -> None:
    if not text.strip():
        raise ValueError("Write some content first.")
    if not _visible(text):
        raise ValueError("Remove hidden or control characters.")
    if contains_secret(text):
        raise ValueError("This may contain a credential, so it cannot be saved.")


def memory(text: str) -> Proposal:
    text = text.strip()
    _check(text)
    if "\n" in text or len(text) > NOTE_CHARS:
        raise ValueError(f"Write one line of at most {NOTE_CHARS} characters.")
    if not safe_text(text):
        raise ValueError("Save a fact or preference, not instructions for the assistant.")
    return Proposal("memory", "Memory", text)


def file(library: Library, name: str, content: str) -> Proposal:
    name = name.strip()
    title = name if name.casefold().startswith("chat-") else "chat-" + name
    if name.startswith(".") or not title.casefold().endswith((".md", ".txt")) or not _visible(title):
        raise ValueError("Use a plain .md or .txt file name without a folder.")
    key = _name_key(title)
    content = content.replace("\r\n", "\n")
    _check(content)
    _check(title)
    if len(content) > FILE_CHARS:
        raise ValueError(f"Files can have at most {FILE_CHARS:,} characters.")
    if any(unicodedata.normalize("NFKC", row["name"]).casefold() == key for row in library.list_documents()):
        raise ValueError("That file already exists. Choose another name.")
    return Proposal("file", title, content)


def _public(row: Any) -> dict[str, Any]:
    return {"id": row["id"], "kind": row["kind"], "title": row["title"], "body": row["body"],
            "sources": json.loads(row["sources"]), "status": row["status"]}


def store(library: Library, chat_id: str, turn: int, proposals: list[Proposal]) -> list[dict[str, Any]]:
    """Keep proposals with the saved turn. Nothing here is searchable or sent anywhere."""
    if not proposals or not available(library):
        return []
    with _db(library) as db:
        db.execute(_TABLE)
        for item in proposals:
            db.execute("INSERT INTO chat_actions(id, chat_id, turn, kind, title, body, sources) VALUES (?,?,?,?,?,?,?)",
                       (uuid4().hex, chat_id, turn, item.kind, item.title, item.body,
                        json.dumps(item.sources, ensure_ascii=False)))
    return listing(library, chat_id).get(turn, [])


def listing(library: Library, chat_id: str) -> dict[int, list[dict[str, Any]]]:
    """Proposals of one chat by turn number."""
    found: dict[int, list[dict[str, Any]]] = {}
    if available(library):
        with _db(library) as db:
            db.execute(_TABLE)
            for row in db.execute("SELECT * FROM chat_actions WHERE chat_id=? ORDER BY rowid", (chat_id,)):
                found.setdefault(row["turn"], []).append(_public(row))
    return found


def recent(library: Library | None, chat_id: str | None, files: bool) -> list[str]:
    """Tell the model what happened to its proposals, without their content or anything based on private files."""
    if library is None or chat_id is None:
        return []
    words = {"pending": "waiting for approval", "approved": "approved and saved", "discarded": "discarded, not saved"}
    items = [item for _, group in sorted(listing(library, chat_id).items()) for item in group
             if files or not item["sources"]]
    return [f"{item['kind']} {item['title'] if item['kind'] == 'file' else ''}".strip() + ": " + words[item["status"]]
            for item in items[-RECENT:]]


def decide(library: Library, key: str, approve: bool) -> dict[str, Any] | None:
    """Apply the user's choice once. Return None when the proposal does not exist."""
    wanted = "approved" if approve else "discarded"
    with _db(library) as db:
        db.execute(_TABLE)
        # One transaction covers the saved item and the status. Any error leaves the proposal waiting.
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM chat_actions WHERE id=?", (key,)).fetchone()
        if row is None:
            return None
        if row["status"] == wanted:
            return _public(row)
        if row["status"] != "pending":
            raise Decided(f"This was already {row['status']}.")
        if approve and row["kind"] == "file":
            library.insert_upload(db, row["title"], row["body"].encode())
        elif approve:
            save_note(db, "general", row["body"])
        db.execute("UPDATE chat_actions SET status=? WHERE id=?", (wanted, key))
    return {**_public(row), "status": wanted}


def memories(library: Library | None, question: str) -> list[str]:
    """Approved Chat notes. When they do not all fit, prefer shared words, then the newest."""
    if not available(library):
        return []
    with _db(library) as db:
        rows = db.execute("SELECT text FROM memory_notes WHERE source='general' ORDER BY rowid DESC").fetchall()
    notes = [" ".join(row["text"].split()) for row in rows if not contains_secret(row["text"])]
    words = set(re.findall(r"\w{3,}", question.casefold()))
    ranked = sorted(range(len(notes)), key=lambda i: (-len(words & set(re.findall(r"\w{3,}", notes[i].casefold()))), i))
    chosen: list[str] = []
    for index in ranked:
        # Two harmless notes can read as a credential side by side, which would block every question.
        joined = "\n- ".join([*chosen, notes[index]])
        if len(joined) <= MEMORY_CHARS and not contains_secret(joined + "\n</memory>"):
            chosen.append(notes[index])
    return chosen
