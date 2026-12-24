"""Opt-in public demo mode (ATLAS_DEMO=1) for anonymous visitors, e.g. a Hugging Face Space.

With ATLAS_DEMO unset nothing here runs and the server behaves exactly as before.
In demo mode the server:

* answers from a read-only copy of Atlas's public, git-tracked guides only (PUBLIC_SOURCES);
  never the owner's library, uploads, saved chats, feedback, reports or test sets;
* keeps each visitor's chats in memory, per browser tab (an X-Atlas-Session header the page
  sends back), with idle expiry and size caps, and never writes them to disk;
* turns off uploads, deletes of documents, PC search, the LangChain web fetcher, knowledge sync,
  feedback, notes and metrics, and every slash command except /help;
* limits each client to a few questions a minute, answers at most two questions at once and
  accepts only configured host names, behind exactly ATLAS_PROXY_HOPS trusted proxies.
"""
from __future__ import annotations

import argparse
import os
import secrets
import shutil
from collections import OrderedDict, deque
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import BoundedSemaphore, Lock
from time import monotonic
from typing import Any
from uuid import uuid4

from rag_agent.config import ROOT
from rag_agent.retrieval.library import Library, _catalog, _source_key

# Repository file -> label shown in citations. Only git-tracked, public files belong here.
PUBLIC_SOURCES: dict[str, str] = {
    "data/Atlas/atlas-faq.json": "Atlas/atlas-faq.json",
    "data/Atlas/atlas-help.md": "Atlas/atlas-help.md",
    "data/Atlas/knowledge-sources.html": "Atlas/knowledge-sources.html",
    "data/Atlas/retrieval-glossary.json": "Atlas/retrieval-glossary.json",
    "data/Atlas/search-modes.json": "Atlas/search-modes.json",
    "game_guides/minecraft.md": "Game guides/minecraft.md",
    "game_guides/stardew_valley.md": "Game guides/stardew_valley.md",
    "game_guides/terraria.md": "Game guides/terraria.md",
}
ALLOWED_COMMANDS = frozenset({"help", "atlas"})
# Routes anonymous visitors may never reach. Matched on the path, before any parsing.
BLOCKED_PREFIXES = ("/api/pc/", "/api/feedback", "/api/memory", "/api/review", "/api/metrics", "/api/actions")
SESSION_HEADER = "x-atlas-session"
UNAVAILABLE = "This isn't available in the public demo."
current_session: ContextVar[str | None] = ContextVar("atlas_demo_session", default=None)


def enabled() -> bool:
    return os.getenv("ATLAS_DEMO", "").strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int, low: int, high: int) -> int:
    try:
        value = int(os.getenv(name, "").strip() or default)
    except ValueError:
        raise ValueError(f"{name} must be a whole number.") from None
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return value


@dataclass(frozen=True)
class Settings:
    allowed_hosts: frozenset[str] = frozenset()
    proxy_hops: int = 1
    asks_per_minute_per_client: int = 10
    asks_per_minute: int = 120
    api_per_minute_per_client: int = 120
    sessions_per_minute_per_client: int = 20
    concurrent_answers: int = 2
    max_question_chars: int = 1000
    frame_ancestors: str = "https://huggingface.co"
    session_idle_seconds: int = 2 * 3600
    max_sessions: int = 300
    max_chats_per_session: int = 10
    max_turns_per_chat: int = 20
    max_session_bytes: int = 64 * 1024 * 1024
    directory: Path = field(default_factory=lambda: ROOT / "output" / "demo")


def settings() -> Settings | None:
    """Demo settings from the environment, or None when demo mode is off."""
    if not enabled():
        return None
    hosts = os.getenv("ATLAS_ALLOWED_HOSTS", "") or os.getenv("SPACE_HOST", "")
    allowed = frozenset(h.strip().lower() for h in hosts.split(",") if h.strip())
    ancestors = os.getenv("ATLAS_FRAME_ANCESTORS", "https://huggingface.co").split()
    for source in ancestors:
        if source != "'none'" and not source.startswith("https://"):
            raise ValueError("ATLAS_FRAME_ANCESTORS takes https:// origins or 'none'.")
    return Settings(
        allowed_hosts=allowed,
        proxy_hops=_int("ATLAS_PROXY_HOPS", 1, 0, 5),
        asks_per_minute_per_client=_int("ATLAS_DEMO_ASKS_PER_MINUTE", 10, 1, 120),
        asks_per_minute=_int("ATLAS_DEMO_ASKS_PER_MINUTE_TOTAL", 120, 1, 6000),
        concurrent_answers=_int("ATLAS_DEMO_CONCURRENT", 2, 1, 8),
        frame_ancestors=" ".join(ancestors) or "'none'",
        directory=Path(os.getenv("ATLAS_DEMO_DIR", "") or ROOT / "output" / "demo"),
    )


# --- Requests ------------------------------------------------------------------------------

def blocked(method: str, path: str) -> bool:
    """Routes that read or write the owner's data, reach other machines, or change the library."""
    if path.startswith(BLOCKED_PREFIXES):
        return True
    return path.startswith("/api/documents") and method in {"POST", "DELETE", "PUT", "PATCH"}


def _forwarded(value: str, hops: int) -> str:
    """The entry the outermost trusted proxy appended: hops entries from the right."""
    entries = [part.strip() for part in value.split(",") if part.strip()]
    return entries[-hops] if hops and len(entries) >= hops else ""


def client_address(headers: Any, peer: str | None, hops: int) -> str:
    """The visitor's address. X-Forwarded-For is read only as deep as the trusted proxies go:
    entries a client added in front of them are ignored, so they cannot dodge the rate limit."""
    if hops:
        forwarded = _forwarded(headers.get("x-forwarded-for", ""), hops)
        if forwarded:
            return forwarded[:64]
    return (peer or "unknown")[:64]


def external_scheme(headers: Any, scheme: str, hops: int) -> str:
    if hops:
        proto = _forwarded(headers.get("x-forwarded-proto", ""), 1).lower()
        if proto in {"http", "https"}:
            return proto
    return scheme


def host_allowed(host: str, allowed: frozenset[str]) -> bool:
    """Configured public host names, plus loopback for the container's own health check.
    "*" allows any host name (only for diagnosing a proxy that rewrites Host)."""
    host = host.strip().lower()
    if "*" in allowed:
        return bool(host)
    name, _, port = host.rpartition(":") if host.count(":") == 1 else (host, "", "")
    if port and not port.isdigit():
        return False
    return (name or host) in allowed | {"localhost", "127.0.0.1"}


def headers(base: dict[str, str], config: Settings, scheme: str) -> dict[str, str]:
    """Security headers for the demo: the Space page may frame the app; everything else is kept."""
    result = {k: v for k, v in base.items() if k != "X-Frame-Options"}
    result["Content-Security-Policy"] = base["Content-Security-Policy"].replace(
        "frame-ancestors 'none'", "frame-ancestors " + config.frame_ancestors)
    if scheme == "https":
        result["Strict-Transport-Security"] = "max-age=31536000"
    return result


def check_question(config: Settings, question: str, source: str,
                   trained: bool | None, ranking: str | None) -> str | None:
    """Why a demo question is refused, or None."""
    if source == "web":
        return "The LangChain mode fetches web pages, so it's off in the public demo. Use My files."
    if trained or ranking is not None:
        return "Only standard search is available in the public demo."
    if len(question.strip()) > config.max_question_chars:
        return f"Questions in the demo are limited to {config.max_question_chars:,} characters."
    text = question.lstrip()
    if text.startswith("/"):
        name = text[1:].split(maxsplit=1)[0].casefold() if len(text) > 1 else ""
        if name not in ALLOWED_COMMANDS:
            return "Only /help is available in the public demo."
    return None


class RateLimiter:
    """Sliding one-minute windows per key, with a bounded number of keys."""

    def __init__(self, per_minute: int, max_keys: int = 10_000) -> None:
        self.per_minute = per_minute
        self.max_keys = max_keys
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = monotonic() if now is None else now
        with self._lock:
            hits = self._hits.pop(key, None) or deque()
            while hits and hits[0] <= now - 60:
                hits.popleft()
            allowed = len(hits) < self.per_minute
            if allowed:
                hits.append(now)
            self._hits[key] = hits
            while len(self._hits) > self.max_keys:
                self._hits.popitem(last=False)
            return allowed


class Gate:
    """Up to `slots` answers at once. Same interface as the server's write lock; locked()
    reports only whether the calling visitor's own session has a question running."""

    def __init__(self, slots: int) -> None:
        self._slots = BoundedSemaphore(slots)
        self._holders: dict[str | None, int] = {}
        self._lock = Lock()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        if not self._slots.acquire(blocking, None if timeout < 0 else timeout):
            return False
        with self._lock:
            session = current_session.get()
            self._holders[session] = self._holders.get(session, 0) + 1
        return True

    def release(self) -> None:
        with self._lock:
            session = current_session.get()
            count = self._holders.get(session, 0) - 1
            if count > 0:
                self._holders[session] = count
            else:
                self._holders.pop(session, None)
        self._slots.release()

    def locked(self) -> bool:
        with self._lock:
            return self._holders.get(current_session.get(), 0) > 0


# --- Per-visitor chats -----------------------------------------------------------------------

@dataclass
class _Chat:
    title: str
    source: str
    updated_at: str
    turns: list[tuple[str, str, list[str]]] = field(default_factory=list)


@dataclass
class _Session:
    seen: float
    chats: dict[str, _Chat] = field(default_factory=dict)
    size: int = 0


class Sessions:
    """Chats held in memory per visitor. Nothing is written to disk; idle sessions expire,
    and the oldest are dropped when there are too many or they use too much memory."""

    def __init__(self, config: Settings) -> None:
        self.config = config
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._lock = Lock()
        self._bytes = 0

    def _expire(self, now: float) -> None:
        cutoff = now - self.config.session_idle_seconds
        while self._sessions:
            key, session = next(iter(self._sessions.items()))
            if (session.seen > cutoff and len(self._sessions) <= self.config.max_sessions
                    and self._bytes <= self.config.max_session_bytes):
                break
            self._bytes -= session.size
            del self._sessions[key]

    def resolve(self, token: str, now: float | None = None) -> tuple[str, bool]:
        """(session id, newly issued). Unknown or expired tokens get a fresh session."""
        now = monotonic() if now is None else now
        with self._lock:
            self._expire(now)
            session = self._sessions.get(token) if 20 <= len(token) <= 64 else None
            if session is not None:
                session.seen = now
                self._sessions.move_to_end(token)
                return token, False
            token = secrets.token_urlsafe(24)
            self._sessions[token] = _Session(seen=now)
            self._expire(now)
            return token, True

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _get(self) -> _Session | None:
        token = current_session.get()
        return self._sessions.get(token) if token else None

    def list_chats(self) -> list[dict[str, Any]]:
        with self._lock:
            session = self._get()
            chats = session.chats.items() if session else []
            rows = [{"id": key, "title": c.title, "updated_at": c.updated_at, "source": c.source}
                    for key, c in chats]
        return sorted(rows, key=lambda row: row["updated_at"], reverse=True)

    def save(self, chat_id: str | None, question: str, answer: str, sources: list[str],
             source: str) -> tuple[str, int]:
        if source not in ("general", "local", "web") or not question.strip() or not answer.strip():
            raise ValueError("Expected a question, answer and valid chat source.")
        with self._lock:
            session = self._get()
            if session is None:
                raise ValueError("Your demo session expired. Reload the page to start again.")
            now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            if chat_id is None:
                if len(session.chats) >= self.config.max_chats_per_session:
                    oldest = min(session.chats, key=lambda key: session.chats[key].updated_at)
                    self._drop(session, oldest)
                chat_id = uuid4().hex
                session.chats[chat_id] = _Chat(" ".join(question.split())[:80], source, now)
            chat = session.chats.get(chat_id)
            if chat is None or chat.source != source:
                raise ValueError("Chat not found for this source. Start a new chat.")
            if len(chat.turns) >= self.config.max_turns_per_chat:
                raise ValueError("This demo chat is full. Start a new chat.")
            size = len(question) + len(answer) + sum(len(s) for s in sources)
            chat.turns.append((question, answer, list(sources)))
            chat.updated_at = now
            session.size += size
            self._bytes += size
            return chat_id, len(chat.turns)

    def _drop(self, session: _Session, chat_id: str) -> None:
        chat = session.chats.pop(chat_id)
        size = sum(len(q) + len(a) + sum(len(s) for s in src) for q, a, src in chat.turns)
        session.size -= size
        self._bytes -= size

    def history(self, chat_id: str) -> list[dict[str, Any]]:
        with self._lock:
            session = self._get()
            chat = session.chats.get(chat_id) if session else None
            turns = list(chat.turns) if chat else []
        messages: list[dict[str, Any]] = []
        for question, answer, sources in turns:
            messages.append({"role": "user", "content": question, "sources": []})
            messages.append({"role": "assistant", "content": answer, "sources": list(sources)})
        return messages

    def delete(self, chat_id: str) -> bool:
        with self._lock:
            session = self._get()
            if session is None or chat_id not in session.chats:
                return False
            self._drop(session, chat_id)
            return True


class DemoLibrary(Library):
    """The public guides only, read-only, with chats kept per visitor in memory."""

    def __init__(self, config: Settings, sessions: Sessions | None = None) -> None:
        directory = config.directory
        try:
            prepare(directory / "data")  # refresh from the repository copy when it is present
        except FileNotFoundError:
            if not any((directory / "data").glob("*")):
                raise
        # The database file only backs feature tables the demo never fills (uploads stay empty).
        super().__init__(db_path=directory / "library.sqlite3", data_dir=directory / "data")
        self.sessions = sessions or Sessions(config)
        self._public = frozenset(_source_key(label) for label in PUBLIC_SOURCES.values())

    def _builtins(self) -> dict[str, Path]:
        return {key: path for key, path in _catalog(self.data_dir).items() if key in self._public}

    def documents(self) -> list[Any]:
        return self._folder_documents(self.data_dir, self._builtins())

    def list_documents(self) -> list[dict[str, Any]]:
        return [row for row in super().list_documents() if not row["removable"]]

    def document_text(self, name: str) -> str:
        path = self._builtins().get(_source_key(name))
        if path is None:
            raise ValueError("Document not found.")
        return self._read_file(path)

    def upload(self, name: str, content: bytes) -> dict[str, Any]:
        raise ValueError(UNAVAILABLE)

    def delete_document(self, id: str) -> bool:
        return False

    def list_chats(self) -> list[dict[str, Any]]:
        return self.sessions.list_chats()

    def save_numbered_turn(self, chat_id: str | None, question: str, answer: str,
                           sources: list[str], source: str = "local") -> tuple[str, int]:
        return self.sessions.save(chat_id, question, answer, sources, source)

    def history(self, chat_id: str) -> list[dict[str, Any]]:
        return self.sessions.history(chat_id)

    def delete_chat(self, chat_id: str) -> bool:
        return self.sessions.delete(chat_id)


# --- Packaging helpers -----------------------------------------------------------------------

def prepare(target: Path, root: Path = ROOT) -> list[str]:
    """Copy exactly the public sources into target. Returns the labels copied."""
    target.mkdir(parents=True, exist_ok=True)
    copied = []
    for repo_path, label in PUBLIC_SOURCES.items():
        source = root / repo_path
        if not source.is_file():
            raise FileNotFoundError(f"Missing public demo source: {repo_path}")
        destination = target / label
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        copied.append(label)
    return copied


def build_index(config: Settings) -> int:
    """Build the search index ahead of the first visitor (used while building the image)."""
    from rag_agent.assistant.chat import index_path
    from rag_agent.retrieval.indexing import agent_chunks, build_vector_store

    store = DemoLibrary(config)
    docs = store.documents()
    model = os.getenv("EMBEDDING_MODEL", "bge-m3")
    build_vector_store(agent_chunks(docs, model), cache_file=index_path(store, "local"), model=model, agentic=True)
    return len(docs)


def serve(port: int, host: str = "127.0.0.1") -> None:
    import uvicorn

    from rag_agent.web.server import create_app

    # One process: sessions and limits live in memory. X-Forwarded-* headers are read by the
    # demo itself (ATLAS_PROXY_HOPS), so uvicorn must not rewrite them.
    uvicorn.run(create_app(), host=host, port=port, access_log=False, proxy_headers=False,
                server_header=False, timeout_keep_alive=5, limit_concurrency=64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare or run Atlas's public demo (ATLAS_DEMO=1).")
    parser.add_argument("command", choices=["prepare", "index", "serve"])
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "7860")))
    # This PC only by default; the container passes 0.0.0.0 so the Space's proxy can reach it.
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    os.environ.setdefault("ATLAS_DEMO", "1")
    config = settings()
    if config is None:
        raise SystemExit("ATLAS_DEMO is set to off; unset it or set it to 1.")
    if args.command == "prepare":
        for label in prepare(config.directory / "data"):
            print(label)
    elif args.command == "index":
        print(f"Indexed {build_index(config)} public documents.")
    else:
        serve(args.port, args.host)


if __name__ == "__main__":
    main()
