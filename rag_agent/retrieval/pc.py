"""Read-only, local PC search with a private, incremental full-text index."""
from __future__ import annotations

import csv
import os
import re
import secrets
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing
from io import BytesIO, StringIO
from itertools import zip_longest
from pathlib import Path
from threading import Event
from time import time
from xml.etree import ElementTree
from zipfile import ZipFile

from langchain_core.documents import Document

from rag_agent.assistant.coordinator import respond
from rag_agent.config import BGE_MODEL, ROOT, bge_ready
from rag_agent.retrieval.evidence import PRIVATE_FIELD, contains_secret
from rag_agent.retrieval.indexing import build_vector_store, split_docs
from rag_agent.retrieval.library import MAX_TEXT_CHARS, MAX_UPLOAD_BYTES, _extract_text

EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
              ".tsv", ".html", ".htm", ".json", ".rst"}
EXCLUDED = {
    "windows", "program files", "program files (x86)", "programdata", "system volume information",
    "recovery", "perflogs", "msocache", "appdata", "windows.old", "windowsapps", "wusystem",
    "node_modules", "site-packages", "venv", "__pycache__", "cache", "temp", "tmp",
    "credentials", "secrets", "passwords", "wallets", "keys", "android", "packages",
}
SENSITIVE = re.compile(r"password|passwd|credential|secret|token|private.?key|api.?key|wallet|recovery.?code|"
                       r"backup.?code|login.?data|cookie|client.?id|service.?account|oauth|mật.?khẩu", re.I)
# Hidden, system, reparse point, offline and recall-on-access files.
SKIP_FLAGS = 0x2 | 0x4 | 0x400 | 0x1000 | 0x40000 | 0x400000
TABLE_DELIMITERS = {".csv": (",", ";"), ".tsv": ("\t",), ".xlsx": ("|",)}
PROFILE = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local")) / "AtlasRAG"
DB_PATH = PROFILE / "pc-search.sqlite3"


def configured_roots() -> list[Path]:
    if os.name != "nt":
        return []
    from ctypes import windll
    roots = []
    for name in os.getenv("ATLAS_PC_DRIVES", "").upper().split(","):
        name = name.strip()
        if re.fullmatch("[A-Z]:", name):
            path = Path(name + "/")
            if windll.kernel32.GetDriveTypeW(str(path)) == 3 and path not in roots:
                roots.append(path)
    return roots


def _allowed(path: Path) -> bool:
    return not (path.name.startswith((".", "$", "~")) or path.name.casefold() in EXCLUDED
                or SENSITIVE.search(path.name) or path in {PROFILE, ROOT / "output", ROOT / "ranking_models"}
                or (path.parent.name.casefold() == "users" and path not in {Path.home(), path.parent / "Public"}))


def _normal(info: os.stat_result) -> bool:
    return not stat.S_ISLNK(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & SKIP_FLAGS)


def discover(root: Path, stop: Event) -> Iterator[tuple[Path, os.stat_result]]:
    folders = [root]
    while folders and not stop.is_set():
        folder = folders.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if stop.is_set():
                        return
                    try:
                        is_dir = entry.is_dir(follow_symlinks=False)
                        if not is_dir and os.path.splitext(entry.name)[1].casefold() not in EXTENSIONS:
                            continue
                        path = Path(entry.path)
                        if not _allowed(path):
                            continue
                        info = entry.stat(follow_symlinks=False)
                        if not _normal(info):
                            continue
                        if is_dir:
                            folders.append(path)
                        elif stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_UPLOAD_BYTES:
                            yield path, info
                    except OSError:
                        continue
        except OSError:
            continue


def _office(content: bytes, suffix: str) -> str:
    """Read cell values or slide text, without evaluating formulas or following links."""
    with ZipFile(BytesIO(content)) as archive:
        shared: list[str] = []
        lines: list[str] = []
        remaining = 16 * 1024 * 1024

        def read_xml(path: str) -> ElementTree.Element:
            nonlocal remaining
            remaining -= archive.getinfo(path).file_size
            if remaining < 0:
                raise ValueError("The expanded Office document is too large.")
            raw = archive.read(path).decode("utf-8-sig")
            if "<!DOCTYPE" in raw or "<!ENTITY" in raw or "\x00" in raw:
                raise ValueError("Unsupported Office markup.")
            return ElementTree.fromstring(raw)

        def text(node: ElementTree.Element) -> str:
            return "".join(t.text or "" for t in node.iterfind(".//{*}t"))

        if suffix == ".xlsx" and "xl/sharedStrings.xml" in archive.namelist():
            shared = [text(item) for item in read_xml("xl/sharedStrings.xml").findall("{*}si")]
        prefix = "xl/worksheets/sheet" if suffix == ".xlsx" else "ppt/slides/slide"
        size = 0
        for name in sorted(archive.namelist(), key=lambda s: (len(s), s)):
            if not name.startswith(prefix) or not name.endswith(".xml") or not name[len(prefix):-4].isdigit():
                continue
            root = read_xml(name)
            if suffix == ".pptx":
                for para in root.iterfind(".//{*}p"):
                    lines.append(text(para))
            else:
                for row in root.iterfind(".//{*}row"):
                    values = []
                    for cell in row.findall("{*}c"):
                        value = cell.findtext("{*}v", "")
                        if cell.get("t") == "s":
                            if not value.isdecimal() or int(value) >= len(shared):
                                raise ValueError("Invalid spreadsheet string reference.")
                            value = shared[int(value)]
                        elif cell.get("t") == "inlineStr":
                            value = text(cell)
                        size += len(value) + 3
                        if size > MAX_TEXT_CHARS:
                            raise ValueError("The spreadsheet has too much text.")
                        values.append(value)
                    lines.append(" | ".join(values))
        return "\n\n".join(lines)


def _private_fields(text: str, suffix: str) -> bool:
    """A table header can follow a title or the contents of an earlier worksheet."""
    for delimiter in TABLE_DELIMITERS.get(suffix, ()):
        rows = csv.reader(StringIO(text, newline=""), delimiter=delimiter, skipinitialspace=True)
        if any(PRIVATE_FIELD.fullmatch(field.strip()) for row in rows for field in row):
            return True
    return False


def _read(path: Path, expected: tuple[int, int], roots: list[Path]) -> str:
    """Recheck the catalog entry before indexing or quoting its current contents."""
    root = next((r for r in roots if path.is_relative_to(r)), None)
    if (root is None or ".." in path.parts or path.suffix.lower() not in EXTENSIONS
            or not _allowed(path) or path.resolve(strict=True) != path):
        raise ValueError("Unavailable file")
    for directory in path.parents:
        if directory == root:
            break
        if not _allowed(directory) or not _normal(directory.lstat()):
            raise ValueError("Unavailable folder")
    info = path.lstat()
    if not _normal(info) or not stat.S_ISREG(info.st_mode) or info.st_size > MAX_UPLOAD_BYTES:
        raise ValueError("Unavailable file")
    with path.open("rb") as file:
        opened = os.fstat(file.fileno())
        if (opened.st_size, opened.st_mtime_ns) != expected:
            raise ValueError("File has changed")
        data = file.read(MAX_UPLOAD_BYTES + 1)
        final = os.fstat(file.fileno())
        if (len(data), final.st_mtime_ns) != expected or final.st_size != expected[0]:
            raise ValueError("File changed while reading")
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".pptx"}:
        text = _office(data, suffix)
    elif suffix in {".pdf", ".docx", ".html", ".htm"}:
        text = _extract_text("document" + suffix, data)
    else:
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        text = data.decode(encoding)
    if (not text.strip() or "\x00" in text or len(text) > MAX_TEXT_CHARS
            or contains_secret(text) or _private_fields(text, suffix)):
        raise ValueError("Unreadable or sensitive document.")
    return text


class PCIndex:
    def __init__(self, roots: list[Path], db: Path = DB_PATH) -> None:
        self.roots = roots
        self.db = db
        self.stop = Event()
        self.status = {"state": "starting", "indexed": 0, "skipped": 0}
        db.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as conn:
            conn.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS files (
                    id INTEGER PRIMARY KEY, path TEXT UNIQUE, bytes INTEGER, modified INTEGER,
                    readable INTEGER NOT NULL
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS words USING fts5(
                    title, body, content='', contentless_delete=1, tokenize='unicode61 remove_diacritics 2'
                );
            """)

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db, timeout=10)

    def consume_ticket(self, supplied: str) -> bool:
        """Only a launcher running under the same Windows profile can issue a ticket."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{43}", supplied):
            return False
        ticket = self.db.with_suffix(".ticket")
        try:
            if not 0 <= time() - ticket.stat().st_mtime < 90:
                return False
            if not secrets.compare_digest(ticket.read_bytes(), supplied.encode()):
                return False
            ticket.unlink()
            return True
        except OSError:
            return False

    def scan(self) -> None:
        """Refresh changed files, publish incremental batches and retire missing paths."""
        self.status = {"state": "scanning", "indexed": 0, "skipped": 0}
        with closing(self.connect()) as db:
            old = {p: (i, size, stamp, ok) for i, p, size, stamp, ok in db.execute("SELECT * FROM files")}
            pending = 0
            for batch in zip_longest(*(discover(root, self.stop) for root in self.roots)):
                for item in batch:
                    if item is None:
                        continue
                    if self.stop.is_set():
                        return
                    path, info = item
                    label = str(path)
                    signature = (info.st_size, info.st_mtime_ns)
                    previous = old.get(label)
                    if previous and previous[1:3] == signature:
                        ok = previous[3]
                    else:
                        try:
                            text = _read(path, signature, self.roots)
                        except OSError:
                            # A locked document can become readable without its timestamp
                            # changing. Retire any stale words and retry on the next scan.
                            self.status["skipped"] += 1
                            continue
                        except Exception:
                            # Remember malformed or confidential files until their content changes.
                            text = ""
                        ok = int(bool(text))
                        if previous:
                            db.execute("DELETE FROM words WHERE rowid=?", (previous[0],))
                        cursor = db.execute("INSERT OR REPLACE INTO files(path,bytes,modified,readable) VALUES(?,?,?,?)",
                                            (label, *signature, ok))
                        if ok:
                            db.execute("INSERT INTO words(rowid,title,body) VALUES(?,?,?)",
                                       (cursor.lastrowid, path.stem, text))
                        pending += 1
                        if pending == 50:
                            db.commit()
                            pending = 0
                    old.pop(label, None)
                    self.status["indexed" if ok else "skipped"] += 1
            if self.stop.is_set():
                return
            for key, *_ in old.values():
                db.execute("DELETE FROM words WHERE rowid=?", (key,))
                db.execute("DELETE FROM files WHERE id=?", (key,))
            db.commit()
        self.status.update(state="ready", updated=int(time()))

    def search(self, question: str) -> list[Document]:
        from rag_agent.retrieval.search import STOP_WORDS

        terms = list(dict.fromkeys(word for word in re.findall(r"[^\W_]+", question.casefold())
                                   if word not in STOP_WORDS and len(word) > 1))[:32]
        if not terms:
            return []
        match = " OR ".join(f'"{word}"' for word in terms)
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT path, bytes, modified FROM words JOIN files ON files.id=words.rowid
                WHERE words MATCH ? ORDER BY bm25(words, 3.0, 1.0) LIMIT 20
            """, (match,)).fetchall()
        docs = []
        for name, size, stamp in rows:
            try:
                text = _read(Path(name), (size, stamp), self.roots)
            except Exception:
                continue
            docs.append(Document(page_content=text, metadata={"source": name}))
        return docs

    def ask(self, question: str) -> dict:
        if not 1 <= len(question.strip()) <= 2000 or contains_secret(question):
            raise ValueError("Use a question of 1–2,000 characters without credentials.")
        docs = self.search(question)
        if not docs:
            return {"answer": "No matching documents found on this PC.", "sources": []}
        chunks = split_docs(docs)
        # Preserve named subjects across unrelated collections that share common terms.
        names = [w.casefold() for w in re.findall(r"\b\w{3,}\b", question)
                 if w[0].isupper() and w.casefold() not in {
                     "the", "how", "what", "where", "which", "why", "when", "does", "who", "can",
                     "find", "show", "give", "tell", "please", "list", "tìm", "cho", "hãy",
                 }]
        for name in names:
            focused = [d for d in chunks if name in d.page_content.casefold()
                       or name in Path(d.metadata["source"]).stem.casefold()]
            if focused:
                chunks = focused
        if len(chunks) > 32:
            keywords = build_vector_store(chunks, model="local-tfidf")
            shortlist = keywords.similarity_search(question, k=32)
            chunks = shortlist or chunks[:32]
        model = BGE_MODEL if bge_ready() else "local-tfidf"
        return respond(build_vector_store(chunks, model=model), question, offline=True, include_excerpts=True)


