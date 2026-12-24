"""Local, single-user document and conversation storage."""

import json
import logging
import sqlite3
import unicodedata
from collections.abc import Generator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import uuid4
from xml.etree import ElementTree
from zipfile import ZipFile

from langchain_core.documents import Document

from rag_agent.config import DATA_DIR, ROOT
from rag_agent.retrieval.sources import html_text, json_text, kind_of

logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 200_000
MAX_LIBRARY_BYTES = 1024 * 1024
MAX_PDF_PAGES = 150
MAX_DOCX_XML_BYTES = 8 * 1024 * 1024
EXTENSIONS = {".md", ".txt", ".pdf", ".docx", ".csv", ".json", ".html", ".htm"}


def _source_key(name: str) -> str:
    """A catalog key only. Never join a client-supplied name to a filesystem path."""
    key = unicodedata.normalize("NFKC", name).casefold()
    if (len(key) > 512 or not key.isprintable() or any(c in key for c in '<>:"\\|?*')
            or any(not part or part.startswith(".") or part != part.strip() for part in key.split("/"))):
        raise ValueError("Invalid library source name.")
    _name_key(key.rsplit("/", 1)[-1])
    return key


def _catalog(directory: Path, *, omit: Path | None = None) -> dict[str, Path]:
    files: dict[str, Path] = {}
    if not directory.is_dir() or directory.is_symlink() or directory.is_junction():
        return files
    for folder, subdirs, filenames in directory.walk():
        subdirs[:] = sorted(d for d in subdirs if not d.startswith(".") and folder / d != omit
                            and not (folder / d).is_junction() and not (folder / d).is_symlink())
        for name in sorted(filenames):
            path = folder / name
            if (name.startswith(".") or path.suffix.casefold() not in EXTENSIONS
                    or path.is_symlink() or not path.is_file()):
                continue
            label = path.relative_to(directory).as_posix()
            try:
                key = _source_key(label)
            except ValueError:
                logger.warning("Skipping invalid source name %r", label)
                continue
            if key in files:
                raise ValueError(f"Duplicate source name in data folder: {label}")
            files[key] = path
    return files


def _name_key(name: str) -> str:
    """Preserve the submitted label but compare names in normalized form."""
    key = unicodedata.normalize("NFKC", name).casefold()
    if (
        not key.isprintable()
        or len(key) > 180
        or key != key.strip()
        or key.startswith(".")
        or any(c in key for c in '<>:"/\\|?*')
        or Path(key).suffix not in EXTENSIONS
    ):
        raise ValueError(
            "Use a plain .md, .txt, .pdf, .docx, .html, .json or .csv filename without a folder."
        )
    return key


def _docx_text(content: bytes) -> str:
    # Only read the document body. Never unpack files or follow external relationships.
    with ZipFile(BytesIO(content)) as archive:
        info = archive.getinfo("word/document.xml")
        if info.file_size > MAX_DOCX_XML_BYTES or info.flag_bits & 1:
            raise ValueError("The Word document is too large or encrypted.")
        xml = archive.read(info).decode("utf-8-sig")
    if "<!DOCTYPE" in xml or "<!ENTITY" in xml or "\x00" in xml:
        raise ValueError("Unsupported Word document markup.")
    root = ElementTree.fromstring(xml)
    if root.tag.rsplit("}", 1)[-1] != "document":
        raise ValueError("Invalid Word document.")
    # This also captures paragraphs inside tables.
    return "\n".join(
        "".join(node.text or "" for node in para.findall(".//{*}t"))
        for para in root.findall(".//{*}p")
    )


def _pdf_text(content: bytes) -> str:
    from pypdf import PdfReader

    if not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF header.")
    with PdfReader(BytesIO(content), strict=True) as reader:
        if reader.is_encrypted:
            raise ValueError("Encrypted PDF files are unsupported.")
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"PDFs must contain at most {MAX_PDF_PAGES} pages.")
        pages: list[str] = []
        size = 0
        for page in reader.pages:
            text = page.extract_text()
            size += len(text)
            if size > MAX_TEXT_CHARS:
                raise ValueError("The PDF contains too much text.")
            pages.append(text)
    return "\n\n".join(pages)


def _extract_text(name: str, content: bytes) -> str:
    return _extract(name, content)[0]


def _extract(name: str, content: bytes) -> tuple[str, str]:
    """Return searchable text and the source type label."""
    if len(content) > MAX_UPLOAD_BYTES:
        raise ValueError("Files must be at most 5 MiB each.")
    extension = Path(_name_key(name)).suffix
    try:
        if extension == ".pdf":
            text = _pdf_text(content)
        elif extension == ".docx":
            text = _docx_text(content)
        else:
            text = content.decode("utf-8-sig")
        raw = text
        if extension == ".json":
            text = json_text(raw)
        elif extension in {".html", ".htm"}:
            text = html_text(raw)
    except UnicodeDecodeError as exc:
        raise ValueError("Expected UTF-8 text.") from exc
    except ValueError:
        raise
    except Exception as exc:
        # ZIP, XML and PDF parsers use different exceptions for malformed documents.
        raise ValueError(f"Unable to read {name}. Check the format and file contents.") from exc
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Files may contain at most {MAX_TEXT_CHARS:,} text characters.")
    if not text.strip() or "\x00" in text:
        raise ValueError("No readable text. Scanned images require OCR before upload.")
    return text, kind_of(name, raw if extension == ".json" else None)


class Library:
    """Read the built-in files on demand. Store uploads as text and chats as turns."""

    def __init__(
        self, db_path: Path = ROOT / "output" / "library.sqlite3", data_dir: Path = DATA_DIR
    ) -> None:
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self._listed: dict[Path, tuple[tuple[int, ...], str]] = {}
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS uploads (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL,
                    name_key TEXT NOT NULL UNIQUE, size INTEGER NOT NULL, body TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    question TEXT NOT NULL, answer TEXT NOT NULL, sources TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS chat_turns ON turns(chat_id, id);
            """)
            # Libraries created before source types existed get the column on first open.
            columns = {row["name"] for row in db.execute("PRAGMA table_info(uploads)")}
            if "kind" not in columns:
                db.execute("ALTER TABLE uploads ADD COLUMN kind TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        # A connection per operation lets concurrent requests use the same library.
        with closing(sqlite3.connect(self.db_path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:
                yield db

    def _builtins(self) -> dict[str, Path]:
        return _catalog(self.data_dir)

    @staticmethod
    def _read(path: Path) -> tuple[str, str]:
        with path.open("rb") as file:
            return _extract(path.name, file.read(MAX_UPLOAD_BYTES + 1))

    @classmethod
    def _read_file(cls, path: Path) -> str:
        return cls._read(path)[0]

    @staticmethod
    def _kind(row: sqlite3.Row) -> str:
        # Uploads saved before the kind column existed fall back to the extension.
        return row["kind"] or kind_of(row["name"])

    @classmethod
    def read_folder(cls, directory: Path) -> list[Document]:
        """Load a folder without opening the upload database, for one-shot terminal runs."""
        return cls._folder_documents(directory, _catalog(directory))

    @classmethod
    def _folder_documents(cls, directory: Path, files: dict[str, Path]) -> list[Document]:
        docs: list[Document] = []
        for path in files.values():
            if path.suffix.casefold() == ".csv":
                continue
            label = path.relative_to(directory).as_posix()
            try:
                text, kind = cls._read(path)
            except (OSError, ValueError) as exc:
                logger.warning("Skipping %s: %s", label, exc)
                continue
            docs.append(Document(page_content=text, metadata={"source": label, "kind": kind}))
        return docs

    def documents(self, *, omit: Path | None = None) -> list[Document]:
        """Read searchable sources, optionally leaving a separately indexed folder to its own search."""
        files = self._builtins() if omit is None else _catalog(self.data_dir, omit=omit)
        docs = self._folder_documents(self.data_dir, files)
        with self._connect() as db:
            for row in db.execute("SELECT name, name_key, body, kind FROM uploads ORDER BY name_key"):
                if row["name_key"].endswith(".csv"):
                    continue
                if row["name_key"] in files:
                    raise ValueError(f"Remove the upload that duplicates a built-in file: {row['name']}")
                docs.append(Document(page_content=row["body"],
                                     metadata={"source": row["name"], "kind": self._kind(row)}))
        return docs

    def list_documents(self) -> list[dict[str, Any]]:
        """Reuse type labels for unchanged files. Searches and previews always read the actual text."""
        rows: list[dict[str, Any]] = []
        labels = {}
        from rag_agent.retrieval import open_library

        indexed = open_library.listing(self.data_dir) if type(self) is Library else {}
        files = _catalog(self.data_dir, omit=self.data_dir / open_library.FOLDER) if indexed else self._builtins()
        for key, path in files.items():
            try:
                info = path.stat()
                signature = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                cached = self._listed.get(path)
                kind = cached[1] if cached and cached[0] == signature else self._read(path)[1]
            except OSError:
                continue
            except ValueError:
                kind = "Unreadable"
            labels[path] = signature, kind
            rows.append({
                "id": "local-" + sha256(key.encode()).hexdigest(),
                "name": path.relative_to(self.data_dir).as_posix(), "size": info.st_size,
                "removable": False, "kind": kind,
            })
        rows.extend({"id": "local-" + sha256(key.encode()).hexdigest(), "name": name, "size": size,
                     "removable": False, "kind": kind_of(name)}
                    for key, (name, size, _) in indexed.items())
        self._listed = labels
        with self._connect() as db:
            for row in db.execute("SELECT id, name, size, kind FROM uploads ORDER BY name_key"):
                rows.append({**dict(row), "kind": self._kind(row), "removable": True})
        return rows

    def document_text(self, name: str) -> str:
        from rag_agent.retrieval import open_library

        key = _source_key(name)
        indexed = open_library.listing(self.data_dir) if type(self) is Library else {}
        if key in indexed:
            return open_library.preview(self.data_dir, indexed[key])
        files = _catalog(self.data_dir, omit=self.data_dir / open_library.FOLDER) if indexed else self._builtins()
        path = files.get(key)
        if path is not None:
            return self._read_file(path)
        with self._connect() as db:
            row = db.execute("SELECT body FROM uploads WHERE name_key = ?", (key,)).fetchone()
        # Older saved chats cited the bundled Atlas files before they were grouped.
        if row is None and "/" not in key and (legacy := files.get("atlas/" + key)):
            return self._read_file(legacy)
        if row is None:
            raise ValueError("Document not found.")
        return row["body"]

    def upload(self, name: str, content: bytes) -> dict[str, Any]:
        with self._connect() as db:
            # Serialize quota checks with inserts so parallel uploads cannot exceed the limit.
            return self.insert_upload(db, name, content)

    def insert_upload(self, db: sqlite3.Connection, name: str, content: bytes) -> dict[str, Any]:
        """Add a document in the caller's transaction, starting one if needed."""
        key = _name_key(name)
        if key in self._builtins():
            raise ValueError("A built-in document already uses that filename.")
        text, kind = _extract(name, content)
        doc_id = uuid4().hex
        if not db.in_transaction:
            db.execute("BEGIN IMMEDIATE")
        used = db.execute("SELECT COALESCE(SUM(length(CAST(body AS BLOB))), 0) FROM uploads").fetchone()[0]
        if used + len(text.encode("utf-8")) > MAX_LIBRARY_BYTES:
            raise ValueError("The uploaded library is limited to 1 MiB of extracted text.")
        try:
            db.execute(
                "INSERT INTO uploads(id, name, name_key, size, body, kind) VALUES (?, ?, ?, ?, ?, ?)",
                (doc_id, name, key, len(content), text, kind),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("That filename already exists. Delete the old upload or rename this file.") from exc
        return {"id": doc_id, "name": name, "size": len(content), "removable": True, "kind": kind}

    def delete_document(self, id: str) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM uploads WHERE id = ?", (id,)).rowcount == 1

    def list_chats(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute("SELECT id, title, updated_at, source FROM chats ORDER BY updated_at DESC")
            return [dict(row) for row in rows]

    def save_turn(
        self, chat_id: str | None, question: str, answer: str, sources: list[str], source: str = "local"
    ) -> str:
        return self.save_numbered_turn(chat_id, question, answer, sources, source)[0]

    def save_numbered_turn(
        self, chat_id: str | None, question: str, answer: str, sources: list[str], source: str = "local"
    ) -> tuple[str, int]:
        """Return the chat ID and the one-based turn used by the feedback API."""
        if source not in ("general", "local", "web") or not question.strip() or not answer.strip():
            raise ValueError("Expected a question, answer and valid chat source.")
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            if chat_id is None:
                chat_id = uuid4().hex
                title = " ".join(question.split())[:80]
                db.execute(
                    "INSERT INTO chats(id, title, source, updated_at) VALUES (?, ?, ?, ?)",
                    (chat_id, title, source, now),
                )
            else:
                updated = db.execute(
                    "UPDATE chats SET updated_at = ? WHERE id = ? AND source = ?",
                    (now, chat_id, source),
                )
                if updated.rowcount != 1:
                    raise ValueError("Chat not found for this source. Start a new chat.")
            db.execute(
                "INSERT INTO turns(chat_id, question, answer, sources) VALUES (?, ?, ?, ?)",
                (chat_id, question, answer, json.dumps(sources, ensure_ascii=False)),
            )
            # Count while this transaction still holds the write lock.
            turn = db.execute("SELECT COUNT(*) FROM turns WHERE chat_id = ?", (chat_id,)).fetchone()[0]
        return chat_id, turn

    def history(self, chat_id: str) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        with self._connect() as db:
            rows = db.execute(
                "SELECT question, answer, sources FROM turns WHERE chat_id = ? ORDER BY id", (chat_id,)
            )
            for row in rows:
                messages.append({"role": "user", "content": row["question"], "sources": []})
                messages.append({
                    "role": "assistant", "content": row["answer"], "sources": json.loads(row["sources"]),
                })
        return messages

    def delete_chat(self, chat_id: str) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM chats WHERE id = ?", (chat_id,)).rowcount == 1
