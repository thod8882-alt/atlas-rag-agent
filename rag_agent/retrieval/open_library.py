"""Read-only, local full-text search over the optional public Knowledge collection."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import unicodedata
from contextlib import closing
from functools import lru_cache
from hashlib import sha256
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from langchain_core.documents import Document

from rag_agent.retrieval.evidence import safe_text

FOLDER = Path("Knowledge") / "Open Library"
INDEX = Path(".atlas") / "search.sqlite3"
_STOP = set("a an and are about can could do does for from how i in is it me of on please the to what when "
            "where which who with would you teach tell explain show why learn".split())
_PREFIX = re.compile(r"^(?:please )?(?:(?:can|could|would) you )?(?:teach me(?: about)?|tell me about|"
                     r"what (?:is|are|was|were)|who (?:is|was|were)|where (?:is|s)|explain|describe|define|"
                     r"i want to learn|summari[sz]e|find|look up|search(?: for)?|"
                     r"(?:give me |write )?(?:a |an |the )?(?:short |brief )?(?:summary|overview) of|"
                     r"what do(?:es)? (?:my|the) (?:open library|library|files|documents|articles?) (?:say )?(?:about|on)) ")
_SUFFIX = re.compile(r"(?: (?:in|from) (?:my|the) (?:open )?(?:library|files|documents)| articles?| say)+$")


def _plain(path: Path) -> bool:
    return not path.is_symlink() and not path.is_junction()


def collection(directory: Path | None) -> Path | None:
    """Only accept an index inside the supplied library. Never fall back to a different user's data."""
    if not isinstance(directory, Path):
        return None
    root = directory / FOLDER
    marker = root / ".atlas" / "collection.json"
    if not all(_plain(p) for p in (directory, root.parent, root, root / ".atlas", root / INDEX, marker)):
        return None
    if not (root / INDEX).is_file() or not marker.is_file():
        return None
    try:
        if marker.stat().st_size < 32768 and json.loads(marker.read_bytes()).get("format") == 1:
            return root
    except (OSError, ValueError, AttributeError):
        pass
    return None


@lru_cache(maxsize=2)
def _listing(path: Path, stamp: tuple) -> dict[str, tuple[str, int, str]]:
    """Cache immutable display metadata only. Recheck the file before reading a preview."""
    from rag_agent.retrieval.library import _source_key

    entries = {}
    for relative, size, digest in json.loads(path.read_bytes()):
        if (len(relative.split("/")) != 3 or not relative.endswith(".txt")
                or not isinstance(size, int) or not 0 < size <= 5 * 1024 * 1024
                or not re.fullmatch("[a-f0-9]{64}", digest)):
            raise ValueError("Invalid open collection listing.")
        name = FOLDER.as_posix() + "/" + relative
        key = _source_key(name)
        if key in entries:
            raise ValueError("Duplicate public document.")
        entries[key] = (name, size, digest)
    return entries


def listing(directory: Path) -> dict[str, tuple[str, int, str]]:
    root = collection(directory)
    if root is None:
        return {}
    path = root / ".atlas" / "files.json"
    try:
        if _plain(path) and path.is_file():
            info = path.stat()
            if info.st_size <= 8 * 1024 * 1024:
                return _listing(path, (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
    except (OSError, ValueError, TypeError):
        logging.getLogger(__name__).warning("Open Library listing unavailable.")
    return {}


def preview(directory: Path, entry: tuple[str, int, str]) -> str:
    name, size, digest = entry
    file = directory / name
    if not all(_plain(p) for p in (file.parent.parent, file.parent, file)) or not file.is_file():
        raise ValueError("Open Library file not found.")
    with file.open("rb") as handle:
        raw = handle.read(size + 1)
    if len(raw) != size or sha256(raw).hexdigest() != digest:
        raise ValueError("Open Library file has changed.")
    return raw.decode("utf8")


def _normal(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    return " ".join(re.findall(r"[^\W_]+", "".join(c for c in text if not unicodedata.combining(c))))


def _valid(root: Path, record: dict, body: str) -> bool:
    path = PurePosixPath(record["path"])
    if (path.is_absolute() or len(path.parts) != 3 or path.suffix != ".txt"
            or any(p.startswith(".") or "\\" in p or ":" in p for p in path.parts)):
        return False
    file = root.joinpath(*path.parts)
    if not all(_plain(p) for p in (file.parent.parent, file.parent, file)) or not file.is_file():
        return False
    url = urlsplit(record["url"])
    if url.scheme != "https" or url.fragment or not safe_text(record["title"]):
        return False
    if url.netloc == "docs.python.org":
        if (not re.fullmatch(r"/3\.14/[a-z-]+/[\w.-]+\.html", url.path) or url.query
                or record["license"] != "PSF License Version 2"
                or record["license_url"] != "https://docs.python.org/3.14/license.html"
                or record["source"] != "Python Software Foundation and contributors"):
            return False
    else:
        domains = {"simple.wikipedia.org": "Simple English", "en.wikipedia.org": "English"}
        if (url.netloc not in domains or url.path != "/w/index.php"
                or not re.fullmatch(r"oldid=[1-9]\d*", url.query)
                or record["source"] != domains[url.netloc] + " Wikipedia contributors"
                or record["license"] != "CC BY-SA 4.0"
                or record["license_url"] != "https://creativecommons.org/licenses/by-sa/4.0/"):
            return False
    if file.stat().st_size > 5 * 1024 * 1024:
        return False
    data = file.read_bytes()
    return (sha256(data).hexdigest() == record["sha256"] and body.encode() in data
            and sha256(body.encode()).hexdigest() == record["body_sha256"])


def _excerpt(body: str, fragment: str) -> str:
    """Return a contiguous quotation, even when FTS returns a partial sentence."""
    fragment = fragment.strip("… \n")
    if fragment and fragment not in body:
        return ""
    if fragment:
        start = body.index(fragment)
        boundary = max(body.rfind(". ", 0, start), body.rfind("\n", 0, start))
        if start - boundary <= 130:
            start = boundary + 1
    else:
        start = 0
    chunk = body[start:start + 520].strip()
    ends = list(re.finditer(r"[.!?](?=\s|$)", chunk))
    if ends and ends[-1].end() >= 80 and fragment in chunk[:ends[-1].end()]:
        return chunk[:ends[-1].end()]
    return chunk.rsplit(" ", 1)[0] if len(chunk) == 520 else chunk


def search(root: Path, question: str, limit: int = 3) -> list[dict]:
    """Prefer a matching title. Otherwise require all significant words in the same full document."""
    if not question.strip() or len(question) > 2000 or not safe_text(question):
        return []
    normalized = _normal(question)
    location = bool(re.match(r"^(?:please )?where (?:is|s) ", normalized))
    key = _SUFFIX.sub("", _PREFIX.sub("", normalized).removesuffix(" located"))
    if key != normalized:
        key = re.sub(r"^(?:the|an|a) ", "", key)
    # Use the tutorial for general language queries. The standard library also has a python.txt page.
    key = {"python": "python tutorial", "python lists": "05 data structures"}.get(key, key)
    terms = list(dict.fromkeys(w for w in key.split() if w not in _STOP))
    if not terms or len(terms) > 24:
        return []
    match = " AND ".join('"' + word + '"' for word in terms)
    results = []
    try:
        with closing(sqlite3.connect((root / INDEX).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            exact = db.execute(
                "SELECT d.meta, w.body, '' FROM names n JOIN documents d ON d.rowid=n.doc "
                "JOIN words w ON w.rowid=d.rowid WHERE n.name=? ORDER BY d.rowid LIMIT ?", (key, limit)
            ).fetchall()
            rows = exact or ([] if location else db.execute(
                "SELECT d.meta, words.body, snippet(words,1,'','','…',34) FROM words "
                "JOIN documents d ON d.rowid=words.rowid WHERE words MATCH ? "
                "ORDER BY bm25(words,10,1),d.rowid LIMIT ?", (match, limit)
            ).fetchall())
            for meta, body, fragment in rows:
                item = json.loads(meta)
                if not _valid(root, item, body):
                    continue
                # Use the actual worked section for these tutorial aliases.
                if item["id"] == "py314-tutorial-introduction" and exact:
                    fragment = "The interpreter acts as a simple calculator"
                if item["id"] == "py314-tutorial-controlflow" and "loops" in key:
                    fragment = 'The "for" statement'
                if item["id"] == "py314-tutorial-datastructures" and "lists" in normalized:
                    fragment = "More on Lists"
                quote = _excerpt(body, fragment)
                if exact and quote and not safe_text(quote):
                    # A code example may trigger the safety filter. Only offer an independent safe paragraph.
                    quote = next((p.strip() for p in body.split("\n\n") if 100 <= len(p) <= 500
                                  and any(t in _normal(p).split() for t in terms) and safe_text(p)), "")
                if not quote or quote not in body or not safe_text(item["title"] + "\n" + quote):
                    continue
                if location and not re.search(r"\b(?:capital|city|town|island|country|province|village|"
                                              r"mountain|river|located)\b[^.]{0,55}\b(?:of|in|near)\b", quote, re.I):
                    continue
                fields = ("id", "title", "source", "license", "license_url", "url", "revision", "sha256")
                results.append({**{k: item[k] for k in fields}, "quote": quote,
                                "file": (FOLDER / item["path"]).as_posix()})
    except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as error:
        raise ValueError("The local Knowledge index could not be verified.") from error
    return results


def candidates(library, question: str = "", history: list | None = None) -> list[Document]:
    """Keep the collection out of eager warmup. A failed index must never trigger a full scan."""
    from rag_agent.retrieval.library import Library

    directory = getattr(library, "data_dir", None)
    if (not isinstance(directory, Path)
            or getattr(type(library), "_builtins", Library._builtins) is not Library._builtins
            or not (directory / FOLDER / ".atlas").exists()):
        return library.documents()
    docs = library.documents(omit=directory / FOLDER)
    root = collection(directory)
    if root is None or not question:
        return docs
    from rag_agent.assistant.coordinator import decompose
    from rag_agent.assistant.followup import standalone

    found = {}
    try:
        for part in decompose(question):
            for item in search(root, standalone(part, history or []), limit=3):
                found.setdefault(item["file"], item)
    except ValueError:
        logging.getLogger(__name__).warning("Open Library search unavailable. Continuing with other documents.")
        return docs
    for name, item in list(found.items())[:8]:
        docs.append(Document(page_content=item["quote"], metadata={"source": name, "kind": "Text",
                                                                    "open_reference": item}))
    return docs


def credit(item: dict) -> str:
    return (f"{item['title']} · {item['source']}\n{item['url']}\n"
            f"{item['license']} · {item['license_url']}")


def lookup(directory: Path, prompt: str) -> dict:
    """Search only the public local corpus and retain attribution in saved chat text."""
    root = collection(directory)
    items = search(root, prompt) if root and prompt else []
    if items:
        answer = "\n\n".join(f"{i}. {credit(item)}\n\n{item['quote']}" for i, item in enumerate(items, 1))
    elif not prompt:
        answer = "Use /knowledge followed by a topic or keywords, for example /knowledge Python loops."
    elif root is None:
        answer = "The open Knowledge collection is not installed in this library."
    else:
        answer = "No verified match in the open Knowledge collection. Try a shorter topic or different keywords."
    return {"mode": "knowledge", "answer": answer, "sources": [item["file"] for item in items], "citations": items}
