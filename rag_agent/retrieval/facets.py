"""Exact, pre-index filters over the existing personal library catalog."""
from __future__ import annotations

import csv
import re
import shlex
from typing import Any

from langchain_core.documents import Document

from rag_agent.assistant import NO_EVIDENCE_EN, NO_EVIDENCE_VI
from rag_agent.retrieval.advanced_search import bilingual_terms
from rag_agent.retrieval.evidence import CACHE_EVIDENCE, PRIVATE_FIELD, plain, safe_text
from rag_agent.retrieval.library import Library

USAGE = 'Use /find folder="Game guides" type=md :: How do I craft a bed?'
FIELDS = {"file", "folder", "type"}


def parse_scope(request: str) -> tuple[dict[str, str], str]:
    raw, sep, question = request.partition("::")
    if not sep or not question.strip():
        raise ValueError(USAGE)
    try:
        fields = shlex.split(raw)
    except ValueError:
        raise ValueError(USAGE) from None
    filters = {}
    for item in fields:
        key, _, value = item.partition("=")
        value = value.strip().casefold()
        if (key not in FIELDS or key in filters or not value or not value.isprintable()
                or any(p in {"", ".", ".."} for p in value.split("/"))):
            raise ValueError(USAGE)
        filters[key] = value
    if not filters:
        raise ValueError(USAGE)
    return filters, question.strip()


def _column_name(label: str) -> str:
    # Match credentials across punctuation, underscores, camel case and invisible separators.
    key = re.sub(r"[\W_]+", "", plain(label))
    if not key or PRIVATE_FIELD.search(key) or re.search(r"token|passcode|matkhau|credential", key):
        raise ValueError("Choose a CSV with short, non-sensitive column names.")
    return key


def _rows(text: str, name: str) -> list[Document]:
    # A row must be one original line so the citation is directly inspectable.
    lines = text.splitlines()
    if len(lines) < 2 or len(lines) > 2001:
        raise ValueError("Use a CSV with a header and 1–2,000 single-line records.")
    token = CACHE_EVIDENCE.set(False)
    try:
        if len(lines[0]) > 180 or not safe_text(name) or not safe_text(lines[0]):
            raise ValueError("Choose a CSV with short, non-sensitive column names.")
        header = next(csv.reader([lines[0]], strict=True))
        keys = [_column_name(label) for label in header]
        if len(keys) < 2 or len(set(keys)) != len(keys):
            raise ValueError("Use at least two distinct CSV column names.")
        docs = []
        for line in lines[1:]:
            if not line.strip():
                continue
            if len(line) > 600:
                raise ValueError("Use single-line CSV records up to 600 characters matching the header.")
            cells = next(csv.reader([line], strict=True))
            if len(cells) != len(header):
                raise ValueError("Use single-line CSV records up to 600 characters matching the header.")
            if safe_text(line):
                docs.append(Document(page_content=line, metadata={"source": name, "kind": "CSV",
                                                                 "_heading": lines[0], "_csv": True,
                                                                 "_cells": cells}))
        return docs
    except csv.Error:
        raise ValueError("Use well-formed, single-line CSV records.") from None
    finally:
        CACHE_EVIDENCE.reset(token)


def scoped_documents(library: Library, filters: dict[str, str], question: str = "") -> list[Document]:
    def selected(name: str) -> bool:
        name = name.casefold()
        return (("file" not in filters or filters["file"] == name)
                and ("folder" not in filters or name.startswith(filters["folder"] + "/"))
                and ("type" not in filters or name.endswith("." + filters["type"].lstrip("."))))

    if filters.get("file", "").endswith(".csv"):
        for item in library.list_documents():
            if selected(item["name"]):
                return _rows(library.document_text(item["name"]), item["name"])
        return []
    from rag_agent.retrieval import open_library

    if question and open_library.collection(getattr(library, "data_dir", None)):
        if "file" in filters:
            name = next((r["name"] for r in library.list_documents() if selected(r["name"])), None)
            if name is None:
                return []
            return [Document(page_content=library.document_text(name), metadata={"source": name})]
        return [d for d in open_library.candidates(library, question) if selected(d.metadata["source"])]
    return [d for d in library.documents() if selected(d.metadata["source"])]


def _field_terms(text: str) -> set[str]:
    # General retrieval drops one-character terms. In a table, X or 2 can distinguish a variant.
    short = set(re.findall(r"\b[^\W_]\b", text.casefold())) - {"ở"}
    return set(bilingual_terms(text)) | short


def _requested_fields(rest: str) -> set[str]:
    """Interpret the words left after removing a complete, named row key."""
    terms = _field_terms(re.sub(r"['’]s\b", "", rest)) - {"show", "much", "many"}
    if "code" in terms:
        terms -= {"access", "door", "room"}
    if re.search(r"\b(where|đâu)\b", rest):
        terms.add("location")
    if re.search(r"\b(why|tại sao)\b", rest):
        terms.add("reason")
    if not terms:
        if re.search(r"\bhow much\b", rest):
            terms.add("cost")
        elif re.search(r"\bhow many\b", rest):
            terms.add("quantity")
        elif re.search(r"\bwhen\b", rest):
            terms.add("time")
        elif re.search(r"\bhow\b", rest):
            terms.add("method")
        elif re.search(r"\bwho\b", rest):
            terms.add("person")
        elif re.search(r"\b(?:used?|uses|dùng)\b", rest):
            terms.add("use")
    return terms


def _row_matches(question: str, cells: list[str], key: int, fields: list[set[str]]) -> bool:
    entity = " ".join(cells[key].casefold().split())
    if not any(c.isalpha() for c in entity):
        return False
    match = re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", question)
    if not match:
        return False
    prefix = re.sub(r"\b(?:a|i)\b", " ", question[:match.start()])
    wanted = _requested_fields(prefix + " " + question[match.end():])
    available = {term for i, value in enumerate(cells) if i != key and value.strip() for term in fields[i]}
    return wanted <= available


def csv_answer(library: Library, filters: dict[str, str], question: str) -> dict[str, Any]:
    """Look up only explicit CSV files. Keep each row out of prose splitting, models and caches."""
    if not filters.get("file", "").endswith(".csv"):
        raise ValueError(USAGE)
    rows = scoped_documents(library, filters)
    if not rows:
        raise ValueError("No searchable documents match all filters.")
    name = rows[0].metadata["source"]
    header = next(csv.reader([rows[0].metadata["_heading"]], strict=True))
    # Prefer a named entity column, otherwise use the first column as the table's key.
    key_labels = {"name", "item", "itemname", "product", "subject", "ten"}
    key = next((i for i, label in enumerate(header) if _column_name(label) in key_labels), 0)
    fields = [_field_terms(label) for label in header]
    query = " ".join(question.casefold().split())
    matches = [row.page_content for row in rows if _row_matches(query, row.metadata["_cells"], key, fields)]
    if len(matches) > 4:
        raise ValueError("More than four rows match. Choose a CSV with a more specific name column.")
    answer = "\n\n".join(f"{row} ({name})" for row in matches)
    if not matches:
        answer = NO_EVIDENCE_VI if re.search(r"[àáảãạăâđèéêìíòóôơùúưạ-ỹ]", query) else NO_EVIDENCE_EN
    trace = {"part": 1, "steps": ["scope", "search", "grade", "verify" if matches else "abstain"],
             "searches": 1, "parents": len(rows), "retained": len(matches),
             "grades": {"relevant": len(matches), "partial": 0, "unrelated": len(rows) - len(matches)}}
    return {"answer": answer, "sources": [name] if matches else [], "mode": "extractive", "confidence": None,
            "checks": {"parts": 1, "accepted": len(matches), "revised": 0, "conflicts": 0,
                       "recovered": 0, "rejected": 0, "retries": 0},
            "agent": {"model_calls": 0, "parts": [trace]}}
