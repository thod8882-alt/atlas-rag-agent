"""Validate and serialize the two approved public record types.

Local and hosted Atlas read exactly the same bytes. The deployment carries one
compressed copy and has no personal database or document folder.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from datetime import date
from pathlib import Path

from rag_agent.ingestion.schema import FIELDS, MAX_RECORDS, TOPICS, validate

ROOT = Path(__file__).resolve().parents[2] / "public_sources"
FILES = ("wikidata.jsonl", "wikipedia.jsonl")
PACK = "references.gz.b64"
WIKI = "English Wikipedia contributors"
BY_SA = "https://creativecommons.org/licenses/by-sa/4.0/"


def validate_passages(raw: bytes) -> list[dict]:
    rows, revisions, ids, hashes = [], set(), set(), set()
    for i, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        d = json.loads(line)
        if (not isinstance(d, dict) or set(d) != FIELDS | {"revision"}
                or not all(isinstance(d[k], str) for k in FIELDS)
                or not re.fullmatch(r"enwiki-[1-9][0-9]*", d["id"]) or not d["title"].strip()
                or d["topic"] not in TOPICS or not 160 <= len(d["text"].strip()) <= 1200
                or len(set(d["text"].casefold().split())) < 12 or d["text"] == d["title"]
                or d["source"] != WIKI or d["license"] != "CC BY-SA 4.0" or d["license_url"] != BY_SA
                or type(d["revision"]) is not int or d["revision"] <= 0
                or d["url"] != f"https://en.wikipedia.org/w/index.php?oldid={d['revision']}"
                or hashlib.sha256(d["text"].encode()).hexdigest() != d["sha256"]
                or d["revision"] in revisions or d["id"] in ids or d["sha256"] in hashes):
            raise ValueError(f"Invalid Wikipedia passage at line {i}")
        date.fromisoformat(d["retrieved"])
        ids.add(d["id"])
        revisions.add(d["revision"])
        hashes.add(d["sha256"])
        rows.append(d)
    if not rows:
        raise ValueError("No licensed introductory passages")
    return rows


def snapshot(folder: Path = ROOT) -> bytes:
    if folder.is_symlink() or any((folder / name).is_symlink() for name in FILES):
        raise ValueError("Use regular public source files")
    descriptions, passages = ((folder / name).read_bytes() for name in FILES)
    return descriptions.rstrip(b"\r\n") + b"\n" + passages


def unpack(raw: bytes) -> list[dict]:
    # Determine the boundary using parsed IDs, never a pathname from a record.
    groups = [bytearray(), bytearray()]
    for line in raw.splitlines():
        group = int(json.loads(line).get("id", "").startswith("enwiki-"))
        groups[group].extend(line + b"\n")
    docs = validate(bytes(groups[0])) + validate_passages(bytes(groups[1]))
    if len(docs) > MAX_RECORDS:
        raise ValueError("Too many published records")
    return docs


def package(folder: Path = ROOT) -> str:
    raw = snapshot(folder)
    unpack(raw)
    return base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")


def read(folder: Path = ROOT) -> list[dict]:
    packed = folder / PACK
    raw = (gzip.decompress(base64.b64decode(packed.read_bytes(), validate=True))
           if packed.is_file() else snapshot(folder))
    return unpack(raw)
