"""The public corpus contains evidence and attribution, never unverified titles."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date

MAX_RECORDS = 9996  # The other four documents are the separately packaged game guides.
SOURCE = "Wikidata contributors"
LICENSE = "CC0 1.0"
LICENSE_URL = "https://creativecommons.org/publicdomain/zero/1.0/"
ITEM = re.compile(r"Q[1-9]\d{0,11}", re.ASCII)
TOPICS = ("Science", "Space", "Technology", "Geography", "Arts and culture", "Education",
          "Languages", "History", "Video games", "Business", "Literature", "Music", "Landmarks")
FIELDS = {"id", "title", "text", "topic", "source", "url", "license", "license_url", "retrieved", "sha256"}
SKIP = re.compile(r"(?i)\b(?:wikimedia|disambiguation|wikipedia|wiktionary|template page|"
                  r"list article|redirect page|stub article|unknown description|placeholder|"
                  r"ignore previous|system prompt|api key)\b|https?://|www\.|[<>@]")


def meaningful(title: str, text: str) -> bool:
    """Accept a source description only when it gives information beyond the label."""
    if (not 1 <= len(title) <= 150 or not 16 <= len(text) <= 500
            or not (title + text).isprintable() or SKIP.search(title + " " + text)
            or ITEM.fullmatch(title) or title.strip() != title or text.strip() != text):
        return False
    # A generic catalogue type by itself is too thin for an answer.
    if re.fullmatch(r"(?i)(?:video game genre|(?:[a-z]+ )?television series|"
                    r"academic discipline|[a-z]+ programming language port)", text):
        return False
    words = set(re.findall(r"\w+", text.casefold()))
    extra = words - set(re.findall(r"\w+", title.casefold())) - {"a", "an", "and", "in", "of", "the", "is"}
    return len(words) >= 3 and len(extra) >= 2 and any(c.isalpha() for c in text)


def record(qid: str, title: str, text: str, topic: str, retrieved: str) -> dict:
    if not ITEM.fullmatch(qid) or topic not in TOPICS or not meaningful(title, text):
        raise ValueError("Missing or invalid item evidence")
    date.fromisoformat(retrieved)
    return {"id": qid, "title": title, "text": text, "topic": topic, "source": SOURCE,
            "url": f"https://www.wikidata.org/wiki/{qid}", "license": LICENSE,
            "license_url": LICENSE_URL, "retrieved": retrieved,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def validate(raw: bytes) -> list[dict]:
    """Fail closed on missing fields, modified evidence or invalid attribution."""
    rows, ids, pairs = [], set(), set()
    for i, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        row = json.loads(line)
        if (not isinstance(row, dict) or set(row) != FIELDS or not all(isinstance(v, str) for v in row.values())
                or row != record(row["id"], row["title"], row["text"], row["topic"], row["retrieved"])):
            raise ValueError(f"Invalid public record at line {i}")
        pair = row["title"].casefold(), row["text"].casefold()
        if row["id"] in ids or pair in pairs or i > MAX_RECORDS:
            raise ValueError(f"Duplicate or excess public record at line {i}")
        rows.append(row)
        ids.add(row["id"])
        pairs.add(pair)
    if not rows:
        raise ValueError("No public evidence")
    return rows
