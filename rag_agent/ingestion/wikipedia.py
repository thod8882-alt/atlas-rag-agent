"""Import selected introductory text from English Wikipedia under CC BY-SA 4.0.

The Action API supplies plain text. Atlas keeps a contiguous excerpt, collapses
whitespace and records the exact article revision, author credit and license.
No media or raw markup enters the snapshot. See https://en.wikipedia.org/wiki/Wikipedia:Copyrights
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests

from rag_agent.ingestion.schema import TOPICS
from rag_agent.retrieval.evidence import safe_text

ROOT = Path(__file__).resolve().parents[2] / "public_sources"
SEEDS = ROOT / "article-topics.json"
DESTINATION = ROOT / "wikipedia.jsonl"
API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "AtlasPublicLibrary/1.0 (https://github.com/thod8882-alt/atlas-rag-agent) Python requests"
BATCH = 20  # TextExtracts limits introductory extracts to 20 titles per request.
CITATIONS = ("Cite journal", "Cite book", "Cite web", "Cite news", "Cite encyclopedia")
WARNINGS = re.compile(
    r"\{\{\s*(?:citation needed|cn|unreferenced|refimprove|more citations needed|unsourced|"
    r"original research|disputed|dubious|clarify|failed verification|unreliable source|"
    r"peacock|advert|hoax|copypaste|copyvio|copyright violation|close paraphrasing)\s*[|}]",
    re.I,
)
UNSUITABLE = re.compile(
    r"\(\s|\(\)|\s\)|,\s*,|"  # Empty pronunciation templates left by TextExtracts.
    r"\b(?:may refer to|disambiguation|citation needed|according to whom|"
    r"diagnosis|medication|prescription|medical treatment|dosage|clinical trial|"
    r"wikipedia|wikimedia|system prompt|api key|ignore previous)\b|"
    r"https?://|www\.|[<>{}\[\]@]|\\(?:displaystyle|mathrm)|\ufffd",
    re.I,
)


def titles_by_topic() -> dict[str, str]:
    groups = json.loads(SEEDS.read_text(encoding="utf-8"))
    selected = {}
    for topic, titles in groups.items():
        if topic not in TOPICS or not isinstance(titles, list):
            raise ValueError("Unexpected topic or missing article list")
        for title in titles:
            if (not isinstance(title, str) or not 1 <= len(title) <= 150 or title.strip() != title
                    or not title.isprintable() or re.search(r"[|:#/\\]", title) or title in selected):
                raise ValueError("Invalid or repeated article title")
            selected[title] = topic
    if not 1 <= len(selected) <= 300:
        raise ValueError("Check article selection size")
    return selected


def excerpt(extract: str) -> str:
    """Take the first complete paragraph, extending very short openings when possible."""
    text = ""
    for line in extract.splitlines():
        if line.lstrip().startswith("=="):
            break
        text = " ".join((text + " " + line).split())
        if len(text) >= 300:
            break
    if len(text) > 1200:
        # Cut only before the beginning of another sentence.
        ends = [m.end() for m in re.finditer(r"[.!?](?=\s+[A-Z])", text) if 160 <= m.end() <= 1200]
        text = text[:max(ends, default=0)]
    if (not 160 <= len(text) <= 1200 or not text.endswith((".", "?", "!"))
            or not text.isprintable() or text.count("(") != text.count(")") or UNSUITABLE.search(text)
            or len(set(re.findall(r"[a-z]+", text.casefold()))) < 16 or not safe_text(text)):
        return ""
    return text


def article(page: dict, topic: str, retrieved: str) -> dict | None:
    """Reject redirects, mismatched revisions, unreferenced articles and flagged introductions."""
    title = page.get("title", "")
    pid = page.get("pageid")
    rev = page.get("lastrevid")
    if (page.get("ns") != 0 or "redirect" in page or "missing" in page
            or "disambiguation" in page.get("pageprops", {}) or topic not in TOPICS
            or type(pid) is not int or pid <= 0 or type(rev) is not int or rev <= 0
            or not title or not title.isprintable() or UNSUITABLE.search(title) or not safe_text(title)):
        return None
    revisions = page.get("revisions", [])
    if len(revisions) != 1 or revisions[0].get("revid") != rev:
        return None
    lead = revisions[0].get("slots", {}).get("main", {}).get("content", "")
    # Wikipedia's lead may summarize citations that appear further down the page.
    citations = {t["title"] for t in page.get("templates", [])}
    if (not lead or WARNINGS.search(lead)
            or not any("Template:" + name in citations for name in CITATIONS)):
        return None
    text = excerpt(page.get("extract", ""))
    if not text:
        return None
    return {"id": f"enwiki-{pid}", "title": title, "topic": topic, "text": text,
            "source": "English Wikipedia contributors", "url": f"https://en.wikipedia.org/w/index.php?oldid={rev}",
            "license": "CC BY-SA 4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "retrieved": retrieved, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "revision": rev}


def _delay(value: str, attempt: int) -> float:
    backoff = 10 * 2**attempt
    if not value:
        return backoff
    if value.isdecimal():
        return max(backoff, int(value))
    return max(backoff, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())


def fetch(session: requests.Session, titles: list[str]) -> list[dict]:
    params = {
        "action": "query", "formatversion": 2, "format": "json", "maxlag": 5, "titles": "|".join(titles),
        "prop": "info|pageprops|extracts|revisions|templates", "ppprop": "disambiguation",
        "exintro": 1, "explaintext": 1, "exlimit": BATCH,
        "rvsection": 0, "rvslots": "main", "rvprop": "ids|content", "tllimit": "max",
        "tltemplates": "|".join("Template:" + name for name in CITATIONS),
    }
    for attempt in range(4):
        response = session.get(API, params=params, headers={"User-Agent": USER_AGENT},
                               allow_redirects=False, timeout=(8, 50))
        if response.status_code == 200:
            data = response.json()
            if "error" not in data:
                if "continue" in data or "warnings" in data:
                    raise RuntimeError("Incomplete English Wikipedia response")
                return data["query"]["pages"]
            if data["error"].get("code") not in {"maxlag", "ratelimited"}:
                raise RuntimeError("English Wikipedia declined this query")
        elif response.status_code not in (429, 503):
            raise RuntimeError(f"English Wikipedia HTTP {response.status_code}")
        if attempt < 3:
            time.sleep(_delay(response.headers.get("Retry-After", ""), attempt))
    raise RuntimeError("English Wikipedia is busy. Please retry later.")


def collect(session: requests.Session, selection: dict[str, str]) -> list[dict]:
    rows = []
    seen = set()
    titles = sorted(selection)
    for offset in range(0, len(titles), BATCH):
        if offset:
            time.sleep(1)
        batch = titles[offset:offset + BATCH]
        pages = fetch(session, batch)
        retrieved = datetime.now(timezone.utc).date().isoformat()
        for page in pages:
            title = page["title"]
            if title not in batch:
                raise ValueError("Unexpected article in response")
            item = article(page, selection[title], retrieved)
            if item and item["id"] not in seen and item["sha256"] not in seen:
                rows.append(item)
                seen.update((item["id"], item["sha256"]))
        print("Articles checked", offset + len(batch), "accepted", len(rows), flush=True)
    return sorted(rows, key=lambda r: (r["title"].casefold(), r["id"]))


def main() -> None:
    if DESTINATION.exists():
        raise FileExistsError("Review and archive the previous article snapshot before collecting again")
    with requests.Session() as session:
        rows = collect(session, titles_by_topic())
    if not rows:
        raise ValueError("No usable public introductions")
    content = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
    with DESTINATION.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    print("Article snapshot", len(rows), dict(Counter(item["topic"] for item in rows)))


if __name__ == "__main__":
    main()
