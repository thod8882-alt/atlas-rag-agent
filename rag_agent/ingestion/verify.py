"""Compare a deterministic sample of stored CC0 text with its linked English item pages."""
from __future__ import annotations

import argparse
import html
import re
import time

import requests

from rag_agent.ingestion.schema import validate
from rag_agent.ingestion.wikidata import DESTINATION, HEADERS


def verify(session: requests.Session, row: dict) -> bool:
    response = session.get(row["url"], headers={"User-Agent": HEADERS["User-Agent"], "Accept-Language": "en"},
                           timeout=(8, 30), allow_redirects=False)
    response.raise_for_status()
    if response.status_code != 200:
        return False
    page = response.content.decode("utf-8")
    tag = re.search(r'<meta name="description" content="([^"]*)"', page)
    title = re.search(r"<title>(.*?) - Wikidata</title>", page)
    return bool(tag and title and html.unescape(tag[1]) == row["text"] and html.unescape(title[1]) == row["title"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*", help="Optional explicit QIDs from the published snapshot")
    args = parser.parse_args()
    docs = validate(DESTINATION.read_bytes())
    by_id = {r["id"]: r for r in docs}
    topics = sorted({r["topic"] for r in docs})
    examples = [next(r for r in docs if r["topic"] == topic)["id"] for topic in topics]
    selected = list(dict.fromkeys(args.ids or ["Q90", "Q2539", "Q319", "Q2", *examples]))
    if len(selected) > 25 or not set(selected) <= by_id.keys():
        parser.error("Choose up to 25 published IDs")
    count = 0
    with requests.Session() as session:
        for qid in selected:
            try:
                matches = verify(session, by_id[qid])
            except requests.RequestException:
                matches = False
            print(qid, "matched" if matches else "review needed", by_id[qid]["url"], flush=True)
            count += int(matches)
            time.sleep(1.5)
    print("Matched", count, "of", len(selected))
    return int(count < len(selected))


if __name__ == "__main__":
    raise SystemExit(main())
