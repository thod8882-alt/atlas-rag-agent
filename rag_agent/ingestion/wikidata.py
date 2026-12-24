"""Collect English descriptions from Wikidata's public CC0 query service.

The seed IDs are fixed public metadata from the Atlas repository. Only explicit
QIDs and queries in this file leave the machine. Raw checkpoints stay in output/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

from rag_agent.ingestion.schema import ITEM, MAX_RECORDS, meaningful, record, validate

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "output" / "public-import"
DESTINATION = ROOT / "public_sources" / "wikidata.jsonl"
SEEDS = ROOT / "public_sources" / "seed-topics.json"
ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {"User-Agent": "AtlasPublicLibrary/1.0 (https://github.com/thod8882-alt/atlas-rag-agent)",
           "Accept": "application/sparql-results+json"}
# Direct instances, ordered by Wikimedia sitelink count within each class.
# Limits are selection ceilings. Sparse and duplicate descriptions are discarded.
CLASSES = {
    "Science": {"Q11344": 130, "Q47574": 350, "Q173227": 150},
    "Space": {"Q634": 60, "Q2537": 250, "Q40218": 400},
    "Technology": {"Q9143": 550, "Q9135": 300, "Q7397": 600, "Q1183543": 150},
    "Education": {"Q11862829": 550},
    "Geography": {"Q3624078": 230, "Q6256": 350, "Q5119": 250, "Q515": 700,
                  "Q4022": 600, "Q8502": 500, "Q23397": 350},
    "Languages": {"Q34770": 500},
    "Video games": {"Q659563": 230, "Q7889": 1200},
    "Landmarks": {"Q9259": 650},
    "Literature": {"Q8261": 600, "Q571": 500},
    "Arts and culture": {"Q3305213": 500, "Q11424": 550, "Q5398426": 400},
    "Music": {"Q34379": 350, "Q482994": 400},
    "History": {"Q198": 500, "Q178561": 450},
    "Business": {"Q4830453": 450},
}


def queries():
    seeds = json.loads(SEEDS.read_text("utf-8"))
    ids = [qid for values in seeds.values() for qid in values]
    if len(ids) > 200 or not all(ITEM.fullmatch(qid) for qid in ids):
        raise ValueError("Invalid public seed IDs")
    yield "seeds", "VALUES ?item { " + " ".join("wd:" + qid for qid in ids) + " }"
    for group in CLASSES.values():
        for qid, cap in group.items():
            yield qid, ("{ SELECT ?item ?links WHERE { ?item wdt:P31 wd:" + qid +
                        " ; wikibase:sitelinks ?links. FILTER(?links >= 12) } "
                        "ORDER BY DESC(?links) ?item LIMIT " + str(cap) + " }")


def query_text(body: str) -> str:
    return ("SELECT ?item ?links ?itemLabel ?itemDescription WHERE { " + body +
            ' SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }')


def fetch(session: requests.Session, query: str) -> list[dict]:
    for attempt in range(3):
        try:
            response = session.get(ENDPOINT, params={"query": query, "format": "json"},
                                   headers=HEADERS, timeout=(8, 55), allow_redirects=False)
            if response.status_code in (429, 503):
                wait = max(15, int(response.headers.get("Retry-After", 30)))
                time.sleep(wait)
                continue
            response.raise_for_status()
            rows = response.json()["results"]["bindings"]
            if isinstance(rows, list):
                return rows
        except (requests.RequestException, ValueError, KeyError):
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
    raise RuntimeError("Public query unavailable")


def checkpoint_name(key: str, body: str) -> Path:
    fingerprint = hashlib.sha256(query_text(body).encode()).hexdigest()[:12]
    return CACHE / f"{key}-{fingerprint}.json"


def collect() -> None:
    CACHE.mkdir(exist_ok=True, parents=True)
    with requests.Session() as session:
        for key, body in queries():
            path = checkpoint_name(key, body)
            if path.exists():
                continue
            try:
                hits = fetch(session, query_text(body))
            except RuntimeError:
                print(key, "unavailable, skipped", flush=True)
                continue
            result = {"retrieved": datetime.now(timezone.utc).date().isoformat(), "rows": hits}
            tmp = path.with_suffix(".partial")
            tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
            print(key, len(hits), flush=True)
            time.sleep(2)


def materialize(limit: int) -> None:
    from rag_agent.retrieval.evidence import safe_text

    seed_groups = json.loads(SEEDS.read_text("utf-8"))
    seeds = {qid: topic for topic, values in seed_groups.items() for qid in values}
    domains = {qid: domain for domain, values in CLASSES.items() for qid in values}
    choices, skipped = {}, Counter()
    for key, body in queries():
        path = checkpoint_name(key, body)
        if not path.exists():
            skipped["unavailable batches"] += 1
            continue
        data = json.loads(path.read_bytes())
        for hit in data["rows"]:
            uri = hit.get("item", {}).get("value", "")
            match = re.fullmatch(r"https?://www\.wikidata\.org/entity/(Q[1-9]\d*)", uri)
            if not match:
                skipped["invalid identifiers"] += 1
                continue
            qid = match[1]
            if key == "seeds" and qid not in seeds:
                raise ValueError("Unexpected seed")
            label, description = hit.get("itemLabel", {}), hit.get("itemDescription", {})
            title, text = label.get("value", ""), description.get("value", "")
            if (label.get("xml:lang") != "en" or description.get("xml:lang") != "en"
                    or not meaningful(title, text)):
                skipped["missing or weak evidence"] += 1
                continue
            if not safe_text(title + " " + text):
                skipped["unsafe"] += 1
                continue
            topic = seeds[qid] if key == "seeds" else domains[key]
            priority = int(hit.get("links", {}).get("value", "0")) if key != "seeds" else 10**6
            row = record(qid, title, text, topic, data["retrieved"])
            if qid not in choices or choices[qid][0] < priority:
                choices[qid] = priority, row
            else:
                skipped["repeat items"] += 1
    ranked = sorted(choices.values(), key=lambda pair: (-pair[0], pair[1]["id"]))
    rows = {}
    for _, item in ranked:
        pair = (item["title"].casefold(), item["text"].casefold())
        if pair not in rows:
            rows[pair] = item
        if len(rows) >= limit:
            break
    docs = sorted(rows.values(), key=lambda r: (r["title"].casefold(), r["id"]))
    raw = "".join(json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n" for d in docs).encode()
    validate(raw)
    if DESTINATION.exists() and len(validate(DESTINATION.read_bytes())) > len(docs):
        raise ValueError("Refusing to replace a larger snapshot with a smaller one")
    temp = DESTINATION.with_suffix(".partial")
    temp.write_bytes(raw)
    temp.replace(DESTINATION)
    print("Published to local snapshot", len(docs), Counter(row["topic"] for row in docs))
    print("Skipped", dict(skipped))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "build", "check"])
    parser.add_argument("--limit", type=int, default=MAX_RECORDS)
    args = parser.parse_args()
    if not 1 <= args.limit <= MAX_RECORDS:
        parser.error("Invalid document limit")
    if args.stage == "collect":
        collect()
    elif args.stage == "build":
        materialize(args.limit)
    else:
        raw = DESTINATION.read_bytes()
        print("Verified", len(validate(raw)), "public reference records", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
