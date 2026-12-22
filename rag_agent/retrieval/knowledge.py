"""Refresh a curated bilingual Wikidata collection without sending any library content."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import requests

from rag_agent.config import DATA_DIR, ROOT
from rag_agent.retrieval.evidence import safe_text

CONFIG = ROOT / "knowledge.json"
API = "https://www.wikidata.org/w/api.php"


def _fetch(ids: list[str]) -> dict[str, Any]:
    entries = {}
    for start in range(0, len(ids), 40):
        batch = ids[start:start + 40]
        response = requests.get(API, params={
            "action": "wbgetentities", "ids": "|".join(batch), "props": "labels|descriptions",
            "languages": "en|vi", "format": "json",
        }, headers={"User-Agent": "AtlasRAG/1.0 (educational local reference library; Python requests)"},
            timeout=(5, 20), allow_redirects=False)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict) or not isinstance(payload.get("entities"), dict):
            raise ValueError("Wikidata did not return entities.")
        for qid in batch:
            entity = payload["entities"].get(qid)
            if not isinstance(entity, dict) or "missing" in entity:
                raise ValueError(f"Missing Wikidata item {qid}.")
            entries[qid] = entity
    return entries


def _value(row: dict[str, Any], field: str, language: str) -> str:
    entry = row.get(field)
    if not isinstance(entry, dict) or not isinstance(entry.get(language), dict):
        return ""
    value = entry[language].get("value")
    if not isinstance(value, str) or not safe_text(value) or len(value) > 500:
        return ""
    return " ".join(value.split())


def _render(topic: str, ids: list[str], entries: dict[str, Any]) -> bytes:
    lines = [f"# {topic.split('/')[-1]} · Wikidata (CC0)"]
    for qid in ids:
        row = entries[qid]
        lines.append(f"## https://www.wikidata.org/wiki/{qid}")
        facts = []
        for lang in ("en", "vi"):
            label = _value(row, "labels", lang) or _value(row, "labels", "en")
            description = _value(row, "descriptions", lang)
            if label and description:
                facts.append(f"{label} — {description.rstrip('.')}.")
        if not facts:
            raise ValueError(f"No usable description for {qid}.")
        lines.append("\n\n".join(facts))
    return ("\n\n".join(lines) + "\n").encode()


def _atomic_write(path: Path, content: bytes) -> None:
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _ensure_folder(path: Path) -> None:
    if path.is_symlink() or path.is_junction():
        raise ValueError("The managed knowledge folders cannot be links.")
    path.mkdir(exist_ok=True)


def _read_state(stamp: Path) -> dict[str, Any]:
    """Treat local hashes as authoritative for deciding whether a file may be replaced."""
    if stamp.is_symlink() or stamp.is_junction() or stamp.is_dir():
        raise ValueError("Invalid sync state path.")
    if not stamp.exists():
        return {}
    try:
        state = json.loads(stamp.read_bytes())
    except (ValueError, RecursionError):
        raise ValueError("Unreadable knowledge sync state. Check Knowledge/.sync.json.") from None
    if not isinstance(state, dict) or not isinstance(state.get("hashes"), dict):
        raise ValueError("Invalid knowledge sync state. Check the saved topic hashes.")
    due = state.get("next_refresh", 0)
    if type(due) not in (int, float) or (isinstance(due, float) and not math.isfinite(due)):
        raise ValueError("Invalid knowledge sync state. Check the next refresh time.")
    return state


def _valid_topic(topic: str) -> bool:
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9 _-]{0,49}/[A-Za-z][A-Za-z0-9 _-]{0,69}", topic):
        return False
    # Reject names that Windows aliases to a device or silently trims.
    return all(part == part.strip() and not re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", part, re.I)
               for part in topic.split("/"))


def sync(directory: Path = DATA_DIR, config: Path = CONFIG, *, force: bool = False) -> dict[str, Any]:
    """Fetch all configured items before replacing any previously usable topic."""
    raw = config.read_bytes()
    settings = json.loads(raw)
    topics = settings.get("topics") if isinstance(settings, dict) else None
    if not isinstance(topics, dict) or not 1 <= len(topics) <= 100:
        raise ValueError("Specify 1–100 knowledge topics.")
    if "refresh_minutes" in settings:
        minutes = settings["refresh_minutes"]
    else:
        # Retain compatibility with older installations, including disabled feeds.
        days = settings.get("refresh_days", 7)
        if type(days) is not int:
            raise ValueError("Use a whole number for refresh_days.")
        minutes = days * 1440
    if type(minutes) is not int or not 0 <= minutes <= 365 * 1440:
        raise ValueError("Set refresh_minutes to a whole number from 0 to 525600.")
    if not minutes and not force:
        return {"status": "disabled"}
    for topic, ids in topics.items():
        if (not _valid_topic(topic) or not isinstance(ids, list) or not 1 <= len(ids) <= 50
                or any(not isinstance(q, str) or not re.fullmatch(r"Q[1-9][0-9]{0,10}", q) for q in ids)
                or len(ids) != len(set(ids))):
            raise ValueError(f"Invalid topic or Wikidata IDs for {topic!r}.")
    if len({topic.casefold() for topic in topics}) != len(topics):
        raise ValueError("Use unique topic names.")
    root = directory / "Knowledge"
    _ensure_folder(directory)
    _ensure_folder(root)
    stamp = root / ".sync.json"
    previous = _read_state(stamp)
    paths = {topic: root / (topic + ".md") for topic in topics}
    for path in paths.values():
        _ensure_folder(path.parent)
        if path.is_symlink():
            raise ValueError("Managed knowledge files cannot be links.")
    started = time.time()
    if (not force and previous.get("config") == _digest(raw)
            and 0 < previous.get("next_refresh", 0) - started <= minutes * 60
            and all(path.is_file() for path in paths.values())):
        return {**previous, "status": "current"}
    ids = list(dict.fromkeys(qid for group in topics.values() for qid in group))
    entries = _fetch(ids)
    documents = {topic: _render(topic, group, entries) for topic, group in topics.items()}
    hashes = {topic: _digest(data) for topic, data in documents.items()}
    changed = []
    for topic, path in paths.items():
        if path.exists():
            actual = _digest(path.read_bytes())
            if actual == hashes[topic]:
                continue
            if actual != previous.get("hashes", {}).get(topic):
                raise ValueError(f"Preserving a locally edited file at Knowledge/{topic}.md.")
        changed.append(topic)
    for topic in changed:
        _atomic_write(paths[topic], documents[topic])
    finished = time.time()
    # Keep a start-to-start cadence. Skip missed ticks rather than queueing downloads.
    interval = minutes * 60
    ticks = 1 + int(max(0, finished - started) // interval) if interval else 0
    state = {"config": _digest(raw), "updated": int(finished), "items": len(ids),
             "topics": len(topics), "hashes": hashes, "refresh_minutes": minutes,
             "next_refresh": started + ticks * interval}
    _atomic_write(stamp, json.dumps(state, indent=2).encode())
    return {**state, "status": "updated", "changed": len(changed)}


if __name__ == "__main__":
    result = sync(force=True)
    print(f"Wikidata · {result['items']} items in {result['topics']} topics · {result['changed']} files updated")
