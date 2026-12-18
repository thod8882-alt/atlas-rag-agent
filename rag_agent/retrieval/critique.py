"""Inspect exact, scoped evidence before presenting an answer. No provider calls."""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from itertools import combinations

from rag_agent.retrieval.advanced_search import bilingual_terms
from rag_agent.retrieval.evidence import Passage, answers_field, plain, safe_text, verify_quote
from rag_agent.retrieval.games import matches_subject

_NOISE = frozenset("""
    describe discuss research debate compare information about topic according sources document
    documents source policy policies says tell give state stated current new old now latest prior
    what which whom many much long how also find any please know does details explain could would
    should need their them there some more these much rules say part team version per get given
    are subject value bao nhieu nhanh hay trong lam nao cua toi cac duoc nay can nhung gi
""".split())
_GROUPS = (
    ("hours", "open", "opening", "closing", "closes", "close", "opened", "times"),
    ("vacation", "leave", "pto", "holidays", "holiday"),
    ("permission", "allowed", "allow", "permitted", "permit", "forbidden", "prohibited"),
    ("coordinator", "coordinates", "coordinating", "organizer"),
    ("timeout", "waiting"),
    ("number", "count"), ("email", "mail"),
)
_ALIASES = {word: group[0] for group in _GROUPS for word in group}
_TIME = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b")
_NUM = re.compile(r"(?<![\w.])([+-]?\d+(?:\.\d+)?)\s*(%|milliseconds?|seconds?|minutes?|"
                  r"hours?|weeks?|months?|days?|users?|seats?|requests?|usd|dollars?|gb|mb|giay|gio|phut|ngay)?(?!\w)")
_NEG = re.compile(r"\b(?:(?:is|are) not (?:allowed|permitted)|must not|may not|forbidden|"
                  r"prohibited|disallowed|not permitted|cannot|khong duoc|cam)\b")
_POS = re.compile(r"\b(?:(?:is|are) (?:allowed|permitted)|may|can|permitted|allowed|duoc phep)\b")
_SCALE = {"second": 1, "giay": 1, "minute": 60, "phut": 60,
          "hour": 3600, "gio": 3600, "millisecond": Decimal("0.001")}
_WEEK = frozenset("monday tuesday wednesday thursday friday saturday sunday weekend weekday".split())


def concepts(text: str) -> frozenset[str]:
    words = bilingual_terms(text)
    # Keep aliases that the generic English tokenizer treats as question boilerplate.
    words += re.findall(r"\b(?:GET|POST|PUT|PATCH|DELETE|FAQ|HTTP|API|JSON|VNPT)\b", text)
    result: set[str] = set()
    for token in words:
        key = plain(token)
        if key in _NOISE:
            continue
        key = _ALIASES.get(key, key)
        if key.endswith("s") and len(key) > 4 and not key.endswith(("ss", "us", "is", "hours")):
            key = key[:-1]
        if len(key) >= 2:
            result.add(key)
    return frozenset(result)


def sentences(passage: Passage) -> list[Passage]:
    if not safe_text(passage.text) or not safe_text(passage.source):
        return []
    verified: list[Passage] = []
    for line in re.split(r"(?<=[.?!])\s+|\n\s*\n|(?m:\n(?=[#*|-]))", passage.text):
        line = re.sub(r"\A(?:#{1,6}[^\n]*\n)+", "", line).strip()
        if line.startswith("#") or len(line) > 600:
            continue
        if exact := verify_quote("", [passage], 0, line):
            verified.append(exact)
    return verified


def relevance(topic: str, quote: Passage) -> float:
    if quote.game_guide and not matches_subject(topic, quote.text):
        return 0.0
    if not answers_field(topic, quote.text):
        return 0.0
    requested, found = concepts(topic), concepts(quote.text)
    overlap = requested & found
    if not overlap or (overlap <= {"day", "training", "service", "year"} and len(requested) > 1):
        return 0.0
    # Reward coverage, breaking ties in favour of more specific passages.
    score = 2 * len(overlap) / (len(requested) + len(overlap)) + 0.05 * len(overlap) / len(found)
    # Link directories and imperative setup instructions can match every query
    # term without explaining a concept. Favour prose for overview questions.
    if quote.text.startswith((">", "* [", "- [", "<", "|", "graph ", "flowchart ")):
        score *= 0.52
    if not re.search(r"(?:code|configure|python|example|implementation|parameter|syntax)", plain(topic)):
        if chr(96) in quote.text or " --> " in quote.text:
            score *= 0.52
    return score


@dataclass(frozen=True)
class Fact:
    kind: str
    value: str
    anchors: frozenset[str]


def _number(value: str, unit: str) -> tuple[str, str]:
    unit = unit.removesuffix("s") if unit != "usd" else unit
    if unit in _SCALE:
        return "duration", str((Decimal(value) * _SCALE[unit]).normalize())
    unit = {"ngay": "day", "dollar": "usd"}.get(unit, unit)
    return unit or "number", str(Decimal(value).normalize())


def fact(quote: Passage) -> Fact | None:
    s = plain(quote.text)
    times = _TIME.findall(s)
    if times:
        kind = "clock"
        value = "|".join(t.zfill(5) for t in times)
        context = _TIME.sub(" ", s)
    elif _NEG.search(s) or _POS.search(s):
        kind, value = "permission", "denied" if _NEG.search(s) else "allowed"
        context = _POS.sub(" ", _NEG.sub(" ", s))
    else:
        scrubbed = re.sub(r"\b(?:19|20)\d{2}\b", "", s)
        numbers = list(_NUM.finditer(scrubbed))
        if len(numbers) == 1:
            match = numbers[0]
            kind, value = _number(match[1], match[2] or "")
            context = _NUM.sub(" ", scrubbed)
        else:
            field = re.fullmatch(r"(.{3,100}\b(?:coordinator|code|id|owner|lead|manager|status))"
                                 r"(?: is(?: named)?|:)\s*([\w -]{1,48})[.]?", s)
            if not field:
                return None
            kind, context, value = "field", field[1], field[2]
    anchors = concepts(context) - {
        "every", "receive", "receives", "entitle", "entitled", "each", "annual", "paid",
        "permission", "not", "must", "under", "granted", "effective", "from", "dated",
    }
    return Fact(kind, value, anchors) if anchors else None


def conflict(topic: str, quotes: list[Passage]) -> tuple[Passage, Passage] | None:
    """Report possible discrepancies, never decide that a newer source supersedes an older one."""
    # This cache lives only for the current comparison.
    @lru_cache(maxsize=64)
    def describe(p: Passage) -> Fact | None:
        return fact(p)

    keywords = concepts(topic)
    items = list(dict.fromkeys(quotes))[:48]
    for a, b in combinations(items, 2):
        if a.source == b.source:
            continue
        first, second = describe(a), describe(b)
        if first is None or second is None or first.kind != second.kind or first.value == second.value:
            continue
        x, y = first.anchors, second.anchors
        common = x & y
        if not common or (keywords and not common & keywords):
            continue
        if (x & _WEEK) != (y & _WEEK):
            continue
        # Distinct product names or roles on two otherwise similar claims matter.
        if (x - y and y - x) or len(common) / len(x | y) < 0.55:
            continue
        return a, b
    return None


def discrepancy(pair: tuple[Passage, Passage], *, vi: bool = False) -> str:
    heading = "Hai nguồn có thể mâu thuẫn. Cần kiểm tra phạm vi áp dụng." if vi else (
        "The sources may disagree. Check which version and conditions apply."
    )
    return heading + "".join(f"\n- {p.text} ({p.source})" for p in pair)


def review(topic: str, draft: Passage | None, options: list[Passage]) -> tuple[Passage | None, bool]:
    """Reject unsupported excerpts. Prefer an exact sentence covering missing concepts."""
    if draft is None:
        return None, False
    exact = any(
        p.source == draft.source and verify_quote("", [p], 0, draft.text) is not None
        for p in options
    )
    if not exact:
        return None, True
    current = relevance(topic, draft)
    best = draft
    for p in options:
        for candidate in sentences(p):
            score = relevance(topic, candidate)
            if score > current + 0.22:
                best, current = candidate, score
    return (best, best != draft) if answers_field(topic, best.text) else (None, True)
