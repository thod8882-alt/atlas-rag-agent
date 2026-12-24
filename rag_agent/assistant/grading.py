"""Local relevance checks for the document agent, before sending any passages."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from rag_agent.assistant.coordinator import sentence_scores
from rag_agent.retrieval import cross_encoder
from rag_agent.retrieval.critique import concepts, sentences
from rag_agent.retrieval.evidence import Passage, answers_field, plain, safe_text

# Matching just an attribute (e.g. "code") does not identify the subject.
_ATTRIBUTES = frozenset("code hours time date day year cost limit number price location duration level".split())
_CODE_WORDS = frozenset("access door room entry unlock enter secret show you".split())
_LOCATION = re.compile(r"^where (?:is|are) (?:the )?", re.I)

# The heading can supply a missing subject for a bare field. It must not lend
# its name to "The North Gate opens..." or "The code for Moonkeep is...".
_BARE_CODE = re.compile(
    r"^(?:(?:the|its|your) )?(?:(?:access|door|entry|room|secret|keypad) )*"
    r"(?:code|combination|keypad|ma(?: cua| phong| truy cap)?)\s*(?:[:=]|(?:is|la)\b)"
)
_BARE_HOURS = re.compile(
    r"^(?:(?:the|its) )?(?:(?:room|gate|door|it) )?(?:is )?"
    r"(?:(?:opens?|closes?|opening hours|hours|mo cua|dong cua|gio lam viec)"
    r"\s*(?:(?:at|from|are|tu|luc|vao) )?[:=-]?\s*)?(?:\d|noon\b|midnight\b)"
)
_SCHEDULE = re.compile(r"\b(?:when|what time|how late|opening|closing|hours|times|mo cua|dong cua|may gio)\b")
_DAY = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekdays?|weekends?|"
    r"(?:vao )?(?:thu (?:hai|ba|tu|nam|sau|bay)|chu nhat|cuoi tuan))\b"
)


def _targeted(question: str, candidate: Passage, field: str, subject: frozenset[str],
              context: frozenset[str], lines: list[Passage]) -> Passage | None:
    """Prefer complete, explicitly named facts over generic facts under the heading."""
    named, implicit = [], []
    pattern = _BARE_CODE if field == "code" else _BARE_HOURS
    for line in lines:
        terms = concepts(line.text)
        text = plain(line.text).lstrip("-* ")
        if field not in terms and not (field == "hours" and re.search(r"\d{1,2}:\d{2}", text)):
            continue
        if not answers_field(question, line.text):
            continue
        if subject <= terms:
            named.append(line)
        elif subject <= context and pattern.match(text):
            implicit.append(line)
    supported = named or implicit
    if not supported:
        return None
    if len(supported) == len(lines):
        return candidate
    return replace(candidate, text=supported[0].text)


@dataclass
class Grades:
    relevant: int = 0
    partial: int = 0
    unrelated: int = 0
    best: frozenset[str] = field(default_factory=frozenset)


def grade(question: str, candidates: list[Passage], counts: Grades) -> list[Passage]:
    """Keep subject matches supported within one sentence and its heading.

    A match spread across unrelated sentences is only a lead for a rewrite.
    Use the calibrated local sentence scorer to rescue paraphrases when available.
    """
    wanted = concepts(question)
    subject = wanted - _ATTRIBUTES or wanted
    # A code for another location is a particularly misleading near match.
    if "code" in wanted:
        subject = subject - _CODE_WORDS or subject
    field = None
    query = plain(question)
    if "code" in wanted and not re.search(r"\b(?:source|http|response|status|error|exit) code\b", query):
        field = "code"
    elif "hours" in wanted and _SCHEDULE.search(query) and not re.search(r"\b(?:how many|number of) hours\b", query):
        field = "hours"
        # Day restrictions are tested on the sentence by answers_field, including
        # bilingual weekday ranges and "daily" schedules.
        topic = (subject & concepts(_DAY.sub(" ", query))) - {"room", "will", "you"}
        subject = topic or subject
    strict = "code" in wanted or _LOCATION.match(question)
    keep: set[Passage] = set()
    excerpts: dict[Passage, Passage] = {}
    uncertain: list[Passage] = []
    for candidate in candidates:
        first = candidate.text.partition("\n")[0]
        heading = first if first.startswith("#") else candidate.heading
        if heading and not safe_text(heading):
            continue
        context = concepts(heading) if heading else frozenset()
        lines = sentences(candidate)
        matches = [wanted & (context | concepts(line.text)) for line in lines]
        best = max(matches, key=lambda hit: (bool(hit & subject), len(hit)), default=frozenset())
        if best & subject and len(best) > len(counts.best):
            counts.best = best
        if field and subject:
            match = _targeted(question, candidate, field, subject, context, lines)
            if match is not None:
                keep.add(candidate)
                excerpts[candidate] = match
            continue
        if strict and not subject.issubset(best):
            continue
        if best & subject and 2 * len(best) >= len(wanted):
            keep.add(candidate)
        else:
            uncertain.append(candidate)

    if uncertain and cross_encoder.enabled():
        try:
            threshold = cross_encoder.threshold()
            for quote, score in sentence_scores(question, uncertain):
                if score >= threshold:
                    keep.update(p for p in uncertain if p.source == quote.source and quote.text in p.text)
        except ValueError:
            pass  # A missing or uncalibrated model leaves local term checks in charge.

    for candidate in candidates:
        if candidate in keep:
            counts.relevant += 1
        elif subject & concepts(candidate.text):
            counts.partial += 1
        else:
            counts.unrelated += 1
    return [excerpts.get(candidate, candidate) for candidate in candidates if candidate in keep]
