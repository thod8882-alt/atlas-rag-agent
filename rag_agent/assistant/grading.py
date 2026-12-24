"""Local relevance checks for the document agent, before sending any passages."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from rag_agent.assistant.coordinator import sentence_scores
from rag_agent.retrieval import cross_encoder
from rag_agent.retrieval.critique import concepts, sentences
from rag_agent.retrieval.evidence import Passage

# Matching just an attribute (e.g. "code") does not identify the subject.
_ATTRIBUTES = frozenset("code hours time date day year cost limit number price location duration level".split())
_CODE_WORDS = frozenset("access door room entry unlock enter secret show you".split())
_LOCATION = re.compile(r"^where (?:is|are) (?:the )?", re.I)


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
    strict = "code" in wanted or _LOCATION.match(question)
    keep: set[Passage] = set()
    excerpts: dict[Passage, Passage] = {}
    uncertain: list[Passage] = []
    for candidate in candidates:
        heading = candidate.text.splitlines()[0]
        context = concepts(heading) if heading.startswith("#") else frozenset()
        lines = sentences(candidate)
        matches = [wanted & (context | concepts(line.text)) for line in lines]
        best = max(matches, key=lambda hit: (bool(hit & subject), len(hit)), default=frozenset())
        if best & subject and len(best) > len(counts.best):
            counts.best = best
        if strict and not subject.issubset(best):
            continue
        if "code" in wanted:
            # Multiple codes in one section must not be interchangeable. Narrow
            # the provider's view to an exact sentence for the requested place.
            codes = [(line, hit) for line, hit in zip(lines, matches) if "code" in hit]
            if codes:
                match = next((line for line, hit in codes if subject <= hit), None)
                if match is None:
                    continue
                if len(codes) > 1:
                    excerpts[candidate] = match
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
