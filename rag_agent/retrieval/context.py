"""Context for retrieval stays separate from the literal text Atlas may quote."""
from __future__ import annotations

import os
import re
from dataclasses import replace

from langchain_core.documents import Document

from rag_agent.retrieval.critique import concepts, sentences
from rag_agent.retrieval.evidence import Passage, safe_text, verify_quote

HEADING = re.compile(r"(?m)^#{1,6}[ \t]+(.+)$")


def sections(docs: list[Document]) -> list[Document]:
    """Attach the actual heading before long sections split into separate parents."""
    result = []
    for doc in docs:
        if (str(doc.metadata.get("source", "")).startswith("Knowledge/") or
                doc.metadata.get("kind") in {"FAQ", "Records", "Glossary", "CSV"}):
            result.append(doc)  # Preserve the structured splitters and record IDs.
            continue
        text = doc.page_content
        points = [0, *(match.start() for match in HEADING.finditer(text) if match.start()), len(text)]
        for start, end in zip(points, points[1:]):
            block = text[start:end]
            if not block.strip():
                continue
            meta = dict(doc.metadata)
            heading = HEADING.match(block)
            if heading:
                meta["_heading"] = heading[1].strip()[:180]
            result.append(Document(page_content=block, metadata=meta))
    return result


def child_size() -> int:
    try:
        size = int(os.getenv("ATLAS_CHILD_CHARS", "360"))
    except ValueError:
        size = 0
    if not 120 <= size <= 800:
        raise ValueError("ATLAS_CHILD_CHARS must be between 120 and 800.")
    return size


def search_units(text: str, heading: str, splitter, *, propositions: bool):
    """Keep a short statement intact. Long statements fall back to overlapping pieces."""
    if propositions:
        units = re.split(r"(?<=[.!?。！？])\s+|\n+", text)
    else:
        units = [text]
    for unit in units:
        if not unit.strip() or (propositions and HEADING.fullmatch(unit.strip())):
            continue
        for piece in splitter.split_text(unit):
            yield f"{heading}\n{piece}" if heading and not piece.startswith("#") else piece


def questions(text: str, heading: str) -> list[str]:
    """Search-only question index. Templates are deterministic and never become evidence."""
    prompts = []
    if heading:
        prompts.append(heading if heading.endswith("?") else f"What is {heading}?")
    for line in re.split(r"(?<=[.!?])\s+|\n+", text):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if match := re.match(r"(?i)to (craft|make|build|grow|plant|get|upgrade|unlock) ([^,]{2,90}),", line):
            prompts.append(f"How do I {match[1]} {match[2]}?")
        elif match := re.match(r"(?i)(.{2,80}?) (opens|closes|starts|ends) (?:at|on) ", line):
            prompts.append(f"When does {match[1]} {match[2][:-1]}?")
        elif match := re.match(r"(?i)(.{2,80}?) (is|are|requires|costs) ", line):
            verb = match[2].lower()
            prompts.append(f"What {verb} {match[1]}?" if verb in {"is", "are"}
                           else f"What does {match[1]} {verb[:-1]}?")
        if len(prompts) >= 4:
            break
    return list(dict.fromkeys(prompt.replace(" The ", " the ", 1) for prompt in prompts))


def segment(question: str, passage: Passage) -> Passage:
    """Keep the contiguous window spanning relevant facts plus one neighbor per side."""
    if len(passage.text) < 480:
        return passage
    wanted = concepts(question)
    lines = sentences(passage)
    if len(lines) < 5 or not wanted:
        return passage
    offsets = []
    cursor = 0
    for line in lines:
        start = passage.text.find(line.text, cursor)
        if start < 0:
            return passage
        cursor = start + len(line.text)
        offsets.append((start, cursor))
    # Keep all sentences that mention the subject, including conflicting claims.
    hits = [i for i, line in enumerate(lines) if wanted & concepts(line.text)]
    if not hits:
        return passage
    start = offsets[max(0, hits[0] - 1)][0]
    end = offsets[min(len(lines) - 1, hits[-1] + 1)][1]
    span = passage.text[start:end]
    if len(span) >= len(passage.text) * 0.85 or not safe_text(span):
        return passage
    if not any(verify_quote(question, [passage], 0, lines[i].text) for i in hits):
        return passage
    return replace(passage, text=span)
