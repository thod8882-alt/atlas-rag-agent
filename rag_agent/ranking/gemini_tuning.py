"""Supervised-tuning data for Gemini on Vertex AI, mirroring Atlas's real quote-selection call.

Each example is the exact request select_quotes sends (system prompt plus the JSON payload
of questions and retrieved passages) and the answer Atlas wants back: the passage number and
the verbatim answer sentence, or [] when the passages do not answer the question.

Only training-split questions are used. Held-out questions and evaluate.py's unanswerable
questions never appear, so evaluate.py --gemini stays a fair test of the tuned model.
Building the files is local. Uploading them to Google is a separate, explicit step.
"""
from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from langchain_core.documents import Document

from rag_agent.ranking.finetuning import Pair
from rag_agent.ranking.splits import exposes_answer, normalized_text, question_groups, question_key
from rag_agent.retrieval.evidence import contains_secret

# Unanswerable from the library, and distinct from evaluate.py's test questions and the
# cross-encoder calibration questions. A test checks both overlaps.
NEGATIVES = [
    "What is the Atlas office postcode?",
    "Who designed the Atlas logo?",
    "How much does the Atlas cloud plan cost per year?",
    "What is the name of the Atlas mascot?",
    "Which airline does the Atlas team fly with?",
    "What is the parking fee at the Atlas building?",
    "When was the Atlas office renovated?",
    "What is the Atlas customer support hotline?",
    "Who approves holiday requests at Atlas?",
    "What is the Atlas server's IP address?",
    "How many monitors does each Atlas desk have?",
    "What is the Atlas company's tax number?",
    "Which coffee brand does the Atlas kitchen stock?",
    "What is the guest Wi-Fi network called?",
    "When does the Atlas annual party take place?",
    "What is the minimum salary at Atlas?",
    "Số điện thoại hỗ trợ của Atlas là gì?",
    "Văn phòng Atlas nằm ở tầng mấy?",
    "Ai là người thiết kế giao diện Atlas?",
    "Giá gói Atlas doanh nghiệp là bao nhiêu?",
]


@dataclass(frozen=True)
class Item:
    """One part of a request: the retrieved part and the answer object, if any."""
    part: Any            # coordinator.Part after lookup
    answer: dict[str, Any] | None
    entry: str           # Split key: an entry for positives, the question for negatives


def payload(parts: Sequence[Any]) -> str:
    """Exactly the user message select_quotes builds."""
    return json.dumps([{"part": p.number, "question": p.question,
                        "passages": [s.text for s in p.candidates]} for p in parts], ensure_ascii=False)


def example(prompt: str, items: Sequence[Item]) -> dict[str, Any]:
    """A Vertex AI Gemini supervised-tuning row. Parts are renumbered 1, 2, … like production."""
    parts = [replace(item.part, number=n) for n, item in enumerate(items, 1)]
    answers = [{**item.answer, "part": n} for n, item in enumerate(items, 1) if item.answer]
    return {
        "systemInstruction": {"role": "system", "parts": [{"text": prompt}]},
        "contents": [
            {"role": "user", "parts": [{"text": payload(parts)}]},
            {"role": "model", "parts": [{"text": json.dumps(answers, ensure_ascii=False)}]},
        ],
    }


def positive(pair: Pair, part: Any, verify: Callable[..., Any]) -> Item | None:
    """Point at the first retrieved passage that holds the answer, if the quote verifies there."""
    if not part.candidates or part.disagreement or part.calculation or part.clarification:
        return None  # Atlas would not ask Gemini about this part.
    for index, passage in enumerate(part.candidates):
        if (passage.source == pair.source and pair.answer in passage.text
                and verify(part.question, part.candidates, index, pair.answer)):
            return Item(part, {"part": part.number, "passage": index, "quote": pair.answer}, pair.entry)
    return None


def negative(question: str, part: Any) -> Item | None:
    if not part.candidates or part.disagreement or part.calculation or part.clarification:
        return None
    return Item(part, None, "negative#" + question)


def _held(keys: Iterable[tuple[str, str]], share: float, seed: int) -> set[str]:
    """Group aliases before retrieval so a failed search cannot change the split."""
    if not 0 < share < 1:
        raise ValueError("Choose a validation share between 0 and 1.")
    groups = question_groups(keys)
    random.Random(seed).shuffle(groups)
    count = min(max(0, len(groups) - 1), max(1, round(len(groups) * share)))
    return set().union(*groups[:count])


def validation_entries(pairs: Sequence[Pair], share: float, seed: int) -> set[str]:
    return _held(((p.entry, p.query) for p in pairs), share, seed)


def protected_answers(pairs: Sequence[Pair]) -> set[str]:
    return {normalized_text(p.answer) for p in pairs if p.answer.strip()}


def available_chunks(chunks: Sequence[Document], protected: Sequence[Pair]) -> list[Document]:
    """Exclude withheld entries and copies of their answers before building the index."""
    entries = {p.entry for p in protected}
    answers = protected_answers(protected)
    return [chunk for chunk in chunks if chunk.metadata.get("entry") not in entries
            and not exposes_answer(chunk.page_content, answers)]


def split_items(items: Sequence[Item], share: float, seed: int) -> tuple[list[Item], list[Item]]:
    """Keep whole entries and shared questions together. Leave singletons in training."""
    held = _held(((item.entry, item.part.question) for item in items), share, seed)
    return [i for i in items if i.entry not in held], [i for i in items if i.entry in held]


def shuffled_examples(items: Sequence[Item], prompt: str, seed: int) -> list[dict[str, Any]]:
    """Give half the eligible positives a second example with a different gold position."""
    rng = random.Random(seed)
    eligible = [item for item in items if item.answer and len(item.part.candidates) > 1]
    rng.shuffle(eligible)
    out = []
    for item in eligible[:(len(eligible) + 1) // 2]:
        assert item.answer is not None
        candidates = list(item.part.candidates)
        index = item.answer["passage"]
        new_index = rng.choice([i for i in range(len(candidates)) if i != index])
        candidates[index], candidates[new_index] = candidates[new_index], candidates[index]
        moved = replace(item, part=replace(item.part, candidates=candidates),
                        answer={**item.answer, "passage": new_index})
        out.append(example(prompt, [moved]))
    return out


def rows(items: Sequence[Item], prompt: str, seed: int, multi_share: float = 0.25) -> list[dict[str, Any]]:
    """Single-part examples for every item, plus two-part ones built from different entries."""
    out = [example(prompt, [item]) for item in items]
    pool = list(items)
    random.Random(seed).shuffle(pool)
    count = round(len(pool) * multi_share)
    for first, second in zip(pool[:count], pool[count:2 * count]):
        if first.entry != second.entry:
            out.append(example(prompt, [first, second]))
    random.Random(seed + 1).shuffle(out)
    return out


def build(train_pairs: Sequence[Pair], negatives: Sequence[str], retrieve: Callable[[str], Any],
          verify: Callable[..., Any], prompt: str, *, validation_share: float = 0.15,
          seed: int = 42, validation_retrieve: Callable[[str], Any] | None = None,
          augment: bool = False) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Retrieve like production, keep answers that verify, and split by entry."""
    if not 0 < validation_share < 1:
        raise ValueError("Choose a validation share between 0 and 1.")
    if {question_key(p.query) for p in train_pairs}.intersection(map(question_key, negatives)):
        raise ValueError("A question cannot be labelled both answerable and unanswerable.")
    if contains_secret(prompt):
        raise ValueError("The system prompt appears to contain credentials.")

    # Filter before counting or combining parts. One unsafe distractor would otherwise
    # put its text into the training file even when the target is a harmless quote.
    held = validation_entries(train_pairs, validation_share, seed)
    held_neg = _held(((q, q) for q in negatives), validation_share, seed)

    def safe_part(question: str, validation: bool) -> Any | None:
        if contains_secret(question):
            return None
        fetch = validation_retrieve if validation and validation_retrieve is not None else retrieve
        part = fetch(question)
        if any(contains_secret(p.text) for p in part.candidates):
            return None
        return part

    train_pos, val_pos, train_neg, val_neg = [], [], [], []
    skipped = flagged = 0
    for pair in train_pairs:
        validation = pair.entry in held
        part = safe_part(pair.query, validation)
        if part is None:
            flagged += 1
            continue
        item = positive(pair, part, verify)
        if item:
            (val_pos if validation else train_pos).append(item)
        else:
            skipped += 1
    for question in negatives:
        validation = question in held_neg
        part = safe_part(question, validation)
        if part is None:
            flagged += 1
        elif item := negative(question, part):
            (val_neg if validation else train_neg).append(item)
    train, validation = rows(train_pos + train_neg, prompt, seed), rows(val_pos + val_neg, prompt, seed + 7)
    extra = shuffled_examples(train_pos, prompt, seed) if augment else []
    if extra:
        train.extend(extra)
        random.Random(seed + 2).shuffle(train)
    stats = {"positives": len(train_pos) + len(val_pos), "negatives": len(train_neg) + len(val_neg),
             "skipped": skipped, "augmented": len(extra),
             "dropped_for_credentials": flagged, "train_examples": len(train), "validation_examples": len(validation),
             "train_positives": len(train_pos), "train_negatives": len(train_neg),
             "validation_positives": len(val_pos), "validation_negatives": len(val_neg)}
    return train, validation, stats


def questions_in(row: dict[str, Any]) -> list[str]:
    return [part["question"] for part in json.loads(row["contents"][0]["parts"][0]["text"])]
