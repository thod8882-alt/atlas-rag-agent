"""Training examples and checks for fine-tuning the cross-encoder on your library.

Each example is a (question, text, label) pair in exactly the form Atlas scores at run time:
  - "passage": the question and a retrieved chunk, as reranking.rerank sends them;
  - "sentence": the question and a quotable sentence with its heading (and glossary alias
    line), as coordinator.sentence_scores sends them.
Positives answer the question. Hard negatives are the other texts retrieval put beside them,
and every text retrieved for a question the library cannot answer. Texts that may answer
without being the labelled line (they repeat most of its words) are left out, not negated.

Only finetune.py's training split and calibrate_cross_encoder.py's unanswerable questions
are used. evaluate.py's held-out and frozen unanswerable questions never are.
This module needs only NumPy, so the PyTorch training environment can import it too.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from rag_agent.ranking.splits import question_key as key

if TYPE_CHECKING:
    from rag_agent.ranking.finetuning import Pair

KINDS = ("passage", "sentence")
SPLITS = ("train", "validation")
# Share of an answer's words a text must repeat to count as a possible answer.
AMBIGUOUS_OVERLAP = 0.6
_WORDS = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class Example:
    question: str
    text: str
    label: int
    kind: str   # "passage" or "sentence"
    group: str  # The texts Atlas ranks together at run time: one question, one kind.
    split: str  # "train" or "validation"

    def __post_init__(self) -> None:
        if (self.kind not in KINDS or self.split not in SPLITS or type(self.label) is not int
                or self.label not in (0, 1) or not isinstance(self.question, str) or not key(self.question)
                or not isinstance(self.text, str) or not self.text.strip()
                or not isinstance(self.group, str) or not self.group.strip()):
            raise ValueError("Invalid cross-encoder training example.")


def overlap(answer: str, text: str) -> float:
    """Share of the answer's words that the text repeats."""
    words = _WORDS.findall(answer.casefold())
    if not words:
        return 0.0
    found = set(_WORDS.findall(text.casefold()))
    return sum(word in found for word in words) / len(words)


def label_passage(pair: Pair | None, index: int | None, gold: set[int], text: str) -> int | None:
    """1 for a chunk holding the labelled answer, 0 for a clear miss, None when unsure."""
    if pair is None:
        return 0  # Nothing in the library answers an unanswerable question.
    if index is None:
        return None  # Not one of the indexed chunks, so it cannot be labelled.
    if index in gold:
        return 1
    if pair.answer in text or overlap(pair.answer, text) >= AMBIGUOUS_OVERLAP:
        return None  # A copy of the answer elsewhere may answer just as well.
    return 0


def label_sentence(pair: Pair | None, source: str, sentence: str) -> int | None:
    """The calibration rule for a correct sentence, plus an unsure band for near copies."""
    if pair is None:
        return 0
    sentence = sentence.strip()
    if not sentence:
        return None
    if source == pair.source and (pair.answer in sentence or sentence in pair.answer):
        return 1
    if overlap(pair.answer, sentence) >= AMBIGUOUS_OVERLAP:
        return None
    return 0


def validation_entries(pairs: Sequence[Pair], share: float = 0.2, seed: int = 7) -> set[str]:
    """Training-split entries kept back for early stopping and the threshold, whole groups at a time."""
    from rag_agent.ranking.finetuning import entry_groups

    if not 0 < share < 1:
        raise ValueError("Choose a validation share between 0 and 1.")
    groups = sorted(entry_groups(pairs), key=lambda group: sorted(group))
    if len(groups) < 2:
        raise ValueError("Validation needs at least two training entries.")
    random.Random(seed).shuffle(groups)
    count = min(len(groups) - 1, max(1, round(len(groups) * share)))
    return set().union(*groups[:count])


def split_questions(questions: Sequence[str], share: float, seed: int) -> tuple[list[str], list[str]]:
    """Split unanswerable questions into training and validation, keeping their order."""
    if not 0 < share < 1 or len(questions) < 2:
        raise ValueError("Need at least two questions and a share between 0 and 1.")
    order = list(range(len(questions)))
    random.Random(seed).shuffle(order)
    count = min(len(questions) - 1, max(1, round(len(questions) * share)))
    held = set(order[:count])
    return ([q for i, q in enumerate(questions) if i not in held],
            [q for i, q in enumerate(questions) if i in held])


def check_disjoint(training: Iterable[str], frozen: Iterable[str]) -> None:
    """Refuse to build data that contains a test question."""
    clash = {key(q) for q in training} & {key(q) for q in frozen}
    if clash:
        raise ValueError(f"{len(clash)} test questions are in the training data.")


def dedupe(examples: Iterable[Example]) -> list[Example]:
    """Keep ranking groups intact and reject aliases crossing the validation boundary."""
    labels: dict[tuple[str, str, str], set[int]] = {}
    first: dict[tuple[str, str, str], Example] = {}
    seen: dict[str, str] = {}
    for example in examples:
        if seen.setdefault(key(example.question), example.split) != example.split:
            raise ValueError("Training and validation questions overlap.")
        ident = (example.group, example.kind, example.text)
        labels.setdefault(ident, set()).add(example.label)
        first.setdefault(ident, example)
    return [example for ident, example in first.items() if len(labels[ident]) == 1]


def write_examples(path: Path, examples: Sequence[Example]) -> str:
    """Write JSON lines and return their SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(asdict(e), ensure_ascii=False) + "\n" for e in examples).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_examples(path: Path) -> list[Example]:
    examples = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                examples.append(Example(**json.loads(line)))
            except (ValueError, TypeError, RecursionError):
                raise ValueError(f"Invalid reranker example at {path.name} line {number}.") from None
    if not examples or examples != dedupe(examples):
        raise ValueError("Regenerate the empty or duplicated reranker examples.")
    return examples


def groups(examples: Sequence[Example]) -> dict[str, list[int]]:
    """Example indices per ranked group, in file order."""
    found: dict[str, list[int]] = {}
    for i, example in enumerate(examples):
        found.setdefault(example.group, []).append(i)
    return found


def summary(examples: Sequence[Example]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for split in SPLITS:
        for kind in KINDS:
            chosen = [e for e in examples if e.split == split and e.kind == kind]
            rows[f"{split}_{kind}"] = {
                "examples": len(chosen), "positives": sum(e.label for e in chosen),
                "groups": len({e.group for e in chosen}),
                "questions": len({e.question for e in chosen}),
            }
    return rows


def auroc(positives: Sequence[float], negatives: Sequence[float]) -> float:
    """Chance that an answerable question outscores an unanswerable one (ties count half)."""
    if not positives or not negatives:
        raise ValueError("AUROC needs both positives and negatives.")
    pos, neg = np.asarray(positives, dtype=float), np.asarray(negatives, dtype=float)
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def ranking(scored: Sequence[tuple[float, int]]) -> dict[str, float]:
    """Hit@1 and reciprocal rank of the first positive in one group; ties rank pessimistically."""
    positives = [score for score, label in scored if label == 1]
    if not positives:
        raise ValueError("A ranked group needs a positive.")
    best = max(positives)
    rank = 1 + sum(1 for score, label in scored if label == 0 and score >= best)
    return {"hit@1": float(rank == 1), "mrr": 1.0 / rank}


def decide(answerable: Sequence[tuple[float, bool]], unanswerable: Sequence[float]) -> dict[str, float]:
    """Best equal-error cut for "quote the top sentence or decline", as calibration chooses it.

    answerable holds (top sentence score, top sentence is correct); a question is right only
    when it is kept and its top sentence is correct. unanswerable holds top sentence scores.
    """
    if not answerable or not unanswerable:
        raise ValueError("Need answerable and unanswerable questions.")
    values = sorted({s for s, _ in answerable} | set(unanswerable))
    if not all(0 <= value <= 1 for value in values):
        raise ValueError("Decision scores must be finite probabilities.")
    cuts = [0.0] + [(a + b) / 2 for a, b in zip(values, values[1:])]
    if values[-1] < 1:
        cuts.append((1 + values[-1]) / 2)
    best: tuple[float, float, float] = (-1.0, -1.0, 0.0)
    for cut in cuts:
        kept = float(np.mean([s >= cut and ok for s, ok in answerable]))
        declined = float(np.mean([s < cut for s in unanswerable]))
        candidate = (round(min(kept, declined), 12), round((kept + declined) / 2, 12), cut)
        if candidate[:2] > best[:2]:
            best = candidate
    cut = best[2]
    return {"threshold": cut, "worst_rate": best[0], "balanced": best[1],
            "answered_correctly": float(np.mean([s >= cut and ok for s, ok in answerable])),
            "declined": float(np.mean([s < cut for s in unanswerable]))}
