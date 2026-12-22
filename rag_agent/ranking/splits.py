"""Group question variants consistently in both the search and language model environments."""
import json
import unicodedata
from collections.abc import Iterable
from pathlib import Path


def independent_questions(directory: Path) -> list[str]:
    """Reserve the evaluation questions before any training examples are built."""
    questions = []
    for name in ("test-v2.json", "guide-questions.json"):
        path = directory / name
        if path.is_file():
            questions.extend(item["question"] for item in json.loads(path.read_bytes())["items"])
    return questions


def normalized_text(text: str) -> str:
    """Match spelling variants for split isolation without editing the source text."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def exposes_answer(text: str, answers: set[str]) -> bool:
    """Search for any complete, normalized reference answer in a candidate passage."""
    normalized = normalized_text(text)
    return any(answer in normalized for answer in answers)


def question_key(question: str) -> str:
    """Ignore Unicode, spacing, case and terminal punctuation variants when splitting."""
    return normalized_text(question).rstrip(" .?!")


def question_groups(questions: Iterable[tuple[str, str]]) -> list[set[str]]:
    """Keep entries connected by a shared question or alias on the same side."""
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    first: dict[str, str] = {}
    for entry, question in questions:
        parents.setdefault(entry, entry)
        key = question_key(question)
        if key:
            parents[root(entry)] = root(first.setdefault(key, entry))
    groups: dict[str, set[str]] = {}
    for entry in sorted(parents):
        groups.setdefault(root(entry), set()).add(entry)
    return list(groups.values())
