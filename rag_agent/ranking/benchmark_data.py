"""Bilingual Atlas benchmark, kept separate from chats and uploaded documents."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

from rag_agent.config import CHUNK_SIZE, TRAINING_DIR
from rag_agent.ranking.training import Example

BENCHMARK_PATH = TRAINING_DIR / "benchmark.json"
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class BenchmarkExample(Example):
    language: Literal["en", "vi"]


class _Row(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, hide_input_in_errors=True)
    question: str = Field(min_length=1, max_length=2000)
    group: str = Field(min_length=1)
    language: Literal["en", "vi"]
    split: Literal["train", "validation", "test"]
    relevant: list[str]


class _Benchmark(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    documents: dict[str, str]
    examples: list[_Row]


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def load_benchmark(path: Path | None = None) -> tuple[list[Document], dict[str, list[Example]]]:
    """Read explicit inline evidence. Source names are labels, never filesystem paths.

    Paraphrases and translations share a topic group. An empty set marks an
    unanswerable question, usable for abstention but excluded from ranking loss.
    """
    raw = _Benchmark.model_validate_json((path or BENCHMARK_PATH).read_bytes())
    docs: list[Document] = []
    for source, passage in raw.documents.items():
        if not re.fullmatch(r"[\w-]+\.md", source) or not passage.strip() or len(passage) > CHUNK_SIZE:
            raise ValueError("Use short .md labels and one non-empty passage per document.")
        docs.append(Document(page_content=passage, metadata={"source": source}))
    if len(docs) < 2:
        raise ValueError("At least two documents are required.")

    questions: set[str] = set()
    groups: dict[str, str] = {}
    splits: dict[str, list[Example]] = {name: [] for name in SPLITS}
    for i, row in enumerate(raw.examples, 1):
        canonical = _normalize(row.question)
        group = _normalize(row.group)
        if not canonical or canonical in questions:
            raise ValueError(f"Duplicate or empty question in row {i}.")
        if not group or groups.setdefault(group, row.split) != row.split:
            raise ValueError(f"Missing group or cross-split group in row {i}.")
        questions.add(canonical)
        relevant = frozenset(row.relevant)
        if len(relevant) != len(row.relevant) or not relevant.issubset(raw.documents):
            raise ValueError(f"Unknown or repeated source in row {i}.")
        splits[row.split].append(BenchmarkExample(row.question, relevant, row.group, row.language))
    for name, rows in splits.items():
        if not any(row.relevant for row in rows):
            raise ValueError(f"{name} needs at least one answerable example.")
    return docs, splits
