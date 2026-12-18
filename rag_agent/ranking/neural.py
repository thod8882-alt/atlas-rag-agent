"""Validated local checkpoint selection and Atlas 2.0 search modes."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from rag_agent.config import MODEL_REVISION, ROOT, TRAINING_DIR, encoder_ready
from rag_agent.retrieval.advanced_search import FEATURE_NAMES, AdvancedIndex
from rag_agent.retrieval.evidence import applicable, safe_text
from rag_agent.ranking.learning import infer
from rag_agent.ranking.ranker import save_json

MODES = ("local-advanced", "local-neural")
RUNS = ROOT / "output" / "runs"
BUNDLED = TRAINING_DIR / "neural.json"
VERSION = 1


def digest(data: Any) -> str:
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def make_checkpoint(model: dict[str, Any], validation: dict[str, Any], approved: int,
                    benchmark_hash: str, seed: int) -> dict[str, Any]:
    payload = {"format": VERSION, "encoder": MODEL_REVISION, "features": list(FEATURE_NAMES),
               "model": model, "validation": validation, "feedback_examples": approved,
               "benchmark": benchmark_hash, "seed": seed}
    return {**payload, "version": digest(payload)[:20]}


def read_checkpoint(path: Path) -> dict[str, Any]:
    try:
        if path.stat().st_size > 4_000_000:
            raise ValueError("Oversized checkpoint")
        data: dict[str, Any] = json.loads(path.read_bytes())
        version = data.pop("version")
        if (version != digest(data)[:20] or data["format"] != VERSION
                or data["encoder"] != MODEL_REVISION or data["features"] != list(FEATURE_NAMES)):
            raise ValueError("Incompatible checkpoint")
        model = data["model"]
        if not (0 <= model["threshold"] <= 1):
            raise ValueError("Invalid threshold")
        infer(model, np.zeros((1, 2, len(FEATURE_NAMES)), dtype=np.float64))
        return {**data, "version": version}
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError("Missing or invalid neural checkpoint. Use local-advanced or run lab.py.") from exc


def file_for(version: str, runs: Path = RUNS) -> Path:
    if version == "bundled":
        return BUNDLED
    if not re.fullmatch("[a-f0-9]{20}", version):
        raise ValueError("Unknown model version.")
    return runs / version / "candidate.json"


def selection(runs: Path = RUNS) -> dict[str, str]:
    p = runs / "selection.json"
    if not p.exists():
        return {"active": "bundled", "previous": ""}
    try:
        info = json.loads(p.read_bytes())
        return {k: str(info[k]) for k in ("active", "previous")}
    except (ValueError, KeyError, TypeError, OSError) as exc:
        raise ValueError("Invalid saved model selection.") from exc


def eligible(candidate: dict[str, Any], current: dict[str, Any] | None = None) -> bool:
    """Predefined validation requirements. Test scores are never used for selection."""
    scores = candidate["validation"]
    minimum = {"top1": 0.60, "recall": 0.65, "abstention": 0.50}
    if current is not None:
        if candidate["benchmark"] != current["benchmark"]:
            return False
        for key in minimum:
            minimum[key] = max(minimum[key], current["validation"][key] - 0.025)
    return bool(scores["questions"] >= 50 and scores["unknown"] >= 10 and all(
        math.isfinite(scores[k]) and requirement <= scores[k] <= 1
        for k, requirement in minimum.items()
    ))


def active_checkpoint(runs: Path = RUNS) -> dict[str, Any]:
    version = selection(runs)["active"]
    checkpoint = read_checkpoint(file_for(version, runs))
    if (version != "bundled" and version != checkpoint["version"]) or not eligible(checkpoint):
        raise ValueError("The active checkpoint failed validation.")
    return checkpoint


def select(version: str, runs: Path = RUNS, *, rollback: bool = False) -> str:
    state = selection(runs)
    if rollback:
        version = state["previous"]
        if not version:
            raise ValueError("No previous version to restore.")
    old = state["active"]
    candidate = read_checkpoint(file_for(version, runs))
    if version not in ("bundled", candidate["version"]):
        raise ValueError("Version mismatch.")
    current = None
    if file_for(old, runs).is_file() and not rollback:
        current = active_checkpoint(runs)
    if not eligible(candidate, current):
        raise ValueError("Candidate failed the validation criteria. Active weights are unchanged.")
    if version != old:
        save_json(runs / "selection.json", {"active": version, "previous": old})
    return str(candidate["version"])


def readiness() -> tuple[bool, bool]:
    if not encoder_ready():
        return False, False
    try:
        active_checkpoint()
    except ValueError:
        return True, False
    return True, True


def benchmark_summary() -> dict[str, Any] | None:
    try:
        current = active_checkpoint()
        folder = RUNS / current["version"]
        report = folder / "report.json"
        fallback = TRAINING_DIR / "neural-metrics.json"
        bundled: dict[str, Any] = json.loads(fallback.read_bytes()) if fallback.exists() else {}
        if bundled.get("version") != current["version"]:
            bundled = {}
        history: list[dict[str, float]] = []
        if report.is_file() or bundled:
            data = json.loads(report.read_bytes()) if report.is_file() else bundled
            keys = ("epoch", "loss", "val_loss", "accuracy", "val_accuracy")
            history = [{k: float(row[k]) for k in keys} for row in data["history"][:500]]
        test = folder / "test.json"
        held = json.loads(test.read_bytes())["results"]["neural"] if test.exists() else bundled.get("test")
        if held:
            return {**held, "method": "Neural", "history": history,
                    "version": current["version"], "split": "held-out test"}
        return {**current["validation"], "method": "Neural", "history": history,
                "version": current["version"], "split": "validation"}
    except (ValueError, KeyError, TypeError, OSError):
        return None


class EnhancedStore(VectorStore):
    """Request-scoped index. Only the selected library can supply a returned Document."""
    def __init__(self, docs: list[Document], mode: str,
                 checkpoint: dict[str, Any] | None = None) -> None:
        if not docs or mode not in MODES:
            raise ValueError("Choose an advanced search mode and supply documents.")
        self.index = AdvancedIndex(docs)
        self.docs = docs
        self.mode = mode
        self.checkpoint = (checkpoint or active_checkpoint()) if mode == "local-neural" else None

    @classmethod
    def from_texts(cls, texts: list[str], embedding: Embeddings,
                   metadatas: list[dict[str, Any]] | None = None, *,
                   ids: list[str] | None = None, **kwargs: Any) -> EnhancedStore:
        raise NotImplementedError("Use EnhancedStore(documents, mode) with Atlas's local encoder.")

    def search_with_confidence(self, query: str, k: int = 4) -> tuple[list[Document], float | None]:
        if not query.strip() or k < 1:
            raise ValueError("Supply a question and a positive limit.")
        if self.checkpoint is None:
            return [doc for doc, _ in self.index.rank(query, k=k)], None
        model = self.checkpoint["model"]
        x = self.index.features(query)
        logits, confidence = infer(model, x[None, :, :])
        prob = float(confidence[0])
        if prob < model["threshold"]:
            return [], prob
        # The model learns pairwise order, so its raw logits need not be positive.
        order = np.argsort(-logits[0], kind="stable")
        best = self.docs[int(order[0])]
        supported = (x[:, 1] > 0) | (x[:, 2] >= 0.30) | (x[:, 3] >= 0.30) | (x[:, 5] > 0)
        if not supported[order[0]] or not applicable(query, best.page_content):
            return [], prob
        hits: list[Document] = []
        for idx in order:
            doc = self.docs[int(idx)]
            if supported[idx] and applicable(query, doc.page_content) and safe_text(doc.page_content):
                hits.append(doc)
                if len(hits) == k:
                    break
        return hits, prob

    def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> list[Document]:
        return self.search_with_confidence(query, k)[0]
