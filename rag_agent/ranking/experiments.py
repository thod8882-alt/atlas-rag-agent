"""Reproducible training, evaluation, and offline retraining on reviewed corrections."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from langchain_core.documents import Document

from rag_agent.retrieval.advanced_search import AdvancedIndex
from rag_agent.retrieval.evidence import applicable
from rag_agent.retrieval.library import Library
from rag_agent.retrieval.reranking import candidate_limit, enabled, rerank
from rag_agent.retrieval.search import LOCAL_MODELS, LocalIndex
from rag_agent.ranking.benchmark_data import BENCHMARK_PATH, load_benchmark
from rag_agent.ranking.learning import calibrated_threshold, fit_model, infer
from rag_agent.ranking.neural import BUNDLED, RUNS, EnhancedStore, eligible, make_checkpoint, read_checkpoint
from rag_agent.ranking.ranker import save_json
from rag_agent.ranking.ranking_math import FloatArray
from rag_agent.ranking.training import Example, retrieval_metrics


def canonical(s: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", s).casefold()))


def augment(docs: list[Document], splits: dict[str, list[Example]], library: Library) -> int:
    """Read approved labels only. Resolve their current source, never export private text."""
    from rag_agent.web.feedback import approved_examples

    blocked = {canonical(e.question) for group in splits.values() for e in group}
    indexed = {d.metadata["source"]: d.page_content for d in docs}
    count = 0
    for row in approved_examples(library):
        if canonical(row.question) in blocked or len(row.relevant) != 1:
            continue
        name = next(iter(row.relevant))
        passage = library.document_text(name)
        if name in indexed and canonical(indexed[name]) != canonical(passage):
            raise ValueError("A feedback source name collides with different benchmark content.")
        if name not in indexed:
            # A correction names a file, not a passage. Select a matching span for long files.
            from rag_agent.retrieval.advanced_search import semantic_chunk

            chunks = semantic_chunk([Document(page_content=passage, metadata={"source": name})])
            if len(chunks) > 1:
                hits = AdvancedIndex(chunks).rank(row.question, k=1)
                if not hits:
                    raise ValueError("A reviewed source could not be mapped to a passage.")
                docs.append(hits[0][0])
            else:
                docs.append(chunks[0])
            indexed[name] = passage
        splits["train"].append(row)
        count += 1
    return count


def matrices(docs: list[Document], questions: Sequence[Example]) -> tuple[FloatArray, FloatArray]:
    index = AdvancedIndex(docs)
    x = np.stack([index.features(e.question) for e in questions])
    y = np.asarray([[d.metadata["source"] in row.relevant for d in docs]
                    for row in questions], dtype=np.float64)
    return x, y


def summarize(rows: Sequence[Example], rankings: list[list[str]]) -> dict[str, Any]:
    """One observation per question. Include abstentions as misses on answerable cases."""
    if len(rows) != len(rankings) or not rows:
        raise ValueError("One ranked result per question is required.")
    graded = [retrieval_metrics(names, row.relevant, 4)
              for row, names in zip(rows, rankings, strict=True) if row.relevant]
    unknown = len(rows) - len(graded)
    empty = sum(not names and not row.relevant for row, names in zip(rows, rankings, strict=True))
    first = int(sum(row["top1"] for row in graded))
    # Translations/paraphrases are related. Resample groups rather than individual questions.
    groups: dict[str, list[int]] = {}
    for row, names in zip(rows, rankings, strict=True):
        if row.relevant:
            groups.setdefault(row.group, []).append(int(bool(names) and names[0] in row.relevant))
    interval = [0.0, 0.0]
    if groups:
        hits = np.array([sum(group) for group in groups.values()])
        size = np.array([len(group) for group in groups.values()])
        sample = np.random.default_rng(13).integers(len(groups), size=(1000, len(groups)))
        values = hits[sample].sum(axis=1) / size[sample].sum(axis=1)
        interval = np.quantile(values, [0.025, 0.975]).tolist()
    return {
        "questions": len(rows), "answerable": len(graded), "first_hits": first,
        "top1": first / max(1, len(graded)), "top1_group_interval": interval,
        "recall": sum(s["recall_at_k"] for s in graded) / max(1, len(graded)),
        "precision": sum(s["precision_at_k"] for s in graded) / max(1, len(graded)),
        "mrr": sum(s["reciprocal_rank"] for s in graded) / max(1, len(graded)),
        "unknown": unknown, "empty_for_unknown": empty,
        "abstention": empty / max(1, unknown), "overall": (first + empty) / len(rows),
    }


def compare_reranking(mode: str, split: str) -> dict[str, Any]:
    """Compare the same candidate pool on the bundled data, with no chat or feedback."""
    if not enabled():
        raise ValueError("Enable ATLAS_RERANK before comparing reranking.")
    if split not in {"validation", "test"}:
        raise ValueError("Use the validation or test split.")
    docs, splits = load_benchmark()
    rows = splits[split]
    store: LocalIndex | EnhancedStore
    if mode == "local-neural":
        store = EnhancedStore(docs, mode, checkpoint=read_checkpoint(BUNDLED))
    elif mode == "local-advanced":
        store = EnhancedStore(docs, mode)
    elif mode in LOCAL_MODELS:
        store = LocalIndex(docs, mode)
    else:
        raise ValueError("Unknown first-stage retrieval mode.")
    before: list[list[str]] = []
    after: list[list[str]] = []
    for row in rows:
        pool = store.similarity_search(row.question, k=candidate_limit(4))
        selected = rerank(row.question, pool, 4)
        before.append([d.metadata["source"] for d in pool[:4]])
        after.append([d.metadata["source"] for d in selected])
    return {
        "mode": mode, "split": split, "candidate_limit": candidate_limit(4), "k": 4,
        "changed_first": sum(a[:1] != b[:1] for a, b in zip(before, after, strict=True)),
        "before": summarize(rows, before), "after": summarize(rows, after),
    }


def evaluate(docs: list[Document], rows: list[Example], model: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a fixed set of methods on the same questions offline."""
    results: dict[str, Any] = {}
    for mode in ("local-tfidf", "local-bm25", "local-hybrid", "local-trained",
                 "fusion", "graph", "neural"):
        start = perf_counter()
        base = LocalIndex(docs, mode) if mode.startswith("local-") else None
        other = None if base else EnhancedStore(docs, "local-neural" if mode == "neural"
                                                else "local-advanced", checkpoint={"model": model})
        predictions: list[list[str]] = []
        for row in rows:
            if base:
                matches = base.similarity_search(row.question, k=len(docs))
            elif other is not None and mode == "neural":
                matches = other.similarity_search(row.question, k=len(docs))
            elif other is not None:
                matches = [doc for doc, _ in other.index.rank(row.question, k=len(docs), graph=mode == "graph")]
            else:
                raise RuntimeError("Invalid benchmark configuration.")
            predictions.append([doc.metadata["source"] for doc in matches])
        elapsed_ms = 1000 * (perf_counter() - start)
        scores = summarize(rows, predictions)
        scores["mean_ms"] = round(elapsed_ms / len(rows), 2)
        scores["by_language"] = {}
        for code in ("en", "vi"):
            ids = [i for i, row in enumerate(rows) if getattr(row, "language", None) == code]
            if ids:
                scores["by_language"][code] = summarize([rows[i] for i in ids], [predictions[i] for i in ids])
        scores["misses"] = [i + 1 for i, (row, p) in enumerate(zip(rows, predictions, strict=True))
                            if (not p or p[0] not in row.relevant) and (row.relevant or p)]
        results[mode] = scores
    return results


def train_candidate(*, library: Library | None = None, seed: int = 42, runs: Path = RUNS) -> dict[str, Any]:
    docs, splits = load_benchmark()
    train_docs = docs.copy()
    approved = augment(train_docs, splits, library) if library else 0
    if library and not approved:
        raise ValueError("No new eligible approved corrections. No model was changed.")
    print(f"Training {len(splits['train'])} | validation {len(splits['validation'])} | "
          f"held out {len(splits['test'])} | approved corrections {approved}", flush=True)
    x, y = matrices(train_docs, splits["train"])
    vx, vy = matrices(docs, splits["validation"])
    result = fit_model(x, y, vx, vy, seed=seed, neural_only=True)
    logits, confidence = infer(result["model"], vx)
    supported = np.array([
        applicable(row.question, docs[int(top)].page_content)
        for row, top in zip(splits["validation"], logits.argmax(axis=1), strict=True)
    ], dtype=np.float64)
    result["model"]["threshold"] = calibrated_threshold(confidence, supported, vy.max(axis=1))
    scores = evaluate(docs, splits["validation"], result["model"])
    summary = {key: scores["neural"][key] for key in (
        "top1", "recall", "mrr", "unknown", "questions", "abstention", "overall",
    )}
    checkpoint = make_checkpoint(result["model"], summary, approved,
                                 hashlib.sha256(BENCHMARK_PATH.read_bytes()).hexdigest(), seed)
    version = checkpoint["version"]
    folder = runs / version
    report = {"split": "validation", "version": version, "approved": approved,
              "results": scores, "history": result["history"], "gate_history": result["gate_history"],
              "experiments": result["experiments"], "meets_minimum": eligible(checkpoint)}
    save_json(folder / "report.json", report)
    save_json(folder / "candidate.json", checkpoint)
    read_checkpoint(folder / "candidate.json")
    return report


def exam(candidate: dict[str, Any], runs: Path = RUNS) -> dict[str, Any]:
    docs, splits = load_benchmark()
    if candidate["benchmark"] != hashlib.sha256(BENCHMARK_PATH.read_bytes()).hexdigest():
        raise ValueError("Benchmark changed since training. Train a fresh candidate.")
    folder = runs / candidate["version"]
    report = {"split": "test", "version": candidate["version"],
              "results": evaluate(docs, splits["test"], candidate["model"])}
    save_json(folder / "test.json", report)
    return report
