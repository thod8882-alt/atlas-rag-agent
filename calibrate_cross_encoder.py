"""Set the cross-encoder's "I don't know" threshold on your library.

    .venv\\Scripts\\python.exe calibrate_cross_encoder.py

Offline answers quote the best-scoring sentence only when its relevance reaches the
threshold, and otherwise decline. The threshold is chosen to separate:
  - answerable questions: the training split of your FAQ, glossary and record questions
    (the same split finetune.py uses), counted when the best sentence is the right one;
  - unanswerable questions: the fixed list below, which differs from evaluate.py's list.
The cut maximises the weaker of "answerable kept" and "unanswerable declined".
evaluate.py's held-out and unanswerable questions are never used, so its scores stay fair.
Runs locally. Nothing is sent to Gemini or any other service.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rag_agent.config import MY_MODEL, RERANKER_DIR, ROOT, reranker_ready
from rag_agent.retrieval import cross_encoder
from rag_agent.ranking.evaluation import candidate_model
from rag_agent.ranking.finetuning import Pair, build_pairs, split_fingerprint, split_pairs
from rag_agent.ranking.ranker import save_json
from rag_agent.retrieval.evidence import Passage

UNANSWERABLE = [
    "What is the password for the Atlas admin account?",
    "Who founded the Atlas project?",
    "What is the email address of the Atlas team?",
    "How many employees work on Atlas?",
    "What time does the Atlas office close on Fridays?",
    "Which bank does Atlas use for payroll?",
    "What is the monthly price of Atlas Pro?",
    "When is the next Atlas team meeting?",
    "What is the weather forecast for tomorrow?",
    "What is my manager's name?",
    "What is the dress code at the Atlas office?",
    "What is the licence plate of the company car?",
    "Mật khẩu Wi-Fi của văn phòng là gì?",
    "Ai là giám đốc của Atlas?",
    "How many days of sick leave do I have left?",
    "Which room is the Atlas server kept in?",
    # Near misses share words with the library but are not answered by it. Without them the
    # threshold only learns to reject off-topic questions and lets near misses through.
    "How do I enable dark mode in Atlas?",
    "What keyboard shortcut opens the settings page?",
    "How do I share a conversation with a colleague?",
    "How do I upload a video file?",
    "How do I back up my Atlas chats to Google Drive?",
    "What is the uptime guarantee for Atlas?",
    "How many tokens does Gemini allow per request?",
    "What is the default temperature setting for Gemini in Atlas?",
    "How do I change the colour of the chat bubbles?",
    "How do I print an answer?",
    "What is the minimum RAM required to run Atlas?",
    "What is the resolution of the Atlas app icon?",
    "Which GPU does Atlas recommend for training?",
    "What is the capital of Atlantis?",
    "How do I bake sourdough bread?",
    "What will the stock market do tomorrow?",
    "What is my favourite colour?",
    "Làm thế nào để bật chế độ tối trong Atlas?",
    "Atlas có ứng dụng cho điện thoại không?",
    "Atlas được giới thiệu lần đầu tại hội nghị nào?",
    "Cần bao nhiêu RAM để chạy Atlas?",
    "Giá cổ phiếu hôm nay là bao nhiêu?",
] + json.loads((ROOT / "rag_agent" / "ranking" / "calibration_questions.json").read_text(encoding="utf-8"))


def correct_sentence(pair: Pair, passage: Passage | None) -> bool:
    """Only an actual sentence from the reference source can be a positive."""
    return bool(passage and passage.source == pair.source and passage.text.strip()
                and (pair.answer in passage.text or passage.text in pair.answer))


def choose(positives: list[float], negatives: list[float]) -> tuple[float, float]:
    """The threshold where the weaker of the two rates is highest, and its balanced accuracy.

    Atlas aims to both answer and decline well, so the cut maximises the lower of the share
    of answerable questions kept and the share of unanswerable ones declined (the equal-error
    point). Balanced accuracy breaks ties; remaining ties keep the lower cut, which answers more.
    """
    if not positives or not negatives:
        raise ValueError("Calibration needs both answerable and unanswerable questions.")
    values = sorted(set(positives) | set(negatives))
    if not all(0 <= score <= 1 for score in values):
        raise ValueError("Calibration scores must be finite probabilities.")
    cuts = [0.0] + [(a + b) / 2 for a, b in pairwise(values)]
    best, chosen, accuracy_at = (-1.0, -1.0), 0.0, 0.0
    for cut in cuts:
        kept = float(np.mean([p >= cut for p in positives]))
        declined = float(np.mean([n < cut for n in negatives]))
        key = (round(min(kept, declined), 12), round((kept + declined) / 2, 12))
        if key > best:
            best, chosen, accuracy_at = key, cut, (kept + declined) / 2
    return chosen, accuracy_at


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, help="Save a candidate threshold here without replacing the live one")
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--embedding", help="Search model for calibration (default: EMBEDDING_MODEL)")
    search.add_argument("--candidate-dir", type=Path, help="Calibrate an uninstalled adapter in its trial folder")
    args = parser.parse_args(argv)
    from dotenv import load_dotenv
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ))
        load_dotenv(ROOT / ".env")
        os.environ["ATLAS_CROSS_ENCODER"] = "true"
        if cross_encoder.model_dir() != RERANKER_DIR:
            parser.error("Use finetune_reranker.py threshold for a tuned reranker's separate validation split.")
        if not reranker_ready():
            print("Run download_model.py --model bge-reranker first.", file=sys.stderr)
            return 1
        if args.candidate_dir:
            stack.enter_context(candidate_model(args.candidate_dir))
            model = MY_MODEL
            path = args.report or args.candidate_dir / "calibration.json"
            if path.resolve() == (RERANKER_DIR / "atlas-threshold.json").resolve():
                parser.error("Choose a separate threshold file for a trial adapter.")
        else:
            model = args.embedding or os.getenv("EMBEDDING_MODEL", "local-tfidf")
            path = args.report or RERANKER_DIR / "atlas-threshold.json"
        os.environ["EMBEDDING_MODEL"] = model
        try:
            return calibrate(model, path)
        except (OSError, ValueError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            return 1


def calibrate(model: str, path: Path) -> int:
    """Score training entries only, using the trial's split when one is supplied."""
    from rag_agent.assistant.coordinator import Part, decompose, lookup, resolve, sentence_scores
    from rag_agent.retrieval import custom
    from rag_agent.retrieval.reranking import cross_candidates
    from rag_agent.retrieval.indexing import build_vector_store, split_docs
    from rag_agent.retrieval.library import Library

    docs = Library().documents()
    adapter = custom.info() if model == MY_MODEL else {}
    train, test = split_pairs(build_pairs(docs), adapter.get("holdout", 0.25), adapter.get("seed", 42))
    fingerprint = split_fingerprint(train, test)
    if adapter and adapter.get("split_fingerprint") != fingerprint:
        raise ValueError("The adapter's training split cannot be verified. Train a new candidate first.")
    store = build_vector_store(split_docs(docs), model=model)

    def best(question: str) -> tuple[Passage | None, float]:
        parts = decompose(question)
        if len(parts) != 1:
            return None, 0.0
        text = parts[0]
        part = lookup(Part(1, text, resolve(text, [], [])), store)
        if part.disagreement or not part.candidates:
            return None, 0.0
        ranked = sentence_scores(text, part.candidates)
        return ranked[0] if ranked else (None, 0.0)

    print(f"Scoring {len(train)} answerable and {len(UNANSWERABLE)} unanswerable questions with {model}…")
    positives, wrong = [], 0
    for pair in train:
        sentence, value = best(pair.query)
        if correct_sentence(pair, sentence):
            positives.append(value)
        else:
            wrong += 1  # The top sentence is not the answer, so its score says nothing about answerability.
    negatives = [best(question)[1] for question in UNANSWERABLE]
    threshold, accuracy = choose(positives, negatives)
    report = {
        "threshold": threshold, "balanced_accuracy": round(accuracy, 4), "model_revision": cross_encoder.model_revision(),
        "embedding": model, "cross_candidates": cross_candidates(4, model),
        "split_fingerprint": fingerprint, "adapter_version": adapter.get("version"),
        "adapter_min_similarity": adapter.get("min_similarity"),
        "answerable": len(positives), "top_sentence_wrong": wrong,
        "unanswerable": len(negatives),
        "kept": sum(score >= threshold for score in positives),
        "declined": sum(score < threshold for score in negatives),
        "answerable_scores": {"p5": round(float(np.percentile(positives, 5)), 4),
                              "median": round(float(np.median(positives)), 4)},
        "unanswerable_scores": {"median": round(float(np.median(negatives)), 4),
                                "max": round(float(max(negatives)), 4)},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_json(path, report)
    print(json.dumps(report, indent=2))
    print(f"Saved the threshold in {path}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
