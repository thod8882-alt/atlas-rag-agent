"""Score the whole RAG pipeline on your library: retrieval, answers and speed.

    .venv\\Scripts\\python.exe evaluate.py           held-out questions, offline
    .venv\\Scripts\\python.exe evaluate.py --all     every question (skips my-model, which trained on most of them)
    .venv\\Scripts\\python.exe evaluate.py --local-llm  check the tuned Qwen quote selector offline
    .venv\\Scripts\\python.exe evaluate.py --gemini  answers selected by Gemini (sends questions and passages)

Questions come from the FAQ, glossary and record files in your library, the same way
finetune.py builds them. The default uses finetune.py's held-out split, so every search
method, your own model included, is scored on entries it never trained on.

Retrieval (first stage, before reranking): Hit@1, Hit@4, Recall@4, Precision@4, MRR and latency
for each installed search method. Answers: Atlas's real answer pipeline for the configured
method, checked for a cited answer, the right source, quotes found word for word in the cited
files (faithfulness), the expected answer, refusals on questions your files cannot answer, and
end-to-end latency. Results are saved in output/rag-eval-report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from rag_agent.config import (
    BGE_MODEL, LOCAL_EMBEDDING_MODEL, MY_MODEL, RERANKER_DIR, ROOT, bge_ready, my_model_ready,
)
from rag_agent.ranking.evaluation import (
    abstained, candidate_model, contains_expected, faithful, intervals, latency, mean, quotes, refused, retrieval_scores,
)
from rag_agent.ranking.finetuning import Pair, build_pairs, gold_chunks, split_fingerprint, split_pairs
from rag_agent.ranking.ranker import save_json
from rag_agent.ranking.splits import exposes_answer, question_key

REPORT = ROOT / "output" / "rag-eval-report.json"
K = 4
# Frozen test set: topics checked with grep to be absent from data/. Atlas should decline these.
# Fixed on 2026-12-21 before any tuning, and kept distinct from the calibration questions in
# calibrate_cross_encoder.py. Do not edit it to improve a score: add new questions to calibration.
UNANSWERABLE = [
    # Near misses: they share words with the library but it does not answer them.
    "What is the Wi-Fi password for the Atlas office?",
    "Who is the CEO of Atlas?",
    "What is the phone number for Atlas customer support?",
    "What is the refund policy for Atlas subscriptions?",
    "How much does parking cost at the Atlas office?",
    "What salary does an Atlas support engineer earn?",
    "What is the street address of the Atlas head office?",
    "How do I export my chats to a PDF file?",
    "How do I connect Atlas to Slack?",
    "What does the /translate command do?",
    "How much does BGE-M3 cost per month?",
    "Who invented the BM25 ranking function?",
    "When was Atlas version 1.0 released?",
    "How many people used Atlas last month?",
    "Which cloud region hosts the Atlas servers?",
    "What is the battery life of the Atlas laptop?",
    "How many users can share one Atlas account?",
    "Which version of Windows did Atlas stop supporting?",
    # Off topic.
    "What was the final score of yesterday's football match?",
    "What is the best recipe for chocolate cake?",
    "What is the current price of Bitcoin?",
    "Who will win the next presidential election?",
    "How tall is my neighbour's house?",
    # Vietnamese.
    "Số điện thoại hỗ trợ khách hàng của Atlas là gì?",
    "Atlas có chính sách hoàn tiền không?",
    "Văn phòng Atlas nằm ở đâu?",
    "Ai đã phát minh ra thuật toán BM25?",
    "Dân số Hà Nội năm 2030 sẽ là bao nhiêu?",
    "Lương trung bình của kỹ sư Atlas là bao nhiêu?",
    "Atlas có hỗ trợ kết nối với Slack không?",
]


def offline_guard(*, local_llm: bool = False) -> list[Any]:
    """Make any Gemini or network call fail loudly, so offline really means offline."""
    blocked = AssertionError("evaluate.py is offline: no Gemini or network calls are allowed.")
    # Local selectors enter generate() but must never reach a provider request.
    target = "_request" if local_llm else "generate"
    return [mock.patch(f"rag_agent.assistant.gemini.{target}", side_effect=blocked),
            mock.patch("requests.sessions.Session.request", side_effect=blocked)]


def local_run_info(held_out: list[Pair], *, extra_questions: tuple[str, ...] = ()) -> dict[str, Any]:
    """Check the exact training files recorded for the local model before scoring it."""
    from rag_agent.llm.local import active_directory, read_splits, runtime_info
    from rag_agent.ranking.gemini_tuning import protected_answers

    model_dir = active_directory()
    run = json.loads((model_dir / "atlas-adapter.json").read_bytes())
    directory = ROOT / "output" / "gemini-tuning"
    paths = directory / "train.jsonl", directory / "validation.jsonl"
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    if not isinstance(run, dict) or digest != run.get("data_sha256"):
        raise ValueError("The current training files do not match the exported local model.")
    test = {question_key(p.query) for p in held_out} | set(map(question_key, UNANSWERABLE))
    test.update(map(question_key, extra_questions))
    answers = protected_answers(held_out)
    for examples in read_splits(*paths):
        for ex in examples:
            for part in json.loads(ex.user):
                if question_key(part["question"]) in test:
                    raise ValueError("Local training or validation examples overlap this test split.")
                if any(exposes_answer(t, answers) for t in part.get("passages", [])):
                    raise ValueError("A tuning passage contains a held-out answer. Rebuild the examples and retrain.")
    info = {key: run.get(key) for key in ("base", "base_revision", "best_epoch", "data_sha256")}
    if run.get("adapter_sha256"):
        info["runtime"] = runtime_info(model_dir)
    return info


def pair_order(pairs: list[Pair], negatives: list[str]) -> str:
    """Require the same questions, entries and row order before paired comparisons."""
    order = [[(p.entry, p.query, p.answer) for p in pairs], negatives]
    return hashlib.sha256(json.dumps(order, ensure_ascii=False).encode()).hexdigest()


def entry_groups(pairs: list[Pair]) -> list[int]:
    """Group paraphrases without copying filenames or library headings into the report."""
    ids: dict[str, int] = {}
    return [ids.setdefault(p.entry, len(ids)) for p in pairs]


def score_retrieval(method: str, chunks: list[Any], pairs: list[Pair], *, index: Any = None) -> dict[str, Any]:
    from rag_agent.retrieval.search import LocalIndex

    if index is None:
        index = LocalIndex(chunks, method)  # Keep the benchmark independent of disk caches.
    position = {id(chunk): i for i, chunk in enumerate(chunks)}
    rows, times = [], []
    for pair in pairs:
        gold = gold_chunks(pair, chunks)
        if not gold:
            raise ValueError(f"Missing indexed answer label in {pair.source}. Check the document and chunking.")
        start = time.perf_counter()
        ranked = index.rank(pair.query, k=len(chunks))
        times.append((time.perf_counter() - start) * 1000)
        order = [position.get(id(doc), -1) for doc, _ in ranked]
        rows.append(retrieval_scores(order, gold, K))
    groups = entry_groups(pairs)
    return {"questions": len(rows), **mean(rows), **latency(times),
            "rows": rows, "entry_groups": groups, "order_sha256": pair_order(pairs, []),
            "intervals": intervals(rows, clusters=groups)}


def score_answers(method: str, docs: list[Any], chunks: list[Any], pairs: list[Pair],
                  online: bool, *, store: Any = None, local_llm: bool = False) -> dict[str, Any]:
    from rag_agent.assistant.coordinator import respond
    from rag_agent.retrieval.indexing import build_vector_store

    if store is None:
        store = build_vector_store(chunks, model=method)
    texts = {str(doc.metadata["source"]): doc.page_content for doc in docs}
    rows, times, failures, errors = [], [], [], []
    fallbacks = 0

    def ask(question: str) -> dict[str, Any]:
        nonlocal fallbacks
        try:
            result = respond(store, question, offline=not (online or local_llm), include_excerpts=True)
        except (ValueError, RuntimeError) as exc:
            errors.append({"question": question, "error": str(exc)})
            return {"answer": "", "sources": [], "error": str(exc)}
        fallbacks += int(result.get("mode") == "fallback")
        return result

    for pair in pairs:
        expected = pair.source
        start = time.perf_counter()
        result = ask(pair.query)
        times.append((time.perf_counter() - start) * 1000)
        answered = not abstained(result)
        grounded = faithful(result["answer"], result["sources"], texts) if answered else None
        matches = [text for text, refs in quotes(result["answer"], result["sources"]) or []
                   if expected in refs] if grounded else []
        row = {"answered": answered, "right_source": answered and expected in result["sources"],
               "faithful": grounded is True, "unreadable": answered and grounded is None,
               "expected_answer": any(contains_expected(pair.answer, text) for text in matches),
               "exact_answer": any(pair.answer.split() == text.split() for text in matches)}
        rows.append({key: float(value) for key, value in row.items()})
        if not (row["right_source"] and row["faithful"] and row["expected_answer"]):
            failures.append({"question": pair.query, "expected_source": expected,
                             "got_sources": result["sources"], "answer": result["answer"][:300],
                             **{key: row[key] for key in ("answered", "right_source", "faithful")},
                             **({"error": result["error"]} if "error" in result else {})})
    refusals, wrong = [], []
    for question in UNANSWERABLE:
        result = ask(question)
        declined = refused(result)
        refusals.append(float(declined))
        if not declined and "error" not in result:
            wrong.append({"question": question, "got_sources": result["sources"], "answer": result["answer"][:300]})
    totals = mean(rows)
    answered = [r for r in rows if r["answered"]]
    # Faithfulness is a property of answers given, so it is measured over answered questions only.
    totals["faithful"] = round(sum(r["faithful"] for r in answered) / len(answered), 4) if answered else 0.0
    totals["unreadable"] = round(sum(r["unreadable"] for r in answered) / len(answered), 4) if answered else 0.0
    groups = entry_groups(pairs)
    conditional = {"faithful", "unreadable"}
    estimates = intervals([{k: v for k, v in r.items() if k not in conditional} for r in rows], clusters=groups)
    answer_groups = [group for group, row in zip(groups, rows, strict=True) if row["answered"]]
    estimates.update(intervals([{k: r[k] for k in conditional} for r in answered], clusters=answer_groups))
    estimates.update(intervals([{"abstained": value} for value in refusals]))
    return {"method": method, "questions": len(rows), **totals, **latency(times),
            "order_sha256": pair_order(pairs, UNANSWERABLE), "entry_groups": groups,
            "rows": rows, "refusals": refusals, "intervals": estimates,
            "unanswerable": len(UNANSWERABLE), "abstained": round(sum(refusals) / max(len(refusals), 1), 4),
            "errors": len(errors), "error_details": errors, "fallbacks": fallbacks,
            "failures": failures, "answered_unanswerable": wrong}


def table(title: str, rows: dict[str, dict[str, Any]], columns: list[tuple[str, str, str]]) -> None:
    print(title)
    print("  " + f"{'method':<14}" + "".join(f"{head:>{len(head) + 3}}" for head, _, _ in columns))
    for name, row in rows.items():
        cells = "".join(f"{format(row.get(key, 0), fmt):>{len(head) + 3}}" for head, key, fmt in columns)
        print(f"  {name:<14}{cells}")


def methods_for(requested: str | None, fingerprint: str | None) -> tuple[list[str], str]:
    """Exclude adapters from both retrieval and answers unless the test split is verified."""
    from rag_agent.retrieval import custom

    methods = [LOCAL_EMBEDDING_MODEL, "local-bm25"]
    if bge_ready():
        methods.append(BGE_MODEL)
    if fingerprint and my_model_ready():
        try:
            adapter_split = custom.info().get("split_fingerprint")
        except ValueError as exc:
            if requested == MY_MODEL:
                raise
            print(f"Skipping my-model. {exc}", file=sys.stderr)
        else:
            if adapter_split == fingerprint:
                methods.append(MY_MODEL)
            else:
                print("Skipping my-model. Its training split cannot be verified for this run.")
    method = requested or os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    if method == MY_MODEL and MY_MODEL not in methods:
        if requested:
            raise ValueError("my-model requires a matching held-out split. Check the seed, holdout and training data.")
        method = BGE_MODEL if BGE_MODEL in methods else LOCAL_EMBEDDING_MODEL
    return methods, method


def calibrated_threshold(path: Path, method: str, fingerprint: str | None = None) -> float:
    from rag_agent.retrieval import cross_encoder, custom
    from rag_agent.retrieval.reranking import cross_candidates

    settings = json.loads(path.read_bytes())
    if (not isinstance(settings, dict) or settings.get("model_revision") != cross_encoder.model_revision(fingerprint)
            or settings.get("embedding") != method or settings.get("cross_candidates") != cross_candidates(K, method)):
        raise ValueError("The calibration does not match the reranker, search method or candidate count.")
    if fingerprint and settings.get("split_fingerprint", fingerprint) != fingerprint:
        raise ValueError("The calibration used a different training split.")
    if method == MY_MODEL:
        adapter = custom.info()
        if (settings.get("adapter_version") != adapter["version"]
                or settings.get("adapter_min_similarity") != adapter.get("min_similarity")):
            raise ValueError("The calibration does not match this adapter or its similarity cutoff.")
    threshold = settings.get("threshold")
    if type(threshold) not in (int, float) or not 0 <= threshold < 1:
        raise ValueError("Invalid calibrated threshold.")
    return float(threshold)


def prepare_reranker(stack: ExitStack, method: str, fingerprint: str | None,
                     calibration: Path | None = None, *, disabled: bool = False) -> str | None:
    """Verify a scoring run and scope any trial cutoff to its calling evaluator."""
    from rag_agent.retrieval import cross_encoder

    if disabled:
        return None
    trial = cross_encoder.model_dir() != RERANKER_DIR
    if not cross_encoder.enabled():
        if trial or calibration:
            raise ValueError("The selected reranker is not available or disabled.")
        return None
    if trial:
        if not fingerprint:
            raise ValueError("Evaluate a trained reranker on held-out entries only.")
        calibration = calibration or cross_encoder.model_dir() / cross_encoder.THRESHOLD_FILE
    revision = cross_encoder.model_revision(fingerprint)
    score = cross_encoder.score

    def checked_score(query: str, texts: list[str]) -> Any:
        try:
            return score(query, texts)
        except ValueError as exc:
            # The app can use lexical search on failure. A benchmark must flag it.
            raise RuntimeError(f"Reranker inference failed: {exc}") from exc

    stack.enter_context(mock.patch.object(cross_encoder, "score", checked_score))
    if calibration:
        value = calibrated_threshold(calibration, method, fingerprint)
        stack.enter_context(mock.patch.object(cross_encoder, "threshold", lambda: value))
    return revision


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="score every question; skips my-model")
    parser.add_argument("--embedding", help="search method for the answer check (default: EMBEDDING_MODEL)")
    parser.add_argument("--seed", type=int, default=42, help="match the finetune.py split")
    parser.add_argument("--holdout", type=float, default=0.25, help="match the finetune.py split")
    parser.add_argument("--report", type=Path, default=REPORT, help="path for this run's JSON report")
    parser.add_argument("--candidate-dir", type=Path, help="evaluate a saved adapter without installing it")
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--gemini", action="store_true", help="let Gemini select quotes; sends data to Gemini")
    selector.add_argument("--local-llm", action="store_true", help="select quotes with the tuned Qwen model offline")
    cross = parser.add_mutually_exclusive_group()
    cross.add_argument("--no-cross-encoder", action="store_true", help="score without the cross-encoder")
    cross.add_argument("--calibration", type=Path, help="test a calibration report without changing live settings")
    args = parser.parse_args(argv)
    if args.candidate_dir and (args.all or args.embedding not in (None, MY_MODEL)):
        parser.error("--candidate-dir requires the my-model held-out evaluation")
    if args.local_llm and args.all:
        parser.error("--local-llm requires a held-out split to avoid scoring its own training data")

    from dotenv import load_dotenv
    from rag_agent.retrieval import cross_encoder

    # Command-line overrides apply only to this evaluation, including when called
    # twice in one Python process. No serving configuration or cached weights change.
    with ExitStack() as stack:
        stack.enter_context(mock.patch.dict(os.environ))
        load_dotenv(ROOT / ".env")
        if args.no_cross_encoder:
            os.environ["ATLAS_CROSS_ENCODER"] = "false"
        if args.candidate_dir:
            stack.enter_context(candidate_model(args.candidate_dir))
            args.embedding = MY_MODEL
        if args.calibration and not cross_encoder.enabled():
            parser.error("--calibration requires an enabled cross-encoder")
        if args.gemini or args.local_llm:
            os.environ["ANSWER_LLM"] = "local" if args.local_llm else "gemini"
        if not args.gemini:
            for guard in offline_guard(local_llm=args.local_llm):
                stack.enter_context(guard)
        try:
            return run(args, stack)
        except (ValueError, OSError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            return 1


def run(args: argparse.Namespace, stack: ExitStack) -> int:
    from rag_agent.assistant import gemini
    from rag_agent.retrieval import cross_encoder, custom, reranking
    from rag_agent.retrieval.indexing import build_vector_store, split_docs
    from rag_agent.retrieval.library import Library

    if args.gemini and not gemini.configured():
        print("Set GEMINI_API_KEY in .env to use --gemini.", file=sys.stderr)
        return 1
    if args.gemini:
        print("Warning: --gemini sends each question and its matching passages from your files to Gemini.")
    if args.local_llm:
        from rag_agent.llm import local
        if not local.ready():
            raise ValueError("Install requirements-local-llm.txt and export the tuned model with finetune_llm.py.")
    docs = Library().documents()
    chunks = split_docs(docs)
    pairs = build_pairs(docs)
    if not pairs:
        raise ValueError("Evaluation needs a labelled FAQ, glossary or records file.")
    fingerprint = None
    if not args.all:
        train, pairs = split_pairs(pairs, args.holdout, args.seed)
        fingerprint = split_fingerprint(train, pairs)
    methods, method = methods_for(args.embedding, fingerprint)
    os.environ["EMBEDDING_MODEL"] = method
    revision = prepare_reranker(stack, method, fingerprint, args.calibration, disabled=args.no_cross_encoder)
    selector = "local-llm" if args.local_llm else "gemini" if args.gemini else "extractive"
    local_run = local_run_info(pairs) if args.local_llm else None
    print(f"{len(docs)} documents | {len(chunks)} chunks | {len(pairs)} "
          f"{'questions' if args.all else 'held-out questions'} | {len(UNANSWERABLE)} unanswerable questions")
    print(f"Reranking {'on' if os.getenv('ATLAS_RERANK', 'true').lower() not in {'0', 'false', 'off', 'no'} else 'off'}"
          f" | cross-encoder {'on' if cross_encoder.enabled() else 'off'}"
          f" | answers {selector}\n")

    # Encode the chosen corpus once. Search and answering still run fresh queries.
    store = build_vector_store(chunks, model=method)
    retrieval = {name: score_retrieval(name, chunks, pairs, index=store if name == method else None)
                 for name in methods}
    answers = score_answers(method, docs, chunks, pairs, args.gemini, store=store, local_llm=args.local_llm)

    table(f"Retrieval quality (top {K}, before reranking):", retrieval, [
        ("questions", "questions", "d"), ("Hit@1", "hit_at_1", ".1%"), ("Hit@4", "hit_at_k", ".1%"),
        ("Recall@4", "recall_at_k", ".1%"), ("Precision@4", "precision_at_k", ".1%"),
        ("MRR", "reciprocal_rank", ".3f"), ("p50 ms", "p50_ms", ".1f"), ("p95 ms", "p95_ms", ".1f")])
    print()
    table("Answers (Atlas's full pipeline):", {method: answers}, [
        ("answered", "answered", ".1%"), ("right source", "right_source", ".1%"),
        ("faithful", "faithful", ".1%"), ("expected answer", "expected_answer", ".1%"),
        ("exact answer", "exact_answer", ".1%"),
        ("declined unanswerable", "abstained", ".1%"), ("p50 ms", "p50_ms", ".0f"), ("p95 ms", "p95_ms", ".0f")])
    if answers["unreadable"]:
        print(f"  {answers['unreadable']:.1%} of answers could not be split into quotes and count as not faithful.")
    print(f"\n{len(answers['failures'])} answer failures, {len(answers['answered_unanswerable'])} "
          f"unsupported answers, {answers['errors']} errors and {answers['fallbacks']} fallbacks. Report: {args.report}")

    save_json(args.report, {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "questions": "all" if args.all else "held-out", "k": K, "gemini": args.gemini,
        "selector": selector, "local_run": local_run,
        "seed": args.seed, "holdout": args.holdout, "split_fingerprint": fingerprint,
        "adapter_version": custom.info()["version"] if MY_MODEL in methods else None,
        "reranking": reranking.enabled(), "cross_encoder": cross_encoder.enabled(),
        "reranker_revision": revision,
        "cross_candidates": reranking.cross_candidates(K, method) if cross_encoder.enabled() else None,
        "threshold": cross_encoder.threshold() if cross_encoder.enabled() else None,
        "documents": len(docs), "chunks": len(chunks), "retrieval": retrieval, "answers": answers,
    })
    return 1 if answers["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
