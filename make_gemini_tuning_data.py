"""Build Gemini supervised-tuning files from your library, locally. Nothing is uploaded.

    .venv\\Scripts\\python.exe make_gemini_tuning_data.py

Writes output/gemini-tuning/train.jsonl, validation.jsonl and stats.json. Each line is the
exact request Atlas sends Gemini to pick quotes, with the answer Atlas wants back. Only
training-split questions are used; held-out and evaluate.py questions are never included.
Upload the two files yourself only if you choose to tune on Vertex AI (see README).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from rag_agent.config import LOCAL_EMBEDDING_MODEL, ROOT
from rag_agent.model_release import save_json

OUT = ROOT / "output" / "gemini-tuning"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--validation-share", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUT, help="Write the JSONL files and statistics here")
    parser.add_argument("--bundled-only", action="store_true", help="use the five Atlas guides without uploads")
    parser.add_argument("--embedding", help="local search method for building candidate lists")
    parser.add_argument("--augment", action="store_true", help="vary the correct passage position in training")
    parser.add_argument("--practice-negatives", action="store_true", help="add 40 unsupported questions for the bundled guides")
    args = parser.parse_args(argv)
    if not 0 < args.validation_share < 1:
        parser.error("Choose a validation share between 0 and 1.")

    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")

    from evaluate import UNANSWERABLE as TEST_NEGATIVES
    from rag_agent.assistant.coordinator import PROMPT, Part, lookup, prepare_part
    from rag_agent.ranking.finetuning import build_pairs, bundled_documents, split_fingerprint, split_pairs
    from rag_agent.ranking.splits import independent_questions, question_key
    from rag_agent.ranking.gemini_tuning import NEGATIVES, available_chunks, build, validation_entries
    from rag_agent.retrieval import cross_encoder, reranking
    from rag_agent.retrieval.evidence import verify_quote
    from rag_agent.retrieval.indexing import build_vector_store, split_docs
    from rag_agent.retrieval.library import Library

    negatives = list(NEGATIVES)
    if args.practice_negatives:
        if not args.bundled_only:
            parser.error("Use --practice-negatives with --bundled-only. Custom libraries may answer these questions.")
        negatives.extend(json.loads((ROOT / "rag_agent/ranking/selector_questions.json").read_bytes()))
    docs = bundled_documents() if args.bundled_only else Library().documents()
    pairs = build_pairs(docs)
    train_pairs, test_pairs = split_pairs(pairs, 0.25, 42)  # The same split finetune.py and evaluate.py use.
    forbidden = {question_key(p.query) for p in test_pairs} | set(map(question_key, TEST_NEGATIVES))
    forbidden.update(map(question_key, independent_questions(ROOT / "evals")))
    if forbidden & ({question_key(p.query) for p in train_pairs} | set(map(question_key, negatives))):
        print("Refusing to build because a test question overlaps the tuning data.", file=sys.stderr)
        return 1

    # A withheld answer should never appear even as a competing passage. Fit separate
    # indexes before ranking, so another eligible document can occupy its place.
    held = validation_entries(train_pairs, args.validation_share, args.seed)
    chunks = split_docs(docs)
    validation_chunks = available_chunks(chunks, test_pairs)
    training_chunks = available_chunks(validation_chunks, [p for p in train_pairs if p.entry in held])
    if not training_chunks or not validation_chunks:
        parser.error("No passages remain after excluding withheld entries.")
    method = args.embedding or os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    print(f"{method}: {len(training_chunks)} training and {len(validation_chunks)} validation passages. "
          f"Retrieving for {len(train_pairs)} positive and {len(negatives)} unsupported questions.", flush=True)

    def retriever(eligible):
        store = build_vector_store(eligible, model=method)

        def retrieve(question: str) -> Part:
            return lookup(prepare_part(1, question, [], []), store)

        return retrieve

    train, validation, stats = build(train_pairs, negatives, retriever(training_chunks), verify_quote, PROMPT,
                                     validation_share=args.validation_share, seed=args.seed,
                                     validation_retrieve=retriever(validation_chunks), augment=args.augment)

    if not train or not validation:
        print("Add independent training and validation entries before exporting.", file=sys.stderr)
        return 1
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for name, rows in (("train", train), ("validation", validation)):
        lines = [json.dumps(row, ensure_ascii=False) for row in rows]
        (out / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        sizes[name] = sum(len(line) + 1 for line in lines)
    stats["characters"] = sizes
    stats.update({
        "bundled_only": args.bundled_only, "seed": args.seed, "validation_share": args.validation_share,
        "embedding": method, "reranking": reranking.enabled(), "practice_negatives": args.practice_negatives,
        "cross_encoder": cross_encoder.model_revision() if cross_encoder.enabled() else None,
        "split_fingerprint": split_fingerprint(train_pairs, test_pairs),
        "chunks": len(chunks), "training_chunks": len(training_chunks), "validation_chunks": len(validation_chunks),
        "data_sha256": hashlib.sha256(b"".join((out / f"{s}.jsonl").read_bytes() for s in ("train", "validation"))).hexdigest(),
    })
    save_json(out / "stats.json", stats)

    print(f"Positives {stats['positives']} | negatives {stats['negatives']} | "
          f"skipped {stats['skipped']} (no verified answer) | dropped for credentials {stats['dropped_for_credentials']}")
    print(f"Train: {len(train)} examples ({stats['train_positives']} answerable, {stats['train_negatives']} "
          f"unanswerable, plus multipart and {stats['augmented']} reordered), {sizes['train']:,} characters")
    print(f"Validation: {len(validation)} examples, {sizes['validation']:,} characters")
    print(f"Wrote {out / 'train.jsonl'} and {out / 'validation.jsonl'}. Nothing was uploaded.")
    print("If you tune on Vertex AI, these files (questions, retrieved passages from your library and "
          "Atlas's system prompt) are what Google receives.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
