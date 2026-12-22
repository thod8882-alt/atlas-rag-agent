"""Make your own search model: train a question adapter on your library.

    .venv\\Scripts\\python.exe finetune.py            train, compare and install if it is not worse
    .venv\\Scripts\\python.exe finetune.py --dry-run  only show the training questions
    .venv\\Scripts\\python.exe finetune.py --candidate-dir output/trial  compare without installing

Training questions come from the FAQ, glossary and record files in your library.
The adapter is trained on every installed base model, BGE-M3 and Qwen3-Embedding-0.6B,
and the base that does best on a validation split of the training entries is kept.
Everything runs locally on the CPU. Nothing is sent to Gemini or any other service.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from langchain_core.documents import Document
from numpy.typing import NDArray

from rag_agent.config import (
    BGE_MODEL, BGE_REVISION, MY_MODEL_DIR, QWEN_MODEL, QWEN_REVISION, ROOT, bge_ready, qwen_ready,
)
from rag_agent.model_release import staged_model
from rag_agent.ranking.finetuning import (
    Encoder, Pair, build_pairs, dense_order, dense_ranker, entry_folds, entry_groups, floor_from, gold_chunks,
    gold_similarities, primary_chunk, score_rankings, split_fingerprint, split_pairs, train_adapter,
)
from rag_agent.ranking import stats
from rag_agent.ranking.ranker import save_json
from rag_agent.retrieval import custom

REPORT = ROOT / "output" / "my-model-report.json"
PENALTIES = (10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01)
# Install only on a statistically supported gain: the 95% interval for the held-out MRR
# difference must sit above zero (and an exact sign test agree), while recall@4 and the
# general benchmark may lose at most this much (non-inferiority).
GATE_MARGIN = 0.02
FOLDS = 4


class Cache:
    """Memoize one corpus or individual queries, preserving inference batch sizes."""

    def __init__(self, encode: Encoder, *, queries: bool = False) -> None:
        self.encode = encode
        self.queries = queries
        self.vectors: dict[str, NDArray[np.float32]] = {}
        self.corpus: tuple[str, ...] = ()
        self.matrix = np.empty((0, custom.DIMENSIONS), dtype=np.float32)

    def __call__(self, texts: list[str]) -> NDArray[np.float32]:
        if not self.queries:
            corpus = tuple(texts)
            if self.corpus != corpus:
                self.matrix = self.encode(texts)
                self.corpus = corpus
            return self.matrix
        # INT8 activations can depend on the batch. Live search embeds one question
        # at a time, so other questions must never affect validation or test scores.
        for text in texts:
            if text not in self.vectors:
                self.vectors[text] = self.encode([text])[0]
        return np.stack([self.vectors[t] for t in texts]) if texts else np.empty((0, custom.DIMENSIONS), np.float32)


@dataclass
class Base:
    """A frozen encoder. Questions and passages are encoded differently for Qwen3."""
    name: str
    revision: str
    passages: Cache
    queries: Cache


class Option(NamedTuple):
    """A model finetune.py could choose. Fields up to base are the selection key, compared in order."""
    validation_mrr: float
    plain: bool          # ties prefer no adapter,
    reference: bool      # then BGE-M3,
    strength: float      # then the larger penalty, which stays closer to the base model
    base: Base
    penalty: float | None

    @property
    def key(self) -> tuple[float, bool, bool, float]:
        return self.validation_mrr, self.plain, self.reference, self.strength


def installed_bases() -> list[Base]:
    """BGE-M3 first: it is the reference every trained model must match."""
    from rag_agent.retrieval import bge
    bases = [Base(BGE_MODEL, BGE_REVISION, Cache(bge.encode), Cache(bge.encode, queries=True))]
    if qwen_ready():
        from rag_agent.retrieval import qwen
        bases.append(Base(QWEN_MODEL, QWEN_REVISION, Cache(qwen.encode_passages), Cache(qwen.encode_queries, queries=True)))
    return bases


def adapted(encode: Encoder, weights: NDArray[np.float32]) -> Encoder:
    return lambda texts: custom.adapt(encode(texts), weights)


def fit(train: Sequence[Pair], chunks: Sequence[Document], base: Base, penalty: float,
        steps: int) -> tuple[NDArray[np.float32], list[float]]:
    """Contrast labelled passages only. Unlabelled and held-out chunks stay searchable."""
    indices: list[int] = []
    for pair in train:
        target = primary_chunk(pair, chunks)
        if target is None:
            raise ValueError(f"Missing indexed training label in {pair.source}.")
        indices.append(target)
    candidates = sorted(set(indices))
    positions = {chunk: i for i, chunk in enumerate(candidates)}
    matrix = base.passages([chunk.page_content for chunk in chunks])
    return train_adapter(base.queries([pair.query for pair in train]), matrix[candidates],
                         [positions[i] for i in indices], penalty=penalty, steps=steps,
                         ignore=[{positions[i] for i in gold_chunks(pair, chunks) if i in positions}
                                 for pair in train])


def cross_validate(train: Sequence[Pair], chunks: Sequence[Document], base: Base, seed: int,
                   steps: int) -> list[dict[str, Any]]:
    """Validation MRR over folds of the training entries, ranked like a real search.

    The first row, penalty None, is the plain base model. Held-out entries are never used.
    """
    folds = entry_folds(train, min(FOLDS, len(entry_groups(train))), seed + 1)

    trials: list[dict[str, Any]] = []
    for penalty in (None, *PENALTIES):
        checks: list[tuple[list[Pair], Encoder]] = []
        scores: list[float] = []
        for inner, check in folds:
            query = base.queries if penalty is None else adapted(base.queries, fit(inner, chunks, base, penalty, steps)[0])
            checks.append((check, query))
            scores.extend(gold_similarities(check, chunks, base.passages, query))
        # Never derive a cutoff on questions the adapter has seen. Plain BGE-M3
        # is the existing reference and always uses the live search default.
        floor = floor_from(scores)
        search_floor = 0.30 if penalty is None and base.name == BGE_MODEL else floor
        rows = [score_rankings(check, chunks, dense_ranker(chunks, base.passages, query, floor=search_floor))
                for check, query in checks]
        mrr = sum(r["mrr"] * r["questions"] for r in rows) / len(train)
        trials.append({"penalty": penalty, "validation_mrr": round(mrr, 4), "min_similarity": floor,
                       "search_floor": search_floor})
        label = f"plain {base.name}" if penalty is None else f"adapter, penalty {penalty}"
        print(f"  {label:<24} validation MRR {mrr:.3f}, cutoff {search_floor:.3f}")
    return trials


def benchmark(bases: Sequence[Base], models: dict[str, NDArray[np.float32]],
              floors: dict[str, float]) -> dict[str, dict[str, float]]:
    """The fictional bilingual benchmark checks that general search did not get worse."""
    from rag_agent.ranking.benchmark_data import load_benchmark
    from rag_agent.ranking.training import retrieval_metrics

    docs, splits = load_benchmark()
    names = [doc.metadata["source"] for doc in docs]
    examples = [e for e in splits["test"] if e.relevant]
    result = {}
    for base in bases:
        matrix = base.passages([doc.page_content for doc in docs])
        encoders = [(base.name, base.queries)]
        if base.name in models:
            encoders.append((f"my-model ({base.name})", adapted(base.queries, models[base.name])))
        for label, encode in encoders:
            vectors = encode([e.question for e in examples])
            rows = [retrieval_metrics([names[i] for i in dense_order(matrix @ v, floors[label])], e.relevant, 4)
                    for e, v in zip(examples, vectors, strict=True)]
            result[label] = {"questions": len(rows), "top1": float(np.mean([r["top1"] for r in rows])),
                             "recall_at_4": float(np.mean([r["recall_at_k"] for r in rows])),
                             "mrr": float(np.mean([r["reciprocal_rank"] for r in rows])),
                             "reciprocal_ranks": [float(r["reciprocal_rank"]) for r in rows]}
    return result


def per_question(pairs: Sequence[Pair], chunks: Sequence[Document],
                 rank: Callable[[str], list[int]], k: int = 4) -> dict[str, list[float]]:
    """Reciprocal rank and recall@k for each question, for paired statistical comparisons."""
    from rag_agent.ranking.evaluation import retrieval_scores

    rows = [retrieval_scores(rank(pair.query), gold_chunks(pair, chunks), k) for pair in pairs]
    return {"reciprocal_rank": [r["reciprocal_rank"] for r in rows],
            "recall_at_k": [r["recall_at_k"] for r in rows]}


def gate(label: str, held: dict[str, dict[str, list[float]]], general: dict[str, dict[str, Any]],
         clusters: Sequence[str], seed: int) -> dict[str, Any]:
    """Compare a candidate with plain BGE-M3 on the same questions, with uncertainty.

    Questions from one library entry are resampled together. The candidate must be
    "better" on held-out MRR and "no worse" (within GATE_MARGIN) on held-out recall@4
    and on the general benchmark's MRR. With 37 held-out questions only a large gain
    passes, which is the point: smaller gains are indistinguishable from chance.
    """
    if label == BGE_MODEL:
        return {"eligible": False, "reason": "plain BGE-M3 won validation"}
    checks = {
        "held_out_mrr": stats.compare(held[BGE_MODEL]["reciprocal_rank"], held[label]["reciprocal_rank"],
                                      clusters=clusters, margin=GATE_MARGIN, seed=seed),
        "held_out_recall_at_4": stats.compare(held[BGE_MODEL]["recall_at_k"], held[label]["recall_at_k"],
                                              clusters=clusters, margin=GATE_MARGIN, seed=seed),
    }
    reference, candidate = general.get(BGE_MODEL, {}), general.get(label, {})
    if "reciprocal_ranks" in reference and "reciprocal_ranks" in candidate:
        checks["benchmark_mrr"] = stats.compare(reference["reciprocal_ranks"], candidate["reciprocal_ranks"],
                                                margin=GATE_MARGIN, seed=seed)
    passed = (checks["held_out_mrr"].decision == "better"
              and checks["held_out_recall_at_4"].decision in ("better", "no worse")
              and "benchmark_mrr" in checks and checks["benchmark_mrr"].decision in ("better", "no worse"))
    reason = "passed" if passed else ("no general benchmark to check" if "benchmark_mrr" not in checks
                                      else "the gain over BGE-M3 is not statistically supported")
    return {"eligible": passed, "reason": reason, "margin": GATE_MARGIN, "confidence": 0.95,
            **{name: verdict.as_dict() for name, verdict in checks.items()}}


def write_candidate(directory: Path, weights: NDArray[np.float32], details: dict[str, Any]) -> None:
    """Never overwrite a previous run. Publish settings only after all weights are on disk."""
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / custom.ADAPTER_FILE).open("xb") as file:
        np.savez(file, weights=weights)
    save_json(directory / custom.INFO_FILE, details)


def install(weights: NDArray[np.float32], details: dict[str, Any]) -> None:
    with staged_model(MY_MODEL_DIR) as staging:
        write_candidate(staging, weights, details)
    custom.reset()


def table(results: dict[str, dict[str, float]]) -> None:
    print(f"  {'method':<30}{'questions':>10}{'top-1':>8}{'recall@4':>10}{'MRR':>7}")
    for name, row in results.items():
        print(f"  {name:<30}{row['questions']:>10}{row['top1']:>8.1%}{row['recall_at_4']:>10.1%}{row['mrr']:>7.3f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--holdout", type=float, default=0.25, help="share of entries kept for testing")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base", choices=["all", BGE_MODEL, QWEN_MODEL], default="all",
                        help="base model to train on; all tries every installed one")
    parser.add_argument("--dry-run", action="store_true", help="show the training questions and stop")
    release = parser.add_mutually_exclusive_group()
    release.add_argument("--force", action="store_true", help="install even without a statistically supported gain over BGE-M3")
    release.add_argument("--candidate-dir", type=Path, help="write a new trial directory without installing")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("Choose at least one training step.")
    if args.candidate_dir and (args.candidate_dir.exists() or
                               args.candidate_dir.resolve().is_relative_to(MY_MODEL_DIR.resolve())):
        parser.error("Choose a new directory outside the active model for --candidate-dir.")

    from rag_agent.retrieval.indexing import split_docs
    from rag_agent.retrieval.library import Library
    from rag_agent.retrieval.search import LocalIndex

    docs = Library().documents()
    pairs = build_pairs(docs)
    try:
        train, test = split_pairs(pairs, args.holdout, args.seed)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"{len(pairs)} questions from {len({p.entry for p in pairs})} entries | "
          f"{len(train)} for training | {len(test)} held out for testing")
    if args.dry_run:
        for pair in pairs:
            print(("test  " if pair in test else "train ") + pair.query)
        return 0
    # BGE-M3 is the reference every model must match, so it is always needed.
    if not bge_ready():
        print("Install requirements-bge.txt and run download_model.py --model bge-m3 first.", file=sys.stderr)
        return 1
    if args.base == QWEN_MODEL and not qwen_ready():
        print("Run download_model.py --model qwen3-embedding first.", file=sys.stderr)
        return 1

    chunks = split_docs(docs)
    # Always compare with BGE-M3. A BGE-only run needn't load the much larger Qwen model.
    bases = [base for base in installed_bases() if args.base == "all" or base.name in (BGE_MODEL, args.base)]
    keyword = LocalIndex(chunks, "local-tfidf")
    positions = {id(chunk): i for i, chunk in enumerate(chunks)}
    rankers: dict[str, Callable[[str], list[int]]] = {
        "keyword": lambda q: [positions[id(d)] for d, _ in keyword.rank(q, k=len(chunks))],
    }
    models: dict[str, NDArray[np.float32]] = {}
    floors: dict[str, float] = {BGE_MODEL: 0.30}
    choices: dict[str, list[dict[str, Any]]] = {}
    training_loss = {}
    folds = min(FOLDS, len(entry_groups(train)))
    options: list[Option] = []
    for base in bases:
        print(f"\n{base.name}: encoding {len(chunks)} library passages")
        if args.base not in ("all", base.name):
            rankers[base.name] = dense_ranker(chunks, base.passages, base.queries, floor=floors[base.name])
            continue
        print(f"Cross-validating on {folds} folds of the training entries:")
        trials = cross_validate(train, chunks, base, args.seed, args.steps)
        choices[base.name] = trials
        best = max(trials[1:], key=lambda row: (row["validation_mrr"], row["penalty"]))
        weights, losses = fit(train, chunks, base, best["penalty"], args.steps)
        training_loss[base.name] = {"initial": losses[0], "final": losses[-1], "penalty": best["penalty"]}
        print(f"Training loss {losses[0]:.3f} -> {losses[-1]:.3f} with penalty {best['penalty']}")
        models[base.name] = weights
        fitted = f"my-model ({base.name})"
        floors[base.name] = trials[0]["search_floor"]
        floors[fitted] = best["search_floor"]
        rankers[base.name] = dense_ranker(chunks, base.passages, base.queries, floor=floors[base.name])
        rankers[fitted] = dense_ranker(chunks, base.passages, adapted(base.queries, weights), floor=floors[fitted])
        reference = base.name == BGE_MODEL
        options.append(Option(trials[0]["validation_mrr"], True, reference, 0.0, base, None))
        options.append(Option(best["validation_mrr"], False, reference, best["penalty"], base, best["penalty"]))

    # Decide on validation, before looking at held-out scores.
    trained = [o for o in options if o.penalty is not None]
    winner = max(trained if args.force else options, key=lambda o: o.key)
    chosen, penalty = winner.base, winner.penalty
    label = chosen.name if penalty is None else f"my-model ({chosen.name})"
    # Preserve a trained candidate for inspection even when the reference wins.
    if label == BGE_MODEL:
        fallback = max(trained, key=lambda o: o.key)
        chosen, penalty = fallback.base, fallback.penalty
    candidate = chosen.name if penalty is None else f"my-model ({chosen.name})"
    weights = models[chosen.name] if penalty is not None else np.eye(custom.DIMENSIONS, dtype=np.float32)
    floor = floors[candidate]
    held = {name: score_rankings(test, chunks, rank) for name, rank in rankers.items()}
    seen = {name: score_rankings(train, chunks, rank) for name, rank in rankers.items()}
    general = benchmark(bases, models, floors)
    held_rows = {name: per_question(test, chunks, rank) for name, rank in rankers.items()}
    decision = gate(label, held_rows, general, [pair.entry for pair in test], args.seed)
    for row in general.values():
        row.pop("reciprocal_ranks", None)   # per-question lists stay out of the printed tables
    print("\nHeld-out questions (entries never seen in training):")
    table(held)
    print("Training questions (shows how well it fit, not how well it generalizes):")
    table(seen)
    print("General benchmark (fictional documents, checks nothing got worse):")
    table(general)
    print(f"\nChosen on validation: {label}")
    eligible = decision["eligible"]
    print(f"Install check: {decision['reason']}.")
    version = custom.version(weights, chosen.revision)
    details = {
        "format": 3, "version": version, "base": chosen.name, "base_revision": chosen.revision,
        "encoding": custom.encoding(chosen.name),
        "method": "question adapter, contrastive loss on labelled passages" if penalty is not None else "identity",
        "penalty": penalty, "steps": args.steps, "seed": args.seed, "holdout": args.holdout,
        "folds": folds, "split_fingerprint": split_fingerprint(train, test),
        "losses": training_loss, "chosen": label, "candidate": candidate, "eligible": eligible, "gate": decision,
        "min_similarity": floor, "search_floors": floors, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "training_questions": len(train), "test_questions": len(test),
        "held_out": held, "training": seen, "benchmark": general, "bases": choices,
    }
    if args.candidate_dir:
        write_candidate(args.candidate_dir, weights, details)
        save_json(args.candidate_dir / "report.json", {**details, "installed": False})
        print(f"Saved {candidate} in {args.candidate_dir}. Eligible for installation: {eligible}. Active model unchanged.")
        return 0
    if not (eligible or args.force):
        save_json(REPORT, {**details, "installed": False})
        print("Kept the current model. BGE-M3 won validation, or the candidate's gain was not statistically supported.")
        return 2
    install(weights, details)
    save_json(REPORT, {**details, "installed": True, "forced": args.force})
    print(f"\nInstalled your model ({version}, based on {chosen.name}) in {MY_MODEL_DIR}.")
    print("Set EMBEDDING_MODEL=my-model in .env and restart Atlas to search with it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
