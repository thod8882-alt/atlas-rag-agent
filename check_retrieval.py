"""Train a separate BGE-M3 candidate on the bundled Atlas guide and evaluate unseen questions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from langchain_core.documents import Document

from finetune import adapted, fit, installed_bases, table
from rag_agent.config import ROOT
from rag_agent.ranking.finetuning import (
    Pair, build_pairs, bundled_documents, dense_ranker, entry_groups, gold_chunks, score_rankings, split_fingerprint,
)
from rag_agent.ranking.ranker import save_json
from rag_agent.retrieval.indexing import split_docs

PENALTY = 0.1
STEPS = 150


def training_pairs(pairs: list[Pair], test: list[Pair]) -> list[Pair]:
    """Withhold entire connected groups, including aliases shared with another entry."""
    held = {p.entry for p in test}
    excluded = {entry for group in entry_groups(pairs + test) if group & held for entry in group}
    return [pair for pair in pairs if pair.entry not in excluded]


def dataset() -> tuple[list[Document], list[Pair], list[Pair]]:
    """Use only bundled guides. Exclude every challenge entry and its aliases from training."""
    docs = bundled_documents()
    chunks = split_docs(docs)
    test = []
    tests = ROOT / "tests" / "fixtures" / "retrieval_challenge.json"
    for case in json.loads(tests.read_text(encoding="utf-8")):
        source = "Atlas/" + case["source"]
        matches = [c for c in chunks if c.metadata["source"] == source and case["anchor"] in c.page_content]
        if len(matches) != 1:
            raise ValueError(f"Expected one indexed answer for {case['question']}")
        chunk = matches[0]
        entry = chunk.metadata.get("entry", source + "#")
        heading = entry.removeprefix(source + "#")
        test.append(Pair(case["question"], heading, case["anchor"], entry))
    train = training_pairs(build_pairs(docs), test)
    if not train or not test or any(not gold_chunks(p, chunks) for p in train + test):
        raise ValueError("Check for missing training or challenge labels.")
    return chunks, train, test


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output" / "retrieval-check",
                        help="Save the challenge weights and report in this folder")
    folder = parser.parse_args(argv).output_dir
    chunks, train, test = dataset()
    base = installed_bases()[0]
    print(f"{base.name}, {len(chunks)} passages, {len(train)} training and {len(test)} test questions", flush=True)
    # Fixed settings chosen before scoring. Never change the active Atlas adapter here.
    weights, losses = fit(train, chunks, base, penalty=PENALTY, steps=STEPS)
    results = {}
    for name, encoder in [("base", base.queries), ("adapted", adapted(base.queries, weights))]:
        rank = dense_ranker(chunks, base.passages, encoder)
        results[name] = score_rankings(test, chunks, rank)
    table(results)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "candidate.npz", weights=weights)
    report = {"base": base.name, "revision": base.revision, "training_questions": len(train),
              "penalty": PENALTY, "steps": STEPS, "split_fingerprint": split_fingerprint(train, test),
              "initial_loss": losses[0], "final_loss": losses[-1], "challenge": results}
    save_json(folder / "report.json", report)


if __name__ == "__main__":
    main()
