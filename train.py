"""Train Atlas's local search weights and compare them on held-out questions."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from rag_agent.config import MODEL_REVISION, RANKER_PATH, ROOT, TOP_K, TRAINING_DIR
from rag_agent.retrieval.search import TRAINING_MODES, LocalIndex
from rag_agent.ranking.ranker import FEATURES, FORMAT, save_json
from rag_agent.ranking.training import evaluate_index, load_dataset, train_weights

REPORT = ROOT / "output" / "ranking-metrics.json"


def train(
    dataset: Path, *, steps: int = 400, learning_rate: float = 0.5, l2: float = 0.01,
    weights_path: Path = RANKER_PATH, report_path: Path = REPORT,
) -> dict[str, Any]:
    if steps < 1:
        raise ValueError("Choose at least one training step.")
    data = load_dataset(dataset)
    settings = {"steps": steps, "learning_rate": learning_rate, "l2": l2}
    print(f"{len(data.docs)} documents | {len(data.train)} training questions | {len(data.test)} held out")
    weights, losses = train_weights(data.docs, data.train, steps=steps, learning_rate=learning_rate, l2=l2)
    if not np.isfinite(weights).all() or not np.isfinite(losses).all() or losses[-1] >= losses[0]:
        raise ValueError("Training did not lower the loss. Check the examples and learning rate.")
    print(f"Regularized training loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    print("Learned weights", ", ".join(f"{name}={w:.4f}" for name, w in zip(FEATURES, weights, strict=True)))
    model = {
        "format": FORMAT, "model_revision": MODEL_REVISION, "features": list(FEATURES),
        "weights": weights.tolist(), "training_questions": len(data.train), "settings": settings,
    }
    results: dict[str, Any] = {}
    print(f"\n{'Method':<18} {'Top 1':>7} {'P@'+str(TOP_K):>8} {'R@'+str(TOP_K):>8} {'MRR':>8}  Empty on unknown")
    for name in TRAINING_MODES:
        index = LocalIndex(data.docs, name, weights=weights if name == "local-trained" else None)
        scores = evaluate_index(index, data.test, TOP_K)
        results[name] = scores
        hit_rate = f"{scores['first_hits']}/{scores['answerable']}"
        print(f"{name:<18} {hit_rate:>7} {scores['precision_at_k']:>8.3f} "
              f"{scores['recall_at_k']:>8.3f} {scores['mrr']:>8.3f}  "
              f"{scores['empty_for_no_answer']}/{scores['no_answer']}")
    report = {
        "model": model, "documents": len(data.docs), "test_questions": len(data.test),
        "k": TOP_K, "loss_curve": losses, "results": results,
    }
    save_json(report_path, report)
    save_json(weights_path, model)
    print("\nWeights saved to", weights_path)
    print("Test results saved to", report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=TRAINING_DIR / "atlas.json",
                        help="Labelled JSON dataset. Training replaces the current search weights.")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.5)
    parser.add_argument("--l2", type=float, default=0.01)
    args = parser.parse_args()
    try:
        train(args.dataset, steps=args.steps, learning_rate=args.learning_rate, l2=args.l2)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
