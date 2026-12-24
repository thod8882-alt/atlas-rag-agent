"""Atlas 2.0 offline experiments. Training never selects new weights implicitly."""
from __future__ import annotations

import argparse
import json
from typing import Any

from rag_agent.retrieval.library import Library
from rag_agent.retrieval.search import LOCAL_MODELS
from rag_agent.ranking.experiments import compare_reranking, exam, train_candidate
from rag_agent.ranking.neural import MODES, RUNS, active_checkpoint, file_for, read_checkpoint, select, selection


def display(report: dict[str, Any]) -> None:
    print(f"\n{report['split'].upper()}  {report['version']}")
    print("Method             Top 1    Recall@4     MRR    Empty unknown    EN     VI")
    for method, s in report["results"].items():
        print(f"{method:15} {s['first_hits']:>3}/{s['answerable']:<4} {s['recall']:>8.3f} "
              f"{s['mrr']:>8.3f}       {s['empty_for_unknown']:>2}/{s['unknown']:<3}     "
              f"{s['by_language']['en']['top1']:>5.1%}  {s['by_language']['vi']['top1']:>5.1%}")
    if "meets_minimum" in report:
        print("Minimum validation checks:", "passed" if report["meets_minimum"] else "failed")
        print("Active model unchanged. Review the report before promotion.")
    print("Run directory:", RUNS / report["version"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train", help="Build a candidate and compare seven retrieval methods.")
    fit.add_argument("--feedback", action="store_true", help="Include approved local corrections.")
    fit.add_argument("--seed", type=int, default=42)
    sub.add_parser("status", help="List active and previous versions.")
    sub.add_parser("promote", help="Activate a candidate after validation.").add_argument("version")
    sub.add_parser("rollback", help="Restore previous weights.")
    check = sub.add_parser("exam", help="Evaluate a frozen version on held-out tests.")
    check.add_argument("version", nargs="?")
    compare = sub.add_parser("rerank", help="Compare retrieval before and after passage reranking.")
    compare.add_argument("--embedding", choices=(*LOCAL_MODELS, *MODES), default="local-tfidf")
    compare.add_argument("--split", choices=("validation", "test"), default="validation")
    sub.add_parser("stress", help="Run bounded local load tests with fictional documents.")
    args = parser.parse_args()
    try:
        if args.command == "train":
            display(train_candidate(library=Library() if args.feedback else None, seed=args.seed))
        elif args.command == "rerank":
            print(json.dumps(compare_reranking(args.embedding, args.split), indent=2))
        elif args.command == "exam":
            candidate = read_checkpoint(file_for(args.version)) if args.version else active_checkpoint()
            display(exam(candidate))
        elif args.command == "promote":
            print("Activated", select(args.version))
        elif args.command == "rollback":
            print("Restored", select("", rollback=True))
        elif args.command == "stress":
            from rag_agent.web.stress import stress
            print(stress())
        else:
            print("Selection:", selection())
            print("Version:", active_checkpoint()["version"])
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
