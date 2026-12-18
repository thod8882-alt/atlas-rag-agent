"""Offline Atlas routing experiments. Training never activates a candidate."""
from __future__ import annotations

import argparse
import json
import sqlite3

from rag_agent.retrieval.library import Library
from rag_agent.ranking import adaptive


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="Train on the demo and save a local candidate.")
    train.add_argument("--feedback", action="store_true", help="Add approved local corrections.")
    train.add_argument("--seed", type=int, default=42)
    sub.add_parser("status", help="Show the active policy and its validation report.")
    sub.add_parser("exam", help="Compare the frozen active policy with fixed routes on held-out data.")
    sub.add_parser("promote", help="Select a version or bundled.").add_argument("version")
    sub.add_parser("rollback", help="Restore the previous policy.")
    sub.add_parser("inspect", help="Print routing estimates and numeric CLS attention.").add_argument(
        "question"
    )
    args = parser.parse_args()
    try:
        if args.command == "train":
            report = adaptive.train_candidate(
                seed=args.seed, library=Library() if args.feedback else None
            )
            if report["eligible"]:
                report["activation"] = f"python lab3.py promote {report['version']}"
        elif args.command == "exam":
            report = adaptive.exam()
        elif args.command == "promote":
            report = {"activated": adaptive.select(args.version)}
        elif args.command == "rollback":
            report = {"restored": adaptive.select()}
        elif args.command == "inspect":
            report = adaptive.inspect(args.question)
        else:
            report = adaptive.status()
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, sqlite3.Error, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
