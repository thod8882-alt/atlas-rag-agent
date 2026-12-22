"""Check the bilingual Atlas reasoning set. Only --live sends the synthetic prompts to Gemini."""
import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from rag_agent.assistant import chat

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "tests" / "fixtures" / "chat_reasoning.json"


def questions() -> list[dict[str, str]]:
    rows = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty question list.")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(field), str) or not row[field].strip()
            for field in ("id", "question", "answer")
        ):
            raise ValueError("Missing question fields.")
        if row["id"] in ids:
            raise ValueError("Duplicate question ID.")
        ids.add(row["id"])
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run selected prompts using your Gemini quota")
    parser.add_argument("--limit", type=int, help="Use only the first N prompts")
    parser.add_argument("--effort", choices=("default", "medium"), default="medium")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        rows = questions()
    except (OSError, ValueError):
        parser.error("Check the reasoning fixture for invalid JSON, missing fields or duplicate IDs.")
    selected = rows[:args.limit]
    print(f"Validated {len(rows)} questions. Selected {len(selected)} with {args.effort} effort.")
    if not args.live:
        print("Offline check only. Use --live to score answers.")
        return 0

    load_dotenv(ROOT / ".env")
    os.environ["GEMINI_THINKING_LEVEL"] = args.effort
    correct = 0
    for row in selected:
        try:
            reply = chat.general_reply(row["question"], [])
        except (ValueError, RuntimeError):
            print(f"Stopped at {row['id']}. Check Gemini configuration and quota.", file=sys.stderr)
            return 2
        match = reply["answer"].strip() == row["answer"].strip()
        correct += match
        print(row["id"], "PASS" if match else "FAIL", flush=True)
    print(f"Exact matches {correct}/{len(selected)}")
    return 0 if correct == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
