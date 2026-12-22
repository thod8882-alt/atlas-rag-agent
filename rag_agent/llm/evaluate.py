"""Compare the untuned and tuned local models on the validation file. Runs offline.

    .venv\\Scripts\\python.exe -m rag_agent.llm.evaluate                      # tuned model
    .venv\\Scripts\\python.exe -m rag_agent.llm.evaluate --model output\\models\\local-llm-base

Each validation example is the exact quote-selection request Atlas sends, with the answer
it wants back. No example in output/gemini-tuning/validation.jsonl is used for training.
Writes the scores and every answer to output/local-llm/eval-<model folder>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from rag_agent.config import LOCAL_LLM_DIR, ROOT
from rag_agent.llm import local
from rag_agent.model_release import save_json


def rotate(example: local.Example) -> local.Example:
    """Move the first passage to the end of each list without changing the correct quote."""
    parts, targets = json.loads(example.user), json.loads(example.target)
    counts = {}
    for part in parts:
        texts = part["passages"]
        counts[part["part"]] = len(texts)
        part["passages"] = texts[1:] + texts[:1]
    for target in targets:
        target["passage"] = (target["passage"] - 1) % counts[target["part"]]
    return local.Example(example.system, json.dumps(parts, ensure_ascii=False), json.dumps(targets, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=LOCAL_LLM_DIR)
    parser.add_argument("--data", type=Path, default=ROOT / "output" / "gemini-tuning" / "validation.jsonl")
    parser.add_argument("--threads", type=int, default=local.THREADS)
    parser.add_argument("--rotate", action="store_true", help="move each first passage to the end to test position bias")
    parser.add_argument("--report", type=Path, help="write results separately from other validation runs")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.report and args.report.resolve() == args.data.resolve():
        parser.error("Choose a report path separate from the validation examples.")
    if not local.ready(args.model):
        raise SystemExit(f"No onnxruntime-genai model in {args.model}. Run finetune_llm.py first.")

    runtime = local.runtime_info(args.model)
    validation_digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    examples = local.read_examples(args.data)
    if args.rotate:
        examples = [rotate(e) for e in examples]
    outputs, seconds = [], []
    local.generate("Reply OK.", "Warm up.", directory=args.model, max_new_tokens=2, threads=args.threads)
    for number, example in enumerate(examples, 1):
        start = time.perf_counter()
        outputs.append(local.generate(example.system, example.user, directory=args.model, threads=args.threads))
        seconds.append(time.perf_counter() - start)
        print(f"{number}/{len(examples)} {seconds[-1]:.1f} s", flush=True)
    scores = local.score(examples, outputs)
    scores["latency_p50_s"] = round(statistics.median(seconds), 2)
    scores["latency_p95_s"] = round(sorted(seconds)[max(0, round(0.95 * len(seconds)) - 1)], 2)
    scores["threads"] = args.threads
    if validation_digest != hashlib.sha256(args.data.read_bytes()).hexdigest():
        raise ValueError("The validation examples changed while scoring.")
    report = {"model": str(args.model), "runtime": runtime, "scores": scores, "rotated": args.rotate,
              "validation_sha256": validation_digest, "answers": [
        {"expected": e.target, "answer": o, "seconds": round(s, 2)}
        for e, o, s in zip(examples, outputs, seconds)]}
    suffix = "-rotated" if args.rotate else ""
    path = args.report or ROOT / "output" / "local-llm" / f"eval-{args.model.name}{suffix}.json"
    save_json(path, report)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
