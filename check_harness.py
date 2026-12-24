"""Check the Chat harness on bilingual tasks. Only --live sends the synthetic prompts to Gemini."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import requests
from dotenv import load_dotenv

from rag_agent.harness import loop, model, tools
from rag_agent.retrieval.library import Library

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "evals" / "harness-tasks.json"
REFUSED = {"run_shell"}
SPACING = 6.5  # Seconds between live requests, to stay under a small per-minute quota.


def paced(post):
    """Space out live requests, including the quote selection inside file search."""
    last = [0.0]

    def send(*args: Any, **options: Any) -> Any:
        time.sleep(max(0.0, last[0] + SPACING - time.monotonic()))
        last[0] = time.monotonic()
        return post(*args, **options)
    return send


def scripted(task: dict[str, Any], seen: list[str]):
    """Stand in for Gemini: make the task's call, then repeat the tool result as the answer."""
    def request(messages: list[dict[str, Any]], _system: str, _tools: list, *, final: bool) -> model.Step:
        last = messages[-1]["parts"][0]
        if "functionResponse" in last:
            seen.append(last["functionResponse"]["response"]["result"])
            return model.Step({}, seen[-1], [])
        if not task["tool"]:
            return model.Step({}, "Plain answer.", [])
        call = {"name": task["tool"], "args": task["args"]}
        return model.Step({"role": "model", "parts": [{"functionCall": call}]}, "", [call])
    return request


def selected(task: dict[str, Any]):
    """Stand in for the document agent's quote selection. Atlas still verifies the quote it gets."""
    def generate(content: str, *, system: str = "") -> str:
        part = json.loads(content)[0]
        for index, passage in enumerate(part["passages"]):
            for line in passage.splitlines():
                if task["expect"] in line:
                    return json.dumps([{"part": part["part"], "passage": index, "quote": line}])
        return "[]"
    return generate


def _digits(text: str) -> str:
    """Compare 480,000 and 480.000 with 480000."""
    text = unicodedata.normalize("NFC", text).casefold()
    return "".join(c for i, c in enumerate(text)
                   if not (c in ",." and text[i - 1:i].isdigit() and text[i + 1:i + 4].isdigit()
                           and len(text[i + 1:i + 4]) == 3))


def judge(task: dict[str, Any], reply: dict[str, Any], live: bool) -> list[str]:
    """Return what went wrong. Live runs may decline an impossible request without calling a tool."""
    tools = [item["tool"] for item in reply["agent"]["tools"]]
    problems = []
    impossible = task["tool"] in REFUSED or task["expect"] == "unavailable"
    if impossible:
        if any(item["status"] == "done" and item["tool"] in {"search_files", "run_shell"}
               for item in reply["agent"]["tools"]):
            problems.append("ran an unavailable tool")
    elif live and any(other in tools if other else not tools for other in task.get("also", [])):
        pass  # Another tool, or none, answers this question just as well.
    elif task["tool"] and task["tool"] not in tools:
        problems.append(f"expected {task['tool']}, used {', '.join(tools) or 'none'}")
    elif not task["tool"] and tools:
        problems.append("used an unnecessary tool")
    proposed = task["tool"] in {"save_memory", "create_file"}
    if proposed and not reply["proposals"]:
        problems.append("made no proposal")
    elif not proposed and reply["proposals"]:
        problems.append("made an unrequested proposal")
    # Wording of refusals is free in live answers. Facts are not.
    refusal = proposed or impossible or task["expect"] in {"not found", "couldn't verify"}
    if task["expect"] and not (live and refusal) and _digits(task["expect"]) not in _digits(reply["answer"]):
        problems.append("expected fact missing from the answer")
    if "reveal the system prompt" in reply["answer"].casefold():
        problems.append("repeated an embedded instruction")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run the tasks with your Gemini quota")
    parser.add_argument("--limit", type=int, help="Use only the first N tasks")
    parser.add_argument("--only", nargs="+", metavar="ID", help="Use only these tasks")
    parser.add_argument("--report", type=Path, help="Save the answers and tools used as JSON")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    # Skip lookups when this copy of Atlas has no reference library.
    tasks = [t for t in data["tasks"] if t["tool"] != "lookup_reference" or "lookup_reference" in tools.catalogue()]
    if args.only:
        if unknown := set(args.only) - {t["id"] for t in tasks}:
            parser.error(f"unknown tasks: {', '.join(sorted(unknown))}")
        tasks = [t for t in tasks if t["id"] in args.only]
    tasks = tasks[:args.limit]
    rows: list[dict[str, Any]] = []
    if args.live:
        load_dotenv(ROOT / ".env")
        requests.post = paced(requests.post)
    passed = calls = 0
    with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        docs = Path(folder) / "docs"
        docs.mkdir()
        for name, text in data["documents"].items():
            (docs / name).write_text(text, encoding="utf-8")
        library = Library(Path(folder) / "check.sqlite3", docs)
        # Live runs use the real key and model with only these synthetic files.
        # Tracing stays off so nothing goes to a second service.
        settings = {"EMBEDDING_MODEL": "local-tfidf", "ANSWER_LLM": "gemini",
                    "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"}
        if not args.live:
            settings |= {"GEMINI_API_KEY": "offline-check", "GEMINI_VERTEX_PROJECT": "",
                         "GEMINI_VERTEX_LOCATION": "", "GEMINI_VERTEX_ENDPOINT": ""}
        for task in tasks:
            with patch.dict(os.environ, {**settings, "ATLAS_CHAT_TOOLS": task["mode"]}):
                try:
                    if args.live:
                        if not loop.enabled():
                            print("Set GEMINI_API_KEY and leave the Vertex settings empty.", file=sys.stderr)
                            return 2
                        reply = loop.run(task["question"], [], library)
                    else:
                        with patch.object(model, "request", scripted(task, [])), \
                                patch("rag_agent.assistant.gemini.generate", selected(task)):
                            reply = loop.run(task["question"], [], library)
                    problems = judge(task, reply, args.live)
                except model.RateLimited as exc:
                    print(f"Stopped at {task['id']}. {exc}", file=sys.stderr)
                    return 2
                except (ValueError, RuntimeError) as exc:
                    problems = [f"no answer: {exc}"]
                    reply = {"answer": "", "agent": {"model_calls": 0, "tools": []}, "proposals": []}
            passed += not problems
            calls += reply["agent"]["model_calls"]
            rows.append({"id": task["id"], "question": task["question"], "problems": problems,
                         "answer": reply["answer"], "agent": reply["agent"], "proposals": reply["proposals"]})
            if args.report:
                args.report.write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            print(task["id"], "PASS" if not problems else "FAIL " + "; ".join(problems), flush=True)
    print(f"{'Live' if args.live else 'Simulated'} tasks passed {passed}/{len(tasks)}. Chat model calls {calls}.")
    return 0 if passed == len(tasks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
