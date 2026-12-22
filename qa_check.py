"""Score Atlas offline on the independent test set in evals/test-v2.json.

    .venv\\Scripts\\python.exe qa_check.py                     configured search method (EMBEDDING_MODEL)
    .venv\\Scripts\\python.exe qa_check.py --embedding local-bm25
    .venv\\Scripts\\python.exe qa_check.py --no-cross-encoder
    .venv\\Scripts\\python.exe qa_check.py --compare A.json B.json --exclude evals/test-v2-exposed.json

The set is TEST-ONLY: hand-written questions (paraphrases, typos, short queries, Vietnamese,
multi-part, comparisons and unanswerable near misses) that no training, tuning or calibration
step may use. It runs Atlas's real answer pipeline offline: Gemini and the network are blocked
exactly as in evaluate.py. Each gold label is checked against its entry before scoring.
A question is skipped when a required part has no remaining valid alternative.

Reports right source, expected answer, faithfulness (quotes found word for word), declined
unanswerable questions and latency, overall, by category and by whether the gold entry was in
finetune.py's training split. Saved in output/qa/test-v2-report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest import mock

from rag_agent.config import LOCAL_EMBEDDING_MODEL, ROOT
from rag_agent.model_release import save_json
from rag_agent.ranking.evaluation import abstained, faithful, intervals, latency, quotes, refused

TEST_SET = ROOT / "evals" / "test-v2.json"
REPORT = ROOT / "output" / "qa" / "test-v2-report.json"
METRICS = ("answered", "right_source", "faithful", "expected_answer")


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


def load_set(path: Path = TEST_SET) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} has no items.")
    seen = set()
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ValueError("Each test item needs a nonempty string id.")
        categories = item.get("categories", [])
        if not isinstance(categories, list) or not all(isinstance(c, str) and c.strip() for c in categories):
            raise ValueError(f"Item {item['id']} needs a list of category names.")
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            raise ValueError(f"Item {item.get('id')} has no question.")
        if item.get("id") in seen:
            raise ValueError(f"Duplicate id {item.get('id')}.")
        seen.add(item.get("id"))
        if item.get("answerable") is True:
            parts = item.get("parts")
            if not isinstance(parts, list) or not parts or not all(
                    isinstance(p, dict) and isinstance(p.get("any_of"), list) and p["any_of"] for p in parts):
                raise ValueError(f"Answerable item {item['id']} needs parts with any_of.")
            for alt in (alt for p in parts for alt in p["any_of"]):
                if not isinstance(alt, dict) or not all(
                        isinstance(alt.get(k), str) and alt[k].strip() for k in ("source", "entry", "contains")):
                    raise ValueError(f"Item {item['id']} has an alternative without source, entry or contains.")
        elif item.get("answerable") is not False:
            raise ValueError(f"Item {item['id']} must set answerable to true or false.")
        elif item.get("parts", []) != []:
            raise ValueError(f"Unsupported question {item['id']} cannot have an answer label.")
    return items


_HEADING = re.compile(r"(?m)^ {0,3}#{1,6}[ \t]+([^\r\n]+)")


def _contains(text: str, fragment: str) -> bool:
    """Allow short text fragments without matching part of a number, price or time."""
    text, fragment = norm(text), norm(fragment)
    if not fragment or fragment not in text:
        return False
    start = r"(?<![\d+−-])(?<!\d[.,:])" if fragment[0].isdigit() else ""
    end = r"(?!\d|[.,:]\d)" if fragment[-1].isdigit() else ""
    return not (start or end) or re.search(start + re.escape(fragment) + end, text) is not None


def _entry_bodies(text: str, entry: str) -> Iterator[str]:
    """Match an entire rendered heading and stop at the next heading."""
    sections = _HEADING.split(text)
    if len(sections) == 1:
        # Older plain-text guides use a label in the same paragraph as the fact.
        for paragraph in re.split(r"\r?\n[ \t]*\r?\n", text):
            if _contains(paragraph, entry):
                yield paragraph
        return
    key = norm(entry)
    for heading, body in zip(sections[1::2], sections[2::2]):
        name = norm(heading)
        if key == name:
            yield body
        elif item := re.fullmatch(r"https://www\.wikidata\.org/wiki/(q\d+)", name):
            # The feed renders an item URL above one or two "label — description" lines.
            if key == item[1] or any(key == norm(line.partition(" — ")[0])
                                      for line in body.splitlines() if " — " in line):
                yield body


def _label_in(alt: dict[str, str], text: str, quote: str | None = None) -> bool:
    if quote is not None and not _contains(quote, alt["contains"]):
        return False
    return any(_contains(body, alt["contains"]) and (quote is None or _contains(body, quote))
               for body in _entry_bodies(text, alt["entry"]))


def stale_labels(items: list[dict[str, Any]], texts: dict[str, str]) -> dict[str, list[str]]:
    """Map item id to the labels whose source, heading or text is no longer in the library.

    An item is only unusable when every alternative of some part is stale."""
    stale: dict[str, list[str]] = {}
    for item in items:
        for part in item.get("parts", []):
            for alt in part["any_of"]:
                if not _label_in(alt, texts.get(alt["source"], "")):
                    stale.setdefault(item["id"], []).append(f"{alt['source']}#{alt['entry']}: {alt['contains']}")
    return stale


def usable(item: dict[str, Any], texts: dict[str, str]) -> bool:
    if not item["answerable"]:
        return True
    return all(any(_label_in(alt, texts.get(alt["source"], "")) for alt in part["any_of"])
               for part in item["parts"])


def part_met(part: dict[str, Any], found: list[tuple[str, list[str]]], texts: dict[str, str],
             excerpts: dict[str, list[str]] | None = None) -> bool:
    """Require the full quote in the labeled entry, even when several entries share a file."""
    for quote, refs in found:
        for alt in part["any_of"]:
            source = alt["source"]
            if source not in refs or not _label_in(alt, texts.get(source, ""), quote):
                continue
            # Identical short FAQ answers can occur under different headings.
            # Use the selected excerpt when it carries that extra context.
            selected = [s for s in (excerpts or {}).get(source, []) if _contains(s, quote)]
            if not selected or any(not _HEADING.search(s) or _label_in(alt, s, quote) for s in selected):
                return True
    return False


def score_answerable(item: dict[str, Any], result: dict[str, Any], texts: dict[str, str]) -> dict[str, bool]:
    answered = not abstained(result)
    sources = list(result.get("sources") or [])
    grounded = faithful(result.get("answer", ""), sources, texts) if answered else None
    found = (quotes(result.get("answer", ""), sources) or []) if answered else []
    return {
        "answered": answered,
        "right_source": answered and all(any(alt["source"] in sources for alt in part["any_of"])
                                         for part in item["parts"]),
        "faithful": grounded is True,
        "unreadable": answered and grounded is None,
        # Expected answer only counts in a faithful answer, as in evaluate.py.
        "expected_answer": grounded is True and all(
            part_met(part, found, texts, result.get("excerpts")) for part in item["parts"]),
    }


def split_of(item: dict[str, Any], train: set[str], held: set[str]) -> str:
    """Whether finetune.py's training split contains any gold entry of this item."""
    entries = {f"{alt['source']}#{alt['entry']}" for part in item.get("parts", []) for alt in part["any_of"]}
    if entries & train:
        return "entry-in-training-split"
    if entries & held:
        return "entry-held-out"
    return "entry-never-trained"


def rate(rows: list[dict[str, Any]], key: str, where: str | None = None) -> float | None:
    pool = [row for row in rows if where is None or row[where]]
    return round(sum(bool(row[key]) for row in pool) / len(pool), 4) if pool else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if row["answerable"]]
    negatives = [row for row in rows if not row["answerable"]]
    summary: dict[str, Any] = {"answerable": len(answerable), "unanswerable": len(negatives)}
    for key in METRICS:
        summary[key] = rate(answerable, key) if key != "faithful" else rate(answerable, key, where="answered")
    summary["declined_unanswerable"] = rate(negatives, "declined")
    summary["fallbacks"] = sum(row.get("mode") == "fallback" for row in rows)
    summary["errors"] = sum("error" in row for row in rows)
    summary.update(latency([row["ms"] for row in rows]))
    return summary


def question_intervals(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Wilson intervals per question. Multiple source alternatives need not share an entry."""
    positives = [row for row in rows if row["answerable"]]
    ordinary = [{k: row[k] for k in METRICS if k != "faithful"} for row in positives]
    cited = [{"faithful": row["faithful"]} for row in positives if row["answered"]]
    unsupported = [{"declined_unanswerable": row["declined"]} for row in rows if not row["answerable"]]
    return {**intervals(ordinary), **intervals(cited), **intervals(unsupported)}


def breakdown(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for label in (row[field] if isinstance(row[field], list) else [row[field]]):
            groups[label].append(row)
    return {label: {"questions": len(group), **{k: v for k, v in summarize(group).items()
                                                  if k not in ("p50_ms", "p95_ms")}}
            for label, group in sorted(groups.items())}


PAIRED = (("expected_answer", True), ("right_source", True), ("answered", True), ("declined", False))


def exposed_ids(path: Path) -> set[str]:
    """IDs to set aside: a JSON list, or groups like {"name": {"ids": [...]}} (evals/test-v2-exposed.json)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    groups = data.values() if isinstance(data, dict) else [{"ids": data}]
    ids = {i for g in groups if isinstance(g, dict) for i in g.get("ids", [])}
    if not ids or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"{path} lists no question ids.")
    return ids


def compare_reports(first: dict[str, Any], second: dict[str, Any],
                    exclude: set[str] | frozenset[str] = frozenset()) -> dict[str, Any]:
    """Pair two reports by question id; no inference. stats.compare gives McNemar p and a paired interval."""
    from rag_agent.ranking.stats import compare

    if first.get("test_set_sha256") != second.get("test_set_sha256"):
        raise ValueError("The two reports scored different test sets.")
    a = {r["id"]: r for r in first["rows"] if r["id"] not in exclude}
    b = {r["id"]: r for r in second["rows"] if r["id"] not in exclude}
    shared = [i for i in a if i in b]
    out: dict[str, Any] = {"questions": len(shared), "excluded": len(exclude), "metrics": {}}
    for key, answerable in PAIRED:
        ids = [i for i in shared if a[i]["answerable"] is answerable]
        if not ids:
            continue
        x = [int(bool(a[i].get(key))) for i in ids]
        y = [int(bool(b[i].get(key))) for i in ids]
        out["metrics"][key] = {
            "questions": len(ids), "first": round(sum(x) / len(ids), 4), "second": round(sum(y) / len(ids), 4),
            **compare(x, y).as_dict(),
            "only_first": [i for i, p, q in zip(ids, x, y) if p > q],
            "only_second": [i for i, p, q in zip(ids, x, y) if q > p]}
    return out


def run(args: argparse.Namespace, stack: ExitStack) -> int:
    from evaluate import local_run_info, prepare_reranker
    from rag_agent.assistant.coordinator import respond
    from rag_agent.ranking.finetuning import build_pairs, bundled_documents, split_fingerprint, split_pairs
    from rag_agent.retrieval import cross_encoder, reranking
    from rag_agent.retrieval.indexing import build_vector_store, split_docs
    from rag_agent.retrieval.library import Library

    if args.set.resolve() == args.report.resolve():
        raise ValueError("Choose a report path separate from the test set.")
    if args.local_llm:
        from rag_agent.llm import local
        if not local.ready():
            raise ValueError("Install requirements-local-llm.txt and export Qwen with finetune_llm.py.")
    items = load_set(args.set)
    docs = bundled_documents() if args.bundled_only else Library().documents()
    texts = {str(doc.metadata["source"]): doc.page_content for doc in docs}
    stale = stale_labels(items, texts)
    skipped = [item["id"] for item in items if not usable(item, texts)]
    train, held = split_pairs(build_pairs(docs), args.holdout, args.seed)
    fingerprint = split_fingerprint(train, held)
    local_run = local_run_info(held, extra_questions=tuple(i["question"] for i in items)) if args.local_llm else None
    train_entries, held_entries = {p.entry for p in train}, {p.entry for p in held}
    method = args.embedding or os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    os.environ["EMBEDDING_MODEL"] = method
    revision = prepare_reranker(stack, method, fingerprint, args.calibration, disabled=args.no_cross_encoder)
    store = build_vector_store(split_docs(docs), model=method)
    print(f"{len(items)} questions ({sum(not i['answerable'] for i in items)} unanswerable) | method {method} | "
          f"cross-encoder {'on' if cross_encoder.enabled() else 'off'} | {len(skipped)} skipped as stale")

    rows: list[dict[str, Any]] = []
    for item in items:
        if item["id"] in skipped:
            continue
        start = time.perf_counter()
        try:
            result = respond(store, item["question"], offline=not args.local_llm, include_excerpts=True)
        except (ValueError, RuntimeError) as exc:
            result = {"answer": "", "sources": [], "error": str(exc)}
        ms = (time.perf_counter() - start) * 1000
        row: dict[str, Any] = {"id": item["id"], "question": item["question"], "answerable": item["answerable"],
                               "categories": item.get("categories", []), "ms": round(ms, 1), "mode": result.get("mode"),
                               "split": split_of(item, train_entries, held_entries) if item["answerable"] else "n/a",
                               "got_sources": result.get("sources", []), "answer": str(result.get("answer", ""))[:400]}
        if "error" in result:
            row["error"] = result["error"]
        if item["answerable"]:
            row.update(score_answerable(item, result, texts))
            ok = row["right_source"] and row["faithful"] and row["expected_answer"]
        else:
            row["declined"] = refused(result)
            ok = row["declined"]
        row["ok"] = bool(ok)
        rows.append(row)
        print(f"  {'ok  ' if ok else 'FAIL'} {item['id']:<26} {ms:7.0f} ms")

    summary = summarize(rows)
    print("\nAnswerable: answered {answered:.1%} | right source {right_source:.1%} | faithful {faithful:.1%} | "
          "expected answer {expected_answer:.1%}".format(**{k: summary[k] or 0.0 for k in METRICS}))
    print(f"Unanswerable: declined {summary['declined_unanswerable'] or 0.0:.1%} | "
          f"latency p50 {summary['p50_ms']:.0f} ms, p95 {summary['p95_ms']:.0f} ms")
    report = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_set": str(args.set.relative_to(ROOT) if args.set.is_relative_to(ROOT) else args.set),
        "test_set_sha256": hashlib.sha256(args.set.read_bytes()).hexdigest(),
        "bundled_only": args.bundled_only, "documents": len(docs),
        "split_fingerprint": fingerprint, "reranker_revision": revision,
        "selector": "local-llm" if args.local_llm else "extractive", "local_run": local_run,
        "method": method, "reranking": reranking.enabled(), "cross_encoder": cross_encoder.enabled(),
        "threshold": cross_encoder.threshold() if cross_encoder.enabled() else None,
        "summary": summary, "intervals": question_intervals(rows), "by_category": breakdown(rows, "categories"),
        "by_split": breakdown([r for r in rows if r["answerable"]], "split"),
        "stale_labels": stale, "skipped_stale": skipped,
        "failures": [row for row in rows if not row["ok"]], "rows": rows,
    }
    save_json(args.report, report)
    print(f"{len(report['failures'])} failures, {summary['errors']} execution errors, "
          f"{summary['fallbacks']} fallbacks. Report: {args.report}")
    if not rows:
        print("No usable questions. Review the stale labels in the report.", file=sys.stderr)
        return 1
    return 1 if summary["errors"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, default=TEST_SET, help="test set JSON")
    parser.add_argument("--report", type=Path, default=REPORT, help="path for this run's JSON report")
    parser.add_argument("--embedding", help="search method (default: EMBEDDING_MODEL)")
    parser.add_argument("--local-llm", action="store_true", help="select quotes with the local Qwen model offline")
    parser.add_argument("--bundled-only", action="store_true", help="use only the five bundled Atlas guides")
    cross = parser.add_mutually_exclusive_group()
    cross.add_argument("--no-cross-encoder", action="store_true", help="score without the cross-encoder")
    cross.add_argument("--calibration", type=Path, help="score a matching trial threshold without installing it")
    parser.add_argument("--seed", type=int, default=42, help="finetune.py split seed, for the split breakdown")
    parser.add_argument("--holdout", type=float, default=0.25, help="finetune.py held-out share")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("FIRST", "SECOND"),
                        help="pair two saved reports by id (McNemar, paired interval); runs nothing")
    parser.add_argument("--exclude", type=Path, help="with --compare: ids to set aside, e.g. evals/test-v2-exposed.json")
    args = parser.parse_args(argv)

    if args.compare:
        try:
            first, second = (json.loads(p.read_text(encoding="utf-8")) for p in args.compare)
            result = compare_reports(first, second, exposed_ids(args.exclude) if args.exclude else set())
        except (ValueError, OSError, KeyError) as exc:
            print(exc, file=sys.stderr)
            return 1
        print(f"{result['questions']} paired questions ({result['excluded']} ids set aside)")
        for key, m in result["metrics"].items():
            d = m["difference"]
            print(f"  {key:<16} n={m['questions']:<3} {m['first']:.1%} -> {m['second']:.1%}  "
                  f"diff {d['estimate']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]  "
                  f"McNemar p={m['mcnemar_p']}  {m['decision']}")
        return 0

    from dotenv import load_dotenv
    from evaluate import offline_guard

    with ExitStack() as stack:
        stack.enter_context(mock.patch.dict(os.environ))
        load_dotenv(ROOT / ".env")
        if args.no_cross_encoder:
            os.environ["ATLAS_CROSS_ENCODER"] = "false"
        if args.local_llm:
            os.environ["ANSWER_LLM"] = "local"
        for guard in offline_guard(local_llm=args.local_llm):
            stack.enter_context(guard)
        try:
            return run(args, stack)
        except (ValueError, OSError, RuntimeError) as exc:
            print(exc, file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
