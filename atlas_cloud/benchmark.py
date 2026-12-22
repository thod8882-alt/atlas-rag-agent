"""Local, synthetic end-to-end reference. Run with python -m atlas_cloud.benchmark."""

import argparse
import hashlib
import json
import math
import os
import secrets
import statistics
import tempfile
from unittest.mock import patch
from contextlib import nullcontext
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from rag_agent.model_release import save_json

from .app import create_app
from . import inference
from .inference import retrieve

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "evals/cloud-pilot.json"


def parse_fixture(fixture):
    if "cases" in fixture:
        questions = [(item["question"], item["source"], item["evidence"]) for item in fixture["cases"]]
        langs = [item["lang"] for item in fixture["cases"]]
    else:
        questions = fixture["questions"]
        langs = ["en"] * len(questions)
    seen = set()
    for question, source, expected in questions:
        key = " ".join(question.casefold().split())
        if not key or key in seen:
            raise ValueError("Empty or duplicate question")
        seen.add(key)
        if source is None and expected is None:
            continue
        if not source or not expected or expected not in fixture["documents"].get(source, ""):
            raise ValueError("Missing or invalid labelled evidence")
    return questions, langs


def rates(k, n):
    return {"count": k, "total": n, "rate": round(k / n, 4) if n else None}


def scores_by_language(questions, langs, passed):
    scores = {}
    for lang in sorted(set(langs)):
        rows = [
            (source, ok)
            for (_, source, _), label, ok in zip(questions, langs, passed, strict=True)
            if label == lang
        ]
        positives = [ok for source, ok in rows if source]
        negatives = [ok for source, ok in rows if not source]
        scores[lang] = {
            "expected": rates(sum(positives), len(positives)),
            "refused": rates(sum(negatives), len(negatives)),
        }
    return scores


def benchmark(path: Path, workers=2, *, fixture_path=FIXTURE, provider="extractive"):
    raw = fixture_path.read_bytes()
    fixture = json.loads(raw)
    questions, langs = parse_fixture(fixture)
    app = create_app(path)
    password = secrets.token_urlsafe(22)
    documents = fixture["documents"]
    inputs = [{"name": k, "body": v} for k, v in documents.items()]

    def login(c, email, bootstrap=False):
        response = c.post(
            "/v1/bootstrap" if bootstrap else "/v1/login", json={"email": email, "password": password}
        )
        response.raise_for_status()
        c.headers["X-CSRF-Token"] = response.json()["csrf"]

    def client():
        return TestClient(app, base_url="http://localhost")

    with client() as c:
        login(c, "owner@example.com", True)
        c.post(
            "/v1/owner/orgs", json={"email": "admin@example.com", "name": "Fixture", "password": password}
        ).raise_for_status()
        login(c, "admin@example.com")
        for i in range(workers):
            c.post(
                "/v1/team", json={"email": f"tester{i}@example.com", "password": password}
            ).raise_for_status()
        for name, body in documents.items():
            c.post("/v1/documents", files={"file": (name, body, "text/plain")}).raise_for_status()
        results = []
        timings = []
        n_pos = n_neg = hits = recall = answered = grounded = correct = refused = 0
        for question, source, match in questions:
            ranked = retrieve(question, inputs, 4000)
            start = time.perf_counter()
            reply = c.post("/v1/ask", json={"question": question, "provider": provider})
            timings.append(1000 * (time.perf_counter() - start))
            reply.raise_for_status()
            data = reply.json()
            if source:
                n_pos += 1
                hits += bool(ranked and ranked[0].source == source)
                recall += any(p.source == source for p in ranked[:4])
                ok = source in data["sources"] and any(
                    block.endswith(" (" + source + ")") and match in block[: -(len(source) + 3)]
                    for block in data["answer"].split("\n\n")
                )
                correct += ok
            else:
                n_neg += 1
                ok = data["refused"]
                refused += ok
            if not data["refused"]:
                answered += 1
                grounded += bool(data["sources"]) and all(
                    any(
                        block.endswith(" (" + s + ")") and block[: -(len(s) + 3)] in documents[s]
                        for s in data["sources"]
                    )
                    for block in data["answer"].split("\n\n")
                )
            results.append(bool(ok))
        tasks = []
        for workflow, question, expected in fixture.get("agents", []):
            created = c.post("/v1/agents", json={"name": workflow, "workflow": workflow})
            created.raise_for_status()
            answer = c.post(
                "/v1/ask", json=dict(agent_id=created.json()["id"], question=question, provider=provider)
            )
            answer.raise_for_status()
            data = answer.json()
            tasks.append(
                all(s in data["sources"] for s in expected)
                if isinstance(expected, list)
                else expected in data["answer"]
            )

    from threading import Barrier

    barrier = Barrier(workers, timeout=30)

    def load(i):
        with client() as c:
            login(c, f"tester{i}@example.com")
            barrier.wait()
            attempts = []
            for question, _, _ in questions[:6]:
                start = time.perf_counter()
                response = c.post("/v1/ask", json={"question": question, "provider": provider})
                attempts.append((response.status_code, 1000 * (time.perf_counter() - start)))
            return attempts

    with ThreadPoolExecutor(max_workers=workers) as pool:
        attempts = [row for batch in pool.map(load, range(workers)) for row in batch]

    def latency(values):
        return {
            "p50": round(statistics.median(values), 1),
            "p95": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 1),
        }

    return {
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "created": int(time.time()),
        "mode": provider,
        "embedding": os.getenv("ATLAS_CLOUD_EMBEDDING", "local-tfidf"),
        "precision_at_1": rates(hits, n_pos),
        "recall_at_4": rates(recall, n_pos),
        "expected": rates(correct, n_pos),
        "by_language": scores_by_language(questions, langs, results),
        "verbatim_attribution": rates(grounded, answered),
        "unsupported_answer_proxy": rates(n_neg - refused, n_neg),
        "agent_success": rates(sum(tasks), len(tasks)),
        "missed_question_numbers": [i for i, ok in enumerate(results, 1) if not ok],
        "missed_workflows": [
            row[0] for row, passed in zip(fixture.get("agents", []), tasks, strict=True) if not passed
        ],
        "latency_ms": latency(timings),
        "concurrency": {
            "users": workers,
            "attempts": len(attempts),
            "errors": rates(sum(code >= 400 for code, _ in attempts), len(attempts)),
            "http_timeouts": rates(sum(code in (408, 504) for code, _ in attempts), len(attempts)),
            "latency_ms": latency([ms for _, ms in attempts]),
        },
        "time_to_first_token_ms": None,
        "tokens_per_second": None,
        "gpu_memory_bytes": None,
        "cost_per_success_vnd": None,
        "limitations": "Synthetic development fixture, in-process HTTP. CPU extraction generates no tokens. No paid cost data.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=2)
    selections = parser.add_mutually_exclusive_group()
    selections.add_argument("--holdout", action="store_true", help="use the separate bilingual fixture")
    selections.add_argument(
        "--confirmation", action="store_true", help="confirm frozen profiles with new documents"
    )
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--strict", action="store_true", help="evaluate the rejected lexical experiment")
    variants.add_argument("--reranker", action="store_true", help="evaluate the installed local BGE reranker")
    args = parser.parse_args()
    provider = "strict" if args.strict else ("reranker" if args.reranker else "extractive")
    if args.reranker and not inference.cross_encoder.enabled():
        parser.error("Install local reranker assets and runtime first.")
    experimental = (
        patch.object(inference, "available", return_value=["strict"]) if args.strict else nullcontext()
    )
    fixture_path = FIXTURE.with_name("cloud-holdout.json") if args.holdout else FIXTURE
    if args.confirmation:
        fixture_path = FIXTURE.with_name("cloud-confirmation.json")
    with experimental, tempfile.TemporaryDirectory() as folder:
        report = benchmark(
            Path(folder) / "pilot.db", args.workers, fixture_path=fixture_path, provider=provider
        )
    print(json.dumps(report, indent=2))
    filename = "confirmation" if args.confirmation else "holdout" if args.holdout else "benchmark"
    if args.strict:
        filename += "-strict"
    if args.reranker:
        report["reranker_revision"] = inference.cross_encoder.model_revision()
        report["threshold"] = inference.cross_encoder.threshold()
        filename += "-reranker"
        if os.getenv("ATLAS_CROSS_ENCODER_DIR", "").strip():
            filename += "-" + report["reranker_revision"][:12]
    save_json(ROOT / "output/cloud" / (filename + ".json"), report)
