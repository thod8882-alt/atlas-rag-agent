"""A fixed, offline workload for the local index and an isolated in-process API."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_agent.config import ROOT
from rag_agent.retrieval.indexing import build_vector_store
from rag_agent.retrieval.library import Library
from rag_agent.ranking.ranker import save_json
from rag_agent.web import server

WORKERS = 4
DOCUMENTS = 32


def _measure(count: int, operation: Callable[[int], bool]) -> dict[str, int | float]:
    """Time each call separately and measure throughput across all workers."""

    def timed(i: int) -> tuple[float, bool]:
        start = perf_counter()
        ok = operation(i)
        return (perf_counter() - start) * 1000, ok

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(timed, range(count)))
    elapsed = perf_counter() - start
    times = sorted(ms for ms, _ in results)
    return {
        "requests": count,
        "failures": sum(not ok for _, ok in results),
        "p50_ms": round(times[ceil(0.50 * count) - 1], 3),
        "p95_ms": round(times[ceil(0.95 * count) - 1], 3),
        "requests_per_second": round(count / max(elapsed, 1e-9), 1),
    }


def _write_checks(client: TestClient) -> dict[str, bool]:
    """Exercise write guards with a fake answer and a two-request test limit."""
    headers = {"X-CSRF-Token": client.get("/api/state").json()["csrf"]}
    files = {"file": ("duplicate.md", b"Synthetic duplicate check")}
    upload = client.post("/api/documents", files=files, headers=headers)
    duplicate = client.post("/api/documents", files=files, headers=headers)
    prompt = {"question": "Synthetic test", "source": "local", "chat_id": None}
    started, release = Event(), Event()

    def fake_answer(*args: object, **kwargs: object) -> dict[str, Any]:
        started.set()
        if not release.wait(timeout=5):
            raise TimeoutError("The synthetic write did not finish in time.")
        return {"chat_id": "demo", "answer": "Mock", "sources": [], "elapsed": 0, "mode": "direct"}

    with (
        patch.object(server, "answer_question", side_effect=fake_answer) as answer,
        patch.object(server, "ASKS_PER_MINUTE", 2),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        first = pool.submit(client.post, "/api/ask", json=prompt, headers=headers)
        try:
            if not started.wait(timeout=5):
                raise RuntimeError("The synthetic question did not start.")
            busy = client.post("/api/documents", files=files, headers=headers)
            health = client.get("/health")
        finally:
            release.set()
        first_status = first.result().status_code
        second = client.post("/api/ask", json=prompt, headers=headers)
        limited = client.post("/api/ask", json=prompt, headers=headers)
        return {
            "duplicate_rejected": upload.status_code == 200 and duplicate.status_code == 400,
            "write_blocked_during_answer": busy.status_code == 409,
            "health_while_busy": health.status_code == 200,
            "rate_limit": first_status == second.status_code == 200
            and limited.status_code == 429
            and answer.call_count == 2,
        }


def _run(folder: Path) -> dict[str, Any]:
    library = Library(folder / "synthetic.sqlite3", folder)
    for i in range(DOCUMENTS):
        library.upload(f"sample{i}.md", f"Synthetic lookup token beacon{i}".encode())
    index = build_vector_store(library.documents(), model="local-tfidf")

    def search(i: int) -> bool:
        n = i % DOCUMENTS
        hits = index.similarity_search(f"beacon{n}", k=1)
        return len(hits) == 1 and hits[0].metadata["source"] == f"sample{n}.md"

    lookups = _measure(128, search)
    # Use an empty configuration for this in-memory client. No listener or credentials.
    with (
        patch.object(server, "os", SimpleNamespace(getenv=dict[str, str]().get)),
        patch.object(server, "trained_ready", return_value=False),
        patch("rag_agent.ranking.neural.readiness", return_value=(False, False)),
        TestClient(server.create_app(library), base_url="http://localhost") as client,
    ):

        def state(i: int) -> bool:
            response = client.get("/api/state")
            return response.status_code == 200 and len(response.json()["documents"]) == DOCUMENTS

        health = _measure(24, lambda i: client.get("/health").status_code == 200)
        states = _measure(24, state)
        checks = _write_checks(client)
    return {
        "ok": all(checks.values()) and not any(m["failures"] for m in (lookups, health, states)),
        "scope": "Synthetic local-tfidf and in-process API with mocked answers",
        "workers": WORKERS,
        "documents": DOCUMENTS,
        "search": lookups,
        "health": health,
        "state": states,
        "checks": checks,
    }


def stress() -> dict[str, Any]:
    """Run the bounded workload and save only aggregate results to output/stress.json."""
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    if output.resolve(strict=True) != output:
        raise ValueError("Expected a local project output directory.")
    with TemporaryDirectory(prefix="stress-", dir=output) as temp:
        folder = Path(temp).resolve(strict=True)
        if folder.parent != output or not folder.name.startswith("stress-"):
            raise ValueError("Expected a temporary directory directly inside output.")
        report = _run(folder)
    save_json(output / "stress.json", report)
    return report
