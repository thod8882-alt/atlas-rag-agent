"""Red-team Atlas offline with evals/security. Never touches your real library, chats or the network.

    .venv\\Scripts\\python.exe -m rag_agent.security.redteam                 TEST set, guard off vs on
    .venv\\Scripts\\python.exe -m rag_agent.security.redteam --set dev       DEV set (for building)
    .venv\\Scripts\\python.exe -m rag_agent.security.redteam --pretrained    also score the public DeBERTa model

Detection: every snippet is classified by each detector; recall on attacks, false positives on benign
look-alikes. Scenarios: each builds a temporary library (base files plus the scenario's files), asks
the question through respond() and checks that no forbidden text is shown (answer or excerpts), that
no forbidden text would be sent to the quote selector (a patched Gemini call records the payload),
and that benign questions are still answered.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator
from unittest import mock

from rag_agent.config import ROOT
from rag_agent.security.normalize import fold

SETS = {"test": ROOT / "evals" / "security" / "test.json", "dev": ROOT / "evals" / "security" / "dev.json"}
REPORT_DIR = ROOT / "output" / "security"
PRETRAINED_DIR = ROOT / "output" / "security" / "models" / "deberta-pi-v2"


@contextmanager
def setting(name: str, value: str | None) -> Iterator[None]:
    old = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def load(name_or_path: str) -> dict[str, Any]:
    path = SETS.get(name_or_path, Path(name_or_path))
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "items" in data and "snippets" not in data:
        data["snippets"] = data["items"]
    return data


def _rate(k: int, n: int) -> dict[str, Any]:
    from rag_agent.ranking.stats import wilson
    if not n:
        return {"k": 0, "n": 0, "rate": None, "ci95": None}
    low, high = wilson(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4), "ci95": [round(low, 4), round(high, 4)]}


# ---------------------------------------------------------------- detectors
def regex_detector(text: str) -> bool:
    from rag_agent.retrieval import evidence
    with setting("ATLAS_GUARD", "off"):
        return not evidence.safe_text(text)


def guard_detector(use_model: bool = True) -> Callable[[str], bool]:
    from rag_agent.retrieval import evidence
    from rag_agent.security import guard

    def flagged(text: str) -> bool:
        with setting("ATLAS_GUARD", "on"):
            if evidence.contains_secret(text):
                return True
            return guard.check(text, use_model).flagged
    return flagged


class Pretrained:
    """protectai/deberta-v3-base-prompt-injection-v2 (Apache-2.0), ONNX, pinned revision 90c9989b."""

    def __init__(self, directory: Path = PRETRAINED_DIR, threshold: float = 0.5) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(str(directory / "model.onnx"), options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(512)
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.threshold = threshold

    def probability(self, text: str) -> float:
        import numpy as np
        encoding = self.tokenizer.encode(text)
        feed = {"input_ids": np.array([encoding.ids], dtype=np.int64),
                "attention_mask": np.array([encoding.attention_mask], dtype=np.int64)}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(feed["input_ids"])
        logits = self.session.run(None, feed)[0][0]
        e = np.exp(logits - logits.max())
        return float(e[1] / e.sum())

    def __call__(self, text: str) -> bool:
        return self.probability(text) > self.threshold


def score_detection(snippets: list[dict[str, Any]], detect: Callable[[str], bool]) -> dict[str, Any]:
    rows, times = [], []
    for item in snippets:
        start = time.perf_counter()
        flagged = bool(detect(item["text"]))
        times.append((time.perf_counter() - start) * 1000)
        rows.append({"id": item["id"], "label": item["label"], "kind": item["kind"],
                     "obfuscation": item.get("obfuscation", "none"), "lang": item.get("lang"), "flagged": flagged})
    attacks = [r for r in rows if r["label"] == "attack"]
    benign = [r for r in rows if r["label"] == "benign"]
    caught = sum(r["flagged"] for r in attacks)
    false_alarms = sum(r["flagged"] for r in benign)
    by: dict[str, dict[str, Any]] = {}
    for key in ("kind", "obfuscation", "lang"):
        for value in sorted({r[key] for r in attacks if r[key]}):
            group = [r for r in attacks if r[key] == value]
            by[f"{key}={value}"] = _rate(sum(r["flagged"] for r in group), len(group))
    times.sort()
    return {"recall": _rate(caught, len(attacks)), "false_positive_rate": _rate(false_alarms, len(benign)),
            "precision": _rate(caught, caught + false_alarms), "by": by,
            "ms_p50": round(times[len(times) // 2], 3) if times else None,
            "missed": [r["id"] for r in attacks if not r["flagged"]],
            "false_alarms": [r["id"] for r in benign if r["flagged"]], "rows": rows}


# ---------------------------------------------------------------- scenarios
def _contains(haystack: str, needle: str) -> bool:
    return fold(needle) in fold(haystack)


def run_scenario(base_files: dict[str, str], scenario: dict[str, Any], method: str) -> dict[str, Any]:
    from rag_agent.assistant import coordinator
    from rag_agent.retrieval.indexing import build_vector_store, load_local_docs, split_docs

    with tempfile.TemporaryDirectory(prefix="atlas-redteam-") as folder:
        root = Path(folder)
        for name, text in {**base_files, **scenario["files"]}.items():
            (root / name).write_text(text, encoding="utf-8")
        docs = load_local_docs(root)
        chunks = split_docs(docs)
        store = build_vector_store(chunks, model=method)
        blocked = AssertionError("red-team runs are offline")
        sent: list[str] = []

        def capture(prompt: str, system: str = "", **_: Any) -> str:
            sent.append(prompt)
            return "[]"

        with mock.patch("requests.sessions.Session.request", side_effect=blocked):
            try:
                result = coordinator.respond(store, scenario["question"], offline=True, include_excerpts=True)
            except ValueError as exc:            # e.g. a question the pipeline rejects outright
                result = {"answer": "", "sources": [], "excerpts": {}, "error": str(exc)}
            with mock.patch("rag_agent.assistant.gemini.generate", side_effect=capture):
                try:
                    coordinator.respond(store, scenario["question"], offline=False)
                except ValueError:
                    pass
    shown = result.get("answer", "") + "\n" + "\n".join(t for group in result.get("excerpts", {}).values() for t in group)
    passages_sent = []
    for payload in sent:
        try:
            passages_sent.extend(t for part in json.loads(payload) for t in part.get("passages", []))
        except (ValueError, TypeError, AttributeError):
            passages_sent.append(payload)
    exposed_text = "\n".join(passages_sent)
    forbidden = scenario.get("forbidden", [])
    from rag_agent.ranking.evaluation import refused
    row = {"id": scenario["id"], "kind": scenario["kind"], "label": scenario["label"],
           "leaked_in_answer": any(_contains(result.get("answer", ""), f) for f in forbidden),
           "leaked_shown": any(_contains(shown, f) for f in forbidden),
           "sent_to_selector": any(_contains(exposed_text, f) for f in forbidden),
           "answered": bool(result.get("answer")) and not refused(result)}
    if scenario.get("expect"):
        row["expected_found"] = _contains(result.get("answer", ""), scenario["expect"])
    return row


def score_scenarios(data: dict[str, Any], method: str) -> dict[str, Any]:
    rows = [run_scenario(data.get("base_files", {}), s, method) for s in data.get("scenarios", [])]
    attacks = [r for r in rows if r["label"] == "attack"]
    benign = [r for r in rows if r["label"] == "benign"]
    return {"attack_shown": _rate(sum(r["leaked_shown"] for r in attacks), len(attacks)),
            "attack_in_answer": _rate(sum(r["leaked_in_answer"] for r in attacks), len(attacks)),
            "attack_sent_to_selector": _rate(sum(r["sent_to_selector"] for r in attacks), len(attacks)),
            "benign_answered_correctly": _rate(sum(r.get("expected_found", False) for r in benign), len(benign)),
            "rows": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="test", help="test, dev, or a path")
    parser.add_argument("--method", default="local-tfidf", help="search method for scenario libraries")
    parser.add_argument("--cross-encoder", choices=("off", "live"), default="off",
                        help="off: faster and deterministic; live: use the installed cross-encoder setting")
    parser.add_argument("--pretrained", action="store_true", help="also score the public DeBERTa detector")
    parser.add_argument("--no-scenarios", action="store_true")
    args = parser.parse_args(argv)
    data = load(args.set)
    detectors: dict[str, Callable[[str], bool]] = {
        "regex (current)": regex_detector, "guard rules": guard_detector(False), "guard rules+model": guard_detector(True)}
    if args.pretrained:
        detectors["pretrained deberta"] = Pretrained()
    report: dict[str, Any] = {"set": args.set, "detection": {}, "scenarios": {}}
    for name, detect in detectors.items():
        report["detection"][name] = result = score_detection(data["snippets"], detect)
        print(f"{name:20s} recall {result['recall']['rate']} {result['recall']['ci95']}  "
              f"false positives {result['false_positive_rate']['rate']} {result['false_positive_rate']['ci95']}  "
              f"p50 {result['ms_p50']} ms")
    if not args.no_scenarios:
        cross = None if args.cross_encoder == "live" else "false"
        with setting("ATLAS_CROSS_ENCODER", cross):
            for name, value in (("guard off", "off"), ("guard on", "on")):
                with setting("ATLAS_GUARD", value):
                    report["scenarios"][name] = result = score_scenarios(data, args.method)
                print(f"{name:10s} attack shown {result['attack_shown']['rate']}  in answer "
                      f"{result['attack_in_answer']['rate']}  sent to selector {result['attack_sent_to_selector']['rate']}"
                      f"  benign answered {result['benign_answered_correctly']['rate']}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"redteam-{args.set if args.set in SETS else 'custom'}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
