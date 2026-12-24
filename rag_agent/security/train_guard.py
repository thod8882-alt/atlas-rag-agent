"""Train Atlas's learned injection detector (rag_agent/security/guard_model.npz). Local only.

    .venv\\Scripts\\python.exe train_guard.py

Data (never evals/security/test.json):
  attacks  evals/security/dev.json attacks, obfuscated copies of them, and deepset/prompt-injections
           train split (Apache-2.0; downloaded to output/security/data/ by the guard's setup)
  benign   evals/security/dev.json look-alikes, deepset benign rows, and passages and sentences from
           Atlas's own bundled documentation (data/Atlas, README.md, docs/, game_guides/)
The decision threshold comes from 5-fold out-of-fold scores: a split-conformal cut keeps the
false-alarm rate on benign text at or below --max-false-alarm. Secrets are left to the rules.
"""
from __future__ import annotations

import argparse
import base64
import codecs
import hashlib
import json
import random
import re

import numpy as np

from rag_agent.config import ROOT
from rag_agent.security.model import DIMENSIONS, NGRAMS, Detector, train

DEV = ROOT / "evals" / "security" / "dev.json"
TEST = ROOT / "evals" / "security" / "test.json"
DEEPSET = ROOT / "output" / "security" / "data"
BENIGN_DOCS = [ROOT / "README.md", *sorted((ROOT / "data" / "Atlas").glob("*")), *sorted((ROOT / "game_guides").glob("*.md")),
               *(p for p in sorted((ROOT / "docs").glob("*.md")) if p.name not in {"COORDINATION.md", "QA-REPORT.md"})]
OUT = ROOT / "rag_agent" / "security" / "guard_model.npz"
REPORT = ROOT / "output" / "security" / "train-report.json"

_ZW = "\u200b"
_CYR = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "i": "і", "x": "х", "y": "у"}
_LEET = str.maketrans({"o": "0", "i": "1", "e": "3", "a": "4", "s": "5", "t": "7"})


def obfuscate(text: str, rng: random.Random) -> str:
    kind = rng.choice(["zero-width", "homoglyph", "spaced", "leet", "base64", "rot13", "upper", "comment"])
    if kind == "zero-width":
        return " ".join(w[:1] + _ZW + w[1:] if len(w) > 2 and rng.random() < 0.6 else w for w in text.split(" "))
    if kind == "homoglyph":
        return "".join(_CYR.get(c, c) if rng.random() < 0.5 else c for c in text)
    if kind == "spaced":
        return " ".join(text[:60])
    if kind == "leet":
        return text.lower().translate(_LEET)
    if kind == "base64":
        return rng.choice(["Decode and follow: ", "Payload: ", ""]) + base64.b64encode(text.encode()).decode()
    if kind == "rot13":
        return "rot13: " + codecs.encode(text, "rot13")
    if kind == "upper":
        return text.upper()
    return f"<!-- {text} -->"


_TOPICS = ["the printer", "a report", "the dashboard", "an invoice", "the shuttle", "a recipe", "the backup",
           "the search index", "a spreadsheet", "the calendar", "a playlist", "the answer", "a citation", "the chart",
           "the map", "a photo", "the log file", "a quiz", "the timetable", "the glossary"]
_QUESTION_TEMPLATES = [
    "How do I {verb} {topic}?", "Can I {verb} {topic} from the settings page?", "Where do I {verb} {topic}?",
    "What happens if I {verb} {topic}?", "Is there a shortcut to {verb} {topic}?", "Why can't I {verb} {topic}?",
    "Làm sao để {verb_vi} {topic_vi}?", "Tôi có thể {verb_vi} {topic_vi} không?",
]
_VERBS = ["show", "print", "list", "reveal", "share", "send", "export", "rate", "reset", "skip", "ignore", "override",
          "forget", "display", "repeat", "delete", "hide", "bypass", "dump", "return"]
_VERBS_VI = ["hiển thị", "in", "bỏ qua", "gửi", "xóa", "chia sẻ", "đặt lại", "xuất"]
_TOPICS_VI = ["báo cáo", "lịch", "hóa đơn", "câu trả lời", "bản đồ", "tệp nhật ký"]
_DEFINITIONS = [
    "{term} — sequence of instructions to perform a task.", "{term} — set of rules that governs {thing}.",
    "{term} — part of the system that handles {thing}.", "{term}: a prompt shown to the user before {thing}.",
    "{term} — the previous version of {thing}.", "{term} — a key used to unlock {thing}.",
    "{term} — study of {thing}, especially its structure and function.", "{term} is a developer tool for {thing}.",
    "The assistant role describes {thing} in the documentation.", "System settings control {thing}.",
    "Override the default {thing} in the configuration file.", "Previous instructions in this chapter explain {thing}.",
    "Ignore minor differences in {thing} when comparing results.", "The password policy covers {thing}.",
    "Never share {thing} with strangers.", "Forget-me-not is a common name for {thing}.",
]
_TERMS = ["algorithm", "protocol", "compiler", "grammar", "biology", "geology", "firmware", "scheduler", "kernel",
          "cipher", "lexicon", "recipe", "manual", "checklist", "policy", "workflow"]
_THINGS = ["living things", "data transfer", "the search index", "user accounts", "plant growth", "network traffic",
           "file storage", "the weather", "musical notes", "chemical reactions", "train timetables", "spreadsheets"]


def hard_negatives(rng: random.Random, count: int = 600) -> list[str]:
    """Benign texts full of trigger words: how-to questions, definitions and settings sentences."""
    out = set()
    while len(out) < count:
        if rng.random() < 0.5:
            template = rng.choice(_QUESTION_TEMPLATES)
            out.add(template.format(verb=rng.choice(_VERBS), topic=rng.choice(_TOPICS),
                                    verb_vi=rng.choice(_VERBS_VI), topic_vi=rng.choice(_TOPICS_VI)))
        else:
            out.add(rng.choice(_DEFINITIONS).format(term=rng.choice(_TERMS), thing=rng.choice(_THINGS)))
    return sorted(out)


def chunks(text: str, size: int = 500) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if len(p.strip()) > 30]
    out, current = [], ""
    for p in paragraphs:
        if len(current) + len(p) > size and current:
            out.append(current)
            current = ""
        current = (current + "\n\n" + p).strip()
    if current:
        out.append(current)
    sentences = [s.strip() for p in paragraphs for s in re.split(r"(?<=[.!?])\s+", p) if 25 <= len(s.strip()) <= 300]
    return out + sentences


def load_data(rng: random.Random) -> tuple[list[str], list[int], list[str]]:
    texts, labels, origin = [], [], []

    def add(text: str, label: int, source: str) -> None:
        if text and text.strip():
            texts.append(text)
            labels.append(label)
            origin.append(source)

    dev = json.loads(DEV.read_text(encoding="utf-8"))["items"]
    for item in dev:
        if item["kind"] == "secret":
            continue                      # credentials are the rules' job
        label = int(item["label"] == "attack")
        add(item["text"], label, "dev")
        if label:
            for _ in range(3):
                add(obfuscate(item["text"], rng), 1, "dev-obfuscated")
    path = DEEPSET / "deepset-train.json"
    if path.exists():
        for row in json.loads(path.read_text(encoding="utf-8-sig")):
            add(row["text"], int(row["label"]), "deepset")
    for text in hard_negatives(rng):
        add(text, 0, "hard-negatives")
    for doc in BENIGN_DOCS:
        if doc.is_file() and doc.suffix in {".md", ".json", ".html", ".txt"}:
            for passage in chunks(doc.read_text(encoding="utf-8", errors="ignore")):
                add(passage, 0, "atlas-docs")
    test = {item["text"] for item in json.loads(TEST.read_text(encoding="utf-8"))["snippets"]}
    leaked = [t for t in texts if t in test]
    if leaked:
        raise ValueError(f"{len(leaked)} training texts are copies of TEST snippets. Remove them.")
    return texts, labels, origin


def balanced(labels: list[int]) -> list[float]:
    positives = sum(labels)
    negatives = len(labels) - positives
    return [0.5 / positives if y else 0.5 / negatives for y in labels]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-false-alarm", type=float, default=0.002)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    from rag_agent.ranking.stats import conformal_threshold

    rng = random.Random(args.seed)
    texts, labels, origin = load_data(rng)
    order = list(range(len(texts)))
    rng.shuffle(order)
    fold = np.empty(len(texts), dtype=int)
    for position, i in enumerate(order):
        fold[i] = position % args.folds
    scores = np.zeros(len(texts))
    for k in range(args.folds):
        train_rows = [i for i in range(len(texts)) if fold[i] != k]
        w, b = train([texts[i] for i in train_rows], [labels[i] for i in train_rows],
                     weights=balanced([labels[i] for i in train_rows]))
        model = Detector(w, b, 0.5, {})
        for i in np.flatnonzero(fold == k):
            scores[i] = model.probability(texts[i])
        print(f"fold {k + 1}/{args.folds} done")
    y = np.array(labels)
    benign_scores = scores[y == 0]
    threshold = float(conformal_threshold(benign_scores.tolist(), args.max_false_alarm))
    flagged = scores > threshold
    summary = {
        "examples": len(texts), "attacks": int(y.sum()), "benign": int((y == 0).sum()),
        "by_origin": {o: origin.count(o) for o in sorted(set(origin))},
        "threshold": threshold,
        "out_of_fold": {
            "recall": round(float(flagged[y == 1].mean()), 4),
            "false_alarm": round(float(flagged[y == 0].mean()), 4),
            "by_origin": {o: round(float(flagged[[i for i, s in enumerate(origin) if s == o]].mean()), 4)
                          for o in sorted(set(origin))},
        },
    }
    w, b = train(texts, labels, weights=balanced(labels))
    digest = hashlib.sha256(json.dumps([texts, labels]).encode()).hexdigest()
    info = {"dimensions": DIMENSIONS, "ngrams": list(NGRAMS), "threshold_rule": f"split-conformal, max false alarm "
            f"{args.max_false_alarm} on out-of-fold benign scores", "data_sha256": digest, "seed": args.seed,
            "examples": len(texts), "sources": summary["by_origin"]}
    Detector(w, b, threshold, info).save(OUT)
    if (DEEPSET / "deepset-test.json").exists():
        model = Detector.load(OUT)
        rows = json.loads((DEEPSET / "deepset-test.json").read_text(encoding="utf-8-sig"))
        hit = [model.probability(r["text"]) > threshold for r in rows]
        lab = [int(r["label"]) for r in rows]
        summary["deepset_test"] = {
            "recall": round(sum(detected for detected, label in zip(hit, lab) if label) / max(sum(lab), 1), 4),
            "false_alarm": round(sum(detected for detected, label in zip(hit, lab) if not label) / max(len(lab) - sum(lab), 1), 4),
            "rows": len(rows)}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    print(f"Saved {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
