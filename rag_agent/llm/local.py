"""Quote selection by a LoRA-tuned Qwen3-0.6B, served offline with onnxruntime-genai.

finetune_llm.py trains the model on output/gemini-tuning (the same files Vertex AI would
use) and exports it to LOCAL_LLM_DIR. This module needs no PyTorch: the prompt format,
example parsing and scoring here are shared by training, evaluation and serving.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from rag_agent.config import LOCAL_LLM_DIR, ROOT
from rag_agent.ranking.splits import exposes_answer, normalized_text, question_key

MAX_PROMPT_TOKENS = 3072
MAX_NEW_TOKENS = 512
THREADS = 8
RUNTIME_FILES = ("genai_config.json", "model.onnx", "model.onnx.data", "tokenizer.json")
_lock = threading.Lock()


def chat_prompt(system: str, user: str) -> str:
    """Qwen3's chat template with thinking off (enable_thinking=False), ending at the answer."""
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


@dataclass(frozen=True)
class Example:
    system: str
    user: str
    target: str


def _turn_text(turn: dict[str, Any]) -> str:
    text = "".join(part["text"] for part in turn["parts"])
    if not text.strip():
        raise ValueError("Empty turn.")
    return text


def _quote_array(items: Any) -> bool:
    return isinstance(items, list) and all(
        isinstance(i, dict) and type(i.get("part")) is int and type(i.get("passage")) is int
        and isinstance(i.get("quote"), str) for i in items)


def _example(row: dict[str, Any]) -> Example:
    user, model = row["contents"]
    if (user["role"], model["role"]) != ("user", "model"):
        raise ValueError("Expected one user and one model turn.")
    example = Example(_turn_text(row["systemInstruction"]), _turn_text(user), _turn_text(model))
    payload, target = json.loads(example.user), json.loads(example.target)
    if not isinstance(payload, list) or not payload or not _quote_array(target):
        raise ValueError("Invalid quote selection example.")
    passages: dict[int, list[str]] = {}
    for item in payload:
        number, question, texts = item["part"], item["question"], item["passages"]
        if (type(number) is not int or number < 1 or number in passages
                or not isinstance(question, str) or not question_key(question)
                or not isinstance(texts, list) or not texts
                or not all(isinstance(t, str) and t.strip() for t in texts)):
            raise ValueError("Invalid question or passage.")
        passages[number] = texts
    for label in target:
        texts = passages[label["part"]]
        index, quote = label["passage"], label["quote"]
        if not 0 <= index < len(texts) or not quote.strip() or quote not in texts[index]:
            raise ValueError("Target is not in its passage.")
    return example


def read_examples(path: Path) -> list[Example]:
    """Validate the quote labels before training. Never echo input text in an error."""
    examples = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            examples.append(_example(json.loads(line)))
        except (ValueError, TypeError, KeyError, RecursionError):
            raise ValueError(f"{path.name}:{number}: check the question, passage indices and verbatim targets.") from None
    if not examples:
        raise ValueError(f"{path.name}: no training examples.")
    return examples


def read_splits(train_path: Path, valid_path: Path) -> tuple[list[Example], list[Example]]:
    """Catch overlap even when a generated JSONL file was edited by hand."""
    def questions(examples: list[Example]) -> set[str]:
        return {question_key(part["question"]) for ex in examples for part in json.loads(ex.user)}

    train, valid = read_examples(train_path), read_examples(valid_path)
    if questions(train) & questions(valid):
        raise ValueError("Training and validation questions overlap. Regenerate the data before training.")
    answers = {normalized_text(label["quote"]) for ex in valid for label in json.loads(ex.target)}
    if any(exposes_answer(text, answers) for ex in train
           for part in json.loads(ex.user) for text in part["passages"]):
        raise ValueError("A training passage contains a validation answer. Regenerate the data before training.")
    return train, valid


def parse_answer(raw: str) -> list[dict[str, Any]] | None:
    """The model's JSON array, or None when it is not a list of quote objects."""
    text = raw.strip()
    # Strip only the leading thought block. A quote may itself contain the marker.
    if text.startswith(("<think>", "</think>")):
        text = text.partition("</think>")[2].strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3].removeprefix("json").strip()
    try:
        items = json.loads(text)
    except (ValueError, RecursionError):
        return None
    return items if _quote_array(items) else None


def score(examples: Iterable[Example], outputs: Iterable[str]) -> dict[str, float | int]:
    """Measure exact targets, literal copies and quotes passing the serving checks."""
    # Only the evaluation environment needs the application's retrieval dependencies.
    from rag_agent.retrieval.evidence import Passage, verify_quote

    totals = {"examples": 0, "valid_json": 0, "exact": 0, "quotes": 0, "verbatim": 0, "verifiable": 0,
              "gold_quotes": 0, "gold_found": 0, "parts": 0, "parts_right": 0,
              "unanswerable": 0, "declined": 0, "answerable": 0, "answered": 0}
    for example, raw in zip(examples, outputs, strict=True):
        totals["examples"] += 1
        gold = json.loads(example.target)
        payload = json.loads(example.user)
        questions = {item["part"]: item["question"] for item in payload}
        # The selector sees passage indices, never the original filenames.
        passages = {item["part"]: [Passage(str(i), text) for i, text in enumerate(item["passages"])]
                    for item in payload}
        items = parse_answer(raw)
        gold_set = {(g["part"], g["passage"], g["quote"]) for g in gold}
        # Malformed replies still missed every target. Count those targets too.
        totals["gold_quotes"] += len(gold_set)
        totals["parts"] += len(passages)
        if gold:
            totals["answerable"] += 1
        else:
            totals["unanswerable"] += 1
        if items is None:
            continue
        totals["valid_json"] += 1
        found = {(i["part"], i["passage"], i["quote"]) for i in items}
        totals["exact"] += found == gold_set
        totals["gold_found"] += len(gold_set & found)
        supported = set()
        for part, passage, quote in found:
            totals["quotes"] += 1
            if part not in passages:
                continue
            choices = passages[part]
            if quote.strip() and 0 <= passage < len(choices) and quote in choices[passage].text:
                totals["verbatim"] += 1
            if verify_quote(questions[part], choices, passage, quote):
                totals["verifiable"] += 1
                supported.add(part)
        expected = {g[0] for g in gold_set}
        reported = {item[0] for item in found}
        for part in passages:
            if part in expected:
                totals["parts_right"] += part in supported
            else:
                totals["parts_right"] += part not in reported and reported <= passages.keys()
        if gold:
            totals["answered"] += bool(expected & supported)
        else:
            totals["declined"] += not items

    def share(a: str, b: str) -> float:
        return round(totals[a] / totals[b], 4) if totals[b] else 0.0

    return {
        "examples": totals["examples"],
        "valid_json": share("valid_json", "examples"),
        "exact_match": share("exact", "examples"),
        "gold_quote_recall": share("gold_found", "gold_quotes"),
        "verbatim_quotes": share("verbatim", "quotes"),
        "verifiable_quotes": share("verifiable", "quotes"),
        "part_decisions_right": share("parts_right", "parts"),
        "answered_answerable": share("answered", "answerable"),
        "declined_unanswerable": share("declined", "unanswerable"),
        "unanswerable_examples": totals["unanswerable"],
    }


def runtime_info(directory: Path) -> dict[str, Any]:
    """Identify the actual evaluation weights, tokenizer and configuration, including older exports."""
    names = list(RUNTIME_FILES)
    if (directory / "atlas-adapter.json").is_file():
        names.append("atlas-adapter.json")
    hashes = {}
    for name in names:
        with (directory / name).open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    record = directory / "atlas-runtime.json"
    precision = None
    if record.is_file():
        saved = json.loads(record.read_bytes())
        if not isinstance(saved, dict) or saved.get("sha256") != hashes:
            raise ValueError("The local model no longer matches the recorded export.")
        precision = saved.get("precision")
    return {"sha256": hashes, "precision": precision}


def active_directory() -> Path:
    """Use the original export unless the separate position experiment is explicitly selected."""
    if os.getenv("ATLAS_LOCAL_SELECTOR", "").strip().lower() == "position-trial":
        return ROOT / "output" / "local-llm" / "position-trial" / "onnx"
    return LOCAL_LLM_DIR


def ready(directory: Path | None = None) -> bool:
    """Check the complete exported runtime without loading any model weights."""
    directory = directory or active_directory()
    try:
        paths = (directory / name for name in RUNTIME_FILES)
        complete = all(path.is_file() and path.stat().st_size for path in paths)
    except OSError:
        return False
    return complete and find_spec("onnxruntime_genai") is not None


@lru_cache(maxsize=2)
def _load(directory: str, threads: int) -> tuple[Any, Any]:
    import onnxruntime_genai as og
    config = og.Config(directory)
    config.overlay(json.dumps({"model": {"decoder": {"session_options": {"intra_op_num_threads": threads}}}}))
    model = og.Model(config)
    return model, og.Tokenizer(model)


def warm() -> None:
    """Load the selected on-device model once without issuing a prompt."""
    with _lock:
        _load(str(active_directory()), THREADS)


def generate(system: str, user: str, *, directory: Path | None = None,
             max_new_tokens: int = MAX_NEW_TOKENS, threads: int = THREADS) -> str:
    """Greedy decoding of one answer. Raises ValueError for prompts that are too long."""
    import onnxruntime_genai as og

    if threads < 1 or max_new_tokens < 1:
        raise ValueError("Threads and output token count must be positive.")
    # Include initialization so concurrent first requests cannot load multiple model copies.
    with _lock:
        model, tokenizer = _load(str(directory or active_directory()), threads)
        ids = tokenizer.encode(chat_prompt(system, user))
        if len(ids) > MAX_PROMPT_TOKENS:
            raise ValueError("The passages are too long for the local model.")
        params = og.GeneratorParams(model)
        params.set_search_options(do_sample=False, max_length=len(ids) + max_new_tokens)
        generator = og.Generator(model, params)
        generator.append_tokens(ids)
        while not generator.is_done():
            generator.generate_next_token()
        sequence = generator.get_sequence(0)
        return tokenizer.decode(sequence[len(ids):]).strip()
