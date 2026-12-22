"""Fine-tune the cross-encoder (bge-reranker-v2-m3) on your library, on this PC.

    .venv\\Scripts\\python.exe finetune_reranker.py data
    output\\venvs\\reranker\\Scripts\\python.exe finetune_reranker.py train
    output\\venvs\\reranker\\Scripts\\python.exe finetune_reranker.py export
    .venv\\Scripts\\python.exe finetune_reranker.py threshold
    .venv\\Scripts\\python.exe finetune_reranker.py check

data    records exactly what Atlas sends the cross-encoder (retrieved passages, and quotable
        sentences with their headings) for finetune.py's training questions and
        calibrate_cross_encoder.py's unanswerable questions, and labels them.
train   trains LoRA adapters on the frozen base model (PyTorch, requirements-reranker.txt),
        retaining the best checkpoint on a validation slice of the training entries.
export  merges the adapters, exports ONNX, quantizes it to INT8 like the base, checks the
        scores against PyTorch, and writes output/models/bge-reranker-atlas/.
threshold   calibrates the exported INT8 model on validation questions only.
check   compares base and tuned models on finetune.py's held-out questions and
        evaluate.py's frozen unanswerable questions, which training never sees.

Everything runs locally. Nothing is uploaded and no Gemini call is made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from rag_agent.config import RERANKER_DIR, RERANKER_TRAIN_DIR, RERANKER_TRAIN_SPEC, ROOT
from rag_agent.model_release import save_json, staged_model
from rag_agent.ranking.reranker_tuning import (
    Example, auroc, check_disjoint, decide, dedupe, groups, key, label_passage, label_sentence,
    ranking, read_examples, split_questions, summary, validation_entries, write_examples,
)

WORK = ROOT / "output" / "reranker-tuning"
BASE_HF = RERANKER_TRAIN_DIR
TUNED = ROOT / "output" / "models" / "bge-reranker-atlas"
BASE_ONNX = RERANKER_DIR
MODES = ("bge-m3", "local-bm25")  # Dense search is Atlas's default; keyword search adds lexical near misses.
SERVING = "bge-m3"                # Validation and checks use the search Atlas runs with.
MAX_TOKENS = 512                  # As cross_encoder.py truncates: only the passage, never the question.
SEED = 7


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verified_base() -> dict[str, Any]:
    spec = json.loads(RERANKER_TRAIN_SPEC.read_bytes())
    for name, details in spec["files"].items():
        path = BASE_HF / name
        if (not path.is_file() or path.stat().st_size != details["bytes"]
                or file_digest(path) != details["sha256"]):
            raise ValueError("Run download_model.py --model bge-reranker-train to restore the pinned weights.")
    return spec


def trained_run(meta: dict[str, Any]) -> dict[str, Any]:
    trained = json.loads((WORK / "train.json").read_bytes())
    if (trained.get("pairs_sha256") != meta["pairs_sha256"]
            or trained.get("split_fingerprint") != meta["split_fingerprint"]
            or trained.get("adapter_sha256") != file_digest(WORK / "adapter" / "adapter_model.safetensors")):
        raise ValueError("The adapter or its examples changed after training. Start a fresh run.")
    return trained


def training_data() -> tuple[list[Example], dict[str, Any]]:
    """Never train or calibrate a modified dataset under an earlier split's identity."""
    path = WORK / "pairs.jsonl"
    meta = json.loads((WORK / "data.json").read_bytes())
    if not isinstance(meta, dict) or file_digest(path) != meta.get("pairs_sha256"):
        raise ValueError("Training pairs changed. Rebuild them with finetune_reranker.py data.")
    examples = read_examples(path)
    if {e.split for e in examples} != {"train", "validation"}:
        raise ValueError("Both training and validation pairs are required.")
    return examples, meta


def require_split(fingerprint: str) -> None:
    if json.loads((WORK / "data.json").read_bytes()).get("split_fingerprint") != fingerprint:
        raise ValueError("The library split changed after reranker training.")


def log(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


# ---------------------------------------------------------------- data (Atlas .venv)

def unique_index(chunks: list[Any]) -> dict[str, int | None]:
    """Duplicate text alone cannot identify the source of a ranked passage."""
    index: dict[str, int | None] = {}
    for i, chunk in enumerate(chunks):
        text = chunk.page_content.strip()
        index[text] = None if text in index else i
    return index


def scoring_query(question: str) -> str:
    """Use the same single part that reaches passage and sentence scoring in the app."""
    from rag_agent.assistant.coordinator import decompose

    parts = decompose(question)
    return parts[0] if len(parts) == 1 else ""


def capture(question: str, store: Any, real_score: Callable[[str, list[str]], np.ndarray]
            ) -> tuple[list[tuple[list[str], np.ndarray]], list[tuple[Any, str]]]:
    """Run Atlas's own lookup and sentence choice, recording every cross-encoder input.

    Passage reranking uses the real model, so the candidates are the ones Atlas would keep.
    Sentence scoring gets strictly falling stand-in scores, so the ranked list comes back in
    input order and each recorded text lines up with its sentence.
    """
    from rag_agent.assistant import coordinator
    from rag_agent.retrieval import cross_encoder

    passages: list[tuple[list[str], np.ndarray]] = []
    sentence_texts: list[str] = []
    sentence_phase = False

    def recorder(query: str, texts: list[str]) -> np.ndarray:
        if sentence_phase:
            sentence_texts.extend(texts)
            return np.linspace(1.0, 0.0, len(texts), dtype=np.float32)
        try:
            values = real_score(query, texts)
        except ValueError as exc:
            # Live retrieval may fall back to lexical scores. Measurements must stop instead.
            raise RuntimeError(f"Reranker scoring failed: {exc}") from exc
        passages.append((list(texts), values))
        return values

    with patch.object(cross_encoder, "score", recorder):
        text = scoring_query(question)
        if not text:
            return [], []
        part = coordinator.lookup(coordinator.prepare_part(1, text, [], []), store)
        sentence_phase = True
        ranked = coordinator.sentence_scores(text, part.candidates) if part.candidates and not part.disagreement else []
    return passages, list(zip((s for s, _ in ranked), sentence_texts, strict=True))


def build_data(args: argparse.Namespace) -> int:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    os.environ.update(ATLAS_CROSS_ENCODER="true", ATLAS_RERANK="true")
    import calibrate_cross_encoder as calibration
    import evaluate as frozen
    from rag_agent.ranking.finetuning import build_pairs, gold_chunks, split_fingerprint, split_pairs
    from rag_agent.ranking.splits import independent_questions
    from rag_agent.retrieval import cross_encoder
    from rag_agent.retrieval.evidence import safe_text
    from rag_agent.retrieval.indexing import build_vector_store, split_docs
    from rag_agent.retrieval.library import Library

    if cross_encoder.model_dir().resolve() != BASE_ONNX.resolve():
        raise SystemExit("Build training data with the base cross-encoder: unset ATLAS_CROSS_ENCODER_DIR.")
    if not cross_encoder.enabled():
        raise ValueError("Install the base bge-reranker before recording training pairs.")
    docs = Library().documents()
    train, test = split_pairs(build_pairs(docs), 0.25, 42)
    unanswerable = list({key(q): q for q in calibration.UNANSWERABLE}.values())
    questions_to_use = [p.query for p in train] + unanswerable
    protected = [p.query for p in test] + list(frozen.UNANSWERABLE)
    protected.extend(independent_questions(ROOT / "evals"))
    check_disjoint(questions_to_use, protected)
    if not all(safe_text(q) for q in questions_to_use):
        raise ValueError("Review unsafe or private question text before training.")
    held = validation_entries(train, args.validation_share, SEED)
    negatives_train, negatives_validation = split_questions(unanswerable, args.negative_share, SEED)
    chunks = split_docs(docs)
    # The full corpus stays searchable. Never train the model to reject a
    # withheld entry just because it appeared as a competing result.
    test_entries = {pair.entry for pair in test}
    excluded = {"train": test_entries | held, "validation": test_entries}
    blocked = {split: [(c.metadata.get("source"), c.page_content) for c in chunks
                       if c.metadata.get("entry") in entries] for split, entries in excluded.items()}
    index_of = unique_index(chunks)

    questions: list[tuple[str, Any, str]] = (
        [(p.query, p, "validation" if p.entry in held else "train") for p in train]
        + [(q, None, "train") for q in negatives_train]
        + [(q, None, "validation") for q in negatives_validation])
    examples: list[Example] = []
    skipped = {"no_candidates": 0, "unlabelled_passages": 0, "unsure_passages": 0,
               "unsure_sentences": 0, "protected_passages": 0, "protected_sentences": 0}
    validation: list[dict[str, Any]] = []
    started = time.time()
    for mode in MODES:
        store = build_vector_store(chunks, model=mode)
        for number, (question, pair, split) in enumerate(questions, 1):
            passages, sentences = capture(question, store, cross_encoder.score)
            if not passages and not sentences:
                skipped["no_candidates"] += mode == SERVING
                if split == "validation" and mode == SERVING:
                    validation.append({"question": question, "answerable": pair is not None})
                continue
            query = scoring_query(question)
            gold = gold_chunks(pair, chunks) if pair else set()
            for texts, _ in passages:
                for text in texts:
                    index = index_of.get(text.strip())
                    if index is None or chunks[index].metadata.get("entry") in excluded[split]:
                        skipped["unlabelled_passages" if index is None else "protected_passages"] += 1
                        continue
                    label = label_passage(pair, index, gold, text)
                    if label is None:
                        skipped["unsure_passages"] += 1
                        continue
                    examples.append(Example(query, text, label, "passage", f"{mode}|passage|{key(question)}", split))
            for sentence, text in sentences:
                if any(sentence.source == source and sentence.text in chunk for source, chunk in blocked[split]):
                    skipped["protected_sentences"] += 1
                    continue
                label = label_sentence(pair, sentence.source, sentence.text)
                if label is None:
                    skipped["unsure_sentences"] += 1
                    continue
                examples.append(Example(query, text, label, "sentence", f"{mode}|sentence|{key(question)}", split))
            if split == "validation" and mode == SERVING:
                validation.append({"question": question, "answerable": pair is not None})
            if number % 25 == 0:
                print(f"{mode}: {number}/{len(questions)} questions, {time.time() - started:.0f} s", flush=True)
    examples = dedupe(examples)
    if not all(any(e.split == split and e.kind == kind and e.label == label for e in examples)
               for split in ("train", "validation") for kind in ("passage", "sentence") for label in (0, 1)):
        raise ValueError("Each split needs positive and negative passages and sentences. Check model availability.")
    digest = write_examples(WORK / "pairs.jsonl", examples)
    meta = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pairs_sha256": digest, "split_fingerprint": split_fingerprint(train, test),
        "train_questions": len(train) - sum(p.entry in held for p in train),
        "validation_questions": sum(p.entry in held for p in train),
        "unanswerable_train": len(negatives_train), "unanswerable_validation": len(negatives_validation),
        "held_out_questions_excluded": len(test), "frozen_unanswerable_excluded": len(frozen.UNANSWERABLE),
        "modes": list(MODES), "skipped": skipped, "counts": summary(examples),
        "validation": validation, "seconds": round(time.time() - started),
    }
    save_json(WORK / "data.json", meta)
    print(json.dumps({k: v for k, v in meta.items() if k != "validation"}, indent=2, ensure_ascii=False))
    return 0


# ---------------------------------------------------------------- training (PyTorch venv)

def validation_report(scores: dict[int, float], examples: list[Example], meta: dict[str, Any]) -> dict[str, float]:
    """Sentence choice and abstention as Atlas decides them, plus passage ranking, on validation."""
    by_group = groups(examples)
    passage_rows, sentence_rows, answerable, unanswerable = [], [], [], []
    for row in meta["validation"]:
        q = key(row["question"])
        for kind in ("passage", "sentence"):
            members = [i for i in by_group.get(f"{SERVING}|{kind}|{q}", []) if i in scores]
            scored = [(scores[i], examples[i].label) for i in members]
            if kind == "passage" and any(label for _, label in scored):
                passage_rows.append(ranking(scored))
            if kind != "sentence":
                continue
            if any(label for _, label in scored):
                sentence_rows.append(ranking(scored))
            top = max(scored, key=lambda row: row[0], default=(0.0, 0))
            if row["answerable"]:
                answerable.append((top[0], top[1] == 1))
            else:
                unanswerable.append(top[0])
    decision = decide(answerable, unanswerable)
    correct = [s for s, ok in answerable if ok]
    return {
        "passage_hit@1": float(np.mean([r["hit@1"] for r in passage_rows])) if passage_rows else 0.0,
        "passage_mrr": float(np.mean([r["mrr"] for r in passage_rows])) if passage_rows else 0.0,
        "sentence_hit@1": float(np.mean([r["hit@1"] for r in sentence_rows])) if sentence_rows else 0.0,
        "abstain_auroc": auroc(correct, unanswerable) if correct else 0.0,
        **{f"decision_{k}": v for k, v in decision.items()},
    }


def train(args: argparse.Namespace) -> int:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    random.seed(SEED)
    examples, meta = training_data()
    verified_base()
    tokenizer = AutoTokenizer.from_pretrained(BASE_HF, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_HF, dtype=torch.float32, local_files_only=True)
    model.config.use_cache = False
    targets = r".*encoder\.layer\.\d+\.(attention\.self\.(query|key|value)|attention\.output\.dense|intermediate\.dense|output\.dense)"
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=args.rank, lora_alpha=2 * args.rank,
                                             lora_dropout=0.05, target_modules=targets, modules_to_save=["classifier"]))
    if args.checkpointing:
        model.base_model.model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    trainable = [p for p in model.parameters() if p.requires_grad]
    parameters = sum(p.numel() for p in trainable)
    print(f"Trainable parameters: {parameters:,}", flush=True)

    def encode(indices: list[int]) -> dict[str, Any]:
        batch = tokenizer([examples[i].question for i in indices], [examples[i].text for i in indices],
                          truncation="only_second", max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        return {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}

    def score_all(split: str) -> dict[int, float]:
        model.eval()
        chosen = [i for i, e in enumerate(examples) if e.split == split and e.group.startswith(SERVING + "|")]
        chosen.sort(key=lambda i: len(examples[i].text))
        out: dict[int, float] = {}
        with torch.no_grad():
            for start in range(0, len(chosen), 16):
                part = chosen[start:start + 16]
                logits = model(**encode(part)).logits[:, 0]
                out.update(zip(part, torch.sigmoid(logits).tolist()))
        model.train()
        return out

    train_groups = [members for g, members in groups(examples).items() if examples[members[0]].split == "train"]
    positives = sum(examples[i].label for g in train_groups for i in g)
    total = sum(len(g) for g in train_groups)
    pos_weight = torch.tensor(min(10.0, (total - positives) / max(positives, 1)))
    steps_per_epoch = math.ceil(len(train_groups) / args.accumulate)
    total_steps = max(1, round(steps_per_epoch * args.epochs))
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    warmup = max(1, round(0.06 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup))))
    history = WORK / "train-log.jsonl"
    history.write_text("", encoding="utf-8")
    report = validation_report(score_all("validation"), examples, meta)
    log(history, {"step": 0, "epoch": 0.0, **report})
    best = (report["decision_balanced"], report["sentence_hit@1"], report["passage_mrr"])
    best_step = 0
    adapter_dir = WORK / "adapter"

    def save_checkpoint() -> None:
        with staged_model(adapter_dir) as staging:
            model.save_pretrained(staging, safe_serialization=True)

    save_checkpoint()
    rng = random.Random(SEED)
    step, started, losses = 0, time.time(), []
    model.train()
    order: list[list[int]] = []
    while step < total_steps:
        if not order:
            order = list(train_groups)
            rng.shuffle(order)
        optimizer.zero_grad()
        batch_count = min(args.accumulate, len(order))
        for _ in range(batch_count):
            members = order.pop()
            if len(members) > args.max_group:
                pos = [i for i in members if examples[i].label]
                neg = [i for i in members if not examples[i].label]
                members = pos + rng.sample(neg, max(0, args.max_group - len(pos)))
            labels = torch.tensor([float(examples[i].label) for i in members])
            logits = model(**encode(members)).logits[:, 0]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=pos_weight)
            if 0 < labels.sum() < len(labels):
                # Listwise: the answering texts should outrank the rest of what Atlas compared them with.
                loss = loss + torch.logsumexp(logits, 0) - torch.logsumexp(logits[labels.bool()], 0)
            (loss / batch_count).backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        if step == 1 or step % 10 == 0:
            print(f"step {step}/{total_steps} loss {np.mean(losses[-40:]):.4f} "
                  f"{(time.time() - started) / step:.1f} s/step", flush=True)
        if step % args.eval_every == 0 or step == total_steps:
            report = validation_report(score_all("validation"), examples, meta)
            log(history, {"step": step, "epoch": round(step / steps_per_epoch, 3),
                          "train_loss": round(float(np.mean(losses[-args.eval_every * args.accumulate:])), 4),
                          "seconds": round(time.time() - started), **report})
            current = (report["decision_balanced"], report["sentence_hit@1"], report["passage_mrr"])
            if current > best:
                best, best_step = current, step
                save_checkpoint()
    summary_row = {"best_step": best_step, "best": best, "steps": total_steps, "epochs": args.epochs,
                   "rank": args.rank, "lr": args.lr, "accumulate": args.accumulate,
                   "trainable_parameters": parameters, "seed": SEED, "max_group": args.max_group,
                   "split_fingerprint": meta["split_fingerprint"],
                   "adapter_sha256": file_digest(adapter_dir / "adapter_model.safetensors"),
                   "seconds": round(time.time() - started), "pairs_sha256": meta["pairs_sha256"]}
    save_json(WORK / "train.json", summary_row)
    print(json.dumps(summary_row), flush=True)
    return 0


# ---------------------------------------------------------------- export (PyTorch venv)

def reference_export(full: Path, picked: list[Example], threads: int) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
    """Export and score PyTorch first, freeing it before loading large ONNX sessions."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(BASE_HF, local_files_only=True)
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE_HF, dtype=torch.float32, attn_implementation="eager", local_files_only=True)
    model = PeftModel.from_pretrained(base, WORK / "adapter", local_files_only=True).merge_and_unload().eval()
    batches = []
    values = []
    with torch.no_grad():
        for e in picked:
            enc = tokenizer(e.question, e.text, truncation="only_second", max_length=MAX_TOKENS, return_tensors="pt")
            inputs = {key: enc[key] for key in ("input_ids", "attention_mask")}
            values.append(float(torch.sigmoid(model(**inputs).logits[0, 0])))
            batches.append({key: tensor.numpy() for key, tensor in inputs.items()})
        sample = tuple(torch.from_numpy(tensor) for tensor in batches[0].values())
        torch.onnx.export(model, sample, str(full), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "batch", 1: "sequence"},
                                        "attention_mask": {0: "batch", 1: "sequence"}, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
    return batches, np.asarray(values)


def compare_export(path: Path, batches: list[dict[str, np.ndarray]], reference: np.ndarray,
                   threads: int) -> dict[str, float]:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    logits = [float(session.run(["logits"], feed)[0][0][0]) for feed in batches]
    delta = np.abs(1 / (1 + np.exp(-np.asarray(logits))) - reference)
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite scores in the exported model.")
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean())}


def export(args: argparse.Namespace) -> int:
    """Publish a checked, self-contained INT8 directory without disturbing the installed base."""
    import gc
    from onnxruntime.quantization import QuantType, quantize_dynamic

    examples, meta = training_data()
    trained = trained_run(meta)
    download = verified_base()
    validation = [e for e in examples if e.split == "validation"]
    picked = random.Random(SEED).sample(validation, min(60, len(validation)))
    with staged_model(TUNED) as staging:
        scratch = staging / "fp32"
        scratch.mkdir(parents=True)
        full, quantized = scratch / "model.onnx", staging / "model_int8.onnx"
        print("Merging and exporting the best adapter.", flush=True)
        batches, reference = reference_export(full, picked, args.threads)
        gc.collect()
        agreement = {"fp32": compare_export(full, batches, reference, args.threads)}
        if agreement["fp32"]["max_abs"] > 1e-3:
            raise ValueError("The ONNX export does not match PyTorch.")
        print("Quantizing to INT8.", flush=True)
        quantize_dynamic(str(full), str(quantized), weight_type=QuantType.QInt8)
        gc.collect()
        agreement["int8"] = compare_export(quantized, batches, reference, args.threads)
        print(json.dumps(agreement, indent=2), flush=True)
        # scratch was created above inside this run's unique staging directory.
        shutil.rmtree(scratch)
        shutil.copy2(BASE_HF / "tokenizer.json", staging / "tokenizer.json")
        save_json(staging / "atlas-model.json", {
            "version": file_digest(quantized), "split_fingerprint": meta["split_fingerprint"],
            "tokenizer_sha256": file_digest(staging / "tokenizer.json"),
            "base_repo": download["repo"], "base_revision": download["revision"],
            "base_sha256": download["files"]["model.safetensors"]["sha256"],
            "pairs_sha256": trained["pairs_sha256"], "lora_rank": trained["rank"], "best_step": trained["best_step"],
            "quantization": "onnxruntime dynamic INT8 (QInt8 weights)", "agreement": agreement,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    print(f"Saved the tuned cross-encoder in {TUNED}. Run finetune_reranker.py threshold before using it.")
    return 0


# ---------------------------------------------------------------- checks (Atlas .venv)

def use_model(directory: Path) -> None:
    from rag_agent.retrieval import cross_encoder

    os.environ["ATLAS_CROSS_ENCODER_DIR"] = str(directory.resolve())
    cross_encoder.reset()


def checked_threshold(directory: Path, fingerprint: str, calibration: Path | None = None) -> float:
    """A test run must never silently use the default cutoff or an older export."""
    import evaluate
    from rag_agent.retrieval import cross_encoder

    use_model(directory)
    if not cross_encoder.enabled():
        raise ValueError("Both rerankers need weights, a tokenizer and a calibrated threshold.")
    try:
        path = calibration or directory / cross_encoder.THRESHOLD_FILE
        return evaluate.calibrated_threshold(path, SERVING, fingerprint)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Check the {directory.name} threshold and training split.") from exc


def validation_questions(rows: list[dict[str, Any]], examples: list[Example],
                         train: list[Any]) -> tuple[list[Any], list[str]]:
    """Only replay questions recorded in the validation portion of the verified data."""
    allowed = {key(e.question) for e in examples if e.split == "validation"}
    pairs = {key(p.query): p for p in train}
    positive, negative = [], []
    seen: set[str] = set()
    for row in rows:
        q = key(row["question"])
        if q not in allowed or q in seen or row["answerable"] is not (q in pairs):
            raise ValueError("Check the validation questions against the saved training pairs.")
        seen.add(q)
        if row["answerable"]:
            positive.append(pairs[q])
        else:
            negative.append(row["question"])
    if seen != allowed:
        raise ValueError("Missing validation questions in the training record.")
    return positive, negative


def measure(store: Any, chunks: list[Any], pairs: list[Any], negatives: list[str],
            *, limit: float | None) -> dict[str, float]:
    """Replay retrieval with the selected export. Only validation may choose a cutoff."""
    from rag_agent.ranking.finetuning import gold_chunks
    from rag_agent.retrieval import cross_encoder

    index_of = unique_index(chunks)
    # capture() temporarily replaces cross_encoder.score with a recorder.
    # Keep a direct reference so the recorder never calls itself.
    real_score = cross_encoder.score
    passage_rows, sentence_rows, answerable, unanswerable, timings = [], [], [], [], []

    def timed(query: str, texts: list[str]) -> np.ndarray:
        start = time.perf_counter()
        out = real_score(query, texts)
        timings.append((time.perf_counter() - start) * 1000 / max(1, len(texts)))
        return out

    for pair in pairs:
        passages, sentences = capture(pair.query, store, timed)
        gold = gold_chunks(pair, chunks)
        for texts, values in passages:
            scored = [(float(s), int(index_of.get(t.strip()) in gold))
                      for s, t in zip(values, texts, strict=True) if index_of.get(t.strip()) is not None]
            if any(label for _, label in scored):
                passage_rows.append(ranking(scored))
        texts = [text for _, text in sentences]
        values = timed(scoring_query(pair.query), texts) if texts else []
        labels = [int(label_sentence(pair, s.source, s.text) == 1) for s, _ in sentences]
        scored = list(zip(map(float, values), labels, strict=True))
        if any(labels):
            sentence_rows.append(ranking(scored))
        top = max(scored, key=lambda row: row[0], default=(0.0, 0))
        answerable.append((top[0], top[1] == 1))
    for question in negatives:
        _, sentences = capture(question, store, timed)
        texts = [text for _, text in sentences]
        unanswerable.append(float(max(timed(scoring_query(question), texts), default=0.0)) if texts else 0.0)
    correct = [s for s, ok in answerable if ok]
    if not passage_rows or not sentence_rows:
        raise ValueError("No correct examples in the scored lists. Check the library and reranker settings.")
    report = {
        "passage_groups_with_answer": len(passage_rows), "sentence_groups_with_answer": len(sentence_rows),
        "passage_hit@1": round(float(np.mean([r["hit@1"] for r in passage_rows])), 4),
        "passage_mrr": round(float(np.mean([r["mrr"] for r in passage_rows])), 4),
        "sentence_hit@1": round(float(np.mean([r["hit@1"] for r in sentence_rows])), 4),
        "abstain_auroc": round(auroc(correct, unanswerable), 4) if correct else 0.0,
        "ms_per_pair": round(float(np.median(timings)), 1),
        "unanswerable": len(unanswerable),
    }
    if limit is None:
        decision = decide(answerable, unanswerable)
        report.update({f"decision_{k}": v for k, v in decision.items()})
        report["answerable"] = len(pairs)
    else:
        report.update({
            "held_out_questions": len(pairs), "threshold": round(limit, 4),
            "answered_correctly_at_threshold": round(float(np.mean([s >= limit and ok for s, ok in answerable])), 4),
            "declined_at_threshold": round(float(np.mean([s < limit for s in unanswerable])), 4),
        })
    return report


def validation_threshold(args: argparse.Namespace) -> int:
    """Score the validation slice with an installed INT8 model and write its threshold file."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    os.environ.update(ATLAS_CROSS_ENCODER="true", ATLAS_RERANK="true")
    from rag_agent.ranking.finetuning import build_pairs, split_fingerprint, split_pairs
    from rag_agent.retrieval.indexing import build_vector_store, split_docs
    from rag_agent.retrieval.library import Library
    from rag_agent.retrieval import cross_encoder, reranking

    directory = args.model_dir.resolve()
    target = args.report or directory / cross_encoder.THRESHOLD_FILE
    if target.resolve() == (BASE_ONNX / cross_encoder.THRESHOLD_FILE).resolve():
        raise ValueError("Write the base model's candidate threshold elsewhere with --report.")
    use_model(directory)
    examples, meta = training_data()
    version = cross_encoder.model_revision(meta["split_fingerprint"])
    model = None
    if directory != BASE_ONNX:
        model = json.loads((directory / "atlas-model.json").read_bytes())
        if model.get("pairs_sha256") != meta["pairs_sha256"]:
            raise ValueError("Regenerate the same training pairs used in the model export.")
    docs = Library().documents()
    train, test = split_pairs(build_pairs(docs), 0.25, 42)
    require_split(split_fingerprint(train, test))
    positives, negatives = validation_questions(meta["validation"], examples, train)
    chunks = split_docs(docs)
    store = build_vector_store(chunks, model=SERVING)
    report = measure(store, chunks, positives, negatives, limit=None)
    calibration = {
        "threshold": report["decision_threshold"], "balanced_accuracy": round(report["decision_balanced"], 4),
        "chosen_on": "validation questions replayed through this INT8 model and its retrieval candidates",
        "embedding": SERVING, "cross_candidates": reranking.cross_candidates(4, SERVING),
        "model_revision": version, "split_fingerprint": meta["split_fingerprint"],
        "model": model, "validation": {k: round(v, 4) for k, v in report.items()},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_json(target, calibration)
    cross_encoder.reset()
    print(json.dumps(calibration["validation"], indent=2))
    return 0


def check(args: argparse.Namespace) -> int:
    """Held-out component checks for each model: never used for training or for choosing anything."""
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    os.environ.update(ATLAS_CROSS_ENCODER="true", ATLAS_RERANK="true")
    import evaluate as frozen
    from rag_agent.ranking.finetuning import build_pairs, split_fingerprint, split_pairs
    from rag_agent.retrieval import cross_encoder
    from rag_agent.retrieval.indexing import build_vector_store, split_docs
    from rag_agent.retrieval.library import Library

    docs = Library().documents()
    train, test = split_pairs(build_pairs(docs), 0.25, 42)
    fingerprint = split_fingerprint(train, test)
    require_split(fingerprint)
    chunks = split_docs(docs)
    store = build_vector_store(chunks, model=SERVING)
    results: dict[str, Any] = {}
    for name, directory in (("base", BASE_ONNX), ("tuned", TUNED)):
        limit = checked_threshold(directory, fingerprint, args.base_calibration if name == "base" else None)
        results[name] = {
            "model_revision": cross_encoder.model_revision(fingerprint), "split_fingerprint": fingerprint,
            **measure(store, chunks, test, frozen.UNANSWERABLE, limit=limit),
        }
        print(name, json.dumps(results[name]), flush=True)
    save_json(WORK / "check.json", results)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data")
    data.add_argument("--validation-share", type=float, default=0.2)
    data.add_argument("--negative-share", type=float, default=0.4)
    fit = sub.add_parser("train")
    fit.add_argument("--epochs", type=float, default=2.0)
    fit.add_argument("--lr", type=float, default=2e-4)
    fit.add_argument("--rank", type=int, default=16)
    fit.add_argument("--accumulate", type=int, default=4)
    fit.add_argument("--max-group", type=int, default=16)
    fit.add_argument("--eval-every", type=int, default=20)
    fit.add_argument("--threads", type=int, default=6)
    fit.add_argument("--no-checkpointing", dest="checkpointing", action="store_false")
    out = sub.add_parser("export")
    out.add_argument("--threads", type=int, default=6)
    cut = sub.add_parser("threshold")
    cut.add_argument("--model-dir", type=Path, default=TUNED)
    cut.add_argument("--report", type=Path)
    compare = sub.add_parser("check")
    compare.add_argument("--base-calibration", type=Path,
                         help="compare with a separate base cutoff without replacing the installed one")
    args = parser.parse_args(argv)
    for name in ("epochs", "lr", "rank", "accumulate", "max_group", "threads", "eval_every"):
        value = getattr(args, name, 1)
        if not 0 < value < math.inf:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive.")
    commands = {"data": build_data, "train": train, "export": export, "threshold": validation_threshold,
                "check": check}
    try:
        with patch.dict(os.environ):
            if args.command in {"train", "export"}:
                os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
            return commands[args.command](args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
