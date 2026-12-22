"""Tune Qwen3-0.6B with LoRA for local quote selection. Nothing is uploaded.

Run with the training environment (see requirements-llm.txt), not Atlas's .venv:

    output\\venvs\\llm\\Scripts\\python.exe finetune_llm.py --time-only     # time a few steps
    output\\venvs\\llm\\Scripts\\python.exe finetune_llm.py --epochs 3      # train, merge, export
    output\\venvs\\llm\\Scripts\\python.exe finetune_llm.py --export-base   # untuned model, to compare

The base model stays frozen. Small LoRA matrices are added to every attention and MLP
projection and trained on output/gemini-tuning/train.jsonl, with the loss on the answer
tokens only. The tuned weights are merged into the base and exported for onnxruntime-genai
to output/models/local-llm, which Atlas serves when ANSWER_LLM=local.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

from rag_agent.config import LLM_BASE_DIR, LLM_BASE_REVISION, LOCAL_LLM_DIR, ROOT
from rag_agent.llm.local import Example, chat_prompt, read_splits, runtime_info
from rag_agent.model_release import save_json, staged_model

DATA = ROOT / "output" / "gemini-tuning"
WORK = ROOT / "output" / "local-llm"
BASE_ONNX = ROOT / "output" / "models" / "local-llm-base"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MAX_TOKENS = 2048


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)
    with (WORK / "train.log").open("a", encoding="utf-8") as handle:
        handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}\n")


def encode(tokenizer, example: Example) -> tuple[list[int], int] | None:
    """Prompt and answer ids, and the prompt length; None if longer than MAX_TOKENS."""
    prompt = chat_prompt(example.system, example.user)
    reference = tokenizer.apply_chat_template(
        [{"role": "system", "content": example.system}, {"role": "user", "content": example.user}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if prompt != reference:
        raise SystemExit("rag_agent.llm.local.chat_prompt no longer matches the Qwen3 chat template.")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(example.target + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = prompt_ids + answer_ids
    return (ids, len(prompt_ids)) if len(ids) <= MAX_TOKENS else None


def example_loss(model, ids: list[int], prompt: int, autocast: bool) -> tuple[torch.Tensor, int]:
    """Summed cross-entropy over the answer tokens only (the prompt is masked out)."""
    import torch

    answer = len(ids) - prompt
    tensor = torch.tensor([ids])
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast):
        # Logits only where they predict answer tokens: the last answer+1 positions minus the final one.
        logits = model(input_ids=tensor, logits_to_keep=answer + 1).logits[0, :-1].float()
    labels = tensor[0, prompt:]
    return torch.nn.functional.cross_entropy(logits, labels, reduction="sum"), answer


def sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def adapter_digest(directory: Path) -> str:
    return sha256([directory / "adapter_config.json", directory / "adapter_model.safetensors"])


def checked_adapter(directory: Path) -> dict:
    """Never merge a different checkpoint under a previous run's training record."""
    metadata = json.loads((directory / "atlas-adapter.json").read_bytes())
    if not isinstance(metadata, dict) or metadata.get("base_revision") != LLM_BASE_REVISION:
        raise ValueError("The adapter uses a different Qwen base revision.")
    if metadata.get("adapter_sha256") != adapter_digest(directory):
        raise ValueError("The saved adapter differs from the recorded training run.")
    return metadata


def position_parent(args: argparse.Namespace, data_digest: str) -> str:
    """Keep the training split and adapter architecture fixed for an order experiment."""
    parent = checked_adapter(WORK / "adapter")
    if parent.get("data_sha256") != data_digest:
        raise ValueError("The position trial needs the same training and validation data as its parent.")
    settings = {"rank": args.rank, "alpha": args.alpha, "dropout": args.dropout, "targets": TARGETS}
    if any(parent.get(key) != value for key, value in settings.items()):
        raise ValueError("Match the LoRA settings of the original adapter for the position trial.")
    return parent["adapter_sha256"]


def export(source: Path, output: Path, precision: str, *, metadata: Path | None = None) -> None:
    """Keep the serving model intact if conversion, validation or publication fails."""
    with staged_model(output) as stage, TemporaryDirectory(dir=WORK, prefix="builder-") as cache:
        command = [sys.executable, "-m", "onnxruntime_genai.models.builder", "-i", str(source),
                   "-o", str(stage), "-p", precision, "-e", "cpu", "-c", cache]
        log("export: " + " ".join(command[3:]))
        subprocess.run(command, check=True)
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            if not (stage / name).exists() and (source / name).exists():
                shutil.copy2(source / name, stage / name)
        config_path = stage / "genai_config.json"
        config = json.loads(config_path.read_bytes())
        decoder = config["model"]["decoder"]
        for name in ("tokenizer.json", decoder["filename"], decoder["filename"] + ".data"):
            if not (stage / name).is_file() or not (stage / name).stat().st_size:
                raise ValueError(f"The model builder did not export {name}.")
        decoder.setdefault("session_options", {})["intra_op_num_threads"] = 8
        config_path.write_text(json.dumps(config, indent=4), encoding="utf-8")
        if metadata is not None:
            shutil.copy2(metadata, stage / "atlas-adapter.json")
        save_json(stage / "atlas-runtime.json", {**runtime_info(stage), "precision": precision})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rank", type=int, default=8, help="LoRA adapter rank")
    parser.add_argument("--alpha", type=float, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--accumulate", type=int, default=8, help="examples per optimizer step")
    parser.add_argument("--warmup", type=float, default=0.1, help="share of steps spent warming up")
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--precision", choices=["int4", "int8", "fp32"], default="int4")
    parser.add_argument("--position-trial", action="store_true",
                        help="continue the verified adapter with reordered passages in a separate trial directory")
    parser.add_argument("--fp32", action="store_true", help="train without bfloat16 autocast")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--time-only", action="store_true", help="time a few examples and stop")
    mode.add_argument("--adapter-only", action="store_true", help="train the adapter and stop before merging")
    mode.add_argument("--merge-only", action="store_true", help="merge a verified adapter without retraining")
    mode.add_argument("--export-base", action="store_true", help="export the untuned base to compare")
    mode.add_argument("--export-only", action="store_true", help="export the merged model from the last run")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.position_trial and args.export_base:
        parser.error("The position trial uses a trained adapter and cannot export the untuned base.")
    if min(args.rank, args.epochs, args.accumulate, args.threads) < 1:
        parser.error("Rank, epochs, accumulation and threads must be positive.")
    if not all(math.isfinite(v) and v > 0 for v in (args.lr, args.alpha)):
        parser.error("Learning rate and alpha must be finite and positive.")
    if not 0 <= args.dropout < 1 or not 0 <= args.warmup < 1:
        parser.error("Dropout and warmup must be in [0, 1).")

    WORK.mkdir(parents=True, exist_ok=True)
    if not args.export_only and not (LLM_BASE_DIR / "model.safetensors").is_file():
        raise SystemExit("Download the qwen3-0.6b base model before training or exporting it.")
    if args.export_base:
        export(LLM_BASE_DIR, BASE_ONNX, args.precision)
        log(f"exported base model to {BASE_ONNX}")
        return
    run = WORK / "position-trial" if args.position_trial else WORK
    run.mkdir(parents=True, exist_ok=True)
    destination = run / "onnx" if args.position_trial else LOCAL_LLM_DIR
    merged = run / "merged"
    adapter_dir = run / "adapter"
    if args.time_only:
        fit(args, adapter_dir)
        return
    if args.adapter_only:
        with staged_model(adapter_dir) as staging:
            fit(args, staging)
        return
    if args.merge_only:
        merge(adapter_dir, merged, args.threads)
        return

    # Windows can retain several GiB of CPU tensors after the optimizer is
    # deleted. Exit each worker before the next phase loads another model.
    if not args.export_only:
        worker = [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve())]
        subprocess.run([*worker, *argv, "--adapter-only"], check=True)
        merge_options = ["--position-trial"] if args.position_trial else []
        subprocess.run([*worker, "--threads", str(args.threads), *merge_options, "--merge-only"], check=True)
    saved = merged / "atlas-adapter.json"
    if not saved.is_file():
        # Older checkpoints kept the run record only beside their adapter.
        saved = adapter_dir / saved.name
        if "adapter_sha256" in json.loads(saved.read_bytes()):
            raise ValueError("Merged checkpoint has no matching training record. Retry --merge-only.")
    export(merged, destination, args.precision, metadata=saved)
    log(f"exported tuned model to {destination}")


def fit(args: argparse.Namespace, adapter_dir: Path) -> None:
    try:
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise SystemExit("Use the separate training environment with requirements-llm.txt.") from None
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(LLM_BASE_DIR, local_files_only=True)
    files = [DATA / "train.jsonl", DATA / "validation.jsonl"]
    data_digest = sha256(files)
    train_raw, valid_raw = read_splits(*files)
    trial_info = {}
    if args.position_trial:
        from rag_agent.llm.ordering import ordered_training, rotated

        parent_digest = position_parent(args, data_digest)
        trial_info = {"parent_adapter_sha256": parent_digest, "ordering": "balanced-v1",
                      "validation_orders": ["original", "rotated"], "validation_examples_per_order": len(valid_raw)}
        valid_raw = valid_raw + [rotated(x) for x in valid_raw]
        log(f"Position trial from adapter {parent_digest}, checking both validation orders.")

    def encode_training(epoch: int) -> list[tuple[list[int], int]]:
        rows = ordered_training(train_raw, args.seed + epoch) if args.position_trial else train_raw
        return [e for e in (encode(tokenizer, x) for x in rows) if e]

    train = encode_training(0)
    valid = [e for e in (encode(tokenizer, x) for x in valid_raw) if e]
    if args.position_trial and len(valid) != len(valid_raw):
        raise ValueError("Every validation example must fit in both orders.")
    if not train or not valid:
        raise SystemExit(f"Training and validation both need examples of at most {MAX_TOKENS} tokens.")
    lengths = sorted(len(ids) for ids, _ in train)
    log(f"train {len(train)}/{len(train_raw)} examples, validation {len(valid)}/{len(valid_raw)} "
        f"(over {MAX_TOKENS} tokens skipped); tokens per example median {lengths[len(lengths) // 2]}, "
        f"max {lengths[-1]}, total {sum(lengths)}")

    model = AutoModelForCausalLM.from_pretrained(LLM_BASE_DIR, dtype=torch.float32, local_files_only=True)
    model.config.use_cache = False
    model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
    if args.position_trial:
        model = PeftModel.from_pretrained(model, WORK / "adapter", is_trainable=True, local_files_only=True)
        if position_parent(args, data_digest) != parent_digest:
            raise ValueError("The starting adapter changed while loading.")
    else:
        lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                          target_modules=TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"LoRA rank {args.rank}, alpha {args.alpha}: {trainable:,} trainable parameters")
    autocast = not args.fp32

    if args.time_only:
        model.train()
        first = max(0, len(train) // 2 - 2)
        sample = sorted(train, key=lambda e: len(e[0]))[first:first + 4]
        start = time.perf_counter()
        for ids, prompt in sample:
            loss, count = example_loss(model, ids, prompt, autocast)
            (loss / count).backward()
        per_token = (time.perf_counter() - start) / sum(len(ids) for ids, _ in sample)
        epoch = per_token * sum(lengths)
        log(f"time-only ({'bf16 autocast' if autocast else 'fp32'}): {per_token * 1000:.1f} ms per token, "
            f"about {epoch / 60:.0f} min per epoch")
        return

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps = args.epochs * math.ceil(len(train) / args.accumulate)
    warmup = max(1, round(steps * args.warmup))
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: (s + 1) / warmup if s < warmup else
                                                 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))

    def validation_loss(network) -> float:
        network.eval()
        total = tokens = 0.0
        with torch.no_grad():
            for ids, prompt in valid:
                loss, count = example_loss(network, ids, prompt, autocast)
                total, tokens = total + loss.item(), tokens + count
        network.train()
        return total / tokens

    history = {"step_loss": [], "validation_loss": [validation_loss(model)]}
    log(f"validation loss before training {history['validation_loss'][0]:.4f}; {steps} optimizer steps")
    best = history["validation_loss"][0]
    started = time.perf_counter()
    step = 0
    model.train()
    for epoch in range(args.epochs):
        order = encode_training(epoch) if args.position_trial and epoch else train[:]
        if len(order) != len(train):
            raise ValueError("Changing passage order changed the training batch count.")
        random.Random(args.seed + epoch).shuffle(order)
        for start in range(0, len(order), args.accumulate):
            group = order[start:start + args.accumulate]
            group_tokens = sum(len(ids) - prompt for ids, prompt in group)
            group_loss = 0.0
            for ids, prompt in group:
                loss, _ = example_loss(model, ids, prompt, autocast)
                (loss / group_tokens).backward()  # token-weighted mean over the group
                group_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            history["step_loss"].append(round(group_loss / group_tokens, 5))
            elapsed = time.perf_counter() - started
            log(f"epoch {epoch + 1} step {step}/{steps} loss {group_loss / group_tokens:.4f} "
                f"lr {schedule.get_last_lr()[0]:.2e} elapsed {elapsed / 60:.1f} min, "
                f"about {elapsed / step * (steps - step) / 60:.0f} min left")
        current = validation_loss(model)
        history["validation_loss"].append(round(current, 5))
        log(f"epoch {epoch + 1} validation loss {current:.4f}")
        if current < best:  # Keep the epoch with the lowest validation loss.
            best = current
            model.save_pretrained(adapter_dir, safe_serialization=True)
            history["best_epoch"] = epoch + 1

    if "best_epoch" not in history:
        raise SystemExit("Validation loss did not improve on the starting checkpoint. Nothing exported.")
    if sha256(files) != data_digest:
        raise ValueError("The training files changed during the run. Keep one dataset for the full fit.")
    metadata = {
        "base": "Qwen/Qwen3-0.6B", "base_revision": LLM_BASE_REVISION, "rank": args.rank,
        "alpha": args.alpha, "dropout": args.dropout, "targets": TARGETS, "epochs": args.epochs,
        "lr": args.lr, "accumulate": args.accumulate, "seed": args.seed, "bf16_autocast": autocast,
        "max_tokens": MAX_TOKENS, "train_examples": len(train), "validation_examples": len(valid),
        "data_sha256": data_digest, "adapter_sha256": adapter_digest(adapter_dir),
        "trainable_parameters": trainable, "threads": args.threads, "warmup": args.warmup,
        "minutes": round((time.perf_counter() - started) / 60, 1),
        **trial_info, **history,
    }
    save_json(adapter_dir / "atlas-adapter.json", metadata)
    log(f"best epoch {history['best_epoch']} (validation loss {best:.4f}), adapter saved")


def merge(adapter_dir: Path, merged: Path, threads: int) -> None:
    metadata = checked_adapter(adapter_dir)
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    log("merging verified adapter with the frozen base")
    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(LLM_BASE_DIR, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(LLM_BASE_DIR, dtype=torch.float32, local_files_only=True)
    tuned = PeftModel.from_pretrained(base, adapter_dir, local_files_only=True).merge_and_unload()
    with staged_model(merged) as staging:
        tuned.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        shutil.copy2(LLM_BASE_DIR / "generation_config.json", staging / "generation_config.json")
        save_json(staging / "atlas-adapter.json", metadata)
    log("merged checkpoint saved")


if __name__ == "__main__":
    main()
