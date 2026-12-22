"""Download and verify the pinned local inference and training models."""

import argparse
import hashlib
import json
from pathlib import Path

import requests

from rag_agent.config import (
    BGE_DIR, BGE_MODEL, BGE_REVISION, LLM_BASE_DIR, LLM_BASE_MODEL, LLM_BASE_REVISION,
    MODEL_DIR, MODEL_REVISION, QWEN_DIR, QWEN_MODEL, QWEN_REVISION,
    RERANKER_DIR, RERANKER_MODEL, RERANKER_REVISION, RERANKER_TRAIN_DIR, RERANKER_TRAIN_MODEL, RERANKER_TRAIN_SPEC,
)

# Git blob IDs for the two JSON files and the LFS SHA-256 for the weights.
FILES = {
    "config.json": (202, "7df26884a1aaaefbd7a30b37c32a25477cfb4c0e"),
    "tokenizer.json": (683666, "3e511f68ccf95c33b9ffd214a94c6d25bdb3034f"),
    "model.safetensors": (30236760, "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2"),
}
BGE_FILES = {
    "tokenizer.json": (17082821, "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790"),
    "onnx/model_int8.onnx": (568456694, "a206e10e995aa2a833924bcd725ba5dd6c3425cd34bac3cf2b5677cd2a1c51d6"),
}

QWEN_FILES = {
    "tokenizer.json": (11423705, "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
    "onnx/model_quantized.onnx": (1120604114, "b39d0623bfc7d2dfc2dcc0d32152c5c5b8d61e9e74679e8222dcce5cf32486b9"),
}

RERANKER_FILES = {
    "tokenizer.json": (17082900, "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3"),
    "onnx/model_int8.onnx": (570727094, "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d"),
}


# Qwen3-0.6B for local LoRA tuning (finetune_llm.py). Needs the training packages in requirements-llm.txt.
LLM_FILES = {
    "config.json": (726, "f5c3703b78ae2a478ae15b247e9f855e0ce2107b"),
    "generation_config.json": (239, "20a8a9156fc8c3f25295ca067f61fdf120d517c5"),
    "tokenizer_config.json": (9732, "417d038a63fa3de29cfde265caedae14d1a58d92"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
    "merges.txt": (1671853, "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "model.safetensors": (1503300328, "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
}


def verified(path: Path, size: int, digest: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    if len(digest) == 40:
        return hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest() == digest
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def model_sources() -> dict[str, tuple[str, str, Path, dict[str, tuple[int, str]]]]:
    spec = json.loads(RERANKER_TRAIN_SPEC.read_bytes())
    training = {name: (row["bytes"], row["sha256"]) for name, row in spec["files"].items()}
    return {
        "potion-base-8M": ("minishlab/potion-base-8M", MODEL_REVISION, MODEL_DIR, FILES),
        BGE_MODEL: ("Xenova/bge-m3", BGE_REVISION, BGE_DIR, BGE_FILES),
        QWEN_MODEL: ("Qdrant/Qwen3-Embedding-0.6B-onnx", QWEN_REVISION, QWEN_DIR, QWEN_FILES),
        RERANKER_MODEL: ("onnx-community/bge-reranker-v2-m3-ONNX", RERANKER_REVISION, RERANKER_DIR, RERANKER_FILES),
        LLM_BASE_MODEL: ("Qwen/Qwen3-0.6B", LLM_BASE_REVISION, LLM_BASE_DIR, LLM_FILES),
        RERANKER_TRAIN_MODEL: (spec["repo"], spec["revision"], RERANKER_TRAIN_DIR, training),
    }


def install(model: str = "potion-base-8M") -> None:
    try:
        repo, revision, directory, files = model_sources()[model]
    except KeyError:
        raise ValueError(f"Unknown model {model!r}.") from None
    directory.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in files.items():
        path = directory / Path(name).name
        if not verified(path, size, digest):
            tmp = path.with_suffix(".part")
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
            with requests.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with tmp.open("wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        if handle.tell() + len(block) > size:
                            raise ValueError(f"Unexpected size for {name}.")
                        handle.write(block)
            if not verified(tmp, size, digest):
                raise ValueError(f"Integrity check failed for {name}. Rerun to retry.")
            tmp.replace(path)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(model_sources()), default="potion-base-8M")
    args = parser.parse_args()
    try:
        install(args.model)
    except requests.RequestException as error:
        status = error.response.status_code if error.response is not None else type(error).__name__
        raise SystemExit(f"Download failed ({status}). Retry or use local-tfidf.") from None
