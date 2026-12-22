"""Local dense embeddings from the pinned Qwen3-Embedding-0.6B INT8 ONNX export.

Qwen3 reads its vector from the last real token, the <|endoftext|> marker the
tokenizer appends. Questions carry a task instruction; passages do not.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rag_agent.config import QWEN_DIR

_LOCK = Lock()
_BATCH_SIZE = 4
MAX_TOKENS = 512
DIMENSIONS = 1024
# The model card's retrieval instruction. Wording matters: a paraphrase of it cut
# top-1 accuracy on the fictional benchmark from 82.5% to 52.5%.
INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"


@lru_cache(maxsize=1)
def _load() -> tuple[Any, Any]:
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except (ImportError, OSError) as exc:
        raise ValueError("Install requirements-bge.txt to use Qwen3.") from exc
    weights = QWEN_DIR / "model_quantized.onnx"
    vocab = QWEN_DIR / "tokenizer.json"
    if not weights.is_file() or not vocab.is_file():
        raise ValueError("Run download_model.py --model qwen3-embedding first.")
    tokenizer = Tokenizer.from_file(str(vocab))
    pad = tokenizer.token_to_id("<|endoftext|>")
    if pad is None:
        raise ValueError("The Qwen3 tokenizer is missing <|endoftext|>. Run download_model.py again.")
    # Truncation keeps the appended <|endoftext|>, so the last real token is always the marker.
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.enable_padding(pad_id=pad, pad_token="<|endoftext|>", direction="right")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def _encode(texts: list[str]) -> NDArray[np.float32]:
    vectors = np.empty((len(texts), DIMENSIONS), dtype=np.float32)
    with _LOCK:
        tokenizer, session = _load()
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = tokenizer.encode_batch(texts[start:start + _BATCH_SIZE])
            mask = np.asarray([item.attention_mask for item in batch], dtype=np.int64)
            inputs = {"input_ids": np.asarray([item.ids for item in batch], dtype=np.int64), "attention_mask": mask}
            hidden = session.run(["last_hidden_state"], inputs)[0]
            last = mask.sum(axis=1) - 1
            vectors[start:start + len(batch)] = hidden[np.arange(len(batch)), last]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Qwen3 returned an invalid vector.")
    return vectors / norms


def encoding() -> str:
    """Settings that shape every vector. Caches and adapters built with other settings are not reused."""
    instruction = hashlib.sha256(INSTRUCTION.encode()).hexdigest()[:12]
    return f"int8-last-token-{MAX_TOKENS}-{instruction}"


def encode_passages(texts: list[str]) -> NDArray[np.float32]:
    return _encode(texts)


def encode_queries(texts: list[str]) -> NDArray[np.float32]:
    return _encode([INSTRUCTION + text for text in texts])
