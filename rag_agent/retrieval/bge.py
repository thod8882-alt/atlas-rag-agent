"""Local dense embeddings from the pinned BGE-M3 INT8 ONNX export."""
from __future__ import annotations

from functools import lru_cache
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rag_agent.config import BGE_DIR

_LOCK = Lock()
_BATCH_SIZE = 4
MAX_TOKENS = 512
# Settings that shape every vector. Caches and adapters built with other settings are not reused.
ENCODING = f"int8-cls-{MAX_TOKENS}"


@lru_cache(maxsize=1)
def _load() -> tuple[Any, Any]:
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except (ImportError, OSError) as exc:
        raise ValueError("Install requirements-bge.txt to use bge-m3.") from exc
    weights = BGE_DIR / "model_int8.onnx"
    vocab = BGE_DIR / "tokenizer.json"
    if not weights.is_file() or not vocab.is_file():
        raise ValueError("Run download_model.py --model bge-m3 before selecting bge-m3.")
    tokenizer = Tokenizer.from_file(str(vocab))
    tokenizer.enable_truncation(max_length=MAX_TOKENS)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("<pad>"), pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def encode(texts: list[str]) -> NDArray[np.float32]:
    """Batch and normalize CLS vectors identically for documents and queries."""
    vectors = np.empty((len(texts), 1024), dtype=np.float32)
    # Multi-part questions can reach the encoder simultaneously. Bound peak memory
    # and avoid loading multiple copies on the first request.
    with _LOCK:
        tokenizer, session = _load()
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = tokenizer.encode_batch(texts[start:start + _BATCH_SIZE])
            inputs = {
                "input_ids": np.asarray([item.ids for item in batch], dtype=np.int64),
                "attention_mask": np.asarray([item.attention_mask for item in batch], dtype=np.int64),
            }
            hidden = session.run(["last_hidden_state"], inputs)[0]
            vectors[start:start + len(batch)] = hidden[:, 0, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("BGE-M3 returned an invalid vector.")
    return vectors / norms
