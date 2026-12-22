"""Search with your own model: a base encoder plus the question adapter trained by finetune.py.

The base is BGE-M3 or Qwen3-Embedding-0.6B, whichever finetune.py found better.
Passages keep their plain base-model vectors. Only a question's vector passes through
your trained matrix, which moves it toward the passages that answer it.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from functools import lru_cache
from typing import Any
from zipfile import BadZipFile

import numpy as np
from numpy.typing import NDArray

from rag_agent.config import (
    BGE_MODEL, BGE_REVISION, MY_MODEL_DIR, QWEN_MODEL, QWEN_REVISION, bge_ready, my_model_ready, qwen_ready,
)

INFO_FILE = "atlas-model.json"
ADAPTER_FILE = "adapter.npz"
DIMENSIONS = 1024
BASES = {BGE_MODEL: (BGE_REVISION, bge_ready), QWEN_MODEL: (QWEN_REVISION, qwen_ready)}


def version(weights: NDArray[np.float32], revision: str) -> str:
    return hashlib.sha256(weights.tobytes() + revision.encode()).hexdigest()[:20]


def encoding(base: str) -> str:
    """The base model's current encoding settings, saved beside the adapter trained with them."""
    from rag_agent.retrieval import bge, qwen
    return qwen.encoding() if base == QWEN_MODEL else bge.ENCODING


@lru_cache(maxsize=1)
def info() -> dict[str, Any]:
    """Training details saved beside the adapter: base model, version, cut-off and scores."""
    if not my_model_ready():
        raise ValueError("Run finetune.py to create your model, or choose another search mode.")
    try:
        data = json.loads((MY_MODEL_DIR / INFO_FILE).read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError("Your model's settings are unreadable. Run finetune.py again.") from exc
    if not isinstance(data, dict):
        raise ValueError("Your model's settings are incomplete. Run finetune.py again.")
    base = data.get("base")
    if not isinstance(base, str) or base not in BASES:
        raise ValueError("Your model uses an unknown base model. Run finetune.py again.")
    revision, ready = BASES[base]
    if data.get("base_revision") != revision:
        raise ValueError(f"Your model was trained on a different {base} download. Run finetune.py again.")
    if not ready():
        raise ValueError(f"Your model needs {base}. Run download_model.py --model {base}.")
    if "encoding" in data and data["encoding"] != encoding(base):
        raise ValueError(f"Your model was trained with different {base} encoding settings. Run finetune.py again.")
    floor = data.get("min_similarity")
    if not isinstance(data.get("version"), str) or type(floor) not in (int, float) or not 0 <= floor < 1:
        raise ValueError("Your model's settings are incomplete. Run finetune.py again.")
    return data


@lru_cache(maxsize=1)
def adapter() -> NDArray[np.float32]:
    details = info()
    try:
        with np.load(MY_MODEL_DIR / ADAPTER_FILE, allow_pickle=False) as saved:
            matrix = np.asarray(saved["weights"], dtype=np.float32)
    except (OSError, ValueError, KeyError, EOFError, BadZipFile, TypeError) as exc:
        raise ValueError("Your model's adapter is unreadable. Run finetune.py again.") from exc
    if matrix.shape != (DIMENSIONS, DIMENSIONS) or not np.isfinite(matrix).all():
        raise ValueError("Your model's adapter is damaged. Run finetune.py again.")
    if details.get("format") in (2, 3) and version(matrix, details["base_revision"]) != details["version"]:
        raise ValueError("Your model's version does not match its weights. Run finetune.py again.")
    return matrix


def adapt(vectors: NDArray[np.float32], matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    """Apply an adapter to unit question vectors and return unit vectors."""
    moved = vectors @ matrix.T
    norms = np.linalg.norm(moved, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms < 1e-9):
        raise ValueError("Your model returned an invalid vector.")
    return (moved / norms).astype(np.float32)


def _base() -> tuple[Callable[[list[str]], NDArray[np.float32]], Callable[[list[str]], NDArray[np.float32]]]:
    """The base model's passage and question encoders."""
    if info()["base"] == QWEN_MODEL:
        from rag_agent.retrieval import qwen
        return qwen.encode_passages, qwen.encode_queries
    from rag_agent.retrieval import bge
    return bge.encode, bge.encode


def encode_queries(texts: list[str]) -> NDArray[np.float32]:
    return adapt(_base()[1](texts), adapter())


def encode_passages(texts: list[str]) -> NDArray[np.float32]:
    return _base()[0](texts)


def reset() -> None:
    """Forget the loaded adapter after finetune.py replaces it."""
    info.cache_clear()
    adapter.cache_clear()
