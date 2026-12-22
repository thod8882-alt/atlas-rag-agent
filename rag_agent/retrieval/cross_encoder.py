"""Local cross-encoder relevance from the pinned bge-reranker-v2-m3 INT8 ONNX export.

A cross-encoder reads the question and a passage together, so it judges whether the
passage answers the question rather than whether the two share words. Atlas uses it
to reorder candidate passages and, offline, to pick the answering sentence or decline.
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rag_agent.config import RERANKER_DIR, RERANKER_REVISION, ROOT, reranker_ready

_LOCK = Lock()
MAX_TOKENS = 512
THRESHOLD_FILE = "atlas-threshold.json"
# Used until calibrate_cross_encoder.py writes a threshold measured on your library.
DEFAULT_THRESHOLD = 0.1


def model_dir() -> Path:
    """A trial can select its own export without replacing the downloaded model."""
    configured = os.getenv("ATLAS_CROSS_ENCODER_DIR", "").strip()
    return ROOT / configured if configured else RERANKER_DIR


@lru_cache(maxsize=1)
def _verified_model(directory: Path) -> tuple[str, str]:
    if directory == RERANKER_DIR:
        return RERANKER_REVISION, ""
    try:
        info = json.loads((directory / "atlas-model.json").read_bytes())
        with (directory / "model_int8.onnx").open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if "tokenizer_sha256" in info:
            with (directory / "tokenizer.json").open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != info["tokenizer_sha256"]:
                    raise ValueError
        if info["version"] != digest or not isinstance(info["split_fingerprint"], str) or not info["split_fingerprint"]:
            raise ValueError
        return digest, info["split_fingerprint"]
    except (ValueError, OSError, TypeError, KeyError):
        raise ValueError("Check the trial reranker weights and atlas-model.json.") from None


def model_revision(fingerprint: str | None = None) -> str:
    revision, split = _verified_model(model_dir())
    if split and fingerprint is not None and fingerprint != split:
        raise ValueError("The reranker was trained with a different question split.")
    return revision


def requested() -> bool:
    flag = os.getenv("ATLAS_CROSS_ENCODER", "true").strip().lower()
    return flag not in {"0", "false", "off", "no"}


def enabled() -> bool:
    """On when the model is installed, unless ATLAS_CROSS_ENCODER turns it off."""
    return requested() and reranker_ready(model_dir())


@lru_cache(maxsize=1)
def _load(directory: Path) -> tuple[Any, Any]:
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except (ImportError, OSError) as exc:
        raise ValueError("Install requirements-bge.txt to use the cross-encoder.") from exc
    _verified_model(directory)
    weights = directory / "model_int8.onnx"
    vocab = directory / "tokenizer.json"
    if not weights.is_file() or not vocab.is_file():
        raise ValueError("Run download_model.py --model bge-reranker first.")
    tokenizer = Tokenizer.from_file(str(vocab))
    # Long passages lose their tail, never the question.
    tokenizer.enable_truncation(max_length=MAX_TOKENS, strategy="only_second")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(weights), options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def score(query: str, texts: list[str]) -> NDArray[np.float32]:
    """Relevance in [0, 1] for each text against the query.

    Pairs run one at a time: the INT8 model quantizes activations per batch, so a
    pair's score would otherwise shift with its neighbours and break the threshold.
    """
    scores = np.empty(len(texts), dtype=np.float32)
    try:
        with _LOCK:
            tokenizer, session = _load(model_dir())
            for i, text in enumerate(texts):
                pair = tokenizer.encode(query, text)
                inputs = {"input_ids": np.asarray([pair.ids], dtype=np.int64),
                          "attention_mask": np.asarray([pair.attention_mask], dtype=np.int64)}
                scores[i] = float(session.run(["logits"], inputs)[0][0][0])
    except (ValueError, MemoryError):
        raise
    except Exception as exc:
        # Tokenizers can raise a plain Exception for overlong questions. Both
        # retrieval and quote selection handle model failures as ValueError.
        raise ValueError("The cross-encoder could not score these passages.") from exc
    if not np.isfinite(scores).all():
        raise ValueError("The cross-encoder returned an invalid score.")
    return (1 / (1 + np.exp(-scores))).astype(np.float32)


def threshold() -> float:
    """Below this best-sentence score, offline answers decline instead of quoting."""
    return _threshold(model_dir())


@lru_cache(maxsize=1)
def _threshold(directory: Path) -> float:
    try:
        settings = json.loads((directory / THRESHOLD_FILE).read_bytes())
        value = settings["threshold"]
        if type(value) not in (int, float) or not 0 <= value < 1:
            raise ValueError
        if directory != RERANKER_DIR:
            revision, split = _verified_model(directory)
            if settings.get("model_revision") != revision or settings.get("split_fingerprint", split) != split:
                raise ValueError
        elif settings.get("model_revision", RERANKER_REVISION) != RERANKER_REVISION:
            return DEFAULT_THRESHOLD
        return float(value)
    except (OSError, ValueError, KeyError, TypeError):
        if directory != RERANKER_DIR:
            raise ValueError("Calibrate this reranker with finetune_reranker.py threshold.") from None
        return DEFAULT_THRESHOLD


def reset() -> None:
    """Forget weights, provenance and the cutoff when switching models in one process."""
    with _LOCK:
        _load.cache_clear()
        _threshold.cache_clear()
        _verified_model.cache_clear()
