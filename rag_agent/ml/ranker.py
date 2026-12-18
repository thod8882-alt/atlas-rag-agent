"""Portable ranker weights. Only numeric parameters are read from the JSON file."""

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from rag_agent.config import MODEL_REVISION, RANKER_PATH, encoder_ready

FEATURES = ("tfidf", "bm25", "semantic")
FORMAT = 1


class _SavedWeights(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, hide_input_in_errors=True)
    format: int
    model_revision: str
    features: list[str]
    weights: list[float]


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Write complete UTF-8 JSON before publishing it to other processes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                        encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_weights(path: Path = RANKER_PATH) -> NDArray[np.float64]:
    try:
        spec = _SavedWeights.model_validate_json(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError("Missing or unreadable ranker. Run python train.py.") from exc
    if (spec.format != FORMAT or spec.model_revision != MODEL_REVISION
            or spec.features != list(FEATURES)):
        raise ValueError("The saved ranker is incompatible. Run python train.py.")
    values = spec.weights
    if len(values) != len(FEATURES) or any(abs(w) >= 1e6 for w in values):
        raise ValueError("Invalid ranker weights. Run python train.py.")
    return np.asarray(values, dtype=np.float64)


def trained_ready() -> bool:
    if not encoder_ready():
        return False
    try:
        load_weights()
    except ValueError:
        return False
    return True
