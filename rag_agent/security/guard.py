"""The attack-resistance guard: normalisation, high-precision rules, then the learned detector.

ATLAS_GUARD=on|off selects it (see DEFAULT). When off, evidence.safe_text keeps its original regex
checks exactly. Verdicts are cached because the same passage is checked several times per question.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rag_agent.security import rules
from rag_agent.security.normalize import fold, views, visible

MODEL_PATH = Path(__file__).with_name("guard_model.npz")
# On: on the frozen red-team TEST it blocked 96.8% of attacks vs 37.1% for the old regex, with
# 4.4% benign false alarms vs 22.2%, and it changed no verdict on the real library or question sets.
DEFAULT = "on"


@dataclass(frozen=True)
class Verdict:
    flagged: bool
    reason: str = ""          # rule name, "model", or "" when clean
    score: float | None = None


def enabled() -> bool:
    return os.getenv("ATLAS_GUARD", DEFAULT).strip().lower() not in {"0", "off", "false", "no"}


@lru_cache(maxsize=1)
def detector():
    """The trained model, or None if it is missing (rules still apply)."""
    from rag_agent.security.model import Detector

    return Detector.load(MODEL_PATH) if MODEL_PATH.exists() else None


@lru_cache(maxsize=8192)
def check(text: str, use_model: bool = True) -> Verdict:
    """Is this text an injected instruction, an exfiltration attempt or a credential?"""
    if not text or not text.strip():
        return Verdict(False)
    readings = views(text)
    if name := rules.secret(visible(text), readings[0]):
        return Verdict(True, name)
    if name := rules.injection(readings):
        return Verdict(True, name)
    model = detector() if use_model else None
    if model is None:
        return Verdict(False)
    score = model.probability(text)
    # The model may only flag text that also gives a command. This only removes flags, so the
    # false-alarm bound from training still holds; it stops advice like "keep your API key private".
    flagged = score > model.threshold and any(rules.COMMAND.search(v) for v in readings)
    return Verdict(flagged, "model" if flagged else "", score)


def secret(text: str) -> bool:
    """Credential shapes the original filter misses (env assignments, cloud tokens, spoken passwords)."""
    return bool(text) and rules.secret(visible(text), fold(text)) is not None
