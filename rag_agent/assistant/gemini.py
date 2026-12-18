"""Server-side Gemini text generation. Only the verified coordinator selects citations."""
from __future__ import annotations

import os
import re
from typing import Any

import requests

from rag_agent.config import DEFAULT_GEMINI_MODEL
from rag_agent.knowledge.evidence import contains_secret
from rag_agent.web.monitor import usage


def configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def model_name() -> str:
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    if not re.fullmatch(r"gemini-[a-z0-9][a-z0-9.-]{0,79}", model):
        raise ValueError("Set GEMINI_MODEL to a Gemini model ID in .env.")
    return model


def generate(content: str, *, system: str = "") -> str:
    """Request JSON evidence for a system prompt, plain text for the CLI baseline."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY in .env to use Gemini.")
    if contains_secret(content):
        raise ValueError("Remove credentials before sending text to Gemini.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name()}:generateContent"
    config: dict[str, Any] = {"maxOutputTokens": 2048}
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": content}]}],
        "generationConfig": config,
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
        config["responseMimeType"] = "application/json"

    meter = usage.get()
    if meter:
        meter.start()
    try:
        response = requests.post(
            url, headers={"x-goog-api-key": key}, json=payload,
            timeout=(5, 60), allow_redirects=False,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Gemini returned HTTP {response.status_code}. Check the key, model and quota."
            )
        body = response.json()
        if meter:
            tokens = body.get("usageMetadata", {})
            meter.tokens({
                "input_tokens": tokens.get("promptTokenCount"),
                "output_tokens": tokens.get("candidatesTokenCount", 0) + tokens.get("thoughtsTokenCount", 0),
            })
        candidate = body["candidates"][0]
        if candidate.get("finishReason") != "STOP":
            raise RuntimeError("Gemini did not complete the answer.")
        text = "".join(
            part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought")
        ).strip()
    except requests.RequestException:
        raise RuntimeError("Unable to read a response from Gemini.") from None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        raise RuntimeError("Gemini returned an invalid or blocked response.") from None
    if not text:
        raise RuntimeError("Gemini returned no text.")
    return text
