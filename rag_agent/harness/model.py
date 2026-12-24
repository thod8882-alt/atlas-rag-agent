"""One Gemini request with tools. Replies are validated here and returned unchanged for the next round."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import requests

from rag_agent.assistant import gemini
from rag_agent.retrieval.evidence import contains_secret
from rag_agent.web.monitor import usage


class ToolsUnsupported(RuntimeError):
    """The configured model rejected the request format."""


class BadCall(RuntimeError):
    """The model wrote a tool call that Gemini could not parse."""


@dataclass(frozen=True)
class Step:
    message: dict[str, Any]
    text: str
    calls: list[dict[str, Any]]


def request(messages: list[dict[str, Any]], system: str, tools: list[dict[str, Any]], *, final: bool) -> Step:
    """final asks for text only. The tools stay declared because earlier messages refer to them."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY in .env to use Gemini.")
    # Signatures are opaque random text and can resemble a key, so check only readable content.
    if contains_secret(system) or any(contains_secret(text) for m in messages for text in _readable(m)):
        raise ValueError("Remove credentials before sending text to Gemini.")
    model = gemini.model_id()
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": messages,
        "tools": [{"functionDeclarations": tools}],
        "toolConfig": {"functionCallingConfig": {"mode": "NONE" if final else "AUTO"}},
        "generationConfig": gemini.chat_config(model),
    }
    meter = usage.get()
    if meter:
        meter.start()
    try:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key}, json=payload, timeout=(5, 60), allow_redirects=False,
        )
        if response.status_code == 400:
            raise ToolsUnsupported("Gemini rejected the tool request.")
        if response.status_code != 200:
            raise RuntimeError(f"Gemini returned HTTP {response.status_code}. Check the key, model and quota.")
        body = response.json()
        if meter:
            tokens = body.get("usageMetadata", {})
            meter.tokens({
                "input_tokens": tokens.get("promptTokenCount"),
                "output_tokens": tokens.get("candidatesTokenCount", 0) + tokens.get("thoughtsTokenCount", 0),
            })
        candidate = body["candidates"][0]
        reason = candidate.get("finishReason")
        if reason in {"MALFORMED_FUNCTION_CALL", "UNEXPECTED_TOOL_CALL"}:
            raise BadCall("Gemini wrote an invalid tool call.")
        if reason == "MAX_TOKENS":
            raise OverflowError
        if reason != "STOP":
            raise RuntimeError("Gemini did not complete the answer.")
        message = candidate["content"]
        parts = message["parts"]
        text = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
        calls = [part["functionCall"] for part in parts if "functionCall" in part]
        if any(not isinstance(call["name"], str) for call in calls):
            raise TypeError
    except requests.RequestException:
        raise RuntimeError("Unable to read a response from Gemini.") from None
    except OverflowError:
        raise ValueError("Gemini reached the response limit. Ask for a shorter answer or split the question.") from None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        raise RuntimeError("Gemini returned an invalid or blocked response.") from None
    if not text and not calls:
        raise RuntimeError("Gemini returned no text.")
    return Step({**message, "role": "model"}, text, calls)


def _readable(message: dict[str, Any]) -> list[str]:
    found = []
    for part in message["parts"]:
        if "text" in part:
            found.append(part["text"])
        if "functionResponse" in part:
            found.append(part["functionResponse"]["response"]["result"])
        if "functionCall" in part:
            found.append(json.dumps(part["functionCall"].get("args", {}), ensure_ascii=False))
    return found
