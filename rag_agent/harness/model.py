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


class RateLimited(RuntimeError):
    """Gemini's quota is used up for now. wait is the seconds it asks for, or None if waiting won't help."""

    def __init__(self, wait: float | None, daily: bool) -> None:
        super().__init__("Today's Gemini quota is used up. Try again tomorrow or check your plan." if daily
                         else "Gemini is limiting requests. Wait a minute and try again.")
        self.wait = wait


class Busy(RateLimited):
    """Gemini is overloaded for a moment (HTTP 503)."""

    def __init__(self) -> None:
        RuntimeError.__init__(self, "Gemini is busy. Try again in a minute.")
        self.wait = 3.0


@dataclass(frozen=True)
class Step:
    message: dict[str, Any]
    text: str
    calls: list[dict[str, Any]]


def request(messages: list[dict[str, Any]], system: str, tools: list[dict[str, Any]], *, final: bool) -> Step:
    """final asks for text only. Pass no tools if the model calls one anyway."""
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
        "generationConfig": gemini.chat_config(model),
    }
    if tools:
        payload["tools"] = [{"functionDeclarations": tools}]
        payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE" if final else "AUTO"}}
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
        if response.status_code == 429:
            raise _rate_limited(response)
        if response.status_code == 503:
            raise Busy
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


def _rate_limited(response: requests.Response) -> RateLimited:
    """Read the quota type and retry delay, for example "retryDelay": "21s"."""
    wait, daily = None, False
    try:
        for detail in response.json()["error"]["details"]:
            daily = daily or any("PerDay" in item.get("quotaId", "") for item in detail.get("violations", []))
            if "retryDelay" in detail:
                wait = float(detail["retryDelay"].removesuffix("s"))
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return RateLimited(None if daily else wait, daily)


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
