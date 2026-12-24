"""The backup brain: a model on this PC, run by Ollama, for when Gemini is offline, busy or limited."""
from __future__ import annotations

import ctypes
import json
import os
import re
import sys
from typing import Any

import requests

from rag_agent.harness.context import clip
from rag_agent.harness.model import Step, _readable
from rag_agent.retrieval.evidence import contains_secret
from rag_agent.web.monitor import usage

URL = "http://127.0.0.1:11434/api/chat"  # Loopback only, so a setting can never send chats elsewhere.
RESULT_CHARS = 3_000  # A small model on a CPU reads slowly.
TIMEOUT = 180
MIN_FREE_GB = 1.5  # Beyond the model itself, so that the rest of the PC stays responsive.


def name() -> str:
    """The configured model, or an empty string when there is no backup."""
    choice = os.getenv("ATLAS_LOCAL_MODEL", "").strip()
    # Ollama can also relay to hosted models, whose names end in cloud.
    if choice and (not re.fullmatch(r"[a-z0-9][a-z0-9._-]*(?::[a-z0-9._-]+)?", choice) or choice.endswith("cloud")):
        raise ValueError("Set ATLAS_LOCAL_MODEL to a model installed in Ollama, such as qwen3.5:4b.")
    return choice


def _free_gb() -> float | None:
    """Available memory on Windows. Other systems return None and skip the check."""
    if sys.platform != "win32":
        return None

    class Status(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (field, ctypes.c_ulonglong) for field in ("total", "free", "page_total", "page_free", "virtual_total",
                                                      "virtual_free", "extended")]

    status = Status(size=ctypes.sizeof(Status))
    return status.free / 1024 ** 3 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None


def _room(session: requests.Session) -> None:
    """Refuse to load the model when that would leave the PC short of memory. A loaded model is already paid for."""
    free = _free_gb()
    if free is None:
        return
    base = URL.removesuffix("/chat")
    loaded = session.get(base + "/ps", timeout=(3, 10), allow_redirects=False).json().get("models", [])
    if any(item["name"] == name() for item in loaded):
        return
    sizes = {item["name"]: item["size"] for item in
             session.get(base + "/tags", timeout=(3, 10), allow_redirects=False).json().get("models", [])}
    if name() not in sizes:
        raise RuntimeError(f"Install the backup model with: ollama pull {name()}")
    if free < sizes[name()] / 1024 ** 3 + MIN_FREE_GB:
        raise RuntimeError("Not enough free memory for the backup model. Close some programs and try again.")


def _schema(value: Any) -> Any:
    """Gemini writes types in capitals. JSON Schema uses lower case."""
    if isinstance(value, dict):
        return {k: v.lower() if k == "type" and isinstance(v, str) else _schema(v) for k, v in value.items()}
    return [_schema(v) for v in value] if isinstance(value, list) else value


def _convert(messages: list[dict[str, Any]], system: str) -> list[dict[str, Any]]:
    """The conversation so far, including tool results that Gemini already asked for."""
    result: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for message in messages:
        parts = message["parts"]
        for part in parts:
            if "functionResponse" in part:
                reply = part["functionResponse"]
                result.append({"role": "tool", "tool_name": reply["name"],
                               "content": clip(reply["response"]["result"], RESULT_CHARS)})
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        calls = [{"function": {"name": p["functionCall"]["name"], "arguments": p["functionCall"].get("args") or {}}}
                 for p in parts if "functionCall" in p]
        if text or calls:
            item: dict[str, Any] = {"role": "assistant" if message["role"] == "model" else "user", "content": text}
            result.append(item | ({"tool_calls": calls} if calls else {}))
    return result


def request(messages: list[dict[str, Any]], system: str, tools: list[dict[str, Any]], *, final: bool) -> Step:
    """Same contract as model.request."""
    if contains_secret(system) or any(contains_secret(text) for m in messages for text in _readable(m)):
        raise ValueError("Remove credentials before sending text to a model.")
    payload: dict[str, Any] = {
        "model": name(), "messages": _convert(messages, system), "stream": False, "think": False, "keep_alive": "2m",
        "options": {"num_ctx": 8192, "num_predict": 800, "temperature": 0.3},
    }
    if tools and not final:
        payload["tools"] = [{"type": "function", "function": _schema(tool)} for tool in tools]
    meter = usage.get()
    if meter:
        meter.start(local=True)
    try:
        # Session settings ignore proxies, which must not see a local conversation.
        with requests.Session() as session:
            session.trust_env = False
            _room(session)
            response = session.post(URL, json=payload, timeout=(3, TIMEOUT), allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f"Ollama returned HTTP {response.status_code}. Check that {name()} is installed.")
        message = response.json()["message"]
        text = message.get("content", "").strip()
        calls = []
        for item in message.get("tool_calls") or []:
            args = item["function"].get("arguments") or {}
            calls.append({"name": item["function"]["name"], "args": json.loads(args) if isinstance(args, str) else args})
        if any(not isinstance(call["name"], str) for call in calls):
            raise TypeError
    except requests.RequestException:
        raise RuntimeError("The local model did not answer. Check that Ollama is running.") from None
    except (KeyError, TypeError, ValueError, AttributeError):
        raise RuntimeError("The local model returned an invalid reply.") from None
    if not text and not calls:
        raise RuntimeError("The local model returned no text.")
    parts = ([{"text": text}] if text else []) + [{"functionCall": call} for call in calls]
    return Step({"role": "model", "parts": parts}, text, calls)
