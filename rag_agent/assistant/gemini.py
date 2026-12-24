"""Server-side Gemini text generation. Only the verified coordinator selects citations."""
from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any

import requests

from rag_agent.config import DEFAULT_GEMINI_MODEL
from rag_agent.retrieval.evidence import contains_secret
from rag_agent.web.monitor import usage


def general_configured() -> bool:
    """Only Gemini credentials enable general conversation."""
    return bool(os.getenv("GEMINI_API_KEY", "").strip()) or vertex_settings() is not None


def _selector() -> str:
    choice = os.getenv("ANSWER_LLM", "").strip().lower() or "gemini"
    if choice not in {"gemini", "local", "off"}:
        raise ValueError("Set ANSWER_LLM to gemini, local or off in .env.")
    return choice


def document_model() -> str:
    """Keep local documents on the PC even when a separate chat key is set."""
    choice = _selector()
    if choice == "local":
        from rag_agent.llm import local
        return "qwen" if local.ready() else "local-missing"
    return "gemini" if choice == "gemini" and general_configured() else "extractive"


def configured() -> bool:
    """Whether document answers can use a language model for quote selection."""
    return document_model() in {"gemini", "qwen"}


def local_llm() -> bool:
    """ANSWER_LLM=local picks quotes with the LoRA-tuned model on this PC instead of Gemini.

    Only document answers use it; general chat still needs Gemini.
    """
    return _selector() == "local"


def vertex_settings() -> tuple[str, str, str] | None:
    """A tuned model on Vertex AI, used instead of GEMINI_API_KEY when all three are set.

    GEMINI_VERTEX_ENDPOINT is the tuned model's endpoint, either its number or the full
    projects/.../locations/.../endpoints/... resource name printed by tune_gemini.py.
    """
    names = ("GEMINI_VERTEX_PROJECT", "GEMINI_VERTEX_LOCATION", "GEMINI_VERTEX_ENDPOINT")
    project, location, endpoint = (os.getenv(name, "").strip() for name in names)
    if not (project or location or endpoint):
        return None
    if not (project and location and endpoint):
        raise ValueError("Set GEMINI_VERTEX_PROJECT, GEMINI_VERTEX_LOCATION and GEMINI_VERTEX_ENDPOINT together.")
    if not re.fullmatch(r"[a-z][a-z0-9-]{4,29}", project) or not re.fullmatch(r"[a-z0-9-]{2,30}", location):
        raise ValueError("Check GEMINI_VERTEX_PROJECT and GEMINI_VERTEX_LOCATION in .env.")
    if re.fullmatch(r"\d{1,30}", endpoint):
        endpoint = f"projects/{project}/locations/{location}/endpoints/{endpoint}"
    if not re.fullmatch(r"projects/[a-z0-9-]{1,30}/locations/[a-z0-9-]{2,30}/endpoints/\d{1,30}", endpoint):
        raise ValueError("Set GEMINI_VERTEX_ENDPOINT to the tuned model's endpoint number or resource name.")
    return project, location, endpoint


def model_name() -> str:
    if document_model() == "qwen":
        label = "tuned Qwen3-0.6B on this PC"
        if not general_configured():
            return label
        return f"{_gemini_name()} (documents: {label})"
    return _gemini_name() if general_configured() else "offline"


def _gemini_name() -> str:
    vertex = vertex_settings()
    if vertex:
        return "tuned Gemini (Vertex endpoint " + vertex[2].rsplit("/", 1)[-1] + ")"
    return model_id()


def model_id() -> str:
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    if not re.fullmatch(r"gemini-[a-z0-9][a-z0-9.-]{0,79}", model):
        raise ValueError("Set GEMINI_MODEL to a Gemini model ID in .env.")
    return model


def generate(content: str, *, system: str = "") -> str:
    """Request JSON evidence when a system prompt is provided."""
    if system:
        choice = _selector()
        if choice == "local":
            return _local_request(content, system)
        if choice == "off":
            raise ValueError("Model selection is disabled for documents.")
    return _request([("user", content)], system, json_mode=bool(system))


def _local_request(content: str, system: str) -> str:
    """Quote selection by the tuned local model. Nothing leaves this PC."""
    from rag_agent.llm import local

    if not local.ready():
        raise ValueError("ANSWER_LLM=local needs the tuned model: run finetune_llm.py, "
                         "and install onnxruntime-genai in .venv.")
    meter = usage.get()
    if meter:
        meter.start(local=True)
    try:
        text = local.generate(system, content)
    except ValueError:
        raise
    except Exception:  # Model load or runtime errors. Never expose internals.
        raise RuntimeError("The local model could not answer.") from None
    if not text:
        raise RuntimeError("The local model returned no text.")
    return text


def converse(question: str, history: list[dict[str, Any]]) -> str:
    """Use only the most recent turns of this general conversation."""
    messages = [("model" if item["role"] == "assistant" else "user", item["content"][:4000])
                for item in history[-6:]]
    messages.append(("user", question))
    return _request(messages, (
        "You are Atlas, a general-purpose assistant. Respond in the user's language unless asked otherwise. "
        "Follow the requested format exactly. Check calculations, constraints and edge cases before answering. "
        "Give a concise answer and explain key assumptions where useful. If a missing fact changes the answer, "
        "identify it or ask one focused question. Be honest about uncertainty. "
        "You cannot access files, live websites, private accounts or external tools in this chat."
    ), json_mode=False, general_chat=True)


def chat_config(model: str) -> dict[str, Any]:
    """Output and thinking limits for Chat, with or without tools."""
    config: dict[str, Any] = {"maxOutputTokens": 2048}
    if re.match(r"gemini-(?:[34][.-]|helium)", model):  # These think before answering.
        effort = os.getenv("GEMINI_THINKING_LEVEL", "medium").strip().lower() or "medium"
        if effort not in {"default", "minimal", "low", "medium", "high"}:
            raise ValueError("Choose default, minimal, low, medium or high for GEMINI_THINKING_LEVEL.")
        # The output limit includes thinking tokens. Keep document selection on its own budget.
        config["maxOutputTokens"] = 8192
        if effort != "default":
            config["thinkingConfig"] = {"thinkingLevel": effort.upper()}
    return config


def _request(messages: list[tuple[str, str]], system: str, *, json_mode: bool, general_chat: bool = False) -> str:
    vertex = vertex_settings()
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key and not vertex:
        if local_llm():
            raise ValueError("Chat needs GEMINI_API_KEY. ANSWER_LLM=local only answers from your files; "
                             "choose My files.")
        raise ValueError("Set GEMINI_API_KEY in .env to use Gemini.")
    if contains_secret(system) or any(contains_secret(text) for _, text in messages):
        raise ValueError("Remove credentials before sending text to Gemini.")
    if vertex:
        return _vertex_request(messages, system, vertex, json_mode=json_mode, general_chat=general_chat)
    model = _gemini_name()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    config: dict[str, Any] = chat_config(model) if general_chat else {"maxOutputTokens": 2048}
    payload: dict[str, Any] = {
        "contents": [{"role": role, "parts": [{"text": text}]} for role, text in messages],
        "generationConfig": config,
    }
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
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
        truncated = general_chat and candidate.get("finishReason") == "MAX_TOKENS"
        if not truncated and candidate.get("finishReason") != "STOP":
            raise RuntimeError("Gemini did not complete the answer.")
        text = "".join(
            part.get("text", "") for part in candidate["content"]["parts"] if not part.get("thought")
        ).strip() if not truncated else ""
    except requests.RequestException:
        raise RuntimeError("Unable to read a response from Gemini.") from None
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        raise RuntimeError("Gemini returned an invalid or blocked response.") from None
    if truncated:
        raise ValueError("Gemini reached the response limit. Ask for a shorter answer or split the question.")
    if not text:
        raise RuntimeError("Gemini returned no text.")
    return text


@lru_cache(maxsize=2)
def _vertex_client(project: str, location: str) -> Any:
    from google import genai
    # Credentials come from GOOGLE_APPLICATION_CREDENTIALS or Application Default Credentials.
    return genai.Client(vertexai=True, project=project, location=location)


def _vertex_request(messages: list[tuple[str, str]], system: str, settings: tuple[str, str, str], *,
                    json_mode: bool, general_chat: bool) -> str:
    """The same request as the REST path, sent to a tuned model's Vertex AI endpoint."""
    project, location, endpoint = settings
    try:
        from google.genai import types
        client = _vertex_client(project, location)
    except ImportError:
        raise ValueError("Install google-genai to use a tuned Gemini model.") from None
    except Exception:  # Missing or invalid credentials. Never expose provider details.
        raise RuntimeError("Unable to reach the tuned Gemini model. Check GOOGLE_APPLICATION_CREDENTIALS.") from None
    config = types.GenerateContentConfig(
        max_output_tokens=8192 if general_chat else 2048,
        system_instruction=system or None,
        response_mime_type="application/json" if json_mode else None,
        http_options=types.HttpOptions(timeout=60_000),
    )
    contents = [types.Content(role=role, parts=[types.Part(text=text)]) for role, text in messages]
    meter = usage.get()
    if meter:
        meter.start()
    try:
        response = client.models.generate_content(model=endpoint, contents=contents, config=config)
    except Exception:  # Network, credential and API errors. Never expose provider details.
        raise RuntimeError("Unable to read a response from the tuned Gemini model. "
                           "Check GOOGLE_APPLICATION_CREDENTIALS and the endpoint.") from None
    try:
        if meter:
            tokens = response.usage_metadata
            meter.tokens({
                "input_tokens": getattr(tokens, "prompt_token_count", None),
                "output_tokens": (getattr(tokens, "candidates_token_count", 0) or 0)
                + (getattr(tokens, "thoughts_token_count", 0) or 0),
            })
        candidate = response.candidates[0]
        reason = str(getattr(candidate.finish_reason, "value", candidate.finish_reason))
        truncated = general_chat and reason == "MAX_TOKENS"
        text = "".join(part.text or "" for part in candidate.content.parts
                       if not getattr(part, "thought", False)).strip() if not truncated else ""
    except (AttributeError, IndexError, TypeError):
        raise RuntimeError("Gemini returned an invalid or blocked response.") from None
    if not truncated and reason != "STOP":
        raise RuntimeError("Gemini did not complete the answer.")
    if truncated:
        raise ValueError("Gemini reached the response limit. Ask for a shorter answer or split the question.")
    if not text:
        raise RuntimeError("Gemini returned no text.")
    return text
