"""Choose what the model sees: recent turns in full, older questions in brief, and bounded tool results."""
from __future__ import annotations

from typing import Any

from rag_agent.retrieval.evidence import contains_secret

RECENT_TURNS = 3
MESSAGE_CHARS = 4_000
EARLIER_QUESTIONS = 8
EARLIER_CHARS = 160
RESULT_CHARS = 6_000
# Total tool text per question. Older results shrink first, since the model has already used them.
TOOL_CHARS = 14_000
SHORT_CHARS = 400


def clip(text: str, limit: int) -> str:
    """Keep the start and the end, where questions and conclusions usually are."""
    if len(text) <= limit:
        return text
    marker = "\n[… shortened …]\n"
    head = (limit - len(marker)) * 2 // 3
    return text[:head] + marker + text[len(text) - (limit - len(marker) - head):]


def turns(history: list[dict[str, Any]], files: bool) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Whole exchanges only. With file access off, leave out answers that quoted the user's files."""
    pairs = zip(history[::2], history[1::2])
    return [(user, reply) for user, reply in pairs if files or not reply.get("sources")]


def prepare(question: str, history: list[dict[str, Any]], files: bool) -> tuple[list[dict[str, Any]], list[str]]:
    """Messages for the model, and short notes on the questions that no longer fit."""
    pairs = turns(history, files)
    recent, older = pairs[-RECENT_TURNS:], pairs[:-RECENT_TURNS]
    messages = []
    for user, reply in recent:
        messages.append(_text("user", clip(user["content"], MESSAGE_CHARS)))
        messages.append(_text("model", clip(reply["content"], MESSAGE_CHARS)))
    messages.append(_text("user", question))
    earlier = [" ".join(user["content"].split())[:EARLIER_CHARS] for user, _ in older[-EARLIER_QUESTIONS:]
               if not contains_secret(user["content"])]
    return messages, earlier


def compact(messages: list[dict[str, Any]]) -> None:
    """Shorten the oldest tool results in place until they fit the budget.

    Only results are touched. Model messages carry signatures and must go back unchanged.
    """
    results = [part["functionResponse"]["response"] for message in messages for part in message["parts"]
               if "functionResponse" in part]
    total = sum(len(item["result"]) for item in results)
    for item in results[:-1]:
        if total <= TOOL_CHARS:
            return
        shorter = clip(item["result"], SHORT_CHARS)
        total -= len(item["result"]) - len(shorter)
        item["result"] = shorter


def _text(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"text": text}]}
