"""Local topic memory and resumable clarification over Atlas's existing saved turns."""
from __future__ import annotations

import re
from typing import Any

from rag_agent.assistant import NO_EVIDENCE_EN, NO_EVIDENCE_VI
from rag_agent.assistant.followup import MAX_HINT, small_talk, standalone, topic
from rag_agent.retrieval.advanced_search import bilingual_terms
from rag_agent.retrieval.evidence import safe_text

_SUBJECT = (
    "Which topic or item do you mean? Give me its name so I can search the documents.",
    "Bạn muốn hỏi về chủ đề hay mục nào? Hãy cho biết tên để tôi tìm trong tài liệu.",
)
_CODE = (
    "Which code do you mean? Please specify the room or service.",
    "Bạn muốn hỏi mã nào? Vui lòng cho biết phòng hoặc dịch vụ.",
)
_REFERENCE = re.compile(r"\b(it|its|they|them|their|that thing|this thing|nó|cái đó|cái này)\b", re.I)
_VAGUE = re.compile(r"(?:more|tell me more|how|why|explain|what about|còn|vì sao|tại sao|nói thêm)", re.I)


def _language(question: str) -> int:
    return int(bool(re.search(r"[àáăâđêéôơưạ-ỹ]", question.casefold())))


def ask_subject(question: str) -> str:
    return _SUBJECT[_language(question)]


def clarification(question: str, focus: str) -> str | None:
    if set(bilingual_terms(focus)) == {"code"}:
        return _CODE[_language(question)]
    if focus == question and (_VAGUE.fullmatch(question) or
                              (_REFERENCE.search(question) and not re.search(r"\b[A-Z][\w-]+\b", question[1:]))):
        return ask_subject(question)
    return None


def context(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold older successful turns into one subject, retaining two recent exchanges.

    Reconstruct from the selected chat only. No global checkpoints or extra deletion path.
    """
    recent: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for user, reply in zip(history[::2], history[1::2]):
        text, answer = user["content"], reply["content"]
        if (text.startswith("/") or small_talk(text) or not safe_text(text)
                or answer in (NO_EVIDENCE_EN, NO_EVIDENCE_VI, *_SUBJECT, *_CODE)):
            continue
        recent.extend([user, reply])
        if len(recent) > 4:
            older, response = recent[:2]
            del recent[:2]
            resolved = standalone(older["content"][:MAX_HINT], summary)
            subject = topic(resolved)[:MAX_HINT]
            if subject:
                summary = [{"role": "user", "content": subject},
                           {"role": "assistant", "content": response["content"][:MAX_HINT]}]
    return summary + recent


def resume(question: str, history: list[dict[str, Any]]) -> str | None:
    """Use a short reply as the missing subject. A new question supersedes the pause."""
    if len(history) < 2 or history[-1]["content"] not in (*_SUBJECT, *_CODE):
        return None
    detail = question.strip().rstrip(".!")
    original = history[-2]["content"].strip().rstrip("?？")
    if (not detail or len(detail) > MAX_HINT or re.search(r"[?？;\n]", detail)
            or re.match(r"^(what|who|how|why|when|where|which|can|does|is|làm sao|khi nào)\b", detail, re.I)
            or not safe_text(detail) or not topic(detail)):
        return None
    if history[-1]["content"] in _CODE:
        return f"{detail} code"
    if not safe_text(original):
        return detail
    if _REFERENCE.search(original):
        return _REFERENCE.sub(lambda _: detail, original)
    return f"{original[:MAX_HINT]} {detail}" if topic(original) else detail
