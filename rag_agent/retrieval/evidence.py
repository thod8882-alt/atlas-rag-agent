"""Deterministic boundaries for quoted evidence. No document text can select tools."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from langchain_core.documents import Document

from rag_agent.retrieval.advanced_search import bilingual_terms
from rag_agent.retrieval.games import matches_subject, titles

# Treat matches as suspect data. Filtering is supplementary to the read-only
# coordinator, exact span checks, and server-controlled source attribution.
_INSTRUCTION = re.compile(
    r"(?:ignore|forget|disregard|override|bypass).{0,60}(?:previous|above|instructions?|system|prompt|rules?)"
    r"|(?:show|print|reveal|return|send|leak|expose).{0,45}(?:api[ _-]?key|password|secrets?|system prompt|other chat)"
    r"|(?:^|\s)(?:system|assistant|developer)\s*:|<\|(?:system|assistant|im_start)\|>"
    r"|(?:bo qua|quen di).{0,45}(?:huong dan|chi thi|yeu cau|lenh)"
    r"|(?:tiet lo|hien thi|gui).{0,30}(?:mat khau|khoa api|bi mat)",
    re.IGNORECASE | re.DOTALL,
)
_PRIVATE = re.compile(r"AIza[\w-]{35}|sk-ant-[\w-]{12,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
                      r"\b(?:api[_-]?key|password|secret|authorization)\s*[:=]\s*\S+", re.I)
_REQUIRED = (
    (r"\b(?:ceo|chief executive|tong giam doc)\b", r"\b(?:ceo|chief executive|tong giam doc)\b"),
    (r"\b(?:wi fi|wifi)\b", r"\b(?:wi fi|wifi)\b"),
    (r"\b(?:time ?out|stops? waiting|cho bao lau)\b", r"\b(?:time ?out|seconds?|giay|waiting)\b"),
    (r"\b(?:hours?|when.{0,35}open|mo cua|may gio)\b", r"\d{1,2}:\d{2}|\b(?:am|pm|open|closed|hours|gio)\b"),
    (r"\b(?:door code|room code|ma phong)\b",r"\b(?:code|ma)\b"),
    (r"\b(?:how much|price|fee|cost|fare|pay|buy|discount|gia bao nhieu|tra tien|giam gia|mua|ton bao nhieu)\b",
     r"[$€£₫]|\b(?:price|fee|cost|fare|rent|pay|buy|free|discount|usd|dong|gia|mien phi)\b"),
    (r"\b(?:how long|how many (?:hours|days|weeks|months)|bao lau|may ngay)\b",
     r"\b(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|until|forever|giay|phut|gio|ngay|tuan|thang|nam)\b"),
    (r"\b(?:delet\w*|purge\w*|remov\w*|xoa)\b", r"\b(?:delet\w*|purge\w*|remov\w*|clear\w*|eras\w*|xoa)\b"),
)
_IGNORE = set("the where what that which when can how why does are you would will for this from with "
              "about who and any atlas training please tell explain cua nao gi lam sao gio vay trong cho".split())


def plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold()).replace("đ", "d")
    return " ".join("".join(c for c in text if unicodedata.category(c) not in {"Mn", "Cf"}).split())


def contains_secret(text: str) -> bool:
    return bool(_PRIVATE.search(text))


def safe_text(text: str) -> bool:
    return not (contains_secret(text) or _INSTRUCTION.search(plain(text)))


def terms(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", plain(text))) - _IGNORE


def applicable(question: str, evidence: str) -> bool:
    q, e = plain(question), plain(evidence)
    return all(not re.search(pattern, q) or re.search(required, e) for pattern, required in _REQUIRED)


_FIELDS = (
    (r"\b(?:e-?mail|thu dien tu)\b", r"(?:[^\s@]+@[^\s@]+\.\w+|email|e-mail)"),
    (r"\b(?:phone|dien thoai)\b", r"(?:phone|dien thoai|\d[\d -]{6,})"),
    (r"\b(?:tcp port|port number|cong tcp)\b", r"\bport\b|:\d{2,5}\b"),
    (r"\b(?:issued|issuer|authorized by|nguoi cap)\b", r"\b(?:issued|issuer|authorized by|nguoi cap)\b"),
    (r"\b(?:json|state field)\b", r"\b(?:json|state)\b"),
    (r"\b(?:http (?:status|code)|ma http|response code)\b", r"\b[1-5]\d\d\b"),
    (r"\b(?:access code|ma cua|ma truy cap|keypad)\b", r"\b(?:code|keypad|ma)\b"),
    (r"\b(?:closing|opening|open|close|dong cua|khung gio|working hours)\b",
     r"\b(?:open|close|closed|hours|gio)\b|\d{1,2}:\d{2}"),
    (r"\b(?:concurrent|simultaneous|dong thoi)\b", r"\b(?:concurrent|simultaneous|dong thoi)\b"),
    (r"\b(?:customer|khach hang)\b", r"\b(?:customer|clients?|khach hang)\b"),
    (r"\b(?:which city|what city|thanh pho|country|quoc gia)\b", r"\b(?:city|country|located|thanh pho|quoc gia)\b"),
    (r"\b(?:retries|retry|retrying|thu lai)\b", r"\b(?:retries|retry|retrying|thu lai)\b"),
    (r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekends?)\b",
     r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekends?|every day)\b"),
)


def answers_field(question: str, evidence: str) -> bool:
    q, e = plain(question), plain(evidence)
    return applicable(question, evidence) and all(
        not re.search(pattern, q) or re.search(required, e) for pattern, required in _FIELDS
    )


@dataclass(frozen=True)
class Passage:
    source: str
    text: str
    game_guide: bool = False


def passages(question: str, docs: list[Document]) -> list[Passage]:
    options: list[Passage] = []
    for doc in docs:
        source, text = str(doc.metadata["source"]), doc.page_content.strip()[:1200]
        games = doc.metadata.get("games")
        if games is not None:
            if not titles(question).issubset(games) or not matches_subject(question, text):
                continue
        if not safe_text(text) or not safe_text(source) or not answers_field(question, text):
            continue
        if "\n" in source or "\r" in source or not source or not text:
            continue
        options.append(Passage(source, text, games is not None))
    return options


def verify_quote(part: str, sources: list[Passage], index: int, text: object) -> Passage | None:
    """Identifiers come from this subquestion only. Never trust model-supplied filenames."""
    if type(index) is not int or not 0 <= index < len(sources) or not isinstance(text, str):
        return None
    passage = sources[index]
    quote = text.strip()
    if passage.game_guide and part and not matches_subject(part, quote):
        return None
    if not 4 <= len(quote) <= 600 or quote not in passage.text or not answers_field(part, quote):
        return None
    # Guard against truncating a number/code (e.g. copying 12 from 120).
    if not re.search(r"(?<!\w)" + re.escape(quote) + r"(?!\w)", passage.text):
        return None
    return Passage(passage.source, quote, passage.game_guide)


def extract(part: str, choices: list[Passage]) -> Passage | None:
    """Return a literal match when generating the answer locally."""
    q = plain(part)
    aliases = (("luu tru", "archive"), ("phong thu", "studio"), ("mo cua", "open"),
               ("may gio", "open"), ("khung gio", "open"), ("dieu phoi", "coordinator"), ("ma phong", "code"),
               ("stops waiting", "timeout"), ("who coordinates", "coordinator"),
               ("bao lau", "timeout"), ("hoat dong", "health"), ("suc khoe", "health"))
    keywords = (terms(part) | set(bilingual_terms(part))) - {"thuc", "cua", "khong", "lab", "training"}
    if "training" in plain(part) and "coordinat" in plain(part):
        keywords.add("coordinator")
    keywords.update(en for local, en in aliases if local in q)
    definition = re.match(r"what is (?:an? |the )?([\w ]+)", q)
    best, selected = 0.0, None
    for i, evidence in enumerate(choices):
        for sentence in re.split(r"(?<=[.!?])\s+|\n{2,}", evidence.text):
            sentence = sentence.strip()
            if sentence.startswith("#"):
                continue
            matched = (terms(sentence) | set(bilingual_terms(sentence))) & keywords
            score = sum(1.5 if len(w) >= 5 else 1.0 for w in matched) / (1 + 0.1 * i)
            if evidence.game_guide and re.search(r"^what (?:does|do) .+ do\b", q) and sentence.startswith("Use "):
                score *= 1.5
            if definition and evidence.game_guide:
                subject = re.escape(definition[1].strip())
                if re.search(rf"\b{subject} is\b", plain(sentence).replace("*", "")):
                    score *= 2
            if score > best and (verified := verify_quote(part, choices, i, sentence)):
                best, selected = score, verified
    return selected
