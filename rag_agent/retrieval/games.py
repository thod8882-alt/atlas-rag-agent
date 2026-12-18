"""Keep the active game and the subject of a question attached to its evidence."""
from __future__ import annotations

import re
from typing import Any

from langchain_core.documents import Document

from rag_agent.config import DOCS_BASE
from rag_agent.retrieval.advanced_search import bilingual_terms

_TITLES = re.compile(r"\b(minecraft|terraria|stardew(?: valley)?)\b", re.I)
_GUIDE = re.compile(r"\b(game guide|video game|gameplay|walkthrough|boss fight|"
                    r"questline|respawn|npc|in-game|hướng dẫn chơi|trò chơi)\b", re.I)
_GENERIC = set("""
    minecraft terraria stardew valley game video play guide help make making craft
    crafting recipe build create item items many much long take takes need want know ways
    best way please tell materials ingredients required requirements needed get
    more work works still also about time start starting
    cách chế tạo cần bao nhiêu mất chơi
""".split())


def titles(text: str) -> set[str]:
    return {name.lower().split()[0] for name in _TITLES.findall(text.replace("_", " "))}


def is_game_guide(source: str, body: str) -> bool:
    if source.casefold().endswith(".csv"):
        return False
    text = source + " " + body
    return bool(titles(text) or _GUIDE.search(text))


def game_guides(docs: list[Document]) -> list[Document]:
    """Exclude unrelated uploads before indexing. Other games can use a 'Game guide' heading."""
    guides: list[Document] = []
    for doc in docs:
        source = doc.metadata["source"]
        if source.startswith(DOCS_BASE + "/"):
            doc.metadata["games"] = ["minecraft"]
        elif is_game_guide(source, doc.page_content):
            doc.metadata["games"] = sorted(titles(source + " " + doc.page_content))
        else:
            continue
        guides.append(doc)
    return guides


def matches_subject(question: str, text: str) -> bool:
    """Require a majority of specific terms, so a wooden pickaxe cannot answer 'diamond pickaxe'."""
    requested = set(bilingual_terms(question)) - _GENERIC
    return len(requested.intersection(bilingual_terms(text))) * 2 > len(requested)


def game_question(question: str, history: list[dict[str, Any]]) -> tuple[str, str | None]:
    """Resolve a game's title locally. Only a title or shared item can enter the new prompt."""
    names = titles(question)
    previous = [m["content"] for m in reversed(history[-6:]) if m["role"] == "user"]
    if not names:
        for message in previous:
            names = titles(message)
            if names:
                break
        if len(names) == 1:
            question = f"{next(iter(names))} {question}"
    elif previous and not (set(bilingual_terms(question)) - _GENERIC):
        # A player replying "Terraria" to the clarification needn't repeat the question.
        if "torch" in bilingual_terms(previous[0]):
            question = f"{question} torch recipe"
    if len(names) > 1 or (not names and "torch" in bilingual_terms(question)):
        return question, ("Bạn đang chơi trò chơi nào? Hãy hỏi từng trò một."
                          if re.search("[ăâđêôơưạ-ỹ]", question.casefold()) else
                          "Which game are you playing? Ask about one title at a time.")
    return question, None
