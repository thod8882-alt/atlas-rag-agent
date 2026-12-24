"""Require the cited game sentence to support the requested item, action and location."""
from __future__ import annotations

import re
from copy import deepcopy

from rag_agent.assistant import NO_EVIDENCE_EN, NO_EVIDENCE_VI
from rag_agent.assistant.coordinator import decompose
from rag_agent.retrieval.critique import concepts

# A recipe may mention many items, including tools and ingredients. Only its
# output can establish how to make the requested item.
_RECIPE = re.compile(
    r"\b(?:craft|make(?!\s+sure)|build|construct|create|recipe for|ingredients for|materials for)\b"
    r"\s*(.*)", re.I,
)
_OUTPUT = re.compile(
    r"^(?:(?:to )?(?:craft|make|build|construct|create) (.+?)(?:,| (?:for|in|with|using|from) )"
    r"|(.+?) requires? |for (.+?), (?:enclose|build|place) )", re.I,
)
_GENERIC = frozenset("""
    be come craft construct create build make making you they them those one first happen take
    ingredient recipe material required requirement require needed need sure help
    prepare valid started starting
""".split())


def _terms(text: str) -> set[str]:
    aliases = {"count": "number", "plant": "crop"}
    return {aliases.get(word, word) for word in concepts(text)} - _GENERIC


# A game qualifier or a position in a recipe ("in one row") is not a place.
# These place nouns occur in the four public guides. Also require the same action.
_PLACE = re.compile(r"\b(?:at|on|in|near|inside) (?:[\w-]+ ){0,3}"
                    r"(?:pond|river|farm|farmhouse|ground|overworld|crafting grid)\b", re.I)
_WHERE_ACTION = re.compile(r"\bwhere (?:(?:can|do|should|could) (?:i|we|you)|to) (\w+)\b", re.I)


def asks_location(question: str) -> bool:
    return bool(re.search(r"\b(?:where|locations?|locate|located)\b", question, re.I))


def _supports_location(question: str, quote: str) -> bool:
    action = _WHERE_ACTION.search(question)
    if not action:
        return bool(re.search(r"\b(?:is|are|can be) (?:located|found|situated) (?:in|at|on|near)\b", quote, re.I))
    return bool(_PLACE.search(quote) and re.search(r"\b" + re.escape(action[1]) + r"\b", quote, re.I))


def _supports(question: str, quote: str, games: set[str]) -> bool:
    requested = _terms(question) - games
    if not requested:
        # A bare game name cannot justify the first recipe in the guide.
        definition = re.fullmatch(r"\s*what is (.+?)\s*[?.!]*", question, re.I)
        return bool(definition and quote.casefold().startswith(definition[1].casefold() + " is "))
    if not requested <= _terms(quote):
        return False
    if asks_location(question) and not _supports_location(question, quote):
        return False
    recipe = _OUTPUT.match(quote)
    request = _RECIPE.search(question)
    if not request:
        # Gathering a material is a different task than using it for crafting.
        if not recipe or not recipe[1]:
            return True
        if re.search(r"\b(?:used for|do with|what does .+ do)\b", question, re.I):
            return False
        request = re.search(r"\b(?:get|find|obtain)\s+(.+)", question, re.I)
        if not request:
            return False
    if re.search(r"\bmove in\b", question, re.I):
        return True
    if recipe is None:
        return False
    product = next(group for group in recipe.groups() if group)
    target = re.split(r"\b(?:with|using|from|for|in|at|if)\b", request[1], maxsplit=1, flags=re.I)[0]
    subject = _terms(target) - games
    return subject <= _terms(product)


def check_game_answer(question: str, result: dict) -> dict:
    """Filter each numbered answer independently. Keep clarifications and calculations intact."""
    if not result["sources"]:
        return result
    questions = decompose(question)
    games = set().union(*(concepts(name) for name in result["sources"]))
    # coordinator.aggregate numbers distinct parts and may combine identical
    # answers. An unnumbered reply can therefore represent several questions.
    blocks = re.split(r"\n\n(?=\d+\. )", result["answer"])
    kept, rejected = [], set()
    for block in blocks:
        prefix = re.match(r"^(\d+)\. ", block) if len(questions) > 1 else None
        number = int(prefix[1]) if prefix else 1
        prompts = [questions[number - 1]] if prefix else questions
        body = block[prefix.end():] if prefix else block
        quotes = [line.rsplit(" (", 1)[0] for line in body.split("\n\n") if " (" in line]
        if all(any(_supports(q, quote, games) for q in prompts) for quote in quotes):
            kept.append(block)
            continue
        if prefix:
            rejected.add(number)
        else:
            rejected.update(p["part"] for p in result["agent"]["parts"] if "verify" in p["steps"])
        refusal = NO_EVIDENCE_VI if re.search(r"[ăâđêôơưạ-ỹ]", prompts[0].casefold()) else NO_EVIDENCE_EN
        kept.append((prefix[0] if prefix else "") + refusal)
    if not rejected:
        return result
    checked = deepcopy(result)
    checked["answer"] = "\n\n".join(kept)
    if "confidence" in checked:
        checked["confidence"] = None
    references = re.findall(r" \(([^()]+)\)", checked["answer"])
    labels = {label for refs in references for label in refs.split(", ")}
    checked["sources"] = [s for s in result["sources"] if s in labels]
    for part in checked["agent"]["parts"]:
        if part["part"] in rejected:
            part["steps"] = [s for s in part["steps"] if s != "verify"] + ["abstain"]
            part["retained"] = 0
            if grades := part.get("grades"):
                grades["unrelated"] += grades["relevant"]
                grades["relevant"] = 0
    if "checks" in checked:
        checked["checks"]["accepted"] = sum(len(group.split(", ")) for group in references)
        checked["checks"]["rejected"] += len(rejected)
    return checked
