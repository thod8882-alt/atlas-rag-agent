"""Rewrite a follow-up question into a standalone search query, offline.

"Does it need an extra install?" after "What ranking does local-hybrid use?" becomes
"Does local-hybrid need an extra install?". The topic of each earlier turn is carried
forward, so a chain of follow-ups keeps pointing at the same subject. No text leaves
the computer: the rewrite uses only the conversation's own words.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rag_agent.assistant import NO_EVIDENCE_EN, NO_EVIDENCE_VI
from rag_agent.retrieval.evidence import safe_text

MAX_EXCHANGES = 3  # Earlier turns rarely decide what "it" means.
MAX_HINT = 180
_TOKEN = re.compile(r"[^\W_](?:[\w.+/:-]*[^\W_])?", re.UNICODE)

_STOP = set("""
a an the and or but nor of to in on for from with by at as into onto about over under per via
is are was were be been being am do does did done doing can could should would will shall may might must
have has had having i me my mine we us our ours you your yours he him his she her hers they them their theirs
it its this that these those there here what which who whom whose when where why how whether if then than
so not no yes also just only more most much many any some each every one ones same other another all both
either neither own new please tell show explain give let lets ok okay thanks thank hi hello hey
là gì nào như thế không có được của và cho tôi bạn mình nó chúng họ này đó kia những các một để với
trong về thì sao còn vậy nữa hay hoặc ở đâu khi bao nhiêu mấy ai làm cái điều cần thêm
""".split())
# Verbs that name the action, not the subject, so they never become the topic.
_VERBS = set("""
use uses used using need needs needed work works working get gets got make makes go goes come comes
take takes put see know want mean means happen happens add adds added start starts stop stops turn
change changes run runs rate ask asks open opens read reads find check keep set try remove delete
install installs installed search searches train trains learn learns save saves saved show shows
send sends contain contains say says call called organize estimate forecast practise practice
refresh rescan type press choose pick enable disable cài dùng xem tìm
""".split())
_NOT_ENTITIES = {"i", "atlas"}

_CONTINUE = re.compile(
    r"(?:tell me more|more|go on|continue|explain(?: (?:more|further|that))?|more details?|details?|"
    r"elaborate|and\??|(?:say it |answer |again )?in (?:vietnamese|english)|translate(?: it)?|"
    r"bằng tiếng (?:việt|anh)|tiếng việt|giải thích thêm|nói thêm|chi tiết hơn|thêm nữa)",
    re.I)
_BARE_WHY = re.compile(r"(?:why|how|how so|why not|really|tại sao|vì sao|sao vậy|như thế nào)", re.I)
_ELLIPSIS = re.compile(
    r"(?:and what about|what about|how about|what of|and for|and|then|also|"
    r"vậy còn|thế còn|còn)\s+(?P<rest>.+?)(?:\s+thì sao|\s+thì thế nào|\s+thì như thế nào|\s+nữa)?",
    re.I)
_DISCOURSE = re.compile(r"^(?:ok(?:ay)?|so|well|alright|right|then|vậy|thế)[,\s]+|"
                        r"\s*,?\s*\b(?:after that|before that|then|too|as well)\s*(?=[?.!]*$)", re.I)
_QUESTION_START = re.compile(
    r"(?:who|what|when|where|why|how|which|whose|is|are|was|were|do|does|did|can|could|should|would|"
    r"will|may|ai|cái gì|khi nào|ở đâu|tại sao|vì sao|bao nhiêu|làm sao|có)\b", re.I)
# Words that stand for the earlier topic. "there" only when it is not "is there".
_PRONOUN = re.compile(
    r"\b(?:(?:that|this|each|which|the same) ones?|its|it|they|them|their|theirs|"
    r"(?<!\bis )(?<!\bare )(?<!\bwas )(?<!\bwere )there(?! (?:is|are|was|were)\b)|"
    r"(?:that|this|those|these)(?=\s*[?.!]*$)|nó|chúng|cái (?:này|đó|kia)|điều (?:này|đó))\b"
    r"|\bones?(?=\s*[?.!]*$)",
    re.I)

_SMALL_TALK = {
    "greeting": re.compile(r"(?:hi|hello|hey|hiya|yo|good (?:morning|afternoon|evening)|xin chào|chào(?: bạn)?|alo)"
                           r"(?: there| atlas| bạn)?", re.I),
    "thanks": re.compile(r"(?:(?:ok(?:ay)?|great|cool|perfect|nice)[, ]*)?(?:thanks|thank you|thx|ty|cheers|"
                         r"cảm ơn|cám ơn)(?: (?:so much|very much|a lot|bạn|nhiều|atlas))*", re.I),
    "identity": re.compile(r"(?:who|what) are you|what(?:'s| is) your name|introduce yourself|"
                           r"bạn là (?:ai|gì)|bạn tên (?:là )?gì", re.I),
    "capabilities": re.compile(r"what can you do|how can you help(?: me)?|help(?: me)?|what do you do|"
                               r"bạn (?:có thể )?làm (?:được )?gì|giúp (?:tôi|mình)", re.I),
    "bye": re.compile(r"(?:bye|goodbye|see you|tạm biệt)(?: atlas)?", re.I),
    "ack": re.compile(r"(?:ok(?:ay)?|got it|i see|cool|great|nice|alright|understood|ừ|vâng|được rồi)", re.I),
}


@dataclass(frozen=True)
class Turn:
    standalone: str
    topic: str
    answer: str


def small_talk(question: str) -> str | None:
    """Name a greeting, thanks, identity, capability or goodbye message, or None for a real question."""
    text = re.sub(r"[\s!?.,:;)(~*\-]+$|^[\s!?.,:;~*\-]+", "", question.strip())
    text = re.sub(r"[^\w\s',]+$", "", text).strip()  # Trailing emoji.
    if not text or len(text) > 60:
        return None
    return next((kind for kind, pattern in _SMALL_TALK.items() if pattern.fullmatch(text)), None)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text)


def _is_entity(token: str, first: bool) -> bool:
    if token.casefold() in _NOT_ENTITIES:
        return False
    if any(ch.isdigit() for ch in token) or any(ch in token for ch in "-_./+:"):
        return True
    if len(token) >= 2 and token.isupper():
        return True  # PC, PDF, RAG, API.
    return not first and token[:1].isupper() and token.casefold() not in _STOP


def _content(text: str) -> list[str]:
    return [t for t in _tokens(text) if t.casefold() not in _STOP and t.casefold() not in _VERBS]


def entities(text: str) -> list[str]:
    """Named things in a question: product names, codes, files and capitalised terms."""
    tokens = _tokens(text)
    phrases: list[str] = []
    i = 0
    while i < len(tokens):
        if _is_entity(tokens[i], i == 0):
            phrase = [tokens[i]]
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            # "BGE-M3 search", "Chat mode", "Knowledge folder": keep one following noun.
            if nxt and nxt.isascii() and nxt.isalpha() and nxt.islower() and nxt not in _STOP and nxt not in _VERBS:
                phrase.append(nxt)
                i += 1
            phrases.append(" ".join(phrase))
        i += 1
    return phrases


def _topic_words(text: str) -> list[str]:
    """Content words, keeping a verb-like word inside a compound noun: "hybrid search", "search model"."""
    tokens = _tokens(text)
    lows = [t.casefold() for t in tokens]

    def noun(i: int) -> bool:
        return 0 <= i < len(lows) and lows[i] not in _STOP and lows[i] not in _VERBS

    return [t for i, t in enumerate(tokens)
            if lows[i] not in _STOP and (lows[i] not in _VERBS or noun(i - 1) or noun(i + 1))]


def topic(text: str) -> str:
    """The subject later turns refer back to: the first named thing, else the content words.

    "Does Chat mode need an API key?" is about Chat mode, so a later "it" means Chat mode.
    """
    found = entities(text)
    return found[0] if found else " ".join(dict.fromkeys(_topic_words(text)))


def _strip_end(text: str) -> str:
    return re.sub(r"[\s?？!.]+$", "", text).strip()


def _cohesive(words: list[str], answer: str) -> bool:
    answer = answer.casefold()
    return any(len(w) >= 4 and w.casefold()[:6] in answer for w in words)


def _rewrite(question: str, prev: Turn | None) -> str:
    if prev is None or not prev.topic:
        return question
    core = _DISCOURSE.sub("", question.strip()).strip() or question.strip()
    bare = _strip_end(core)
    if _CONTINUE.fullmatch(bare):
        return prev.standalone
    if _BARE_WHY.fullmatch(bare):
        return f"{bare} {_strip_end(prev.standalone)}?"
    match = _ELLIPSIS.fullmatch(bare)
    if match:
        rest = match["rest"].strip()
        if _QUESTION_START.match(rest):
            core = bare = rest  # "And what is a chunk?" is a full question of its own.
        elif not _PRONOUN.search(rest):
            target = re.sub(r"^(?:a|an)\s+", "", rest, flags=re.I)
            if re.match(r"the\s", target, re.I) and not entities(target):
                return f"{target} {prev.topic}"  # "what about the download size?" asks about an attribute.
            if prior := re.search(re.escape(prev.topic), prev.standalone, re.I):
                prefix = prev.standalone[:prior.start()]
                if re.match(r"the\s", target, re.I):
                    prefix = re.sub(r"\bthe\s+$", "", prefix, flags=re.I)
                return prefix + target + prev.standalone[prior.end():]
            return target
        else:
            core = bare = rest
    pronoun = _PRONOUN.search(core)
    if pronoun and pronoun.group() != "IT":
        own = entities(core[:pronoun.start()])
        if own:
            return question  # "Does BGE-M3 need a GPU or does it run on CPU?" names its own subject.
        return _PRONOUN.sub(lambda _: prev.topic, core)
    if entities(core):
        return question
    words = _content(core)
    if _QUESTION_START.match(core):
        # A complete question keeps its own subject unless it plainly continues the last
        # answer: "How big is the download?" right after an answer about download_model.py.
        if (len(words) <= 2 and re.search(r"\bthe\b", core, re.I) and _cohesive(words, prev.answer)
                and entities(prev.standalone)):
            return f"{bare} {prev.topic}?"
        return question
    if len(words) <= 1 or (len(words) == 2 and (re.search(r"\bthe\b", core, re.I) or _cohesive(words, prev.answer))):
        return f"{bare} {prev.topic}?"
    return question


def standalone(question: str, history: list[dict[str, Any]]) -> str:
    """Return the question as a self-contained search query, given earlier messages.

    History is a list of {"role": "user"|"assistant", "content": ...} messages, oldest
    first. Commands, small talk and unanswered turns do not change the topic.
    """
    history = history[-2 * MAX_EXCHANGES:]
    prev: Turn | None = None
    for i, message in enumerate(history):
        if message.get("role") != "user":
            continue
        text = str(message.get("content", "")).strip()
        if (not text or text.startswith("/") or not safe_text(text) or small_talk(text)
                or re.fullmatch(r"[\d\s.,()+*/^%-]+", text)):
            continue
        # A pending user part in a multipart question has no assistant turn yet.
        answer = ""
        if i + 1 < len(history) and history[i + 1].get("role") == "assistant":
            answer = str(history[i + 1].get("content", "")).strip()
            if not answer or answer in (NO_EVIDENCE_EN, NO_EVIDENCE_VI):
                continue
        rewritten = _rewrite(text[:MAX_HINT], prev)[:MAX_HINT]
        prev = Turn(rewritten, topic(rewritten) or (prev.topic if prev else ""), answer[:MAX_HINT])
    result = _rewrite(question, prev)
    if len(result) > len(question) + MAX_HINT or not safe_text(result):
        return question
    return result
