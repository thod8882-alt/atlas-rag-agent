"""Offline public references. Only grounded title, subject and relationship matches answer."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from threading import Lock

from rag_agent.ingestion.store import read
from rag_agent.retrieval.evidence import safe_text

DEFINITION = re.compile(
    r"^(?:what (?:is|are|was|were)|who (?:is|was)|tell me about|explain|describe|define|"
    r"give me (?:a |an )?(?:definition|overview) of|what s|meaning of|definition of)\s+")
CAPITAL = re.compile(r"^(?:the )?capital(?: city)? (?:of|for) (?:the )?(.+)$")
LOCATION = re.compile(r"(?:where (?:is|s) (.+?)(?: located)?|(?:which|what) country is (.+) in)")
LEARN = re.compile(r"^(?:(?:can|could|would) you )?(?:teach me|(?:help me |i want to )?learn) (?:about )?")
PLACE = re.compile(r"\b(?:capital(?: city)?|city|town|village|municipality|country|island|river|lake|"
                   r"mountain|province|district) (?:in|of) \w", re.I)
ALIASES = {
    "python programming language": "python", "python programming": "python",
    "ai": "artificial intelligence", "ml": "machine learning", "ha noi": "hanoi",
    "viet nam": "vietnam", "usa": "united states", "uk": "united kingdom",
}
SERVER_TERMS = {"server", "servers", "web server", "web servers"}
NO_LESSON = "I couldn't find a verified lesson on that topic in the selected references."
ABSTAIN = "I couldn't verify this in the public references. Try a topic name or search the library."


def normalized(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[\w+#]+", text, re.UNICODE))


def parse_question(question: str) -> tuple[str, str]:
    """Keep the requested relationship separate from the whole subject, including qualifiers."""
    key = normalized(question).removeprefix("please ").removesuffix(" please")
    if match := LOCATION.fullmatch(key):
        return "location", match[1] or match[2]
    if match := LEARN.match(key):
        return "learn", key[match.end():]
    if key.startswith(("who is ", "who was ")):
        return "person", DEFINITION.sub("", key, count=1)
    key = DEFINITION.sub("", key, count=1)
    match = re.fullmatch(r"what does (.+) mean", key)
    return "definition", match[1] if match else key


def canonical(key: str) -> str:
    name = re.sub(r"^(?:the|an|a) ", "", key)
    return ALIASES.get(name, name)


def reply(answer: str, steps: list[str], seen: int = 0,
          evidence: list[tuple[dict, str]] | None = None) -> dict:
    citations = [{**doc, "quote": quote} for doc, quote in evidence or ()]
    kept = len(citations)
    trace = {"part": 1, "steps": steps, "searches": steps.count("search"), "parents": seen,
             "retained": kept, "grades": {"relevant": kept, "partial": 0, "unrelated": max(0, seen - kept)}}
    return {"answer": answer, "sources": [doc["url"] for doc in citations], "citations": citations,
            "agent": {"model_calls": 0, "parts": [trace]}, "mode": "extractive"}


class ReferenceIndex:
    """Index public labels and words once. Browsing is more permissive than answering."""

    def __init__(self, rows: list[dict]):
        self.docs = sorted(rows, key=lambda r: (r["title"].casefold(), r["id"]))
        self.titles = defaultdict(list)
        self.words = defaultdict(set)
        self.scopes = defaultdict(set)
        self.labels = []
        self.counts = Counter()
        for i, doc in enumerate(self.docs):
            label = normalized(doc["title"])
            self.labels.append(label)
            self.titles[label].append(i)
            self.titles[normalized(doc["id"])].append(i)
            self.scopes[doc["topic"]].add(i)
            self.counts["passages" if "revision" in doc else "descriptions"] += 1
            for word in set((label + " " + normalized(doc["text"])).split()):
                self.words[word].add(i)
        self.topics = [{"name": key, "count": len(ids)} for key, ids in sorted(self.scopes.items())]

    def _matching(self, key: str, scope: str) -> set[int]:
        pools = [self.words.get(w, set()) for w in set(key.split())]
        if scope:
            pools.append(self.scopes.get(scope, set()))
        if not pools:
            return set(range(len(self.docs)))
        pools.sort(key=len)
        return pools[0].intersection(*pools[1:])

    def browse(self, q: str, scope: str, offset: int, limit: int) -> dict:
        key = normalized(q)
        if key not in self.titles:
            key = ALIASES.get(key, key)
        matches = self._matching(key, scope)
        matches.update(i for i in self.titles.get(key, ()) if not scope or self.docs[i]["topic"] == scope)
        if key:
            indices = sorted(matches, key=lambda i: (self.labels[i] != key, not self.labels[i].startswith(key),
                                                     key not in self.labels[i], i))
        else:
            indices = sorted(matches)
        return {"total": len(self.docs), "count": len(indices), **self.counts, "topics": self.topics,
                "documents": [self.docs[i] for i in indices[offset:offset + limit]]}

    def _titles(self, key: str, scope: str) -> list[dict]:
        return [self.docs[i] for i in self.titles.get(key, ()) if not scope or self.docs[i]["topic"] == scope]

    def _capitals(self, country: str, scope: str) -> list[dict]:
        if scope and scope != "Geography":
            return []
        # Require the actual sentence to call this city the capital of the named country.
        pattern = re.compile(r"^(?:the )?capital(?: city)?(?: and (?:the )?(?:most populous|largest|"
                             r"second largest) city)? (?:of|in) (?:the )?" + re.escape(country) + r"$")
        hits = self._matching("capital " + country, "Geography")
        return [self.docs[i] for i in hits if pattern.fullmatch(normalized(self.docs[i]["text"]))]

    def handles(self, question: str) -> bool:
        """Use the same intent and aliases for routing and for retrieval."""
        intent, key = parse_question(question)
        alias = canonical(key)
        return (intent == "learn" or key in self.titles or alias in self.titles
                or alias in SERVER_TERMS or bool(CAPITAL.fullmatch(key)))

    def _web_server_examples(self, scope: str) -> list[tuple[dict, str]]:
        """Show a specific web example, never infer a general lesson from a product name."""
        if scope and scope != "Technology":
            return []
        candidates = self._matching("web server", "Technology") | self._matching("web servers", "Technology")
        examples = []
        for i in sorted(candidates):
            doc = self.docs[i]
            if "revision" not in doc or not safe_text(doc["title"] + " " + doc["text"]):
                continue
            for sentence in re.split(r"(?<=[.!?])\s+", doc["text"]):
                if re.search(r"\bweb servers?\b", sentence, re.I) and re.search(r"\bbrowsers?\b", sentence, re.I):
                    examples.append((doc, sentence))
                    break
        return examples[:2]

    def answer(self, question: str, scope: str = "") -> dict:
        intent, key = parse_question(question)
        steps = ["scope", intent, "search"]
        if not key or not safe_text(question):
            return reply(ABSTAIN, [*steps, "abstain"])
        if intent in {"definition", "location"} and (match := CAPITAL.fullmatch(key)):
            country = match[1]
            docs = self._capitals(ALIASES.get(country, country), scope)
            steps.append("check_relation")
        else:
            docs = self._titles(key, scope)
            alias = canonical(key)
            if not docs and alias != key:
                steps.extend(["rewrite", "search"])
                docs = self._titles(alias, scope)
            if intent == "person":
                # This collection's game entries describe titles and genres, not people.
                docs = [d for d in docs if d["topic"] != "Video games"]
            elif intent == "location":
                # An exact title cannot by itself establish where a place is.
                steps.append("check_location")
                docs = [d for d in docs if d["topic"] == "Geography" and PLACE.search(d["text"])]
                docs = [d for d in docs if "revision" not in d] or docs
            elif not docs and alias in SERVER_TERMS:
                steps.extend(["search", "check_web_context"])
                examples = self._web_server_examples(scope)
                if examples:
                    answer = "\n\n".join(["These examples cover web servers.",
                                         *(quote for _, quote in examples),
                                         "This collection has no verified server setup or administration tutorial."])
                    return reply(answer, [*steps, "grade", "verify"], len(examples), examples)
        steps.append("grade")
        if not docs:
            return reply(NO_LESSON if intent == "learn" else ABSTAIN, [*steps, "abstain"])
        # Prefer an actual introductory passage when it matches the same title.
        choices = [d for d in docs if "revision" in d] or docs
        if len(choices) != 1:
            return reply("Several records match. Choose a topic or search the library for the item ID.",
                         [*steps, "clarify"], len(docs))
        doc = choices[0]
        if not safe_text(doc["title"] + " " + doc["text"]):
            return reply(ABSTAIN, [*steps, "abstain"], len(docs))
        answer = doc["title"] + " — " + doc["text"]
        if intent == "learn":
            kind = "an introductory passage" if "revision" in doc else "a short definition"
            answer += f"\n\nI found {kind}. This collection has no verified lesson or exercises on this topic."
        return reply(answer, [*steps, "verify"], len(docs), [(doc, doc["text"])])


_index = None
_lock = Lock()


def public_index() -> ReferenceIndex:
    global _index
    with _lock:
        if _index is None:
            _index = ReferenceIndex(read())
        return _index
