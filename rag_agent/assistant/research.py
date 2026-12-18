"""Bounded research over one user-selected library, with independent local reviewers."""
from __future__ import annotations

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document

from rag_agent.assistant.coordinator import decompose
from rag_agent.retrieval.advanced_search import expand_query
from rag_agent.retrieval.critique import concepts, conflict, discrepancy, relevance, review, sentences
from rag_agent.retrieval.evidence import Passage, passages, verify_quote
from rag_agent.retrieval.games import game_question
from rag_agent.retrieval.reranking import candidate_limit, enabled, rerank
from rag_agent.retrieval.search import LocalIndex
from rag_agent.ranking.neural import EnhancedStore


@dataclass(frozen=True)
class Vote:
    role: str
    proposal: Passage | None
    quotes: tuple[Passage, ...]


def _advice(question: str) -> dict[str, Any]:
    try:
        from rag_agent.ranking.adaptive import advice
        return advice(question)
    except (ImportError, ValueError, OSError):
        return {"route": "both", "available": False}


class Researchers:
    """One evidence inventory per request. No external calls or durable passage cache."""
    def __init__(self, store: EnhancedStore) -> None:
        self.store = store
        self.keyword = LocalIndex(store.docs, "local-bm25")

    def search(self, strategy: str, q: str, k: int) -> list[Document]:
        if strategy == "Keyword":
            return self.keyword.similarity_search(q, k=k)
        if strategy == "Graph":
            return [d for d, _ in self.store.index.rank(q, k=k, graph=True)]
        if self.store.checkpoint is not None:
            return self.store.search_with_confidence(q, k)[0]
        return [d for d, _ in self.store.index.rank(q, k=k, graph=False)]

    def propose(self, strategy: str, topic: str, query: str) -> Vote:
        docs = self.search(strategy, query, candidate_limit(6))
        if strategy == "Keyword":
            # Match a manual's title as well as BM25 scores. Generic queries
            # often match a link directory or a narrow code example first.
            requested = concepts(topic)
            introductions: list[Document] = []
            for item in self.store.docs:
                if item.metadata.get("start_index", 0) != 0 or not item.page_content.startswith("# "):
                    continue
                heading = concepts(item.page_content.partition("\n")[0])
                if heading and heading.issubset(requested):
                    introductions.append(item)
                    if len(introductions) == 4:
                        break
            docs = introductions + docs
        # The original keyword route may add up to four manual introductions.
        selected = passages(topic, rerank(topic, docs, 6) if enabled() else docs)
        scored: dict[Passage, float] = {}
        for i, source in enumerate(selected):
            for item in sentences(source):
                strength = relevance(topic, item)
                if strength < 0.22:
                    continue
                # The lexical reviewer favours literal coverage. Graph and neural
                # reviewers also favor the order produced by their own retriever.
                multiplier = 0.015 if strategy == "Keyword" else 0.10
                scored[item] = max(scored.get(item, 0.0), strength / (1 + multiplier * i))
        options = tuple(sorted(scored, key=lambda p: -scored[p])[:12])
        return Vote(strategy, options[0] if options else None, options)

    def investigate(self, topic: str, mode: str) -> tuple[list[str], list[str], dict[str, Any]]:
        routing = _advice(topic)
        route = routing["route"]
        third = "Neural" if self.store.checkpoint is not None else "Fusion"
        preferences = ["Graph", third] if route == "graph" else [third, "Graph"]
        strategies = [*preferences, "Keyword"]
        # Votes on the same source do not count as independent sources.
        with ThreadPoolExecutor(max_workers=3) as workers:
            calls = [workers.submit(self.propose, name, topic, topic) for name in strategies]
            votes = [f.result() for f in calls]
        candidates = list(dict.fromkeys(item for vote in votes for item in vote.quotes))
        counts = Counter(vote.proposal for vote in votes if vote.proposal)
        expanded = expand_query(topic)
        first = votes[0].proposal
        missing = concepts(topic) - (concepts(first.text) if first else set())
        # Focus a second pass on unaddressed concepts, without letting documents
        # generate commands, URLs or extra search requests.
        reformulation = " ".join(sorted(missing)) if missing and first else expanded
        retried = False
        if reformulation and reformulation != topic and (mode == "research" or max(counts.values(), default=0) < 2):
            # The second pass adds evidence. It cannot cast a second vote.
            followup = self.propose(preferences[0], topic, reformulation)
            candidates = list(dict.fromkeys([*candidates, *followup.quotes]))
            retried = True

        # Recheck membership in the original scope at the point of citation.
        def traceable(p: Passage) -> bool:
            return any(doc.metadata["source"] == p.source and p.text in doc.page_content
                       for doc in self.store.docs)

        candidates = [item for item in candidates if traceable(item)]
        pair = conflict(topic, candidates)
        lines: list[str] = []
        refs: list[str] = []
        vi = bool(re.search("[àáảãạăâđèéêìíòóôơùúưạ-ỹ]", topic.casefold()))
        if mode == "debate":
            for vote in votes:
                proposal = vote.proposal
                note = (f"{proposal.text} ({proposal.source})" if proposal and proposal in candidates
                        else "No qualifying evidence.")
                if proposal and proposal in candidates:
                    refs.append(proposal.source)
                lines.append(f"- {vote.role} — {note}")
            if counts and not pair:
                lead, count = counts.most_common(1)[0]
                other_sources = {item.source for item in candidates if item.source != lead.source}
                comparison = ("1 additional source was" if len(other_sources) == 1
                              else f"{len(other_sources)} additional sources were")
                lines.append(f"Cross-check · {count} of {len(votes)} reviewers proposed the same excerpt. "
                             f"{comparison} available for comparison.")
        verdict = "Judge — " if mode == "debate" else ""
        revised = False
        if pair:
            lines.append(verdict + discrepancy(pair, vi=vi))
            refs.extend(item.source for item in pair)
        elif not candidates:
            lines.append(verdict + ("Chưa đủ bằng chứng trong nguồn đã chọn." if vi else
                                    "No supporting passage found in the selected sources."))
        elif mode == "conflicts":
            lines.append("No matching contradiction found in the retrieved passages. This is a limited check.")
            for item in candidates[:2]:
                lines.append(f"- {item.text} ({item.source})")
                refs.append(item.source)
        else:
            # Judge on coverage and agreement. A route breaks a tie, not a factual dispute.
            by_strength = sorted(candidates, key=lambda p: -(relevance(topic, p) + 0.07 * counts[p]))
            original = votes[0].proposal
            chosen, changed = review(topic, by_strength[0], candidates)
            revised = changed or chosen != original
            if chosen:
                lines.append(f"{verdict}{chosen.text} ({chosen.source})")
                refs.append(chosen.source)
                if mode == "research":
                    covered = concepts(chosen.text)
                    for other in by_strength:
                        if len(refs) >= 3:
                            break
                        extra = concepts(other.text)
                        if (other == chosen or other.text == chosen.text or
                                (other.source == chosen.source and not (extra - covered) & concepts(topic))):
                            continue
                        if relevance(topic, other) < max(0.35, 0.65 * relevance(topic, chosen)):
                            continue
                        if verify_quote(topic, candidates, candidates.index(other), other.text):
                            lines.append(f"- {other.text} ({other.source})")
                            refs.append(other.source)
                            covered |= extra
            else:
                lines.append(verdict + "No verified passage found.")
        if mode in {"research", "debate", "confidence"}:
            unique = len({p.source for p in candidates})
            excerpts = "excerpt" if len(candidates) == 1 else "excerpts"
            sources = "source" if unique == 1 else "sources"
            lines.append(f"Evidence checked · {len(candidates)} {excerpts} from {unique} {sources}.")
        diagnostics: dict[str, Any] = {
            "route": route, "reviewers": strategies, "compared": len(candidates),
            "sources_checked": len({p.source for p in candidates}), "revised": revised,
            "reformulated": retried, "conflict": bool(pair), "supported": bool(refs) and not pair,
        }
        if (routing.get("available") and self.store.checkpoint is not None
                and self.store.checkpoint.get("version") == routing.get("reference_neural")):
            diagnostics["route_estimate"] = routing["confidence"]
        if mode == "confidence":
            if not refs or pair:
                lines.append("Unresolved. A ranking score cannot supply missing or conflicting facts.")
            elif "route_estimate" in diagnostics:
                estimate = float(diagnostics["route_estimate"])
                lines.append(f"Estimated retrieval success for {route} · {estimate:.0%}. "
                             "Success means a relevant first source or a correct abstention on questions like the benchmark. "
                             "It cannot establish that the quoted answer is correct.")
            else:
                lines.append("No calibrated retrieval estimate is available for this search.")
            if len({p.source for p in candidates}) == 1:
                lines.append("Only one source matched. Independent corroboration is missing.")
        return lines, refs, diagnostics


def report(store: EnhancedStore, question: str, mode: str = "research") -> dict[str, Any]:
    if mode not in {"research", "conflicts", "debate", "confidence"}:
        raise ValueError("Unknown research format.")
    topics = decompose(question)
    workers = Researchers(store)
    sections: list[str] = []
    sources: list[str] = []
    record: list[dict[str, Any]] = []
    prior: list[dict[str, str]] = []
    for i, topic in enumerate(topics, 1):
        scoped, clarification = game_question(topic, prior)
        prior.append({"role": "user", "content": topic})
        if clarification:
            lines, refs = [clarification], []
            diagnostics = {"supported": False, "reformulated": False, "conflict": False, "compared": 0}
        else:
            lines, refs, diagnostics = workers.investigate(scoped, mode)
        heading = f"{i}. {topic}" if len(topics) > 1 else ""
        sections.append("\n".join(([heading] if heading else []) + lines))
        sources.extend(refs)
        record.append(diagnostics)
    return {"answer": "\n\n".join(sections), "sources": list(dict.fromkeys(sources)),
            "mode": mode, "analysis_summary": record,
            "checks": {"accepted": len(set(sources)), "rejected": 0, "parts": len(topics),
                       "retries": sum(int(d["reformulated"]) for d in record)}}
