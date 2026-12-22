"""Tenant-scoped evidence selection. No filesystem tools or open-ended agent execution."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass

from langchain_core.documents import Document

from rag_agent.assistant.coordinator import PROMPT, decompose, sentence_scores
from rag_agent.assistant.followup import standalone
from rag_agent.llm import local
from rag_agent.retrieval import cross_encoder
from rag_agent.retrieval.critique import concepts
from rag_agent.retrieval.evidence import Passage, extract, passages, safe_text, verify_quote
from rag_agent.retrieval.indexing import build_vector_store, split_docs
from rag_agent.tools.calculator import calculate
from . import providers

REFUSAL = "I couldn't verify that from the selected knowledge base."


class InvalidCalculation(ValueError):
    """A rejected numeric expression is a user input error."""


def available() -> list[str]:
    return (
        ["auto", "extractive"]
        + (["reranker"] if cross_encoder.enabled() else [])
        + (["local-qwen"] if local.ready() else [])
        + providers.available()
    )


@dataclass
class Answer:
    answer: str
    sources: list[str]
    provider: str
    refused: bool = False
    fallback: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    estimated: bool = False


def bounded(options, budget):
    """Do not split a candidate mid-sentence to fill the remaining context."""
    selected = []
    for option in options:
        if len(option.text) <= budget:
            budget -= len(option.text)
            selected.append(option)
    return selected


def model_quote(model, question, evidence):
    texts = [p.text for p in evidence]
    if model == "local-qwen":
        payload = json.dumps([{"part": 1, "question": question, "passages": texts}], ensure_ascii=False)
        raw = local.generate(PROMPT, payload)
        items = local.parse_answer(raw)
        choices = [
            verify_quote(question, evidence, t["passage"], t["quote"])
            for t in (items or [])
            if t["part"] == 1
        ]
        quote = next((q for q in choices if q), None)
        invalid = items is None or bool(items and not quote)
        return quote, math.ceil((len(PROMPT) + len(payload)) / 4), math.ceil(len(raw) / 4), True, invalid
    raw, tokens_in, tokens_out = providers.metered_answer(model, question, texts)
    raw = raw.strip()
    estimated = tokens_in is None or tokens_out is None
    if tokens_in is None:
        tokens_in = math.ceil((sum(map(len, texts)) + len(question)) / 4)
    if tokens_out is None:
        tokens_out = math.ceil(len(raw) / 4)
    if raw == "[]":
        return None, tokens_in, tokens_out, estimated, False
    for i in range(len(evidence)):
        if verified := verify_quote(question, evidence, i, raw):
            return verified, tokens_in, tokens_out, estimated, False
    return None, tokens_in, tokens_out, estimated, True


def retrieve(question, docs, budget):
    """The input is a tenant + knowledge-base snapshot. Never use a shared vector cache."""
    if not docs:
        return []
    chunks = split_docs([Document(page_content=r["body"], metadata={"source": r["name"]}) for r in docs])
    if not chunks:
        return []
    method = "bge-m3" if os.getenv("ATLAS_CLOUD_EMBEDDING") == "bge-m3" else "local-tfidf"
    store = build_vector_store(chunks, model=method, cache_file=None)
    ranked = store.similarity_search(question, k=12)
    return bounded(passages(question, ranked), budget)


_NUMBER = re.compile(r"(?<!\w)\d+(?:[.:,]\d+)*(?!\w)")
_CLOCK = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b|\b\d{1,2}\s*(?:am|pm)\b", re.I)


def covers_request(question, quote):
    """Conservative lexical filter. Every substantive concept and number must be present."""
    wanted = concepts(question)
    found = concepts(quote)
    if _CLOCK.search(quote):
        found = found | {"time", "hours"}
    return bool(wanted) and wanted <= found and set(_NUMBER.findall(question)) <= set(_NUMBER.findall(quote))


def infer(question, docs, workflow, provider, context_limit, history):
    # All agent workflows are finite read-only operations over this request's capabilities.
    # The only non-retrieval tool is the existing bounded arithmetic parser.
    if workflow == "research":
        try:
            calculation = calculate(question)
        except ValueError:
            raise InvalidCalculation from None
        if calculation:
            return Answer(str(calculation), [], "calculator")
    focus = standalone(question, history) if history else question
    if not safe_text(focus):
        return Answer(REFUSAL, [], "extractive", refused=True)
    parts = decompose(focus)[:3] or [focus]
    evidence = retrieve(focus, docs, context_limit)
    if not evidence:
        return Answer(REFUSAL, [], "extractive", refused=True)
    if workflow == "summarize":
        picks = []
        for passage in evidence:
            sentence = re.split(r"(?<=[.!?])\s+|\n+", passage.text.strip())
            for text in sentence:
                if text.startswith("#"):
                    continue
                if quote := verify_quote(focus, [passage], 0, text):
                    picks.append(quote)
                    break
            if len(picks) == 3:
                break
        return render(picks, Answer("", [], "extractive"))
    if workflow == "compare":
        picks = {}
        for passage in evidence:
            if quote := extract(focus, [passage]):
                picks.setdefault(quote.source, quote)
        if len(picks) < 2:
            return Answer(
                "I need evidence from two different documents to compare them.",
                [],
                "extractive",
                refused=True,
            )
        return render(list(picks.values())[:3], Answer("", [], "extractive"))
    result = Answer("", [], provider)
    picks = []
    for part in parts:
        quote = None
        direct = extract(part, evidence)
        if provider == "auto":
            # A short, strongly matched local quote is cheaper than generative selection.
            model = "extractive" if direct or not local.ready() else "local-qwen"
        else:
            model = provider
        if model == "reranker":
            # Bound CPU work and decline if calibration or scoring is unavailable.
            candidates = evidence[:4]
            if sum(len(re.findall(r"[.!?]\s|\n", p.text)) + 1 for p in candidates) > 48:
                return render([], result)
            try:
                limit = cross_encoder.threshold()
                scored = sentence_scores(part, candidates)
            except ValueError:
                return render([], result)
            if scored and scored[0][1] >= limit:
                quote = scored[0][0]
        elif model == "strict":
            if direct and covers_request(part, direct.text):
                quote = direct
        elif model != "extractive":
            try:
                quote, tin, tout, estimated, invalid = model_quote(model, part, evidence[:5])
                result.input_tokens += tin
                result.output_tokens += tout
                result.estimated |= estimated
                if invalid:
                    result.fallback = True
                    model = "extractive"
            except (ValueError, RuntimeError, OSError, ImportError, TimeoutError):
                result.fallback = True
                model = "extractive"
        if model == "extractive":
            quote = direct
        result.provider = model
        # A shared place, organisation or category word alone can select a different subject.
        if (
            model != "reranker"
            and quote
            and len(concepts(part)) >= 2
            and len(concepts(part) & concepts(quote.text)) < 2
        ):
            quote = None
        if not quote and model in ("strict", "reranker"):
            return render([], result)
        if quote and quote not in picks:
            picks.append(quote)
    return render(picks, result)


def render(quotes: list[Passage], result: Answer):
    valid = [q for q in quotes if safe_text(q.text) and safe_text(q.source)]
    result.sources = list(dict.fromkeys(q.source for q in valid))
    result.answer = "\n\n".join(f"{q.text} ({q.source})" for q in valid) or REFUSAL
    result.refused = not valid
    return result
