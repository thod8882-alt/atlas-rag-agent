"""Training pairs and fair evaluation for fine-tuning your own search model.

Pairs come only from structured sources in your library: FAQ questions, glossary
terms and record fields. The bundled glossary has additional bilingual paraphrases.
Questions and their positive labels are split by entry. All passages are search candidates.
The model is a frozen base encoder plus one trained matrix applied to question vectors only.
Training and checking both rank the same chunks Atlas searches, not single entries.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from numpy.typing import NDArray

from rag_agent.ranking.evaluation import retrieval_scores
from rag_agent.ranking.splits import question_groups

STRUCTURED = {"FAQ", "Glossary", "Records"}
Encoder = Callable[[list[str]], NDArray[np.float32]]


def bundled_documents() -> list[Document]:
    """Read only the five published guides, without opening an upload database."""
    from rag_agent.config import ROOT
    from rag_agent.retrieval.library import Library

    folder = ROOT / "data" / "Atlas"
    names = ("atlas-faq.json", "retrieval-glossary.json", "search-modes.json",
             "knowledge-sources.html", "atlas-help.md")
    docs = []
    for name in names:
        path = folder / name
        if path.resolve() != path:
            raise ValueError("A bundled guide links outside its original location.")
        content, kind = Library._read(path)
        docs.append(Document(page_content=content, metadata={"kind": kind, "source": "Atlas/" + name}))
    return docs


@dataclass(frozen=True)
class Pair:
    query: str
    passage: str  # The whole entry, heading included.
    answer: str   # The exact line that answers the query, used to find it in indexed chunks.
    entry: str    # Source and heading. Pairs from one entry always share a split.

    @property
    def source(self) -> str:
        """Filenames and headings can both contain a literal hash."""
        suffix = "#" + self.passage.partition("\n")[0]
        return self.entry.removesuffix(suffix) if self.entry.endswith(suffix) else self.entry.partition("#")[0]


def _entries(text: str) -> list[tuple[str, list[str]]]:
    """Split rendered Markdown into (heading, nonblank body lines) per "## " entry."""
    entries: list[tuple[str, list[str]]] = []
    for block in re.split(r"^## ", text, flags=re.MULTILINE)[1:]:
        heading, _, body = block.partition("\n")
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        if heading.strip() and lines:
            entries.append((heading.strip(), lines))
    return entries


def build_pairs(docs: Sequence[Document]) -> list[Pair]:
    pairs: list[Pair] = []
    for doc in docs:
        kind = doc.metadata.get("kind")
        if kind not in STRUCTURED:
            continue
        source = str(doc.metadata.get("source"))
        # Claude-generated paraphrases are specific to the bundled glossary. Keep
        # them in the same group as the original term through both data splits.
        extra = {}
        if kind == "Glossary" and source == "Atlas/retrieval-glossary.json":
            extra = json.loads(Path(__file__).with_name("glossary_queries.json").read_text(encoding="utf-8"))
        for heading, lines in _entries(doc.page_content):
            entry = f"{source}#{heading}"
            passage = f"{heading}\n" + "\n".join(lines)
            if kind == "FAQ":
                pairs.append(Pair(heading, passage, lines[0], entry))
            elif kind == "Glossary":
                names = [heading]
                for line in lines[1:]:
                    match = re.fullmatch(rf"{re.escape(heading)} is also called (.+)\.", line)
                    if match:
                        names += [name.strip() for name in match.group(1).split(", ") if name.strip()]
                for name in names:
                    pairs.append(Pair(f"What is {name}?", passage, lines[0], entry))
                pairs.append(Pair(f"What does {heading} mean?", passage, lines[0], entry))
                pairs.extend(Pair(query, passage, lines[0], entry) for query in extra.get(heading, []))
            else:
                prefix = heading + " "
                for line in lines:
                    label, colon, _ = line.removeprefix(prefix).partition(":")
                    if line.startswith(prefix) and colon and label:
                        pairs.append(Pair(f"{label} for {heading}?", passage, line, entry))
    return pairs


def entry_groups(pairs: Sequence[Pair]) -> list[set[str]]:
    return question_groups((p.entry, p.query) for p in pairs)


def split_fingerprint(train: Sequence[Pair], test: Sequence[Pair]) -> str:
    """Bind a run to its labelled examples without writing any source text into metadata."""
    def rows(pairs: Sequence[Pair]) -> list[tuple[str, str, str, str]]:
        return sorted((p.entry, p.query, p.answer, p.passage) for p in pairs)

    payload = json.dumps([rows(train), rows(test)], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def split_pairs(pairs: Sequence[Pair], holdout: float = 0.25, seed: int = 42) -> tuple[list[Pair], list[Pair]]:
    """Hold out whole question groups. Leave at least two alternatives inside every training fold."""
    if not 0 < holdout < 1:
        raise ValueError("Choose a held-out share between 0 and 1.")
    entries = entry_groups(pairs)
    if len(entries) < 4:
        raise ValueError("Fine-tuning needs at least 4 independent FAQ, glossary or record entries.")
    count = max(1, round(len(entries) * holdout))
    if len(entries) - count < 3:
        raise ValueError("Reduce the held-out share to leave at least three independent training entries.")
    random.Random(seed).shuffle(entries)
    held = set().union(*entries[:count])
    return [p for p in pairs if p.entry not in held], [p for p in pairs if p.entry in held]


def entry_folds(pairs: Sequence[Pair], folds: int = 4, seed: int = 42) -> list[tuple[list[Pair], list[Pair]]]:
    """Cross-validation folds by entry: each entry is checked exactly once and never trained on then."""
    entries = entry_groups(pairs)
    if len(entries) < folds or folds < 2:
        raise ValueError("Add more FAQ, glossary or record entries for cross-validation.")
    random.Random(seed).shuffle(entries)
    groups = [set().union(*entries[i::folds]) for i in range(folds)]
    return [([p for p in pairs if p.entry not in group], [p for p in pairs if p.entry in group]) for group in groups]


def contrastive_loss(queries: NDArray[np.float64], candidates: NDArray[np.float64],
                     positives: NDArray[np.int64], change: NDArray[np.float64],
                     temperature: float, penalty: float,
                     ignore: NDArray[np.bool_] | None = None, *,
                     base_scores: NDArray[np.float64] | None = None) -> tuple[float, NDArray[np.float64]]:
    """Loss and gradient for the adapter W = I + change.

    Each question should score its own passage above every other candidate:
    softmax cross-entropy over the scores (W q) . c / temperature. Candidates marked
    in ignore, such as an overlapping chunk that also holds the answer, are left out
    instead of being pushed away. The penalty keeps W near the identity, so a few
    dozen examples cannot undo what the base model learned.
    """
    n = len(queries)
    if base_scores is None:
        base_scores = queries @ candidates.T
    scores = (base_scores + queries @ change.T @ candidates.T) / temperature
    if ignore is not None:
        scores = np.where(ignore, -np.inf, scores)
    # Log-sum-exp keeps the loss consistent with its gradient even for very hard negatives.
    scores -= scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    totals = exp_scores.sum(axis=1)
    loss = float((np.log(totals) - scores[np.arange(n), positives]).mean())
    loss += penalty * float((change ** 2).sum())
    grad_scores = exp_scores / totals[:, None]
    grad_scores[np.arange(n), positives] -= 1
    grad_scores /= n
    # d score_ij / d change = c_j q_i^T / temperature
    gradient = candidates.T @ grad_scores.T @ queries / temperature + 2 * penalty * change
    return loss, gradient


def curvature_bound(queries: NDArray[np.float64], candidates: NDArray[np.float64],
                    temperature: float, penalty: float) -> float:
    """An upper bound L on the largest Hessian eigenvalue of contrastive_loss, so 1/L is a safe step.

    Proof. Question i's scores are s_i = C @ change @ q_i / temperature, and the Hessian of
    log-sum-exp is diag(p) - p p^T, whose eigenvalues lie in [0, 1/2]. For any direction D,
        D^T H D <= (1/2) (1/n) sum_i |C D q_i|^2 / t^2 = |C D Q^T|_F^2 / (2 n t^2)
                <= |C|_2^2 |D|_F^2 |Q|_2^2 / (2 n t^2),
    using |A B|_F <= |A|_2 |B|_F twice. Ignored candidates only delete entries of p, which keeps
    the same bound. The penalty adds 2 * penalty. This returns the bound without the factor 1/2,
    a 2x safety margin (the value training has always used).
    """
    spread = np.linalg.norm(queries, 2) * np.linalg.norm(candidates, 2) / temperature
    return float(2 * penalty + spread ** 2 / len(queries))


def _coordinates(vectors: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64] | None]:
    """Represent short, wide batches in an orthonormal basis for their row space."""
    if len(vectors) >= vectors.shape[1]:
        return vectors, None
    basis, coefficients = np.linalg.qr(vectors.T, mode="reduced")
    return coefficients.T, basis


def train_adapter(queries: NDArray[np.float32], candidates: NDArray[np.float32],
                  positives: Sequence[int], *, penalty: float, steps: int = 500,
                  temperature: float = 0.05,
                  ignore: Sequence[Collection[int]] | None = None) -> tuple[NDArray[np.float32], list[float]]:
    """Accelerated gradient descent on the adapter. Returns the matrix W and the loss per step.

    The objective is convex with a unique minimum. Plain gradients, unlike Adam's
    per-entry scaling, only ever change W in directions the training questions and
    passages span, so the rest of the base model's space is left exactly as it was.
    """
    q = np.asarray(queries, dtype=np.float64)
    c = np.asarray(candidates, dtype=np.float64)
    pos = np.asarray(positives, dtype=np.int64)
    if q.ndim != 2 or c.ndim != 2 or not q.shape[1] or q.shape[1] != c.shape[1] or pos.shape != (len(q),):
        raise ValueError("Questions, candidates and positives do not match.")
    if not len(q) or pos.min() < 0 or pos.max() >= len(c):
        raise ValueError("Every question needs one candidate passage.")
    if not (0 < penalty < np.inf and 0 < temperature < np.inf) or steps < 1:
        raise ValueError("Use finite positive penalty and temperature values and at least one step.")
    if not np.isfinite(q).all() or not np.isfinite(c).all():
        raise ValueError("Question and passage vectors must be finite.")
    skip = None
    if ignore is not None:
        if len(ignore) != len(q):
            raise ValueError("Give one set of ignored candidates per question.")
        skip = np.zeros((len(q), len(c)), dtype=bool)
        for row, others in enumerate(ignore):
            skip[row, [i for i in others if 0 <= i < len(c)]] = True
        skip[np.arange(len(q)), pos] = False
    # Every gradient has the form C.T @ A @ Q. With orthonormal bases V and U,
    # the update V @ change @ U.T has exactly the same norm as change. Optimize
    # the smaller matrix and reconstruct the full adapter just once at export.
    dimensions = q.shape[1]
    base_scores = q @ c.T
    q, query_basis = _coordinates(q)
    c, passage_basis = _coordinates(c)
    curvature = curvature_bound(q, c, temperature, penalty)
    change = np.zeros((c.shape[1], q.shape[1]))
    previous = change
    losses: list[float] = []
    for step in range(1, steps + 1):
        ahead = change + (step - 2) / (step + 1) * (change - previous) if step > 1 else change
        loss, gradient = contrastive_loss(q, c, pos, ahead, temperature, penalty, skip, base_scores=base_scores)
        losses.append(loss)
        previous, change = change, ahead - gradient / curvature
    losses.append(contrastive_loss(q, c, pos, change, temperature, penalty, skip, base_scores=base_scores)[0])
    if passage_basis is not None:
        change = passage_basis @ change
    if query_basis is not None:
        change = change @ query_basis.T
    weights = np.eye(dimensions) + change
    if not np.isfinite(weights).all():
        raise ValueError("Training diverged.")
    return weights.astype(np.float32), losses


def gold_chunks(pair: Pair, chunks: Sequence[Document]) -> set[int]:
    """Match the answer or its truncated prefix within the original entry."""
    source = pair.source
    # Older indexes may have only source labels, or no labels at all.
    has_sources = any("source" in chunk.metadata for chunk in chunks)
    scoped = [(i, chunk) for i, chunk in enumerate(chunks)
              if chunk.metadata.get("source") == source or not has_sources
              or ("source" not in chunk.metadata and chunk.metadata.get("entry") == pair.entry)]
    if any("entry" in chunk.metadata for _, chunk in scoped):
        scoped = [(i, chunk) for i, chunk in scoped if chunk.metadata.get("entry") == pair.entry]
    for needle in (pair.answer, pair.answer[:80]):
        found = {i for i, chunk in scoped if needle in chunk.page_content}
        if found:
            return found
    return set()


def primary_chunk(pair: Pair, chunks: Sequence[Document]) -> int | None:
    """The chunk to train toward: the gold chunk that also holds the entry's heading, else the first."""
    gold = sorted(gold_chunks(pair, chunks))
    heading = pair.passage.partition("\n")[0]
    return next((i for i in gold if heading in chunks[i].page_content), gold[0] if gold else None)


def score_rankings(pairs: Sequence[Pair], chunks: Sequence[Document],
                   rank: Callable[[str], list[int]], k: int = 4) -> dict[str, float]:
    """Top-1 accuracy, recall at k and mean reciprocal rank over every indexed chunk."""
    rows = []
    for pair in pairs:
        gold = gold_chunks(pair, chunks)
        if not gold:
            raise ValueError(f"Missing indexed answer label in {pair.source}.")
        rows.append(retrieval_scores(rank(pair.query), gold, k))

    def average(key: str) -> float:
        return sum(row[key] for row in rows) / len(rows) if rows else 0.0

    return {"questions": len(rows), "top1": average("hit_at_1"),
            f"recall_at_{k}": average("recall_at_k"), "mrr": average("reciprocal_rank")}


def dense_order(scores: NDArray[np.float32], floor: float | None = None) -> list[int]:
    """Keep the same absolute similarity cutoff and stable ties as dense search."""
    return [int(i) for i in np.argsort(-scores, kind="stable") if floor is None or float(scores[i]) >= floor]


def dense_ranker(chunks: Sequence[Document], passages: Encoder, queries: Encoder,
                 floor: float | None = None) -> Callable[[str], list[int]]:
    matrix = passages([chunk.page_content for chunk in chunks])

    def rank(query: str) -> list[int]:
        return dense_order(matrix @ queries([query])[0], floor)

    return rank


def gold_similarities(pairs: Sequence[Pair], chunks: Sequence[Document],
                      passages: Encoder, queries: Encoder) -> list[float]:
    """Highest similarity of each validation question to one of its correct chunks."""
    matrix = passages([chunk.page_content for chunk in chunks])
    best = []
    for pair in pairs:
        gold = sorted(gold_chunks(pair, chunks))
        if not gold:
            raise ValueError(f"Missing indexed answer label in {pair.source}.")
        best.append(float(np.max(matrix[gold] @ queries([pair.query])[0])))
    return best


def floor_from(scores: Sequence[float]) -> float:
    """Pool out-of-fold scores and allow a margin below their second percentile."""
    if not len(scores):
        return 0.30
    if not np.isfinite(scores).all():
        raise ValueError("Similarity scores must be finite.")
    return round(max(0.30, float(np.percentile(scores, 2)) - 0.05), 3)
