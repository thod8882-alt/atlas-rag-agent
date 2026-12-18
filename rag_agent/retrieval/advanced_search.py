"""Local bilingual retrieval. The vocabulary contains concepts, never labelled sources."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from functools import lru_cache
from math import log

import numpy as np
from langchain_core.documents import Document
from numpy.typing import ArrayLike

from rag_agent.config import CHUNK_SIZE
from rag_agent.retrieval import search
from rag_agent.ranking.ranking_math import BM25, FloatArray

FEATURE_NAMES = ("tfidf", "bm25", "semantic", "bilingual", "expanded", "coverage", "rrf", "graph")

# This is a small domain lexicon, not a general translation system. Recognize
# multi-word concepts before removing stop words. Both languages use the same
# frozen encoder on the aligned text, including documents written in Vietnamese.
_LEXICON = {
    "craft": "crafting|crafted|chế tạo|công thức",
    "bed": "beds|giường",
    "torch": "torches|đuốc",
    "furnace": "furnaces|lò nung",
    "wool": "len|lông cừu",
    "plank": "planks|ván gỗ",
    "pickaxe": "pickaxes|cuốc chim",
    "workbench": "work bench|bàn làm việc",
    "housing": "house|houses|nhà ở",
    "parsnip": "parsnips|củ cải|củ cải vàng",
    "grow": "grows|growing|growth|phát triển|lớn",
    "harvest": "harvesting|thu hoạch",
    "water": "watering|waters|tưới|tưới nước",
    "crop": "crops|cây trồng",
    "sprinkler": "sprinklers|vòi phun nước|vòi tưới",
    "rain": "rainy|raining|rains|trời mưa|mưa",
    "night": "nights|đêm",
    "survive": "survival|sống sót|sinh tồn",
    "respawn": "hồi sinh",
    "pack": "packs",
    "archive": "records room|archives|phòng lưu trữ|phòng hồ sơ|kho lưu trữ",
    "studio": "recording room|audio room|sound studio|phòng thu âm|phòng thu|phòng ghi âm",
    "recording": "thu âm|ghi âm",
    "code": "combination|keypad|mã|mã số|mật mã|bàn phím",
    "door": "cửa|cửa ra vào",
    "access": "entry|entrance|lối vào|vào|truy cập",
    "open": "opens|opening|mở cửa|mở",
    "close": "closes|closing|đóng cửa|đóng",
    "hours": "giờ làm việc|khung giờ|mấy giờ|giờ",
    "day": "days|ngày",
    "training": "đào tạo|tập huấn",
    "coordinator": "coordinates|coordinating|organizer|organizes|manages|điều phối viên|điều phối|quản lý",
    "booking": "bookings|reserve|schedule|reservation|đặt phòng|lịch đặt|đặt lịch|đặt",
    "study": "reading room|quiet room|phòng tự học|phòng đọc|tự học",
    "room": "rooms|phòng",
    "lab": "laboratory|phòng thí nghiệm|phòng thực hành",
    "time": "thời gian|khi nào|bao giờ",
    "timeout": "time out|waiting|thời gian chờ|hết thời gian chờ|chờ|thời hạn chờ",
    "request": "requests|yêu cầu",
    "service": "dịch vụ",
    "health": "healthy|availability|sức khỏe|hoạt động|sẵn sàng",
    "monitor": "monitoring|probe|giám sát",
    "server": "máy chủ",
    "endpoint": "route|path|đường dẫn|điểm cuối",
    "check": "checks|verify|kiểm tra",
    "status": "state|trạng thái|tiến độ|tình trạng",
    "response": "reply|phản hồi",
    "field": "property|trường|thuộc tính",
    "result": "kết quả",
    "success": "successful|worked|succeeds|thành công",
    "practice": "thực hành|thử nghiệm",
    "backup": "backups|sao lưu|bản sao lưu",
    "storage": "lưu trữ",
    "failed": "failure|failures|thất bại",
    "upload": "uploading|uploads|tải lên|đăng tải",
    "permission": "approval|authorize|permits|phê duyệt|chấp thuận|cho phép|quyền",
    "personal": "cá nhân",
    "internal": "nội bộ",
    "customer": "customers|client|clients|khách hàng",
    "real": "actual|genuine|thật|thực tế",
    "information": "details|thông tin|chi tiết",
    "data": "dữ liệu",
    "document": "documents|records|tài liệu|hồ sơ",
    "evidence": "proof|bằng chứng|căn cứ",
    "missing": "unsupported|thiếu|không có",
    "answer": "answers|trả lời|câu trả lời",
    "source": "sources|references|nguồn|tài liệu tham khảo",
    "citation": "cite|referencing|trích nguồn|trích dẫn|dẫn nguồn",
    "assignment": "assignments|homework|write up|bài viết|bài tập",
    "submit": "submission|hand in|nộp bài|nộp",
    "policy": "rules|quy định|chính sách|quy tắc",
    "visitor": "guest|guests|visitors|khách",
    "badge": "badges|pass|passes|thẻ",
    "color": "colour|shade|màu",
    "return": "returning|trả lại|hoàn trả|trả",
    "reception": "quầy lễ tân|lễ tân",
    "exit": "lối ra",
    "book": "books|sách",
    "library": "thư viện",
    "borrow": "loan|mượn|thời hạn mượn",
    "renew": "renewing|renewals|renewal|gia hạn",
    "portal": "cổng học viên|cổng thông tin",
    "account": "tài khoản",
    "login": "sign in|đăng nhập",
    "authentication": "verification|authenticator|xác thực|xác minh",
    "unlock": "mở khóa",
    "recovery": "recover|khôi phục|lấy lại",
    "instructor": "teacher|instructors|giảng viên|giáo viên",
    "learner": "student|students|learners|học viên|sinh viên",
    "class": "course|classes|lớp học|lớp|khóa học",
    "workshop": "workshops|hội thảo",
    "seats": "capacity|size|chỗ ngồi|sức chứa|sĩ số",
    "registration": "register|signup|signups|enrollment|enroll|sign up|đăng ký|ghi danh",
    "roster": "class list|danh sách lớp",
    "merge": "duplicate|duplicates|merging|gộp|trùng",
    "database": "cơ sở dữ liệu|csdl",
    "sandbox": "môi trường thử nghiệm",
    "dataset": "datasets|bộ dữ liệu|tập dữ liệu",
    "menu": "trình đơn|danh mục",
    "select": "choose|change|switch|chọn|đổi|chuyển",
    "alternate": "alternative|other|thay thế|khác",
    "latest": "last|newest|recent|mới nhất|gần nhất|vừa xong",
    "reset": "resetting|đặt lại|khởi tạo lại",
    "notebook": "notebooks|sổ tay",
    "equipment": "hardware|device|devices|thiết bị|phần cứng",
    "repair": "repairs|sửa chữa|sửa",
    "fault": "broken|faults|issue|outage|lỗi|sự cố|hỏng",
    "ticket": "tickets|phiếu hỗ trợ|phiếu",
    "attendance": "điểm danh|chuyên cần",
    "report": "reports|báo cáo|báo",
    "export": "downloads|download|retrieve|fetch|lấy|xuất|tải xuống",
    "file": "filename|tệp|tập tin",
    "network": "networks|wireless|wi fi|wifi|ssid|internet|mạng không dây|mạng|mất mạng",
    "queue": "hàng đợi",
    "event": "events|sự kiện",
    "desk": "quầy",
    "box": "hộp",
    "method": "phương thức",
    "shuttle": "bus|xe đưa đón|xe buýt",
    "gate": "cổng",
    "staff": "employee|nhân viên",
    "robotics": "robot|robots|rô bốt",
    "fair": "exhibition|hội chợ|triển lãm",
    "team": "teams|đội|nhóm",
    "cost": "price|fee|charge|giá|phí|tốn|tiền",
    "limit": "quota|maximum|giới hạn|hạn mức|tối đa",
}

_RELATED = {
    "workbench": "work bench",
    "archive": "records", "recording": "studio", "open": "hours", "close": "hours",
    "coordinator": "coordinates", "booking": "bookings", "health": "status",
    "timeout": "request", "server": "service", "endpoint": "api", "failed": "failure",
    "ticket": "fault", "registration": "enrollment", "class": "workshop",
    "network": "wireless", "shuttle": "bus", "login": "account",
    "citation": "source", "badge": "pass", "loan": "borrow", "reset": "restore",
}
_STOP = search.STOP_WORDS.union(
    "me my give tell please should must we our which who name there i get need have has "
    "atlas fictional demo sample example this use uses using used only their its at each "
    "by called that these under if or as must may does someone today into also about find "
    "dùng xem tới về anh chị gửi hay mình tên sau trước hoặc nhất lấy "
    "tôi mình bạn được có gì nào ở và để là cho thì cần của không ai phải này trong"
    " các như ra khi một trên đến làm sao thế bao nhiêu vào lúc đâu từ".split()
)


def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))


def _ascii(text: str) -> str:
    return unicodedata.normalize("NFD", text.replace("đ", "d")).encode("ascii", "ignore").decode()


def _vocabulary() -> dict[tuple[str, ...], str]:
    phrases: dict[tuple[str, ...], str] = {}
    for concept, synonyms in _LEXICON.items():
        for phrase in synonyms.split("|"):
            words = _words(phrase)
            phrases[words] = concept
            if len(words) > 1:
                phrases[tuple(_ascii(word) for word in words)] = concept
    return phrases


_PHRASES = _vocabulary()
_MAX_WORDS = max(map(len, _PHRASES))


def bilingual_terms(text: str) -> list[str]:
    """Longest-match tokenization retains identifiers and Vietnamese word boundaries."""
    words = _words(text)
    tokens: list[str] = []
    i = 0
    while i < len(words):
        end = min(len(words), i + _MAX_WORDS)
        while end > i + 1 and words[i:end] not in _PHRASES:
            end -= 1
        word = _PHRASES.get(words[i:end], words[i])
        if word not in _STOP and len(word) > 1:
            tokens.append(word)
        i = end
    return tokens


def _unit(values: FloatArray) -> FloatArray:
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def _encode(texts: list[str]) -> FloatArray:
    batches = [search.encode_texts(texts[i:i + 256]) for i in range(0, len(texts), 256)]
    return _unit(np.concatenate(batches).astype(np.float64))


def bilingual_embeddings(texts: list[str]) -> FloatArray:
    return _encode([" ".join(bilingual_terms(text)) or text for text in texts])


def expand_query(query: str) -> str:
    terms = list(dict.fromkeys(bilingual_terms(query)))
    related = [_RELATED[t] for t in terms if t in _RELATED]
    return " ".join(dict.fromkeys([*terms, *related])) or query.strip()


def _focus(query: str) -> str:
    return re.split(r"\s+(?:instead of|rather than|thay vì)\s+", query, maxsplit=1, flags=re.I)[0]


def query_variants(query: str) -> list[str]:
    """Search the original, concept expansion, and up to three subquestions."""
    parts = re.split(r"\s+(?:and|và|cũng như)\s+|[?;]+", query, flags=re.I)
    clauses = [part.strip() for part in parts if len(_words(part)) >= 2]
    candidates = [query.strip(), expand_query(query)]
    if len(clauses) > 1:
        candidates.extend(clauses[:3])
    return list(dict.fromkeys(candidates))


def reciprocal_rank_fusion(rankings: Iterable[Iterable[int]], k: int = 60) -> dict[int, float]:
    """Each distinct item receives 1 / (k + rank) from each ordered list."""
    if k < 0:
        raise ValueError("RRF requires a nonnegative rank constant.")
    merged: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(dict.fromkeys(ranking), 1):
            merged[item] += 1.0 / (k + rank)
    return dict(sorted(merged.items(), key=lambda pair: -pair[1]))


def maximal_marginal_relevance(
    scores: ArrayLike, embeddings: ArrayLike, k: int = 4, relevance: float = 0.80,
) -> list[int]:
    """Greedy MMR using the largest pairwise cosine with an existing selection."""
    values = np.asarray(scores, dtype=np.float64)
    matrix = np.asarray(embeddings, dtype=np.float64)
    if (k < 1 or not 0 <= relevance <= 1 or matrix.ndim != 2
            or values.shape != (len(matrix),) or not np.isfinite(values).all()
            or not np.isfinite(matrix).all()):
        raise ValueError("MMR needs finite scores, one vector per score and relevance in [0, 1].")
    rows = _unit(matrix)
    chosen: list[int] = []
    redundant = np.zeros(len(rows))
    for _ in range(min(len(rows), k)):
        utility = relevance * values - (1 - relevance) * redundant if chosen else values.copy()
        utility[chosen] = -np.inf
        best = int(np.argmax(utility))
        chosen.append(best)
        redundant = np.maximum(redundant, rows @ rows[best])
    return chosen


def semantic_chunk(
    docs: list[Document], *, max_chars: int = CHUNK_SIZE, similarity: float = 0.35,
) -> list[Document]:
    """Group adjacent sentences by meaning, retaining the exact spans and source metadata."""
    if max_chars < 1 or not -1 <= similarity <= 1:
        raise ValueError("Choose a positive chunk size and a valid cosine threshold.")
    chunks: list[Document] = []
    for doc in docs:
        text = doc.page_content
        if len(text) <= min(max_chars, 400) and text.strip():
            chunks.append(Document(page_content=text, metadata={**doc.metadata, "start_index": 0}))
            continue
        # Keep whitespace with the preceding sentence so that joining chunks is lossless.
        units = re.split(r"(?<=[.!?。！？])\s+|\n{2,}|(?=\n#{1,6}\s)", text)
        spans: list[tuple[int, int]] = []
        start = 0
        for part in units:
            if not part.strip():
                continue
            position = text.index(part, start)
            if spans:
                spans[-1] = (spans[-1][0], position)
            start = position + len(part)
            spans.append((position if spans else 0, start))
        if not spans:
            continue
        spans[-1] = (spans[-1][0], len(text))
        vectors = bilingual_embeddings([text[a:b] for a, b in spans]) if len(spans) > 1 else None
        boundaries = [0]
        for i, (a, b) in enumerate(spans):
            changed = (vectors is not None and i > 0
                       and float(vectors[i - 1] @ vectors[i]) < similarity)
            heading = text[a:b].lstrip().startswith("#")
            if a > boundaries[-1] and (
                b - boundaries[-1] > max_chars or heading
                or (changed and a - boundaries[-1] >= min(180, max_chars // 3))
            ):
                boundaries.append(a)
            while b - boundaries[-1] > max_chars:
                limit = boundaries[-1] + max_chars
                space = text.rfind(" ", boundaries[-1] + max_chars // 2, limit)
                boundaries.append(space + 1 if space >= 0 else limit)
        for a, b in zip(boundaries, [*boundaries[1:], len(text)]):
            if text[a:b].strip():
                chunks.append(Document(page_content=text[a:b], metadata={**doc.metadata, "start_index": a}))
    return chunks


class KnowledgeGraph:
    """A local document–entity graph. Shared mentions link different sources."""

    def __init__(self, terms: Sequence[Sequence[str]]) -> None:
        mentions: dict[str, set[int]] = defaultdict(set)
        for i, words in enumerate(terms):
            for token in words:
                if len(token) > 2 or token.isnumeric():
                    mentions[token].add(i)
        self.mentions = dict(mentions)
        self.entities = [frozenset(word for word in words if word in mentions) for words in terms]
        self.idf = {word: log((1 + len(terms)) / (1 + len(ids))) + 1
                    for word, ids in mentions.items()}

    def neighbors(self, entity: str) -> list[str]:
        """Other concepts sharing at least one passage with this entity."""
        terms = set(bilingual_terms(entity))
        return sorted({other for term in terms for i in self.mentions.get(term, set())
                       for other in self.entities[i] if other not in terms})

    def propagate(self, terms: set[str], scores: FloatArray) -> FloatArray:
        """Traverse query → documents → shared entities → supporting documents."""
        result = np.zeros(len(self.entities))
        seeds = np.argsort(-scores, kind="stable")[:3]
        for item in seeds:
            i = int(item)
            if scores[i] <= 0:
                continue
            entities = self.entities[i]
            # Return direct entity evidence as well as two-hop links. Limit the
            # frequency of linking concepts so boilerplate cannot link all pages.
            result[i] += scores[i] * len(entities & terms) / max(1, len(terms))
            links: dict[int, float] = defaultdict(float)
            for term in sorted(entities - terms):
                postings = self.mentions[term]
                if 2 <= len(postings) <= max(2, min(50, len(self.entities) // 3)):
                    for j in postings:
                        if j != i:
                            links[j] += self.idf[term] / (len(postings) - 1)
            scale = max(1.0, sum(links.values()))
            for j, weight in links.items():
                result[j] += scores[i] * weight / scale
        return np.clip(result, 0.0, 1.0)


def _positive_ranks(scores: FloatArray, threshold: float = 0.0) -> list[int]:
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order[:20] if scores[i] > threshold]


class AdvancedIndex:
    """A shared feature pipeline for classical retrieval and the learned reranker."""

    def __init__(self, docs: list[Document]) -> None:
        if not docs or any(not doc.page_content.strip() for doc in docs):
            raise ValueError("Advanced search needs nonempty passages.")
        self.docs = docs
        self.base = search.LocalIndex(docs, "local-hybrid")
        terms = [bilingual_terms(doc.page_content) for doc in docs]
        self.bm25 = BM25(terms)
        self.graph = KnowledgeGraph(terms)
        self.dense = _encode([" ".join(words) or doc.page_content for words, doc in zip(terms, docs)])
        # Cache within this index only. A new library snapshot gets a fresh cache.
        limit = max(1, min(512, 12_000 // len(docs)))
        self._cached = lru_cache(maxsize=limit)(self._compute)

    def _compute(self, query: str) -> FloatArray:
        base = self.base.feature_matrix(query)
        query = _focus(query)
        terms = set(bilingual_terms(query))
        variants = query_variants(query)
        aligned = bilingual_embeddings([query, *variants[1:]])
        similarities = self.dense @ aligned.T
        bilingual = similarities[:, 0]
        rankings = [
            _positive_ranks(base[:, 0]), _positive_ranks(base[:, 1]),
            _positive_ranks(base[:, 2], 0.30), _positive_ranks(bilingual, 0.30),
        ]
        expanded = np.zeros(len(self.docs))
        for i, phrase in enumerate(variants):
            raw = self.bm25.score(bilingual_terms(phrase))
            lexical = raw / (1 + raw)
            score = 0.65 * lexical + 0.35 * similarities[:, i]
            rankings.append(_positive_ranks(score, 0.15))
            expanded = np.maximum(expanded, score)

        coverage = np.zeros(len(self.docs))
        total = 0.0
        for token in sorted(terms):
            weight = self.graph.idf.get(token, log(1 + len(self.docs)) + 1)
            total += weight
            for j in self.graph.mentions.get(token, set()):
                coverage[j] += weight
        coverage /= max(1.0, total)

        # Normalize by the maximum possible RRF score, keeping this feature in [0, 1].
        fused = np.zeros(len(self.docs))
        for j, value in reciprocal_rank_fusion(rankings, k=10).items():
            fused[j] = value * 11 / len(rankings)
        return np.column_stack((base, bilingual, expanded, coverage, fused))

    def features(self, query: str, *, graph: bool = True) -> FloatArray:
        if not query.strip():
            raise ValueError("Enter a nonempty question.")
        direct = self._cached(query.strip())
        support = np.zeros(len(self.docs))
        if graph:
            terms = set(bilingual_terms(_focus(query)))
            support = self.graph.propagate(terms, 0.65 * direct[:, 4] + 0.35 * direct[:, 5])
        return np.column_stack((direct, support))

    def rerank(self, scores: ArrayLike, k: int = 4) -> list[tuple[Document, float]]:
        """Remove exact duplicate chunks, then diversify the strongest candidates."""
        values = np.asarray(scores, dtype=np.float64)
        if k < 1 or values.shape != (len(self.docs),) or not np.isfinite(values).all():
            raise ValueError("Supply one finite score per passage and a positive limit.")
        threshold = max(0.0, 0.30 * float(values.max()))
        seen: set[str] = set()
        candidates: list[int] = []
        for item in np.argsort(-values, kind="stable"):
            index = int(item)
            if values[index] <= threshold:
                break
            content = " ".join(self.docs[index].page_content.split())
            if content not in seen:
                seen.add(content)
                candidates.append(index)
            if len(candidates) >= max(20, 5 * k):
                break
        if not candidates:
            return []
        strength = values[candidates] / values[candidates[0]]
        picked = maximal_marginal_relevance(strength, self.dense[candidates], k)
        return [(self.docs[candidates[i]], float(values[candidates[i]])) for i in picked]

    def rank(self, query: str, k: int = 4, *, graph: bool = True) -> list[tuple[Document, float]]:
        x = self.features(query, graph=graph)
        # Both modes use identical non-graph signals, enabling a paired comparison.
        scores = x[:, :7] @ np.array([0.05, 0.06, 0.10, 0.26, 0.25, 0.16, 0.12])
        evidence = (x[:, 1] > 0) | (x[:, 2] >= 0.30) | (x[:, 3] >= 0.30) | (x[:, 5] > 0)
        if graph:
            scores += 0.16 * x[:, 7]
            evidence |= x[:, 7] >= 0.15
        return self.rerank(np.where(evidence, scores, 0.0), k)
