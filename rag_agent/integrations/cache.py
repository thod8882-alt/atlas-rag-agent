"""Opt-in Redis cache for quote coordinates. Documents and chat text stay out of Redis."""
from __future__ import annotations

import hmac
import json
import os
import secrets
from functools import lru_cache
from threading import Lock
from typing import TYPE_CHECKING, Any

from rag_agent.retrieval.evidence import Passage, verify_quote

if TYPE_CHECKING:
    from rag_agent.assistant.coordinator import Part


class QuoteCache:
    def __init__(self, client: Any, ttl: int):
        self.client = client
        self.ttl = ttl
        self._secret = secrets.token_bytes(32)
        self._lock = Lock()
        self._counts = {"hits": 0, "misses": 0, "writes": 0, "errors": 0}

    def _record(self, event: str) -> None:
        with self._lock:
            self._counts[event] += 1

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"enabled": True, "ttl": self.ttl, **self._counts}

    def key(self, scope: str, part: Part, selector: str) -> str:
        # A process-local secret isolates restarts and prevents dictionary lookups.
        data = [scope, selector, part.question, part.focus, part.query,
                [(p.source, p.heading, p.text) for p in part.candidates]]
        digest = hmac.digest(self._secret, json.dumps(data, ensure_ascii=False).encode(), "sha256")
        return "atlas:quotes:v1:" + digest.hex()

    def read(self, key: str, part: Part) -> list[Passage]:
        try:
            raw = self.client.get(key)
            if raw is None:
                self._record("misses")
                return []
            if not isinstance(raw, bytes) or not 32 < len(raw) <= 1024:
                raise ValueError
            tag, data = raw[:32], raw[32:]
            if not hmac.compare_digest(tag, hmac.digest(self._secret, key.encode() + data, "sha256")):
                raise ValueError
            spans = json.loads(data)
            if not isinstance(spans, list) or not 1 <= len(spans) <= 4:
                raise ValueError
            quotes = []
            for i, start, end in spans:
                if not 0 <= i < len(part.candidates) or not 0 <= start < end <= len(part.candidates[i].text):
                    raise ValueError
                quote = verify_quote(part.focus, part.candidates, i, part.candidates[i].text[start:end])
                if not quote:
                    raise ValueError
                quotes.append(quote)
        except Exception:
            # Cache corruption, connection failures and protocol errors are misses.
            self._record("errors")
            return []
        self._record("hits")
        return quotes

    def write(self, key: str, part: Part) -> None:
        spans = []
        for quote in part.quotes:
            for i, candidate in enumerate(part.candidates):
                if candidate.source != quote.source:
                    continue
                start = candidate.text.find(quote.text)
                if start >= 0 and verify_quote(part.focus, part.candidates, i, quote.text) == quote:
                    spans.append([i, start, start + len(quote.text)])
                    break
            else:
                return
        if not spans:
            return
        data = json.dumps(spans).encode()
        tag = hmac.digest(self._secret, key.encode() + data, "sha256")
        try:
            self.client.set(key, tag + data, ex=self.ttl)
            self._record("writes")
        except Exception:
            self._record("errors")


@lru_cache(maxsize=1)
def configured() -> QuoteCache | None:
    url = os.getenv("ATLAS_REDIS_URL", "").strip()
    if not url or os.getenv("ATLAS_DEMO", "").strip().lower() in {"1", "true", "on", "yes"}:
        return None
    try:
        from redis import Redis
        from redis.backoff import NoBackoff
        from redis.retry import Retry

        ttl = int(os.getenv("ATLAS_REDIS_TTL", "300"))
        if not 1 <= ttl <= 86400 or not url.startswith(("redis://", "rediss://")) or "?" in url:
            return None
        client = Redis.from_url(url, socket_connect_timeout=0.4, socket_timeout=0.4,
                                retry=Retry(NoBackoff(), 0), max_connections=8)
        return QuoteCache(client, ttl)
    except (ImportError, TypeError, ValueError):
        return None


def stats() -> dict[str, Any]:
    cache = configured()
    return cache.stats() if cache else {"enabled": False}
