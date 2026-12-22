"""Process-local performance counters, with no prompts, answers or document names."""
from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from typing import Any


@dataclass
class Usage:
    calls: int = 0
    local_calls: int = 0
    inputs: int = 0
    outputs: int = 0
    reported: int = 0
    lock: Lock = field(default_factory=Lock)

    def start(self, count: int = 1, *, local: bool = False) -> None:
        with self.lock:
            self.calls += count
            if local:
                self.local_calls += count

    def tokens(self, data: Any) -> None:
        if not data:
            return
        incoming, outgoing = data.get("input_tokens"), data.get("output_tokens")
        if type(incoming) is int and type(outgoing) is int and min(incoming, outgoing) >= 0:
            with self.lock:
                self.inputs += incoming
                self.outputs += outgoing
                self.reported += 1


usage: ContextVar[Usage | None] = ContextVar("atlas_usage", default=None)


def estimate(inputs: int, outputs: int) -> float | None:
    try:
        rates = [float(os.environ[f"ATLAS_{kind}_USD_PER_MILLION"]) for kind in ("INPUT", "OUTPUT")]
    except (KeyError, ValueError):
        return None
    if not all(math.isfinite(value) and 0 <= value < 1e6 for value in rates):
        return None
    return round((rates[0] * inputs + rates[1] * outputs) / 1_000_000, 8)


class Monitor:
    def __init__(self) -> None:
        self.samples: deque[tuple[float, Usage, bool]] = deque(maxlen=500)
        self.lock = Lock()

    @contextmanager
    def measure(self) -> Generator[None, None, None]:
        totals = Usage()
        token = usage.set(totals)
        start = perf_counter()
        ok = False
        try:
            yield
            ok = True
        finally:
            usage.reset(token)
            with self.lock:
                self.samples.append(((perf_counter() - start) * 1000, totals, ok))

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            rows = list(self.samples)
        times = sorted(ms for ms, _, _ in rows)
        calls = sum(u.calls for _, u, _ in rows)
        local_calls = sum(u.local_calls for _, u, _ in rows)
        remote_calls = calls - local_calls
        inputs = sum(u.inputs for _, u, _ in rows)
        outputs = sum(u.outputs for _, u, _ in rows)
        complete = remote_calls == sum(u.reported for _, u, _ in rows)
        cost = estimate(inputs, outputs) if remote_calls else 0.0
        return {
            "requests": len(rows), "failed": sum(not ok for _, _, ok in rows),
            "avg_ms": round(sum(times) / max(1, len(times)), 1),
            "p95_ms": round(times[math.ceil(0.95 * len(times)) - 1], 1) if times else 0,
            "model_calls": calls, "local_model_calls": local_calls, "remote_model_calls": remote_calls,
            "input_tokens": inputs, "output_tokens": outputs,
            "estimated_usd": cost if complete else None,
        }
