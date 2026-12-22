"""Time the existing local int4 quote selector. Run with python -m atlas_cloud.generation_benchmark."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import statistics
import time

from rag_agent.config import LLM_BASE_MODEL, LOCAL_LLM_DIR, ROOT
from rag_agent.llm import local
from rag_agent.model_release import save_json

FIXTURE = ROOT / "evals/cloud-pilot.json"
REPORT = ROOT / "output/cloud/generation.json"
TOKEN_LIMIT = 64


@dataclass(frozen=True)
class Sample:
    inputs: int
    generated: int
    first: float
    total: float


def load(threads: int):
    """Open the original CPU export in this process only. Never follow a trial selector."""
    if not local.ready(LOCAL_LLM_DIR):
        raise ValueError("Requires the existing int4 export and optional onnxruntime-genai package.")
    identity = local.runtime_info(LOCAL_LLM_DIR)
    if identity["precision"] != "int4":
        raise ValueError("Requires a recorded int4 export.")
    import onnxruntime_genai as og

    config = og.Config(str(LOCAL_LLM_DIR))
    config.clear_providers()
    config.overlay(json.dumps({"model": {"decoder": {"session_options": {"intra_op_num_threads": threads}}}}))
    model = og.Model(config)
    return og, model, og.Tokenizer(model), identity


def measure(og, model, ids, *, clock=time.perf_counter) -> Sample:
    """Time through generation of the first token ID, then count only subsequent IDs for decode."""
    params = og.GeneratorParams(model)
    params.set_search_options(do_sample=False, max_length=len(ids) + TOKEN_LIMIT)
    start = clock()
    generator = og.Generator(model, params)
    generator.append_tokens(ids)
    if generator.is_done():
        raise ValueError("No generated tokens.")
    generator.generate_next_token()
    first = clock()
    while not generator.is_done():
        generator.generate_next_token()
    end = clock()
    count = len(generator.get_sequence(0)) - len(ids)
    if not 1 <= count <= TOKEN_LIMIT or end < first or first < start:
        raise ValueError("Invalid output count or timer.")
    return Sample(len(ids), count, first - start, end - start)


def percentiles(values):
    if not values:
        return {"p50": None, "p95": None}
    return {
        "p50": round(statistics.median(values), 2),
        "p95": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 2),
    }


def aggregate(samples: list[Sample]) -> dict:
    speeds = [
        (s.generated - 1) / (s.total - s.first) for s in samples if s.generated > 1 and s.total > s.first
    ]
    return {
        "count": len(samples),
        "input_tokens": sum(s.inputs for s in samples),
        "generated_tokens": sum(s.generated for s in samples),
        "at_token_limit": sum(s.generated == TOKEN_LIMIT for s in samples),
        "time_to_first_token_ms": percentiles([s.first * 1000 for s in samples]),
        "generation_ms": percentiles([s.total * 1000 for s in samples]),
        "decode_count": len(speeds),
        "decode_tokens_per_second": percentiles(speeds),
    }


def benchmark(threads: int = 2, rounds: int = 1) -> dict:
    if threads not in (1, 2) or not 1 <= rounds <= 5:
        raise ValueError("Choose 1–2 threads and 1–5 rounds.")
    og, model, tokenizer, identity = load(threads)
    from rag_agent.assistant.coordinator import PROMPT

    raw = FIXTURE.read_bytes()
    fixture = json.loads(raw)
    ids = []
    for question, source, _ in fixture["questions"][:6]:
        payload = [{"part": 1, "question": question, "passages": [fixture["documents"][source]]}]
        prompt = local.chat_prompt(PROMPT, json.dumps(payload, ensure_ascii=False))
        ids.append(tokenizer.encode(prompt))
    if len(ids) != 6 or any(not 0 < len(seq) <= local.MAX_PROMPT_TOKENS for seq in ids):
        raise ValueError("Expected six short fixture prompts.")
    measure(og, model, ids[-1])  # Warm up on a separate question.
    samples = [measure(og, model, seq) for _ in range(rounds) for seq in ids[:5]]
    return {
        "scope": "warm_cpu_model_only",
        "model": {"base": LLM_BASE_MODEL, **identity},
        "onnxruntime_genai": og.__version__,
        "fixture_sha256": hashlib.sha256(raw).hexdigest(),
        "system_prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "threads": threads,
        "rounds": rounds,
        "warmup_count": 1,
        "max_new_tokens": TOKEN_LIMIT,
        **aggregate(samples),
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args(argv)
    try:
        report = benchmark(args.threads, args.rounds)
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        raise SystemExit(f"Generation benchmark unavailable. {error}") from None
    save_json(REPORT, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
