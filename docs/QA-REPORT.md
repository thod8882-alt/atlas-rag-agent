# QA report

Independent quality checks across the lanes on [COORDINATION.md](COORDINATION.md).
Status: **in progress** (QA loop running). Final numbers are added at the end.

## Independent test set: `evals/test-v2.json`

TEST-ONLY. No training, tuning, calibration, threshold choice or prompt example may use it.
It sits outside `data/` so the library never indexes it. `qa_check.py` checks every gold label
against the indexed text before scoring and skips a question whose label text has gone.

| Group | Questions |
|---|---|
| Answerable | 56 |
| — gold entry never trained on (Wikidata `Knowledge/`, help page, web page) | 21 |
| — gold entry in finetune.py's held-out split | 9 |
| — gold entry in finetune.py's training split (new wording) | 26 |
| Unanswerable near misses (library has the entity, not the asked fact) | 15 |
| Vietnamese / typo / short / multi-part / comparison / cross-lingual | 9 / 4 / 9 / 5 / 3 / 3 |

Contamination scan (2026-12-22): no test-v2 question appears in any training, calibration or
tuning file in the repo or `output/` (only in `qa_check` reports).

## Baseline (2026-12-22 08:35)

Live settings: bge-m3 retrieval, base bge-reranker-v2-m3 cross-encoder, threshold 0.054, offline
extractive answers. Report: `output/qa/test-v2-baseline.json`.

| Metric | test-v2 | evaluate.py frozen set (95% lane) |
|---|---|---|
| Answered (answerable) | 98.2% | — |
| Right source | 92.9% | — |
| Faithful (verbatim quotes) | 98.2% | 100% |
| Expected answer | 89.3% | 91.9% |
| Declined unanswerable | **40.0%** (6/15) | 90.0% |
| Latency p50 / p95 | 1977 / 4641 ms | 985 ms p50 |

By where the gold entry sits: held-out 100% expected, training split 88.5%, never trained 85.7%.

What the cross-encoder adds on independent questions (same set, `--no-cross-encoder`,
`output/qa/test-v2-no-cross-encoder.json`): expected answer 67.9% → 89.3%, right source
87.5% → 92.9%, declined unanswerable 6.7% → 40.0%; cost p50 54 → 1977 ms, p95 79 → 4641 ms.

Main finding: the decline rate does not carry over from the frozen set. All 9 misses follow one
pattern: the entity is in the library but the asked fact is not (population, moons, length,
painter, download time, default setting, rate-limit change, alias count), and Atlas quotes the
entity's description or the nearest limit line. The threshold was chosen against negatives
phrased like the frozen list.

Other failures: a two-part question declines its second part although the first quote answers
both (and the mixed answer can't be parsed by `evaluation.quotes()`); "Which search mode is on by
default?" declines; the records-key question quotes the JSON example instead of the rule; "Who
invented the piano?" quotes Galileo instead of the Vietnamese line that names Cristofori.

## Leak check: Qwen pilot

Verified independently. `output/gemini-tuning/train.jsonl`, which trained the pilot in
`output/models/local-llm`, has evaluate.py held-out FAQ entries (heading = the held-out question,
plus its answer) as distractor passages in 80 of 161 rows (18 of 23 held-out entries). None
appear as targets or as the asked question. The pilot's scores on evaluate.py questions are
therefore optimistic. Codex's audited replacements (`output/refinement/isolated-qwen/data`,
`output/refinement/strict-tfidf`) contain no held-out questions or answers, no frozen
UNANSWERABLE question and no test-v2 question. `.env` sets no ANSWER_LLM, so the pilot is not live.

## Leak check: frozen unanswerable list vs calibration

Confirmed the cross-encoder lane's finding: `calibrate_cross_encoder.UNANSWERABLE` contains
Vietnamese translations of two frozen evaluate.py questions ("Mật khẩu Wi-Fi của văn phòng là
gì?" ≈ the Wi-Fi password question, "Ai là giám đốc của Atlas?" ≈ the CEO question). The live
threshold 0.054 and the tuned reranker both saw them, so the frozen 90% decline rate is slightly
optimistic. Exact-match disjointness checks don't catch translations. test-v2 contains neither.

## Review: Codex-lane files (read-only)

| Severity | File | Finding |
|---|---|---|
| Low | `knowledge.json` | `refresh_minutes: 1` re-checks Wikidata every minute while the server runs: about 4 API requests a minute, ~5,760 a day. A daily or weekly value is enough for descriptions. |
| Low | `rag_agent/retrieval/library.py` `documents()` | An upload whose name matches a file later added to `data/` makes every search fail ("Remove the upload that duplicates a built-in file") until it is deleted. Skipping the upload with a warning would keep search working. |
| Low | `library.py` `_catalog` | Two data files whose names collide after NFKC + casefold (e.g. full-width or ligature characters) raise and break both the file list and search. |
| Low | `rag_agent/retrieval/pc.py` `ask()` | Any capitalised word not on the short stop list counts as a "name". A sentence-initial verb such as "Summarize" or "Explain" narrows the chunks to those containing that verb. |
| Low | `rag_agent/model_release.py` `staged_model` | On Windows the swap fails if the running server holds the local model files open (onnxruntime maps `model.onnx.data`). The old model stays intact; stop the server before exporting. |
| Nit | tests | A test mocks the Qwen export but logs the real `output\models\local-llm` path; the files are untouched. |

Checked and fine: path and link checks in `pc.py` (`_allowed`, `resolve(strict=True)`, junction
and reparse-flag checks, per-read size and mtime revalidation), XML entity rejection in the
Office/Word readers, FTS query built only from word characters, the single-use 90-second PC
ticket, atomic Wikidata writes that keep locally edited files, and upload quota checks in one
transaction.

## Review: reranker threshold logic (`finetune_reranker.py`, read-only, asked by Codex)

- OK: the replay matches serving (same query as `part.focus` without history; the same
  heading-plus-alias sentence texts; the same top-sentence-vs-limit rule as `cross_quotes`).
- Low–medium: `decide()` keeps the lowest of tied cuts, the most willing to answer. Prefer the
  middle of the best interval.
- Low: multi-part questions score 0.0 in `measure()` (answerable → wrong, unanswerable → declined).
- Make sure `check` uses `--base-calibration` from the same validation slice for the base model.

## QA loop log

| Time | Suite | Notes |
|---|---|---|
| 2026-12-22 08:44 | 384 OK (55 s) | baseline recorded |
