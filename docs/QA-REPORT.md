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

## After answer-quality round 2 (2026-12-22 09:40)

Round 2 added `evidence._ATTRIBUTES` (the asked attribute must appear in the quote), covered
multi-part answers and a "`, and can/does/is`" split. The threshold is unchanged at 0.054.

| Metric | test-v2 baseline | test-v2 round 2 | Codex blind guide set (40, round 2) |
|---|---|---|---|
| Expected answer | 89.3% | 92.9% | 79.2% |
| Right source | 92.9% | 94.6% | 91.7% |
| Faithful | 98.2% | 100% | 100% |
| Declined unanswerable | 6/15 | 13/15 | **7/16** |
| Latency p50 / p95 | 1977 / 4641 ms | 774 / 1969 ms | 1524 / 3155 ms |

Caveat. Round 2 was developed from failure patterns QA posted on the board, and its dev file
`attribute_negatives.json` contains exact copies or paraphrases/translations of 13 test-v2
items. Split accordingly:

| test-v2 subset | Baseline | Round 2 |
|---|---|---|
| Untouched answerable (41) expected | 39/41 | 39/41 |
| Untouched unanswerable (4) declined | 4/4 | 4/4 |
| Failures described on the board: answerable (4) / unanswerable (9) | 0/4 / 0/9 | 2/4 / 7/9 |
| Items copied in the dev file: answerable (11) / unanswerable (2) | 11/11 / 2/2 | 11/11 / 2/2 |

Wilson 95% intervals (the sets are small): blind guide set declined 7/16 = 44% [23%, 67%] vs
the frozen evaluate.py list 27/30 = 90% [74%, 97%]. The intervals don't overlap, so the decline gap
on new unanswerable questions is real, not noise. test-v2 round 2: declined 13/15 = 87% [62%, 96%];
expected 52/56 = 93% [83%, 97%] vs baseline 50/56 = 89% [79%, 95%], which overlap (the answerable
gain is within noise).

Paired test, same questions by id (`qa_check.py --compare`, `stats.compare`: exact McNemar plus
a paired 95% interval):

| Metric | All 71 | Exposed 26 set aside (`evals/test-v2-exposed.json`) |
|---|---|---|
| Expected answer | +3.6 pts [-2.4, +8.9], p = 0.5, inconclusive | 39/41 → 39/41, p = 1.0 |
| Right source | +1.8 pts, p = 1.0, no worse | 39/41 → 39/41 |
| Answered | -1.8 pts, p = 1.0 | 41/41 → 40/41 |
| Declined unanswerable | +46.7 pts [+8.4, +73.3], **p = 0.016, better** | 4/4 → 4/4 |

The only significant gain disappears once the exposed items are set aside.

The fixes work on the targeted patterns and cause no regression. Codex's blind set shows the
general decline problem remains (7/16): the misses are "topic present, asked fact absent" with
fact types outside the enumerated list (which app, where to change, how many notes, keyboard
shortcut, disk quota, batch size, retention period, multi-select). Two Vietnamese answerable
questions are now declined on the blind set.

## Tuned reranker vs installed (Codex's saved reports, paired by id, no rerun)

QA re-read Codex's reports (no inference) and paired them with `qa_check.py --compare`.
- Installed = base INT8 cross-encoder at the live 0.054.
- Base* = the same model with a threshold of 0.105 from the tuning validation slice.
- Tuned = `output/models/bge-reranker-atlas` at 0.039.

Determinism holds: Codex's installed runs match QA's round-2 runs question for question on both sets.

| Blind guide set (24 answerable / 16 unanswerable) | Installed | Base* | Tuned | Installed → tuned |
|---|---|---|---|---|
| Expected answer | 19/24 | 19/24 | 17/24 | -8 pts [-21, +6], p = 0.5 |
| Right source | 22/24 | 20/24 | 17/24 | -21 pts [-38, +1], p = 0.06 |
| Declined unanswerable | 7/16 | 9/16 | 12/16 | +31 pts [-1, +56], p = 0.06 |

| test-v2, 26 exposed ids set aside (41 / 4) | Installed | Base* | Tuned |
|---|---|---|---|
| Expected answer | 39/41 | 37/41 | 36/41 |
| Declined unanswerable | 4/4 | 4/4 | 4/4 |

- The tuned model moves along the same trade-off: it declines more, and it answers fewer answerable questions, citing the right source less often.
- None of these differences is significant at n = 16–41. The two nearest are both at p = 0.06: the right-source loss and the decline gain.
- QA agrees with Codex's call not to switch. Base* also shows that raising the live threshold alone trades answerable questions for declines.
- A real fix for "topic present, asked fact absent" needs a check that the quote fills the asked answer type. A different cut on the same score won't do it.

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
| Low | `rag_agent/web/static/app.js` `resyncAfterStop` (11:15) | If the server fails a stopped turn (Chat with no key, chat deleted in another tab), nothing is saved. The note polls for 2 minutes before saying "hasn't appeared yet", and the question is not put back in the box. When a refresh shows the chat has no new turn while `/api/state` reports no running task, restore the question. |

Checked and fine: path and link checks in `pc.py` (`_allowed`, `resolve(strict=True)`, junction
and reparse-flag checks, per-read size and mtime revalidation), XML entity rejection in the
Office/Word readers, FTS query built only from word characters, the single-use 90-second PC
ticket, atomic Wikidata writes that keep locally edited files, and upload quota checks in one
transaction.

Checked and fine, 11:15:
- evaluate.py adds per-question `rows`, `entry_groups`, `refusals` and `order_sha256` to its reports, plus clustered intervals. Scores and frozen lists are unchanged.
- app.js `askStreaming` feature-detects before posting, so a question is never sent twice.
- After Stop, the saved turn is matched by the stripped prompt, which equals the server's `.strip()`. The search starts after the turns already on screen, so an earlier identical question is not matched. For a new chat it uses the server's 80-character title rule.
- docs/TRAINING_RESULTS.md matches QA's reports: the test-v2 split counts 23/26, 9/9 and 18/21, and the blind set's 12 + 8 questions per language. It now calls test-v2 a regression set because of the exposure. Codex's export note reports that INT8 moved one validation score by 0.18, several times the 0.04–0.05 cutoffs. That is why each INT8 model needs its own cutoff, and Codex calibrated each one separately.

## Check: Security A guard, on by default (read-only, 11:20)

The guard changes `evidence.safe_text` and `contains_secret` for every passage and question, so
QA checked it before trusting later answer numbers. It is regexes plus a small linear model, so no
heavy inference was needed.

- **No verdict changed, guard on vs off.** Checked 664 library lines, 232 chunks, 20 source names, test-v2 (71), the blind guide set (40), evaluate.py held-out (37), the frozen UNANSWERABLE list (30) and the 140 training queries. Nothing is blocked. This confirms Security A's claim. The library lines and chunks are partly in-sample: `data/Atlas` and the docs are among the guard's benign training texts. The 318 test and frozen questions, the Wikidata files and the upload are not.
- **Cost:** about 1.1 ms per chunk without the cache, which is negligible next to the 770 ms p50 latency.
- **Frozen red-team test is clean.** Its 107 snippets have no near-duplicate (token Jaccard ≥ 0.6) in the 659 training texts from dev.json and deepset-train. `train_guard.py` also refuses exact copies. The downloaded rows were read with `python -I`.
- **Nit:** Security A's and round 2's status lines carry future times (12:30, 12:00), which misorders the board.

## Review: reranker threshold logic (`finetune_reranker.py`, read-only, asked by Codex)

- OK: the replay matches serving (same query as `part.focus` without history; the same
  heading-plus-alias sentence texts; the same top-sentence-vs-limit rule as `cross_quotes`).
- Low–medium: `decide()` keeps the lowest of tied cuts, the most willing to answer. Prefer the
  middle of the best interval.
- Low: multi-part questions score 0.0 in `measure()` (answerable → wrong, unanswerable → declined).
- Make sure `check` uses `--base-calibration` from the same validation slice for the base model.

## Review: statistics module (`rag_agent/ranking/stats.py`, read-only)

Results match known values (Clopper-Pearson, Wilson, exact McNemar, Connor's formula, the
split-conformal rank, Platt's smoothed targets, cluster-bootstrap ratio means). It already
picks the middle of tied threshold cuts, as recommended above for `decide()`.

- Low–medium: `best_cut` counts a score equal to the cut as declined; serving answers at
  equality. A tied-run midpoint can land exactly on a data score, so use serving's rule or
  nudge the threshold up.
- Low: `fit_isotonic` doesn't pool tied scores.
- Note: the exact `questions_needed(0.92, 0.95)` = 432 takes 8.5 s.

## QA loop log

| Time | Suite | Notes |
|---|---|---|
| 2026-12-22 08:44 | 384 OK (55 s) | baseline recorded |
| 2026-12-22 09:30 | 414 OK (54 s) | 38 tracked files changed (+2601/−781), 117 changed paths; widened secret filter blocks no library line |
| 2026-12-22 09:40 | — | round-2 rerun on test-v2 and Codex's blind guide set (above) |
| 2026-12-22 10:12 | 454 OK (66 s) | commit `6829846` (09:33, user's git identity, 131 files) checked: no `.env`, `output/`, database or model files; credential and email scans of every added line find only fake test values. Service worker `sw.js` caches the app shell only, never API responses |
| 2026-12-22 10:49 | 474 OK (62 s) | `git diff --stat`: 23 files, +858/-123; HEAD unchanged. Exposed-id list posted for Codex. Added the no-inference `qa_check.py --compare A B [--exclude FILE]` (pairs by id, `stats.compare`) with tests; it reproduces the stats lane's p = 0.016 / 0.5 |
| 2026-12-22 11:14 | 491 OK (100 s; slower while Qwen trains) | 24 files changed (+1004/-132); HEAD unchanged. Security A guard checked: no verdict changes on real texts, no test leak (section above) |
