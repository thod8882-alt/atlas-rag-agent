# Training and validation results

**Keep BGE-M3 for search.** It won cross-validation with the same similarity filter used for serving. Both the frozen encoder and its question adapter found the correct first passage on 34 of 37 unseen questions. Calibration reduced unsupported answers on the original benchmark. The independent test revealed a larger refusal problem.

## What improved

The offline document pipeline now verifies complete quotes, checks the requested field, preserves negation and decimal values, and treats a model’s empty selection as an abstention. A retry affects only unresolved parts. Each sentence must be traceable to the source that received credit.

| Run | Answerable questions | Unsupported questions | Cited text found in source |
| --- | --- | --- | --- |
| Initial BGE-M3 run | 35/37 matched the original scoring rule | 23/30 declined | 35/35 |
| BGE-M3 with the cross-encoder disabled | 26/37 matched exactly | 18/30 declined | 36/36 |
| Calibrated BGE-M3 | 34/37 matched exactly | 27/30 declined | 34/34 |
| Calibrated BGE-M3 with the question adapter | 34/37 matched exactly | 27/30 declined | 34/34 |

The new configuration answered three unsupported questions. The initial run answered seven. It also accepted one more positive under the earlier scoring rule. Scoring, verification and calibration all changed between those runs. The initial report did not record the current exact-match metric, so it cannot establish a one-question loss in exact matches.

**A faithful quote can still be irrelevant.** The attribution column covers answers to answerable questions. It checks whether every quoted span occurs in its named source. It cannot establish that the quote answers the question. The separate refusal column captures the risk of quoting genuine text for an unsupported request.

The controlled comparison used identical code, documents and questions with the cross-encoder on and off. Enabling the calibrated cross-encoder added eight exact answers and nine correct refusals. The tradeoff was latency. The median for an answerable question rose from 87 ms to 1,004 ms, and the 95th percentile rose from 151 ms to 2,660 ms. Neither run reported errors or fallback answers.

## How the comparison was kept separate

1. The snapshot contained 20 documents and 232 searchable chunks. The FAQ, glossary and record sources supplied 177 labeled questions. The split used seed 42 and reserved 25% of entry groups, giving 140 training questions and 37 held-out questions. Entry sizes vary.
2. Related entries, aliases and formatting variants stayed together. Test passages were still searchable, as they must be for document retrieval. Their questions and positive labels were excluded from fitting. Unlabeled passages did not become training negatives.
3. Four folds of the training entries selected the base encoder and regularization strength using mean reciprocal rank (MRR). Each question was embedded individually. The minimum accepted similarity for an adapter came from predictions on questions excluded from that fold’s training. The trainer then applied that cutoff to validation, the held-out test and the separate benchmark. Candidate choice was fixed before looking at test results.
4. Sentence calibration used the 140 training questions and a separate pool of 70 unsupported questions, including 32 English and Vietnamese examples contributed by Claude. Only a correct top sentence in its reference source qualified as positive. The threshold maximized the lower of the positive acceptance rate and negative refusal rate. Balanced accuracy broke ties. For BGE-M3, 132 questions had a correct top sentence and eight did not. A cutoff of 0.05399 kept 116 of those 132 sentences and declined 62 of the 70 unsupported calibration questions.
5. The final pipeline test used 37 held-out positives and 30 separate unsupported questions. Network and Gemini requests were blocked. A missing citation, processing error or invented answer could not earn credit for a correct refusal.

One positive changes the rate by 2.7 percentage points, and one unsupported example changes its rate by 3.3 points. Small differences deserve caution. Questions about the same entry also share facts, so this sample cannot represent all possible conversations.

## Retriever comparison

Each question adapter trained for 500 steps. BGE-M3 used a regularization penalty of 3.0 and its loss fell from 0.601 to 0.534. Qwen3-Embedding used 0.1 and its loss fell from 0.519 to 0.191. Training loss measures fit to the examples. The following scores show how well the ranking carried over.

| Encoder | Validation MRR | Correct first | Found in top four | Held-out MRR | Separate benchmark MRR |
| --- | --- | --- | --- | --- | --- |
| Keyword baseline | — | 30/37 | 30/37 | 0.819 | — |
| BGE-M3 | **0.9671** | 34/37 | 37/37 | 0.955 | 0.931 |
| BGE-M3 with adapter | 0.9634 | 34/37 | 37/37 | 0.955 | 0.931 |
| Qwen3-Embedding | 0.8952 | 34/37 | 37/37 | 0.959 | 0.894 |
| Qwen3-Embedding with adapter | 0.9091 | 36/37 | 37/37 | 0.986 | 0.869 |

The adapted Qwen retriever found two additional first results on 37 test questions. Its validation ranking was weaker and it lost 0.0625 MRR against BGE-M3 on the 80-question fictional benchmark, beyond the installer’s 0.02 tolerance. Selecting a winner after seeing the test results would undermine the comparison.

**Why the earlier conclusion changed.** The original trainer compared every passage before applying the minimum similarity required by live search. That trial favored the BGE adapter (validation MRR 0.9709), then estimated its minimum score on examples it had already fitted. The revised trainer pools each validation question’s best correct score, takes the second percentile minus 0.05 and enforces a lower bound of 0.30. The resulting cutoffs were 0.300 for the BGE reference, 0.422 for its adapter, 0.348 for Qwen and 0.361 for its adapter.

Plain BGE-M3 won after filtering. The BGE adapter’s weights were identical to the previous trial, but its minimum similarity changed from 0.434 to 0.422. Its new calibration is bound to that cutoff and its weight version. All trial artifacts stayed separate from the active installation.

## Independent questions

A separate test by Claude used 71 hand-written questions from `evals/test-v2.json`. This set stayed outside the index, training, calibration and model selection. All labels still matched the library. Some questions asked for familiar facts in new ways. Others tested entries outside the training split.

| Measure | Calibrated BGE-M3 |
| --- | --- |
| Returned a cited answer | 55/56 answerable questions |
| Cited the required sources for every part | 52/56 |
| Matched the expected evidence for every part | **50/56 (89.3%)** |
| Verbatim attribution | 54/55 answers could be verified. One could not be parsed. |
| Correctly declined unsupported requests | **6/15 (40%)** |

The answer matched on 23/26 questions about entries represented in training, 9/9 about entries held out from that split and 18/21 about other entries. The test checks the required evidence in each cited source. It uses different questions and scoring criteria from the 37-question exact-match test.

**Nine unsupported requests received an answer.** This is the clearest remaining weakness. Treat a citation as a way to check the evidence. For important decisions, open the source and confirm that it supports the specific claim. Keep this test frozen and use separate reviewed examples for future training.

## Other retrieval checks

| Check | Result | Interpretation |
| --- | --- | --- |
| Independent bilingual retrieval challenge | BGE-M3 found the correct first passage on 9/12 questions. A separately trained adapter found 7/12. Both found 11/12 in the top four. | This used 97 passages from five guides and 150 training questions. The challenge adapter used 150 steps and a fixed 0.1 penalty. It is separate from the 500-step trial above. |
| Linear ranker | Training loss fell from 2.398 to 0.501 on 38 examples. First hits were 21/22 and MRR was 0.955. | Training reproduced the bundled weights. The ranker returned no matches on only 1/4 unknown questions. Final answer verification remains important. |
| Optimizer equivalence | On a synthetic 104-question, 232-candidate, 1,024-dimensional batch over 100 iterations, the new implementation produced the same exported float32 matrix. | One single-thread CPU comparison took 0.341 seconds versus 10.672 seconds for the original update. These timings cover the numerical update only. They exclude embedding and chat latency. |

## Reranker training

The reranker compares a question with a candidate passage and then with individual sentences. Training used 110 answerable and 42 unsupported questions. BGE-M3 search and BM25 provided 2,646 labeled pairs in 600 ranking groups. The 404 positives included both passages and sentences. The builder excluded 557 protected passages, 477 protected sentences and 122 ambiguous examples. After normalizing case, Unicode and whitespace, the audit found zero complete validation or test answers in training inputs.

The run trains 8,128,513 parameters with rank 16, a learning rate of 0.0001 and four groups per optimizer step. The original transformer weights stay frozen. Every 50 steps, Atlas evaluates 30 positive and 28 unsupported validation questions. It ranks checkpoints by balanced accuracy, then first-sentence accuracy and passage MRR. A question for which retrieval found no correct candidate still counts against the decision score.

**Checkpoint progress.** Before fitting, the model selected a correct answer above its validation cutoff for 27/30 questions and declined 26/28 unsupported requests. At step 50 those counts were 28/30 and 28/28. These are development scores. The INT8 export needs its own cutoff and separate pipeline tests.

## Local quote selection

Qwen3-0.6B chooses literal quotes for document answers. General chat uses a separate provider. Qwen3-Embedding only ranks search results. All fitting here used the local CPU. The runs sent no data to Gemini or Vertex AI.

**Why the pilot was set aside.** The pilot's 161 training and 25 validation rows had distinct questions and labels, but some unrelated passages in the prompts contained held-out answers. Those distractors exposed answers for 19 of the 23 held-out entries. The archived pilot is excluded from the comparison.

**Replacement data.** Only five bundled Atlas guides contributed text. Atlas built separate retrieval indexes before selecting candidate passages, withholding validation and test entries from training. It also blocked normalized copies of their answers. The audit verified all 263 target quotes against their sources. None of the 1,206 training contexts contained a protected answer. None of the 152 validation contexts contained a test answer.

| Split | Distinct questions | Final examples | Whole examples with no answer | Target quotes |
| --- | --- | --- | --- | --- |
| Training | 120 answerable and 44 unsupported | 265 | 47 | 239 |
| Validation | 18 answerable and 8 unsupported | 32 | 9 | 24 |

Single questions also appear in multipart requests. Sixty training examples move the right passage to a different slot. The ordinary validation set places all 24 answers in the first slot, so a second check moves the first passage to the end and remaps the labels. This tests whether the selector relies on order.

The untuned model produced parseable selections on 4/32 examples, matched 1/32 complete target sets and recovered 2/24 target quotes. A malformed reply counts as a miss even when the reference contains no quotes.

## Reproduce the checks

The [workflow](WORKFLOW.md#evaluate-and-train) covers setup, commands and the difference between trial artifacts and live settings. The [component reference](COMPONENTS.md#training-and-evaluation) maps the training, inference and evaluation modules.

| Local path | What to inspect |
| --- | --- |
| `output/refinement/baseline.json` | Initial offline report, using the earlier scoring rules |
| `output/refinement/bge/` | Fresh calibration, extractive pipeline evaluation, and the matching `no-cross-encoder.json` comparison |
| `output/refinement/bge/qa-check.json` | Independent 71-question test, including the set fingerprint, category breakdown and entry splits |
| `output/refinement/eval-bge.json` and `output/refinement/eval-adapter.json` | Initial comparison of complete answers for BGE-M3 and its calibrated trial adapter |
| `output/refinement/validated-adapter/report.json` | Final model comparison with serving cutoffs, version, seed, split fingerprint, losses, folds and benchmarks |
| `output/refinement/adapter/report.json` | Superseded trial with unfiltered rankings, retained for comparison |
| `output/refinement/challenge/report.json` | The isolated 12-question experiment and its fixed settings |
| `output/refinement/ranker-metrics.json` | The linear training curve and retrieval checks |
| `output/local-llm/` | Qwen progress, validation reports, best adapter and merged checkpoint |
| `output/refinement/isolated-qwen/` | Audited dataset and selector evaluation reports |
| `output/reranker-tuning/` | Pair counts, checkpoint history, calibration and model comparisons |
| `output/refinement/qwen-pilot/` | Excluded pilot and its verified backup manifest |

Raw reports can contain questions, filenames and excerpts. They remain under the ignored `output/` directory. The project guide uses aggregate results. Changes to local uploads, scheduled public knowledge refreshes, model revisions, ranking options or the evaluation code can change future scores. Several training and evaluation processes shared this CPU, so timings vary.

