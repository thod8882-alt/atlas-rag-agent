# Training and validation results

**Keep BGE-M3 for search and retain the installed reranker.** In the final extractive pipeline, the trained reranker declined five more unsupported requests on the blind bilingual guide test, but it also missed two more answerable questions. The sample is small. Use this report to decide which errors matter most for the intended library.

## Initial comparison

The offline document pipeline now verifies complete quotes, checks the requested field, preserves negation and decimal values, and treats a model’s empty selection as an abstention. A retry affects only unresolved parts. Each sentence must be traceable to the source that received credit.

| Run | Answerable questions | Unsupported questions | Cited text found in source |
| --- | --- | --- | --- |
| Initial BGE-M3 run | 35/37 matched the original scoring rule | 23/30 declined | 35/35 |
| BGE-M3 with the cross-encoder disabled | 26/37 matched exactly | 18/30 declined | 36/36 |
| Calibrated BGE-M3 | 34/37 matched exactly | 27/30 declined | 34/34 |
| Calibrated BGE-M3 with the question adapter | 34/37 matched exactly | 27/30 declined | 34/34 |

The initial calibrated configuration answered three unsupported questions. The initial run answered seven. The initial run also accepted one more positive under the earlier scoring rule. Scoring, verification and calibration all changed between those runs. The initial report did not record the current exact-match metric, so it cannot establish a one-question loss in exact matches.

**A faithful quote can still be irrelevant.** The attribution column covers answers to answerable questions. It checks whether every quoted span occurs in its named source. It cannot establish that the quote answers the question. The separate refusal column captures the risk of quoting genuine text for an unsupported request.

This early controlled comparison used identical code, documents and questions with the cross-encoder on and off. Enabling the calibrated cross-encoder added eight exact answers and nine correct refusals. The tradeoff was latency. The median for an answerable question rose from 87 ms to 1,004 ms, and the 95th percentile rose from 151 ms to 2,660 ms. Neither run reported errors or fallback answers.

## How the comparison was kept separate

1. The snapshot contained 20 documents and 232 searchable chunks. The FAQ, glossary and record sources supplied 177 labeled questions. The split used seed 42 and reserved 25% of entry groups, giving 140 training questions and 37 held-out questions. Entry sizes vary.
2. Related entries, aliases and formatting variants stayed together. Test passages were still searchable, as they must be for document retrieval. Their questions and positive labels were excluded from fitting. Unlabeled passages did not become training negatives.
3. Four folds of the training entries selected the base encoder and regularization strength using mean reciprocal rank (MRR). Each question was embedded individually. The minimum accepted similarity for an adapter came from predictions on questions excluded from that fold’s training. The trainer then applied that cutoff to validation, the held-out test and the separate benchmark. Candidate choice was fixed before looking at test results.
4. Sentence calibration used the 140 training questions and a separate pool of 70 unsupported questions, including 32 English and Vietnamese examples contributed by Claude. Only a correct top sentence in its reference source qualified as positive. The threshold maximized the lower of the positive acceptance rate and negative refusal rate. Balanced accuracy broke ties. For BGE-M3, 132 questions had a correct top sentence and eight did not. A cutoff of 0.05399 kept 116 of those 132 sentences and declined 62 of the 70 unsupported calibration questions.
5. The pipeline test used 37 held-out positives and 30 separate unsupported questions. Network and Gemini requests were blocked. A missing citation, processing error or invented answer could not earn credit for a correct refusal. Two unsupported questions have close translations in the reranker training negatives. The final comparison also reports the remaining 28.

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

## Regression checks and a blind evaluation

Claude wrote 71 questions in `evals/test-v2.json` covering familiar facts in new words, unfamiliar entries and unsupported requests. Every label had a matching reference or was marked unsupported. The following figures describe the first calibrated run, before the second round of answer checks.

| Measure | Calibrated BGE-M3 |
| --- | --- |
| Returned a cited answer | 55/56 answerable questions |
| Cited the required sources for every part | 52/56 |
| Matched the expected evidence for every part | **50/56 (89.3%)** |
| Verbatim attribution | 54/55 answers could be verified. One could not be parsed. |
| Correctly declined unsupported requests | **6/15 (40%)** |

The answer matched on 23/26 questions about entries represented in training, 9/9 about entries held out from that split and 18/21 about other entries. The test checks the required evidence in each cited source. It uses different questions and scoring criteria from the 37-question exact-match test.

**Nine unsupported requests received an answer in the first run.** That finding prompted new English and Vietnamese checks for missing attributes, such as a measurement or a date. Some later development examples overlapped with these 71 questions, and reviewers had seen several failures. This set now measures regression. It was excluded from fitting the model weights and setting thresholds.

A separate agent wrote `evals/guide-questions.json` without seeing the other tests, answer code or results. The set contains 12 answerable and eight unsupported questions in each of English and Vietnamese. All 30 reference spans were verified against the five bundled guides. The questions have no exact normalized matches in the reviewed training, calibration or earlier evaluation data. These questions cover familiar documents. Of the 30 required evidence fragments, 22 also occur in training passages and 15 in target quotes. Some are short. The test measures responses to new questions about familiar content. The blind check runs against the five guides only, so its percentages should be compared within that test.

## Other retrieval checks

| Check | Result | Interpretation |
| --- | --- | --- |
| Independent bilingual retrieval challenge | BGE-M3 found the correct first passage on 9/12 questions. A separately trained adapter found 7/12. Both found 11/12 in the top four. | This used 97 passages from five guides and 150 training questions. The challenge adapter used 150 steps and a fixed 0.1 penalty. It is separate from the 500-step trial above. |
| Linear ranker | Training loss fell from 2.398 to 0.501 on 38 examples. First hits were 21/22 and MRR was 0.955. | Training reproduced the bundled weights. The ranker returned no matches on only 1/4 unknown questions. Final answer verification remains important. |
| Optimizer equivalence | On a synthetic 104-question, 232-candidate, 1,024-dimensional batch over 100 iterations, the new implementation produced the same exported float32 matrix. | One single-thread CPU comparison took 0.341 seconds versus 10.672 seconds for the original update. These timings cover the numerical update only. They exclude embedding and chat latency. |

## Reranker training

The reranker compares a question with a candidate passage and then with individual sentences. Training used 110 answerable and 42 unsupported questions. BGE-M3 search and BM25 provided 2,646 labeled pairs in 600 ranking groups. The 404 positives included both passages and sentences. The builder excluded 557 protected passages, 477 protected sentences and 122 ambiguous examples. After normalizing case, Unicode and whitespace, the audit found zero complete validation or test answers in training inputs.

Atlas trained 8,128,513 parameters for 300 steps with rank 16, a learning rate of 0.0001 and four groups per step. The transformer weights stayed frozen. Every 50 steps, Atlas evaluated 30 answerable and 28 unsupported questions. It ranked checkpoints by balanced accuracy, then first-sentence accuracy and passage MRR. A question for which retrieval found no correct candidate still counted against the decision score.

**Checkpoint selection.** Before fitting, the model selected a correct answer above its validation cutoff for 27/30 questions and declined 26/28 unsupported requests. At step 50 those counts reached 28/30 and 28/28. Step 150 was the first checkpoint with those scores and the best passage MRR of 0.983. Later checkpoints tied it. These development results use the same questions that guided checkpoint selection.

**Export check.** On 60 sampled validation pairs, the largest absolute score difference between PyTorch and full-precision ONNX was below 0.000002. INT8 quantization moved scores by 0.0054 on average and up to 0.180 on one pair. Atlas therefore replayed retrieval for each INT8 model on the same validation questions and calculated each model’s cutoff separately. The installed reference retained its original cutoff for a third comparison.

The preserved run used raw question punctuation in the training pairs. The current builder and the serving evaluation both use the question after decomposition, which can remove a trailing question mark. Regenerating the pairs can therefore produce a different fingerprint.

| Model | Validation cutoff | Validation correct / declined | Test correct / declined | Test passage first | Test sentence first |
| --- | --- | --- | --- | --- | --- |
| Downloaded INT8 | 0.10493 | 26/30 and 25/28 | 31/37 and 28/30 | 36/37 | 35/37 |
| Trained INT8 | 0.03854 | 27/30 and 28/28 | 33/37 and 30/30 | 34/37 | 33/37 |

The component check above scores the highest sentence against its cutoff. It counts first-place results independently of that cutoff. A lower first-place score can coexist with more accepted correct answers. The complete pipeline also verifies sources, filters evidence and handles multiple parts. It can produce different results. The downloaded and newly quantized files may also differ in the way their weights were compressed.

## Local quote selection

Qwen3-0.6B chooses literal quotes for document answers. General chat uses a separate provider. Qwen3-Embedding only ranks search results. All fitting here used the local CPU. The runs sent no data to Gemini or Vertex AI.

**Why the pilot was set aside.** The pilot's 161 training and 25 validation rows had distinct questions and labels, but some unrelated passages in the prompts contained held-out answers. Those distractors exposed answers for 19 of the 23 held-out entries. The archived pilot is excluded from the comparison.

**Replacement data.** Only five bundled Atlas guides contributed text. Atlas built separate retrieval indexes before selecting candidate passages, withholding validation and test entries from training. It also blocked normalized copies of their answers. The audit verified all 263 target quotes against their sources. None of the 1,206 training contexts contained a protected answer. None of the 152 validation contexts contained a test answer.

| Split | Distinct questions | Final examples | Whole examples with no answer | Target quotes |
| --- | --- | --- | --- | --- |
| Training | 120 answerable and 44 unsupported | 265 | 47 | 239 |
| Validation | 18 answerable and 8 unsupported | 32 | 9 | 24 |

Single questions also appear in multipart requests. Sixty training examples move the right passage to a different slot. The ordinary validation set places all 24 answers in the first slot, so a second check moves the first passage to the end and remaps the labels. This tests whether the selector relies on order.

**First fit.** Atlas trained 5,046,272 LoRA parameters for three passes, using rank 8, alpha 16, dropout 0.05, an initial peak learning rate of 0.0002 and eight examples per optimizer step. All 265 examples fit under the 2,048-token limit. The run completed 102 steps in about 156 minutes on this CPU, excluding merge and export. Validation loss started at 0.5599 and fell to 0.0275, 0.0138 and 0.0067. The third checkpoint was exported at INT4.

| Selector and order | Parseable of 32 | Exact sets of 32 | Target quotes of 24 | Correct refusals of 9 | Median |
| --- | --- | --- | --- | --- | --- |
| Untuned, original | 4 | 1 | 2 | 0 | 9.66 s |
| Three passes, original | 31 | 26 | 20 | 7 | 4.32 s |
| Three passes, rotated | 30 | 19 | 13 | 7 | 4.52 s |
| Extra pass, original | 32 | 27 | 22 | 6 | 4.69 s |
| Extra pass, rotated | 31 | 19 | 16 | 4 | 4.39 s |

Each exact set requires the right part, passage number and literal quote for every target. A malformed reply counts as a miss even when the reference contains no quotes. These measurements use four inference threads and exclude retrieval. The same 32 examples helped select the checkpoint, so these are development results.

**Further training.** The first export lost seven exact sets when the first candidate moved to the end. Atlas continued from the verified adapter in a separate experiment with a smaller peak learning rate of 0.00005. All 239 training targets kept the same quote and passage. Among the 237 targets with more than one candidate, the original first, middle and last counts were 173, 40 and 24. The new counts were 80, 78 and 79. Two targets had only one possible position. The extra pass uses no new facts, and its checkpoint comparison uses both validation orders.

The fourth pass took 53.2 minutes and completed 34 optimizer steps. Loss over both orders fell from 0.01766 to 0.01052. The selector found two more target quotes in the original order and three more after rotation. It gained one exact set on the original order, tied on the rotated order and declined fewer unsupported requests in both. The 24 target occurrences represent only 13 distinct quotes. Keep the original three-pass export available and keep the additional pass separate. A new decision needs more distinct evidence and unseen questions.

## Final answer comparison

Each row uses BGE-M3. “Installed” uses the existing 0.05399 cutoff. “Recalibrated” uses the same base weights with the 0.10493 cutoff. “Trained” uses the new reranker at 0.03854. These are offline document answers. No live Gemini answers were evaluated.

| Pipeline | Exact of 37 | Declined of 30 | Regression evidence of 56 | Declined of 15 | Blind evidence of 24 | Declined of 16 |
| --- | --- | --- | --- | --- | --- | --- |
| Without reranker | 26 | 19 | — | — | — | — |
| Installed | 34 | 27 | 52 | 13 | 19 | 7 |
| Recalibrated | 32 | 28 | 49 | 13 | 19 | 9 |
| Trained | 33 | 30 | 47 | 14 | 17 | 12 |
| Three passes + installed | 31 | 28 | 34 | 11 | 12 | 9 |
| Three passes + trained | 29 | 28 | 35 | 11 | 12 | 10 |
| Extra pass + installed | 34 | 26 | 27 | 13 | 9 | 9 |
| Extra pass + trained | 33 | 25 | 27 | 13 | 10 | 10 |

**Why neither Qwen export became the default.** With the installed reranker, the fourth pass improved exact matches from 31 to 34 on the 37 held-out questions. It also lost two correct refusals and fell from 12 to nine correct answers on the 24 independently written guide questions. The three-pass model did better on the independent questions but still fell short of the extractive pipeline’s 19. Each Qwen row represents an actual local selection run. All four completed all three suites with zero execution errors or fallbacks. The incorrect answers count against model quality.

**The blind set is the most useful check on new questions.** With the installed reranker, Atlas found the required evidence for 9/12 English and 10/12 Vietnamese questions. It declined 4/8 and 3/8 unsupported requests, respectively. With the trained reranker those figures were 8/12 and 9/12 for evidence, and 7/8 and 5/8 for refusals. The 95% Wilson intervals for refusing unsupported requests span 23–67% for the installed version and 51–90% for the trained version. Sixteen requests cannot settle the question for other libraries.

**Sensitivity to repeated material.** After removing two translated questions from the 30 unsupported cases, the installed, recalibrated and trained rerankers declined 26, 26 and 28 of the remaining 28. After setting aside 26 exposed regression questions, the same three systems found the expected evidence for 39, 37 and 36 of 41 questions. They all declined the four remaining unsupported requests. On the same 41 remaining positives, the three-pass selector matched 25 with the installed reranker and 26 with the trained one. The fourth-pass selector matched 21 and 20 respectively.

**Paired comparisons.** Against the installed configuration, the trained reranker gained one exact answer and lost two. The estimated change was −2.7 percentage points with a 95% interval of −10.5 to +6.6. It gained three refusals and lost none, a change of +10 points with an interval of −4.2 to +20. The intervals combine paired resampling with a binary interval. The 10,000 resamples group positive questions by source entry. Refusals are resampled individually. These descriptive comparisons use no adjustment for multiple tests.

**Latency.** With the safety guard enabled, the median answerable question took 104 ms without a reranker. With the installed, recalibrated and trained variants it took 747, 826 and 1,372 ms respectively. For the three-pass selector the corresponding medians were 4,823 ms with the installed reranker and 4,248 ms with the trained one. The fourth pass took 4,256 and 3,554 ms. Hardware load varies, so small timing differences need repeated measurements.

**Separate cloud results.** The cloud application evaluates customer-style document retrieval with fictional organisations and its own ranking and inference path. See the [cloud evaluation](../docs/PROJECT_STATE.md#cloud-quality) before applying the results in this chapter to a tenant workspace.

## Reproduce the checks

The [workflow](WORKFLOW.md#evaluate-and-train) covers setup, commands and the difference between trial artifacts and live settings. The [component reference](COMPONENTS.md#training-and-evaluation) maps the training, inference and evaluation modules.

| Local path | What to inspect |
| --- | --- |
| `output/refinement/baseline.json` | Initial offline report, using the earlier scoring rules |
| `output/refinement/bge/` | Fresh calibration, extractive pipeline evaluation, and the matching `no-cross-encoder.json` comparison |
| `output/refinement/bge/qa-check.json` | Earlier 71-question regression report, including the set fingerprint, category breakdown and entry splits |
| `output/refinement/bge/final.json` and `qa-final.json` | Final installed baseline for complete answers and the 71 regression questions |
| `output/refinement/blind/` | Per-question reports on the 40 guide questions |
| `output/Atlas-Run-Summary.json` | Aggregate counts, uncertainty intervals, model versions and report fingerprints |
| `output/refinement/eval-bge.json` and `output/refinement/eval-adapter.json` | Initial comparison of complete answers for BGE-M3 and its calibrated trial adapter |
| `output/refinement/validated-adapter/report.json` | Final model comparison with serving cutoffs, version, seed, split fingerprint, losses, folds and benchmarks |
| `output/refinement/adapter/report.json` | Superseded trial with unfiltered rankings, retained for comparison |
| `output/refinement/challenge/report.json` | The isolated 12-question experiment and its fixed settings |
| `output/refinement/ranker-metrics.json` | The linear training curve and retrieval checks |
| `output/local-llm/` | Qwen progress, validation reports, best adapter and merged checkpoint |
| `output/local-llm/position-trial/` | Separate fourth pass, parent adapter fingerprint, ordinary and rotated validation and end-to-end comparisons |
| `output/refinement/isolated-qwen/` | Audited dataset and selector evaluation reports |
| `output/reranker-tuning/` | Pair counts, checkpoint history, calibration and model comparisons |
| `output/refinement/qwen-pilot/` | Excluded pilot and its verified backup manifest |

Raw reports can contain questions, filenames and excerpts. They remain under the ignored `output/` directory. The project guide uses aggregate results. Changes to local uploads, scheduled public knowledge refreshes, model revisions, ranking options or the evaluation code can change future scores. Several training and evaluation processes shared this CPU, so timings vary.

