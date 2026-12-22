# Project state and release assessment

**22 December 2026 · Local pilot.** The personal chatbot still runs independently. Atlas AI Cloud supports synthetic organisations, document retrieval, metering, compute simulations and financial modelling. Keep access on a trusted workstation until the release gates below are met.

## Repository audit

The expansion started from revision `07b23cd` on `atlas-update-2026-12-22`, following `6829846`. The baseline contained 207 tracked files, including 77 under `rag_agent/` and 62 under `tests/`. The review covered the file inventory, configuration paths, dependency sets, storage, local model exports, training reports, API entry points, UI, tests and deployment scripts. Private documents and credentials stayed local.

| Area | Baseline | Decision |
| --- | --- | --- |
| Personal assistant | FastAPI UI and CLI, optional Gemini, local retrieval, source checks, history, feedback, arithmetic, opt-in PC search and a read-only demo | Keep its database, settings and endpoints separate from the cloud service. |
| Orchestration | LangChain documents and vector interfaces, custom coordinator, optional ONNX models | Reuse the verified components. DeepAgents was importable but no active DeepAgents graph was found in the request path. |
| Training | Local BGE, Qwen and reranker assets with independent experiments | Keep the installed settings. Protect test answers and preserve checkpoints. Compare exports against frozen questions before any change. |
| Customer controls | A personal library and demo sessions could not provide enterprise tenant isolation | Introduce separate accounts, a tenant database, scoped retrieval, organisation keys, roles, exports and usage tracking. |
| Operations | Local launcher and public demo build scripts | Add a dedicated cloud build, local smoke test, backup and recovery procedures and a manual CI workflow. No external deployment. |

The pre-expansion offline baseline passed 525 Python tests. Private BGE-M3 retrieval found the right first passage for 34/37 held-out questions and the right passage among four for 37/37. The installed private answer pipeline matched 34/37 references and declined 27/30 unsupported requests. See [training results](../docs/TRAINING_RESULTS.md) for split limitations, calibration, selector trials and paired comparisons. The cloud service uses a different retrieval and answer path.

## Runtime and dependency checks

- The project interpreter, LLM training interpreter and reranker training interpreter ran with Python 3.14.3 and passed dependency consistency checks during the audit. Use explicit interpreter paths to avoid activation and Store launcher issues.
- The private installation imported LangChain 1.5.3, LangChain Core 1.9.5, DeepAgents 0.7.48 including `create_deep_agent`, Hugging Face Hub 2.7.0 and ONNX Runtime 1.32.0. Tests used downloaded assets and mocked online services. No live provider credential, payment account or cloud GPU was validated.
- A local advisory report for the shared private environment flagged AnyIO 4.13.0, urllib3 2.6.3, cryptography 46.0.6, pyasn1 0.6.3 and orjson 3.11.7. That environment was preserved during the running model jobs. Keep it isolated and review optional SDK updates before reusing it for sensitive work.
- The cloud environment uses 44 resolved packages. The separate verification environment uses 73 with test, document, local encoder and ONNX extras. Both passed `pip check` and a pinned-package `pip-audit` scan with no known advisories returned on the date above. This point-in-time scan does not cover OS packages, the container image, every training environment or unknown vulnerabilities. Repeat on the target deployment. To reproduce the verification environment, use the test, docs, BGE, local LLM and ML requirement files together.
- Base requirements pin AnyIO 4.14.2 and urllib3 2.8.0. The optional verification environment resolved cryptography 51.0.1 and pyasn1 0.6.5 without requiring orjson. Local resolved lists and scan outputs are under `output/cloud/`. Recheck version pins and wheel hashes for each platform.

## Cloud quality

**Default extraction is fast but can return irrelevant text.** For a pilot where an unsupported claim is costly, test the trained BGE reranker as an explicit option. If missing an answer is more costly, compare the original BGE. Collect customer-specific evidence before setting a default. Neither profile eliminates errors.

The following confirmation run used eight new fictional documents, 24 supported questions and 16 unsupported questions. English and Vietnamese were equally represented. A second independent author prepared this set after the three profiles were fixed. No changes to model weights or cutoffs followed the results.

| Cloud profile | Expected evidence | Correct refusals | Attributed replies | Median / p95 |
| --- | --- | --- | --- | --- |
| Local extraction | 14/24 | 6/16 | 29/29 | 66.8 / 112.1 ms |
| Original BGE | 23/24 | 12/16 | 27/27 | 641.6 / 1,474.5 ms |
| Trained BGE | 21/24 | 15/16 | 23/23 | 407.8 / 1,374.6 ms |

All three retrieved the required source first and within the top four on 23/24 cases. A reply is attributed when every quoted span is present in its named source. This measure includes answers to unsupported questions. A real quotation can still be an incorrect answer.

| Profile | English evidence / refusals | Vietnamese evidence / refusals | Missed case numbers in `evals/cloud-confirmation.json` |
| --- | --- | --- | --- |
| Extraction | 5/12 and 2/8 | 9/12 and 4/8 | 1–4, 6–8, 10–11, 15–17, 19, 21–24, 26–27, 39 |
| Original BGE | 12/12 and 6/8 | 11/12 and 6/8 | 7, 10, 22, 23, 24 |
| Trained BGE | 11/12 and 8/8 | 10/12 and 7/8 | 6, 23, 24, 38 |

The trained reranker reduced unsupported replies from four to one relative to original BGE while losing two expected answers. With only 16 negatives, one answer changes the rate by 6.25 points. Treat the result as an indication for a supervised pilot. This comparison used TF-IDF retrieval throughout. The two BGE exports used their existing cutoffs of 0.05399 and 0.03854. Latencies include ordinary API work and initial model loading where applicable. Shared CPU load makes small differences unreliable.

## Earlier cloud experiments

The development fixture in `evals/cloud-pilot.json` contains four documents. The initial extraction rule answered one unsupported question by matching a place name alone. A check for additional subject overlap reduced that to zero. Extraction and both BGE profiles found all eight expected answers and refused all four unsupported requests. Three workflow checks covered a research fact, a summary fact and sources for a comparison. These exercises measure limited task completion.

The first independent bilingual set in `evals/cloud-holdout.json` contains 16 supported and 10 unsupported questions. It exposed the remaining relevance problem and prompted the stricter experiment. It now serves as a regression set.

| Profile | Evidence | Refusals | Missed cases |
| --- | --- | --- | --- |
| Local extraction | 13/16 | 4/10 | 1, 3–6, 8, 13–14, 19 |
| Require every concept and number | 1/16 | 10/10 | 1, 2, 4, 6, 7, 11, 12, 15–17, 20–21, 23–24, 26 |
| Original BGE | 13/16 | 5/10 | 1, 3–6, 13–14, 19 |
| Trained BGE | 12/16 | 8/10 | 1, 4–6, 17, 22 |

The strict lexical rule refused nearly everything on the bilingual set and missed case 8 on the development fixture. It is available only for reproducing the experiment. It is absent from the customer interface.

## Benchmark protocol

Run `python -X utf8 -m atlas_cloud.benchmark` in the selected environment. Add `--holdout` or `--confirmation` for the corresponding set. Add `--reranker` with the original local model, then repeat in a new process with `ATLAS_CROSS_ENCODER_DIR=output/models/bge-reranker-atlas`. The rejected experiment uses `--strict`. The optional model setup is in the [handover](HANDOVER.md#check-local-model-options).

- The harness verifies fixture labels, creates a temporary tenant and uploads source files through the real handlers. It records the input file hash, active profile, case numbers, rates and latencies. The question must lead to the required span in a block cited to the correct document. The negative metric counts answered unsupported questions. It is a narrow proxy for unsupported claims. Broader hallucination measurement needs human review.
- Retrieval precision at one and recall at four count the required document in the first or first four eligible passages. One labelled source is expected per question. Default development latency was 51.6 ms median and 65.8 ms p95. HTTP runs in process and excludes internet transport.
- Two users made 12 additional requests per confirmation profile with zero HTTP errors or 408/504 responses. Concurrent p95 was 141.8 ms for extraction, 1,598.6 ms for original BGE and 1,474.1 ms for trained BGE. This does not establish maximum concurrent capacity. Increase `--workers` for a controlled saturation test. Report rejected work separately.
- A separate warm Qwen CPU test used two threads and five prompts. Median time to first generated token was 2.62 s, median generation time 4.33 s and median decode speed 19.74 tokens/s. This excludes retrieval, HTTP, model loading and tokenisation. See [generation methodology](../docs/GENERATION_BENCHMARK.md).
- CPU extraction has no generated-token throughput. GPU memory and actual cost per success are unavailable here. Populate those metrics only from an authenticated hardware reporter and reconciled cost records. Results from simulated nodes are excluded.

## Security assessment

This is a local engineering review with automated tests. Independent assessment and operating controls are still required. No unauthorised external security tests were performed.

| Risk | Implemented control | Remaining gate |
| --- | --- | --- |
| Tenant leakage | Scoped queries, composite keys, tenant and actor checks, fresh vector stores and guard-cache bypass. Two-organisation tests include deletion, service keys and chat history. | Establish database-enforced policies and review export permissions before shared hosting. |
| Revocation races | Revalidate identity at transactions, check source snapshots and reserve pending quota. Password change clears all sessions. Late-reply and simultaneous-quota tests cover regressions. | One process only. Provider calls already submitted cannot be recalled. |
| Account abuse | Salted PBKDF2-HMAC-SHA256 at 600,000 iterations, hashed random keys and cookies, eight-hour sessions, CSRF, role checks, rotation, origin and host checks, throttling and audit events | Add MFA or an enterprise identity provider, recovery, secure invitations, distributed throttling and an approved TLS boundary. |
| Untrusted files | File type, size and text limits, PDF subprocess with a timeout and restricted environment, optional local ClamAV with a required mode | Require an up-to-date scanner, separate parser sandbox and storage encryption. Windows resource isolation and live antivirus were not verified. |
| Prompt or tool abuse | Text guard, credential patterns including Atlas service and node keys, general reply screening, complete-quote verification, bounded calculator, fixed workflows and no shell. Model endpoints require operator configuration. | Filters can miss hostile text. Maintain egress controls and review each additional tool or data destination. |
| Logs and retention | Request IDs, route templates and generic errors. Administrator export excludes hashes, keys and internal provider cost references. | Protect local logs, create off-host tamper-resistant audit storage and approve backup, erasure and financial retention rules. |
| Billing | Server-issued event IDs, fee calculation, immutable application-level cost matching and partial coverage indicators | Cost reconciliation is manual with no reversal endpoint. Define corrections and customer disputes before enabling commerce. |

Control references include the OWASP guides for [password storage](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html), [session management](https://cheatsheetseries.owasp.org/cheatsheets/Session_Management_Cheat_Sheet.html) and [file uploads](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html).

## Verification record

- The integrated Windows suite passed 596 Python tests and 15 private browser JavaScript tests. Ruff passed across application code and tests. Separate Chromium checks exercised the personal assistant at 1,370 and 390 px and the cloud application at 1,400, 390 and 320 px.
- The local staged CPU build passed readiness, authentication, owner and member boundaries, document upload, retrieval, citations and a heartbeat. Its reviewed build context excludes the working database, private settings, uploads and trained model files.
- Disposable backup and restore tests checked integrity, digest handling, conflicting destinations and recovery. The Windows link check used simulated reparse metadata because the test account lacked symlink privileges. A real customer restore remains untested.
- Docker and Podman were unavailable on Windows and in WSL. The Compose configuration, systemd service and manual GitHub workflow were prepared but no Linux deployment, container run or hosted CI run was completed. Live provider endpoints, physical GPU dispatch, public access, payment processing and infrastructure provisioning remain untested or intentionally disabled.

## Release decisions

**Use fictional data for the current pilot.** Prioritise access review, consented customer-specific evaluation, extraction quality, secure onboarding and recovery. Exercise live antivirus, network restrictions and container deployment on an approved isolated host. Establish recovery targets and test a restore with a designated operator. Expand concurrency only after moving reservations and limits into shared state.

Track actual successful-request cost, repeat usage, unsupported replies, acceptance by language and support workload. Test the proposed VND tiers in customer interviews. No paying customers, revenue, margin, electricity costs, utilisation figures or projected returns are asserted by this report. Follow the [roadmap](../docs/ROADMAP.md) for the conditions that justify moving from APIs to rental, ownership or colocation.
