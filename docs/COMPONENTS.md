# Atlas component reference

Use [How Atlas works](WORKFLOW.md) for an end-to-end walkthrough or jump to an implementation below. All repository paths are relative to the project root.

[Entry points](#entry-points) · [Runtime modules](#runtime-modules) · [Search methods](#search-methods) · [HTTP routes](#http-routes) · [Configuration](#configuration) · [Stored data](#stored-data) · [Training and evaluation](#training-and-evaluation) · [Tests](#tests)

## Public reference service

The [developer map](REPOSITORY.md) separates the public FastAPI app in [deploy/online.py](../deploy/online.py) from the personal routes below. The public app exposes health and source counts at `GET /api/health`, bounded browsing at `GET /api/library` and question answering at `POST /api/ask`. The [same offline index](../rag_agent/retrieval/reference.py) answers personal `/reference` commands. [Collection details](../public_sources/README.md) cover attribution, licenses and limits.

## Entry points

| File | Role |
| --- | --- |
| [serve.py](../serve.py) | Checks the loopback port, reads settings, disables tracing and starts Uvicorn. Supports `--status` and `--port`. |
| [main.py](../main.py) | Runs [nine CLI stages](WORKFLOW.md#use-the-terminal) from package checks through interactive chat. |
| [start-atlas.ps1](../start-atlas.ps1) | Uses the project Python, checks an existing listener or starts a hidden server on port 8765, then polls `/health`. |
| [Open Atlas PC.cmd](../Open%20Atlas%20PC.cmd) and [open_pc.py](../open_pc.py) | Start or reuse the local server and open a tab with a one-time Windows profile ticket. |
| [download_model.py](../download_model.py) | Downloads a pinned model from Hugging Face. Checks sizes and file digests before replacing local files. The default is `potion-base-8M`. |
| [knowledge.json](../knowledge.json) and [knowledge.py](../rag_agent/retrieval/knowledge.py) | Define and refresh the curated public collection. A direct module run forces one refresh. |
| [docs/build_guide.py](../docs/build_guide.py) and [guide-template.html](../docs/guide-template.html) | Render the workflow, component reference and [training results](TRAINING_RESULTS.md) into `output/Atlas-Guide.html`. The optional [documentation package](../requirements-docs.txt) provides Markdown parsing. The builder checks local links before writing. |

## Runtime modules

The [rag_agent package](../rag_agent/) groups application code by responsibility. [config.py](../rag_agent/config.py) defines project paths, guide URLs, chunk size, overlap, result count, model revisions and installation checks.

### Conversation and tools

| Module | Main responsibilities |
| --- | --- |
| [assistant/chat.py](../rag_agent/assistant/chat.py) | `answer_question` validates chat scope, routes commands and local small talk, provides history and saves successful replies. `general_reply` tries local arithmetic before asking Gemini. |
| [assistant/followup.py](../rag_agent/assistant/followup.py) | Resolves pronouns and incomplete follow-ups from at most six recent messages. It skips commands, small talk and explicit refusals. The expanded query stays in local search and evidence checks. |
| [assistant/commands.py](../rag_agent/assistant/commands.py) | Recognizes [slash commands](WORKFLOW.md#use-document-commands), restricts tools by source and chooses a research index. |
| [assistant/agent.py](../rag_agent/assistant/agent.py) | Runs the [LangGraph workflow](WORKFLOW.md#verify-an-answer), dispatches parallel tasks, validates search requests and limits retries. |
| [assistant/grading.py](../rag_agent/assistant/grading.py) | Grades each candidate locally and keeps related evidence for the answer model. The trace counts relevant, partial and unrelated passages. |
| [assistant/memory.py](../rag_agent/assistant/memory.py) | Resolves missing subjects using the current chat and resumes a paused question after clarification. |
| [retrieval/hierarchy.py](../rag_agent/retrieval/hierarchy.py) | Maps excerpts back to the original passages and combines local retry rankings with BM25 by passage ID. |
| [assistant/coordinator.py](../rag_agent/assistant/coordinator.py) | `respond` routes document questions to the agent. Shared helpers split questions, select quotes and assemble cited answers. `covered` tests whether another part’s evidence can answer an unresolved question before [assembling the reply](WORKFLOW.md#combine-multipart-answers). |
| [assistant/gemini.py](../rag_agent/assistant/gemini.py) | `converse` handles general chat. `generate` requests quote selections from Gemini, Vertex AI or an optional local Qwen export. The coordinator verifies returned evidence. |
| [llm/local.py](../rag_agent/llm/local.py) | Validates the training and validation files, formats prompts, runs the exported Qwen3-0.6B selector with `onnxruntime-genai` and scores its quotes. At inference, prompts are limited to 3,072 tokens and generation defaults to 512 new tokens. |
| [model_release.py](../rag_agent/model_release.py) | Writes complete JSON reports through a temporary file. Builds a model beside its destination, swaps it in after validation and restores the previous directory if the swap fails. |
| [assistant/research.py](../rag_agent/assistant/research.py) | Runs local keyword, graph and neural or fusion searches. Checks source membership, disagreements and proposed evidence. |
| [tools/calculator.py](../rag_agent/tools/calculator.py) | Uses fractions for bounded arithmetic and percentages, floating-point numbers for list statistics and cited evidence for time differences and unit conversions. See [input formats and limits](WORKFLOW.md#use-the-calculator). |
| [tools/insights.py](../rag_agent/tools/insights.py) | Parses numeric series and CSV columns, compares last value, rolling mean, trend and seasonal forecasts, and computes what-if scenarios. |
| [tools/tutor.py](../rag_agent/tools/tutor.py) | Generates bilingual math and linear algebra exercises, grades answers and persists topic progress. |

### Retrieval and evidence

The [retrieval modules](../rag_agent/retrieval/) call the [security checks](../rag_agent/security/) when screening candidate evidence.

| Module | Main responsibilities |
| --- | --- |
| [library.py](../rag_agent/retrieval/library.py) | `Library` catalogs folder files, extracts text, enforces upload quotas, retrieves source previews and manages SQLite chat data. |
| [sources.py](../rag_agent/retrieval/sources.py) | Converts FAQ, glossary, record and HTML sources into citable text. Limits rendered JSON size and omits record fields whose names suggest credentials. |
| [knowledge.py](../rag_agent/retrieval/knowledge.py) | Validates topics, downloads Wikidata descriptions and maintains generated Markdown and sync state. |
| [pc.py](../rag_agent/retrieval/pc.py) | `PCIndex` scans eligible files, maintains a separate full-text index and reopens current files for [local PC questions](WORKFLOW.md#search-this-pc). |
| [indexing.py](../rag_agent/retrieval/indexing.py) | Loads local and guide text. `split_docs` preserves metadata. `build_vector_store` chooses the index class. |
| [search.py](../rag_agent/retrieval/search.py) | `LocalIndex` implements LangChain's vector-store interface, sparse and dense scoring, relative cutoffs, deduplication and snapshot caching. |
| [advanced_search.py](../rag_agent/retrieval/advanced_search.py) | Bilingual term matching, semantic splitting, query expansion, reciprocal rank fusion, graph propagation and diverse passage selection. |
| [bge.py](../rag_agent/retrieval/bge.py) | BGE-M3 CPU inference using normalized first-token vectors. |
| [qwen.py](../rag_agent/retrieval/qwen.py) | Qwen3-Embedding CPU inference using the last real token and an instruction for queries. |
| [custom.py](../rag_agent/retrieval/custom.py) | Checks the selected base revision, loads a question adapter and normalizes transformed vectors. Passage vectors use the base encoder directly. |
| [cli_search.py](../rag_agent/retrieval/cli_search.py) | Retrieves and reranks the passages printed by `--stage search`. |
| [reranking.py](../rag_agent/retrieval/reranking.py) | Chooses the candidate count and uses cross-encoder relevance or a lexical score to order passages. |
| [cross_encoder.py](../rag_agent/retrieval/cross_encoder.py) | Scores question–text pairs individually with the local BGE reranker and loads the sentence acceptance threshold. |
| [evidence.py](../rag_agent/retrieval/evidence.py) | Filters likely credentials and embedded instructions. `answers_field` checks requested attributes, schedule details and weekdays in passages and quotes. `verify_quote` checks the numbered passage and complete text span. |
| [security/guard.py](../rag_agent/security/guard.py), [normalize.py](../rag_agent/security/normalize.py) and [rules.py](../rag_agent/security/rules.py) | Inspect candidate text for sensitive values and embedded instructions. The optional guard checks several normalized readings and caches decisions. |
| [security/model.py](../rag_agent/security/model.py) and [guard_model.npz](../rag_agent/security/guard_model.npz) | A small logistic classifier uses character sequences as features. When the weights are absent, the guard can still apply its rules. |
| [critique.py](../rag_agent/retrieval/critique.py) | Finds comparable claims, flags possible conflicts across sources and reviews candidate sentences for relevance. |

### HTTP service and browser

| Module | Main responsibilities |
| --- | --- |
| [web/demo.py](../rag_agent/web/demo.py) | Optional read-only demo for the bundled public guides. Each tab uses a temporary session. See [demo packaging](../deploy/DEPLOY.md). The separate [cloud pilot](../docs/ARCHITECTURE.md) has its own identities, database and server. |
| [web/server.py](../rag_agent/web/server.py) | FastAPI application factory, background jobs, versioned assets, request checks, rate control, library operations, PC authorization and JSON or streamed question responses. |
| [web/warmup.py](../rag_agent/web/warmup.py) | Prepares local search and optional models in a background thread. Discards the new cache if a second read shows changed source labels or text. `Warmup.snapshot()` reports [startup progress](WORKFLOW.md#check-startup-progress) and elapsed seconds once finished. |
| [web/feedback.py](../rag_agent/web/feedback.py) | Review queue, ratings, corrections, approvals, eligible training examples and source-specific notes. |
| [web/monitor.py](../rag_agent/web/monitor.py) | Tracks the last 500 measured turns across both chat routes per process. Measures the answer worker after any warm-up wait. Counts local and Gemini calls separately. Only Gemini usage enters the token cost estimate. |
| [web/stress.py](../rag_agent/web/stress.py) | Bounded, four-worker synthetic index and API checks in a temporary library. Uses an in-process test client and mocked answers. |
| [static/index.html](../rag_agent/web/static/index.html) | Chat workspace, mode controls, dialogs and inline icon definitions. |
| [static/app.js](../rag_agent/web/static/app.js) | Initializes the browser, retries connections, reads streamed progress and handles Stop. Manages the current chat, citations, review, notes, metrics and the PC panel. |
| [static/style.css](../rag_agent/web/static/style.css) | Layout, visual states, responsive navigation and dialog styles. |
| [static/manifest.webmanifest](../rag_agent/web/static/manifest.webmanifest) | Defines the installable progressive web app (PWA), its root scope, standalone window and [SVG](../rag_agent/web/static/icon.svg), [192 px](../rag_agent/web/static/icon-192.png) and [512 px](../rag_agent/web/static/icon-512.png) icons. |
| [static/sw.js](../rag_agent/web/static/sw.js) | Service worker for the [cached interface](WORKFLOW.md#install-the-web-app). Registers at the root so the home page can open from cache when the server is unavailable. |

### Telegram and Redis

[The private bot](../rag_agent/integrations/telegram.py) connects to the existing FastAPI routes from a separate process. [The optional Redis cache](../rag_agent/integrations/cache.py) can reuse verified quote positions after grading. `GET /api/metrics` includes `quote_cache.enabled` and, when enabled, `ttl` in seconds plus process-level `hits`, `misses`, `writes` and `errors`. The `cache_hit` trace step means Atlas verified cached spans against the current evidence.

See [setup and data handling](../docs/TELEGRAM.md) for the owner check, bot commands and cache configuration.

## Search methods

The [base dependencies](../requirements.txt) cover FastAPI, Uvicorn, request validation, HTTP and multipart handling, configuration loading, PDF parsing, LangChain document types and splitters, and NumPy. The local library uses Python's SQLite support. The browser uses static HTML, CSS and JavaScript.

- **Model2Vec** uses [requirements-ml.txt](../requirements-ml.txt) and the default `download_model.py` download.
- **ONNX** uses [requirements-bge.txt](../requirements-bge.txt) and the indicated `download_model.py --model NAME` download. BGE-M3 and Qwen3-Embedding use 1,024-dimensional vectors and cap input at 512 tokens. The separate cross-encoder scores pairs up to 512 tokens.
- **Local Qwen generation** uses [requirements-local-llm.txt](../requirements-local-llm.txt) in the application environment. Training and conversion use [requirements-llm.txt](../requirements-llm.txt) in `output/venvs/llm/`. The [training workflow](WORKFLOW.md#train-and-check-the-local-quote-selector) shows the commands.
- **Cross-encoder training** uses [requirements-reranker.txt](../requirements-reranker.txt) in `output/venvs/reranker/`. The downloader verifies the original checkpoint against the [training file manifest](../rag_agent/ranking/reranker_base.json). See the [reranker workflow](WORKFLOW.md#train-and-check-the-reranker) for validation and export.

| `EMBEDDING_MODEL` or CLI `--embedding` | Ranking behavior | Additional requirements |
| --- | --- | --- |
| `local-tfidf` | Default keyword matching with heading, term coverage and identifier signals | Base only |
| `local-bm25` | Term rarity, frequency and length normalization | Base only |
| `local-semantic` | Dense cosine similarity | Model2Vec |
| `local-hybrid` | Weighted lexical and semantic scores plus coverage and identifier signals | Model2Vec |
| `local-trained` | Learned linear combination of TF-IDF, normalized BM25 and semantic features | Model2Vec and compatible [ranker.json](../ranking_models/ranker.json) |
| `local-advanced` | Combines bilingual terms, dense search, expanded queries, coverage, rank fusion and graph links | Model2Vec |
| `local-neural` | Scores the same eight features with a neural ranker and checks an evidence probability threshold | Model2Vec and a validated [neural checkpoint](../rag_agent/ranking/neural.py) |
| `bge-m3` | Multilingual dense retrieval | ONNX and `bge-m3` |
| `my-model` | Uses a packaged question adapter with its recorded base and similarity floor | ONNX, the trained package and its `bge-m3` or `qwen3-embedding` base |

For a document request, the browser sends `trained: false` for standard search, `trained: true` for trained search or `ranking` set to `advanced` or `neural`. Standard search uses the configured model, falling back to `local-tfidf` when the configured value is one of those three separately selectable modes. Omitting both request options lets `answer_question` use the configured model directly. The browser checks model readiness before offering the advanced choices.

The ONNX `bge-reranker` can rescore results from any of these methods. `bge-reranker-train` downloads its PyTorch training checkpoint. `qwen3-embedding` supplies an adapter base and `qwen3-0.6b` supplies the local quote selector. These four downloads have separate roles from the `--embedding` choices.

## HTTP routes

[server.py](../rag_agent/web/server.py) owns the main routes and registers the review and memory routes from [feedback.py](../rag_agent/web/feedback.py). Automatic OpenAPI pages and slash redirects are disabled. All paths below are relative to the local server.

### Request rules

- Use `localhost` or `127.0.0.1` consistently. When present, `Origin` must match the request scheme and host. The server rejects cross-site and same-site fetches from other origins.
- When `ATLAS_PASSWORD` is set, HTTP Basic credentials use username `atlas`. `GET /health` is exempt. The application shares one local workspace.
- After 10 failed sign-ins in 60 seconds, protected requests receive `429` even with correct credentials until an attempt leaves the window. A request without an authorization header can trigger the initial `401` challenge without counting as a failure.
- Read `csrf` from `GET /api/state` and send it as `X-CSRF-Token` on POST and DELETE. Use a known `Content-Length` without transfer encoding. An empty DELETE can omit the length. Requests other than uploads have a 32 KiB write limit. Uploads allow 5 MiB of file data plus up to 64 KiB for multipart framing.
- Both chat routes share a write lock with library, review and memory changes. PC routes bypass that lock. One PC question can run alongside a chat. A second question needing the same lock gets `409` before it counts toward the question limit.
- The two chat routes and `/api/pc/ask` share a separate limit of 10 questions per rolling 60 seconds per server process. Only chat requests appear in the request monitor.

### Response headers

| Header | Policy |
| --- | --- |
| `Content-Security-Policy` | Allows scripts, styles, images, connections, manifests, workers and form submissions from the same origin. Other resource types default to blocked. Base URLs and framing are disabled. |
| `Cross-Origin-Opener-Policy` and `Cross-Origin-Resource-Policy` | Both use `same-origin`. |
| `Permissions-Policy` | Denies camera, microphone, geolocation, payment, USB, serial and Bluetooth access. |
| `Referrer-Policy`, `X-Content-Type-Options` and `X-Frame-Options` | `no-referrer`, `nosniff` and `DENY`, respectively. |
| `Cache-Control` | Defaults to `no-store`. The [interface files](#browser-caching) have their own policies. |

### Application and library

| Method | Path | Input or result |
| --- | --- | --- |
| GET | `/health` | `ok: true` and `warm` set to `off`, `warming`, `ready` or `failed`. No document or chat information. |
| GET | `/` | HTML with versioned script and stylesheet URLs |
| GET | `/static/{filename}` | `app.js`, `style.css`, `icon.svg`, `icon-192.png` or `icon-512.png` |
| GET | `/manifest.webmanifest` | Installation metadata and icons for the app |
| GET | `/sw.js` | Interface caching worker, or a worker that unregisters itself when password protection is enabled |
| GET | `/api/state` | Request token, general Chat configuration (`ready`), document selection (`document_model`), local warm-up (`warm.state` and optional `warm.seconds`), search readiness, version, knowledge refresh, PC availability (`pc_enabled`), library write status (`writing`), documents and saved chats |
| GET | `/api/metrics` | Process counters, `model_calls`, `remote_model_calls`, `local_model_calls`, Gemini usage estimates and the available neural benchmark summary |
| POST | `/api/ask` | [Question payload](WORKFLOW.md#follow-a-chat-turn) with `source`, `question` and optional `chat_id`. Document modes allow one of `trained` or `ranking`. Returns the answer, `chat_id` and one-based `turn` assigned during the save. Use that turn number for feedback across browser tabs. |
| POST | `/api/ask/stream` | Same JSON payload and saved result as `/api/ask`, delivered with [progress events](#streamed-questions) as newline-delimited JSON. |
| GET | `/api/chats/{chat_id}` | Source and ordered messages |
| DELETE | `/api/chats/{chat_id}` | Deletes the chat, its turns and their feedback |
| GET | `/api/source` | Query parameter `name` selects a catalog label. Returns extracted `text`. |
| POST | `/api/documents` | One multipart `file` field. Saves extracted text and invalidates the local chat index. |
| DELETE | `/api/documents/{document_id}` | Removes an upload and invalidates the index. Folder files remain under filesystem control. |

### Streamed questions

Send `Content-Type: application/json`, `Accept: application/x-ndjson` and the usual CSRF token. Check the HTTP status before reading events. A busy server can return an ordinary `409` response before streaming. Once the stream starts, read each complete UTF-8 line as a JSON object.

| `stage` | Client action |
| --- | --- |
| `warming` | Optional. Wait for startup preparation. |
| `working` | Show progress while Atlas prepares the reply. The server can forward additional stages if the answer function provides them. |
| `planning`, `indexing` | Interpret the question and prepare the collection if needed. |
| `searching`, `ranking`, `grading`, `retrying` | Find excerpts, check their parent passages and repeat a search if needed. These stages can recur for different parts. |
| `answering`, `checking` | Request a model decision when enabled and verify the result. Document replies can include `result.agent` with step names, search and passage counts by part, and the total number of answer-model calls. |
| `done` | Display the complete `result` object, including the saved chat ID and turn. |
| `error` | Read `status` and `detail` from the event. The HTTP response may already have status 200. |

The server sends progress and a final result, with no partial answer text. Clients without a stream reader can use `POST /api/ask` directly. The browser also falls back to this route if an older server returns `404` or `405` for the stream.

If a connection ends without a final event, the outcome is unknown. Avoid automatically repeating an accepted request. The worker holds the write lock until processing finishes, even if the client disconnects. [Check the saved chat before retrying](WORKFLOW.md#read-progress-and-stop-waiting).

### Browser caching

The server appends `?v=` with the first 12 hexadecimal characters of each file’s SHA-256 digest to the script and stylesheet URLs. An exact match allows one year of immutable HTTP caching. Missing or outdated versions, icons, HTML, manifest and worker use `no-cache` for revalidation. API responses use `no-store`.

The browser separately requests a service worker when the page is a secure context and the browser supports it. Without a password, it caches successful same-origin GETs for the interface as they occur. It checks the cache first for versioned files and otherwise tries the network before falling back to a saved copy. It skips home page URLs with a query string. A first visit may have no cached page yet.

The worker keeps one version per file path in `atlas-shell-v1` and removes older `atlas-shell-` caches on activation. When `ATLAS_PASSWORD` is set, `/sw.js` instead serves a cleanup worker that clears the Atlas interface caches and unregisters itself on activation. The browser must reach the server to receive this update.

### Feedback and memory

| Method | Path | Input or result |
| --- | --- | --- |
| GET | `/api/review` | Optional `offset` and `chat_id`. A one-based `turn` requires a chat ID. Returns items, total and correction choices. |
| POST | `/api/feedback` | `chat_id`, one-based `turn`, `rating` and optional `correction`. Returns a new review ID. |
| POST | `/api/feedback/{key}/approve` | Approves an unchanged, searchable local source correction |
| DELETE | `/api/feedback/{key}` | Removes the current review |
| GET | `/api/memory` | Saved notes, newest first |
| POST | `/api/actions/{id}/approve` or `/discard` | Decides a [Chat proposal](HARNESS.md#saving-with-approval) once |
| POST | `/api/memory` | `source` of `general`, `local` or `web` and a `text` note. Returns its ID. |
| DELETE | `/api/memory/{key}` | Removes a note |

### Private PC requests

The [launcher](WORKFLOW.md#search-this-pc) issues a single-use ticket valid for 90 seconds. Each successful exchange creates a separate eight-hour session. The server keeps up to 16 sessions and evicts the one nearest expiry when full. An expired, evicted or missing session returns `403`. The two POST routes also require the usual CSRF header.

| Method | Path | Input or result |
| --- | --- | --- |
| POST | `/api/pc/unlock` | Send the ticket in `X-Atlas-Ticket`. The browser sends an empty JSON object. Read `session` from the response. |
| GET | `/api/pc/status` | Send the session in `X-Atlas-PC`. Returns `drives`, `state`, `indexed`, `skipped` and, after a successful scan, `updated`. |
| POST | `/api/pc/ask` | Send `X-Atlas-PC` and a JSON object containing only `question` (1–2,000 characters after trimming). Returns a local answer, source paths and any matching excerpts. |

### Error responses

Errors generally carry `detail`. Check `400` for invalid input, `401` for sign-in, `403` for origin or token failures, `404` for missing resources, `409` for concurrent writes, stale reviews or duplicate notes, `411` for framing, and `413` for size limits. A `429` response supplies `Retry-After: 60`. Unexpected server failures can return a generic `502`.

For a handled `ValueError`, the server replaces recognized absolute paths with `[path]` and limits the detail to 300 characters in both JSON and streamed errors. Authorized PC results still include the matching file paths. Review diagnostics before sharing them. The audit notes in `docs/SECURITY-REVIEW.md` are available only in the local checkout because they contain machine-specific details.

## Configuration

Use [.env.example](../.env.example) as a starting point. Keep actual credentials outside documentation and version control. The main launchers load `.env` from the project root. Restart after changing server settings, cached model files or calibrated thresholds.

| Setting | Behavior in this project |
| --- | --- |
| `GEMINI_API_KEY` | Enables Gemini API-key requests. Without a provider or a local selector, document replies use offline extraction. |
| `ANSWER_LLM` | Unset or `gemini` uses Gemini for document selection when available. `off` uses local extraction. `local` uses the exported Qwen selector with local extraction as a fallback. General generated Chat still needs Gemini. |
| `ATLAS_LOCAL_SELECTOR` | `standard` selects the three-pass export. `position-trial` selects the optional second export for local inference, warm-up and evaluation. This does not turn on local generation by itself. |
| `GEMINI_MODEL` | API model identifier. Default `gemini-3.5-flash-lite`. |
| `GEMINI_THINKING_LEVEL` | For the API client’s supported general chat models, defaults to `medium`. Other accepted values are `default`, `minimal`, `low` and `high`. Document selection has its own token budget. |
| `GEMINI_VERTEX_PROJECT`, `GEMINI_VERTEX_LOCATION`, `GEMINI_VERTEX_ENDPOINT` | Configure all three together to use the Vertex endpoint in preference to the API key. The optional `google-genai` client uses Google application credentials, including `GOOGLE_APPLICATION_CREDENTIALS` when supplied. |
| `EMBEDDING_MODEL` | Default document retrieval method. See [search methods](#search-methods). |
| `ATLAS_RERANK` | Enables second-stage passage ordering by default. Setting it to `false` also stops widening the candidate pool. |
| `ATLAS_CROSS_ENCODER` | Enabled when the optional model is ready unless explicitly disabled. Controls both passage scoring and local sentence selection. |
| `ATLAS_CROSS_ENCODER_DIR` | Optional reranker folder, absolute or relative to the project root. Point it at a calibrated trial such as `output/models/bge-reranker-atlas`. Remove the override and restart to use the downloaded model. |
| `ATLAS_GUARD` | `off` uses the original evidence checks. `on` (default) enables the extended rules and the local detector when its weights are present. Restart to apply the setting. See [what the checks cover](WORKFLOW.md#check-sensitive-text). |
| `ATLAS_CROSS_CANDIDATES` | Positive override for the cross-encoder pool. For four requested hits, the default cap is four with `bge-m3` or `my-model` and 16 otherwise. The cap cannot add candidates that retrieval never returned. |
| `ATLAS_PASSWORD` | Optional Basic authentication password for the shared workspace. The username is `atlas`. Enabling it also retires the [interface caching worker](#browser-caching). |
| `ATLAS_PC_DRIVES` | Empty by default. Comma-separated drive letters such as `C:,D:` enable indexing on eligible fixed Windows drives. |
| `ATLAS_INPUT_USD_PER_MILLION`, `ATLAS_OUTPUT_USD_PER_MILLION` | The Gemini cost estimate requires both rates and complete token counts for every remote call. A window with only local calls reports zero. |
| `refresh_minutes` and `topics` in [knowledge.json](../knowledge.json) | Change the refresh interval and the public ID lists for each `Folder/Topic`. A zero interval disables automatic refresh. Legacy `refresh_days` is read only when the minute setting is absent. |

### Optional demonstration

`ATLAS_DEMO=1` enables the read-only demo. Its settings are separate from customer accounts. `ATLAS_DEMO_DIR` selects its directory and `PORT` sets its listening port. `ATLAS_ALLOWED_HOSTS` or `SPACE_HOST` configures allowed hosts. `ATLAS_FRAME_ANCESTORS` restricts embedding. Set `ATLAS_PROXY_HOPS` to the number of trusted proxies. Rate limits use `ATLAS_DEMO_ASKS_PER_MINUTE` and `ATLAS_DEMO_ASKS_PER_MINUTE_TOTAL`. `ATLAS_DEMO_CONCURRENT` caps active requests. Do not enable this mode for private customer files.

## Stored data

Treat the following local files as private. SQLite data is unencrypted. Indexes can expose searchable terms even when the original documents are elsewhere. Credentials and likely instructions are screened using patterns in some request paths. These checks cannot reliably detect every sensitive value.

| Location | Contents and lifetime |
| --- | --- |
| [data/Atlas](../data/Atlas/) and other `data/` subfolders | Bundled material and local source files. Folder documents are read on demand. |
| `data/Knowledge/` | Generated Wikidata Markdown and hidden `.sync.json` state, kept across restarts |
| `output/library.sqlite3` | `uploads` stores extracted bodies. `chats` and `turns` store conversations and citation lists. `turn_feedback`, `memory_notes` and `tutor_progress` are created when needed. |
| `output/library.local.npz` and `output/library.web.npz` | Reusable term and vector snapshots for the interactive library and guides |
| `output/cli-local.npz` and `output/cli-web.npz` | Separate one-shot CLI snapshots. Advanced and neural modes build indexes per request. |
| `output/models/` | Downloaded models, `bge-reranker/atlas-threshold.json` and `my-model/` with `adapter.npz` and `atlas-model.json` |
| `output/local-llm/` and `output/models/local-llm*/` | Local training log, adapter, merged checkpoint and ONNX exports for quote selection. These are separate from the `my-model` search adapter. |
| `atlas-runtime.json` in each new Qwen selector export | Precision and SHA-256 hashes of `genai_config.json`, `model.onnx`, `model.onnx.data`, `tokenizer.json` and, when present, `atlas-adapter.json`. [Validation](../rag_agent/llm/evaluate.py) checks the recorded hashes. For older exports without a record it computes hashes and reports unknown precision. |
| `output/reranker-tuning/` and `output/models/bge-reranker-atlas/` | Local training pairs, validation summaries, conversion artifacts and the experimental cross-encoder. |
| `output/qa/test-v2-report.json` and `output/qa/guide.json` | Default [independent QA report](WORKFLOW.md#read-the-independent-qa-report) and the separate path specified in the guide-only example. Reports contain stale labels, skipped questions and answer excerpts. |
| `output/runs/` and `output/adaptive/` | Versioned neural and routing candidates, exam results and separate `selection.json` files tracking active and previous versions |
| `output/retrieval-check/` and `output/gemini-tuning/` | Isolated candidate weights and report, or tuning JSONL and statistics. Tuning files can contain original passages. |
| `output/` reports | `ranking-metrics.json`, `my-model-report.json`, `rag-eval-report.json` and `stress.json`. Answer failures may include questions, source names and answer excerpts. |
| `%LOCALAPPDATA%\AtlasRAG\pc-search.sqlite3` | Private Windows path catalog, file signatures, readability flags and searchable FTS terms. The one-use `pc-search.ticket` lives beside the database. |
| Browser and process memory | Browser tab search preference in `sessionStorage`, PC authorization in page memory, server request tokens and a rolling metrics window. Restarting the server invalidates its request tokens. |
| Guard cache | The server retains up to 8,192 recent text checks in process memory, including the input strings. Removing a document does not flush this cache. Restarting the server clears it. |
| Browser Cache Storage | The [service worker](#browser-caching) stores the home page, manifest, icons, script and styles. It leaves API responses, document previews and chat history out of this cache. |

Deleting an upload does not rewrite saved conversations or previously generated reports. Clearing a chat also removes its reviews. Notes, practice progress, models and the PC index have separate lifetimes. [The ignore rules](../.gitignore) distinguish generated and local material from bundled examples.

## Training and evaluation

The [workflow guide](WORKFLOW.md#evaluate-and-train) explains which commands can change active models. These files implement the separate training paths.

| Entry point or module | Responsibility |
| --- | --- |
| [check_chat.py](../check_chat.py) and [check_retrieval.py](../check_retrieval.py) | Reasoning fixture checks and a separate adapter challenge using [test fixtures](../tests/fixtures/). |
| [finetune.py](../finetune.py) and [ranking/finetuning.py](../rag_agent/ranking/finetuning.py) | Group questions, locate answer chunks, fit a question projection, estimate a similarity cutoff from validation folds and compare each option with the reference before installation. [glossary_queries.json](../rag_agent/ranking/glossary_queries.json) adds bundled paraphrases. |
| [ranking/splits.py](../rag_agent/ranking/splits.py) | Normalizes formatting variants and groups entries connected by shared questions or aliases. `independent_questions` reads both reserved question sets when present so the reranker and quote-selection data builders can reject overlaps. |
| [finetune_llm.py](../finetune_llm.py) | Fits a LoRA adapter for Qwen3-0.6B quote selection. Keeps the best validation epoch, checks the adapter and merges it with the base. Fitting, merging and ONNX conversion use separate processes in the training environment. |
| [llm/evaluate.py](../rag_agent/llm/evaluate.py) | Checks validation array format, exact targets, verbatim quotes, runtime evidence acceptance, refusals and latency. `--rotate` tests the same prompts after moving each first passage to the end and updating the reference positions. |
| [llm/ordering.py](../rag_agent/llm/ordering.py) | Varies the order of candidate passages during the optional position trial. Updates every target index so the quote still names the same passage. |
| [finetune_reranker.py](../finetune_reranker.py) and [ranking/reranker_tuning.py](../rag_agent/ranking/reranker_tuning.py) | Create labeled passage and sentence pairs, train a LoRA cross-encoder, convert the best checkpoint to INT8, fit its threshold on validation data and compare it with the downloaded model. |
| [evaluate.py](../evaluate.py) and [ranking/evaluation.py](../rag_agent/ranking/evaluation.py) | Compute retrieval, answer and refusal metrics, latency and failure reports. When a reply includes both evidence and a refusal, the parser skips explicit refusals and checks the remaining citations. |
| [ranking/stats.py](../rag_agent/ranking/stats.py) | Computes rate intervals, paired tests, grouped bootstrap estimates, sample sizes and calibration measures. Compare systems on identical questions and in the same order. |
| [qa_check.py](../qa_check.py) | Checks evidence against each required entry offline. Saves diagnostics and returns 1 on a question execution error or an entirely stale set. Incorrect answers alone leave the exit code at 0. |
| [test-v2.json](../evals/test-v2.json), [test-v2-exposed.json](../evals/test-v2-exposed.json) and [guide-questions.json](../evals/guide-questions.json) | The library regression set contains 56 answerable and 15 unsupported questions. The exclusions file records 26 items seen during rule development. The [blind guide test](WORKFLOW.md#read-the-independent-qa-report) contains 24 answerable and 16 unsupported questions. |
| [ranking/attribute_negatives.json](../rag_agent/ranking/attribute_negatives.json) | Development examples for checking whether a source states the requested fact. Some overlap with the library regression set. Excluded from the reported calibrations and model fitting. |
| [train_guard.py](../train_guard.py) and [security/redteam.py](../rag_agent/security/redteam.py) | Train the local text detector using development data and evaluate the evidence checks with temporary libraries. The [development](../evals/security/dev.json) and [test](../evals/security/test.json) fixtures are separate. |
| [calibrate_cross_encoder.py](../calibrate_cross_encoder.py) | Estimates a sentence cutoff on correctly attributed training sentences and a separate negative set, including [32 bilingual practice questions](../rag_agent/ranking/calibration_questions.json) supplied by Claude. `--report` saves a trial threshold. |
| [make_gemini_tuning_data.py](../make_gemini_tuning_data.py) and [ranking/gemini_tuning.py](../rag_agent/ranking/gemini_tuning.py) | Build separate training and validation indexes before retrieval. Exclude withheld answers and likely secrets, construct one- and two-part targets and optionally vary passage order. [selector_questions.json](../rag_agent/ranking/selector_questions.json) adds 40 optional English and Vietnamese unsupported requests for the bundled guides. |
| [tune_gemini.py](../tune_gemini.py) | Submit or check a Google Vertex AI job using existing Cloud Storage files. |
| [train.py](../train.py) and [ranking/training.py](../rag_agent/ranking/training.py) | Validate the linear ranking dataset and group splits, fit weights and compare held-out retrieval across methods. |
| [ranking/ranking_math.py](../rag_agent/ranking/ranking_math.py) and [ranking/ranker.py](../rag_agent/ranking/ranker.py) | BM25, cosine similarity, softmax loss, gradients, numeric weight validation and atomic JSON writes. |
| [ranking/benchmark_data.py](../rag_agent/ranking/benchmark_data.py) | Reads the separate [bilingual benchmark](../ranking_models/benchmark.json) and keeps related question groups within one split. |
| [lab.py](../lab.py) and [ranking/experiments.py](../rag_agent/ranking/experiments.py) | Add eligible approved examples when requested, compare methods, train candidates and run held-out exams. |
| [ranking/learning.py](../rag_agent/ranking/learning.py) | Learns pairwise ranking with hard negatives and a separate model estimating whether evidence exists. |
| [ranking/neural.py](../rag_agent/ranking/neural.py) | Validates checkpoint versions and thresholds, handles promotion and rollback, and exposes `EnhancedStore` and the benchmark summary. |
| [lab3.py](../lab3.py), [ranking/adaptive.py](../rag_agent/ranking/adaptive.py) and [ranking/transformer.py](../rag_agent/ranking/transformer.py) | Train and calibrate a small Transformer that estimates success for graph, neural and combined retrieval. Examine, select and restore research routing policies. |

[ranking_models](../ranking_models/) holds the fictional [linear training dataset](../ranking_models/atlas.json), [sample passages](../ranking_models/fixtures/), benchmark, [linear weights](../ranking_models/ranker.json), [neural checkpoint](../ranking_models/neural.json), [neural metrics](../ranking_models/neural-metrics.json) and [adaptive policy](../ranking_models/adaptive.json). The optional experiments use these separately from the conversation library. [Legacy game guides](../game_guides/) are outside the default document root and have no dedicated chat mode.

## Tests

Install [requirements-test.txt](../requirements-test.txt) for the application, Starlette test client and Google SDK types used by mocked Vertex tests. Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -q` from the repository root. The optional encoder integration tests can be skipped when model files are absent. [tests/__init__.py](../tests/__init__.py) normally disables the real cross-encoder so unit tests can supply their own scores.

Run `node --test tests/web/preview.test.js tests/web/stream.test.js` for the browser [preview](../tests/web/preview.test.js) and [stream reader](../tests/web/stream.test.js) checks. If a restricted environment reports `spawn EPERM`, recent Node versions can run both files in the current process with `--test-isolation=none` immediately after `--test`.

| Suite | Coverage |
| --- | --- |
| [assistant](../tests/assistant/) | [Chat routing](../tests/assistant/test_chat_routing.py), [CLI prompt checks](../tests/assistant/test_cli_model.py), Gemini requests, [multipart answers](../tests/assistant/test_multipart.py), research and reasoning checks |
| [retrieval](../tests/retrieval/) | Source extraction, entry boundaries, knowledge sync, PC search, embeddings, reranking and [attribute checks](../tests/retrieval/test_evidence.py) |
| [ranking](../tests/ranking/) | Ranking math, training, split isolation, answer labels, evaluation, adaptation, tuning data and [QA report and exit code checks](../tests/ranking/test_qa_check.py) |
| [security](../tests/security/test_guard.py) | Screening of credentials and embedded instructions, normalization and detector behavior |
| [tools](../tests/tools/) | [Arithmetic precision and input formats](../tests/tools/test_calculator_precision.py), time series, scenarios and tutoring |
| [web](../tests/web/) and [test_release.py](../tests/test_release.py) | Feedback, [PC sessions, sign-in limits and response headers](../tests/web/test_security.py), [warm-up, streaming and interface caching](../tests/web/test_app_shell.py), workload checks, checkpoint validation and rollback |

[Back to the component list](#atlas-component-reference) · [Workflow guide](WORKFLOW.md) · [Project README](../README.md)
