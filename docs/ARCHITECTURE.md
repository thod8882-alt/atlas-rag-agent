# Atlas AI Cloud architecture

Atlas runs two independent applications. Personal Atlas keeps the existing library and assistant on port 8765. Atlas AI Cloud runs on port 8787 with separate identities, storage and dashboards. A fresh cloud installation can answer local document questions on a CPU without any model download, provider account or payment credentials.

## Follow a request

A customer uploads a source, selects a knowledge base and asks a question. The server derives organisation, role and user from a session or service credential. Browser requests never choose a tenant identifier for retrieval. A single FastAPI worker coordinates inference. SQLite transactions are short and never span a model call.

1. Authenticate, verify browser writes and enforce request, body and traffic limits. Reserve one of two inference slots and check monthly quota including other in-flight work for this organisation.
2. Load the active organisation, agent and knowledge base. A previous chat must belong to the same identity and organisation. The server uses up to six previous turns to resolve follow-ups.
3. Read only this knowledge base’s text. Split with LangChain and rank up to twelve chunks in a fresh index. Retain complete pieces of evidence within a configurable 500–8,000 character budget. The default is 4,000. The tokenizer can count a different number of tokens for each language.
4. Execute the selected workflow. A research answer can use arithmetic or quote selection. Summaries retain up to three supported excerpts. Comparisons require two distinct files. There is no arbitrary code, shell, browsing, delegated agent or file system tool in the cloud workflows.
5. Revalidate the session or service key, organisation, source snapshot, conversation and quota. Commit the turn and usage event together. Send the answer with source names, request ID, provider, elapsed time and refusal or fallback indicators.
6. Release reserved capacity on every exit. A busy service returns HTTP 429. A failed inference can record a failed attempt without a usage charge. A retry starts a new request, so clients should check for a saved answer after a lost connection.

## Component map

| Boundary | Implementation | Responsibility |
| --- | --- | --- |
| Entry | `cloud.py`, `atlas_cloud/app.py` | Local server, schema setup, owner creation, backup commands, health, validation and structured request logs |
| Authentication | `atlas_cloud/auth.py` | Identity, passwords, service credentials, session revocation, CSRF and traffic limits |
| Tenant state | `atlas_cloud/db.py`, `workspace.py` | Schema, transaction guard, organisations, users, settings, key lifecycle, exports, audit and deletion |
| Knowledge | `documents.py`, `files.py`, `pdf_reader.py` | Multipart upload, scanner, extraction, knowledge bases, agents, chats and in-flight quota reservations |
| Intelligence | `inference.py`, `providers.py` | Scoped retrieval, fixed workflows, model selection, evidence verification and fallback |
| Shared AI code | `rag_agent/assistant/`, `retrieval/`, `llm/`, `tools/calculator.py` | Follow-ups, decomposition, chunks, embeddings, quote checks, optional ONNX selector and arithmetic |
| Infrastructure | `compute.py`, `deploy/cloud/heartbeat.py` | Inventory, telemetry, desired models, admission, reservations, drain and recovery |
| Accounting | `economics.py`, `finance.py` | Subscription terms, credits, usage, costs, forecasts and owner reports |
| Interfaces | `atlas_cloud/static/` | Same-origin HTML, CSS and JavaScript for the platform owner and customer workspace |
| Operations | `backup.py`, `deploy/cloud/`, `.github/workflows/cloud.yml` | Snapshots, staged builds, service configuration, smoke tests and manual verification workflow |
| Measurement | `benchmark.py`, `generation_benchmark.py`, `evals/cloud-pilot.json`, `tests/cloud/` | CPU retrieval and answer checks, optional local generation timing, API and browser regression tests |

Short module names in this table are relative to `atlas_cloud/`. Personal Atlas has a separate [workflow](../docs/WORKFLOW.md) and [component inventory](../docs/COMPONENTS.md). Its local PC search, personal memory, chat database and public demo routes are outside the cloud application.

## Access and data ownership

| Principal | Allowed scope |
| --- | --- |
| Platform owner | Provision or suspend organisations. Manage contracts, credits, compute inventory and planning. Review aggregate usage and alerts. No customer document or conversation route. |
| Organisation administrator | Configure the organisation’s model and evidence budget. Manage teammates, API credentials and shared content. Download a full organisation export or confirm deletion. |
| Member | Ask questions, manage personal chats, create and delete shared documents and agents, view billing and usage. |
| Service key | List organisation document metadata and ask questions. Chats have a key-specific identity. A key cannot manage users, settings or credentials. |
| Node credential | Update telemetry for that one worker. Rotation invalidates its old token. It has no access to customer APIs. |

**Tell customers about exports.** Each user’s interactive history is private to that identity. A full administrator export includes all organisation chats, text, contact details, usage and audit records. It excludes password hashes and secret tokens. Knowledge bases separate retrieval within an organisation. They do not create different member permissions. Members can delete shared content. Restrict membership accordingly.

The pilot stores extracted document text in the cloud database. Original upload bytes are discarded after processing. Source names are unique per organisation and knowledge base. SQL predicates and composite keys bind related records. Cloud requests bypass the shared safety cache for raw input. A new per-request search index prevents a second organisation from retrieving a previous index. The shared runtime can reuse model weights.

Organisation deletion requires its exact name and the current administrator password. Cascades remove tenant state from the active database, including financial and audit history. Previously exported files, historical snapshots and data already sent to approved providers have independent lifecycles. Define retention and recovery policies before handling regulated data.

## Model routing and tools

The default `auto` route tries a supported local quote first. Where evidence is ambiguous and a local Qwen runtime is ready, the model can select from up to five passages per part. A selected quote must exist in its credited passage. A valid empty selection declines the question. Malformed output and provider failures can fall back to extraction. A real quotation can still be irrelevant.

| Choice | Requirements and limitations |
| --- | --- |
| `extractive` | Local TF-IDF and sentence selection. No generative tokens or inference service. |
| `reranker` | Optional BGE cross-encoder. Scores complete sentences from up to four retrieved passages using the existing controller and cutoff. Missing or invalid custom calibration causes a refusal. |
| `local-qwen` | Optional verified Qwen3-0.6B INT4 export and ONNX Runtime GenAI packages. Structured output contains a part, passage index and literal quote. |
| BGE-M3 retrieval | Optional local embedding assets and dependencies. Set `ATLAS_CLOUD_EMBEDDING=bge-m3` in the cloud process after verification. |
| Ollama, vLLM or Hugging Face | Explicitly configured loopback model services. A separate runtime can use an NVIDIA GPU. The service operator controls device placement. |
| External | Requires explicit operator configuration, egress opt-in and organisation approval. A selected question and passages can leave the host. Keep disabled until approved. |

The installed DeepAgents package provides a separate framework. The personal application uses a bounded Python coordinator and LangChain documents and stores. Atlas preserves those components. Connecting a [DeepAgents graph](https://docs.langchain.com/oss/python/deepagents/overview) to tenant data requires a reviewed backend, separate state per tenant and explicit tool capabilities. No unrestricted graph is exposed.

## Infrastructure and scheduling

The owner can register simulated, local, rented and privately owned nodes. Each real node reports actual model readiness and available measurements. Inventory tracks GPU type and count, VRAM, utilisation, processor load, RAM, temperature, power, latency, disk, active work, queue depth and uptime. Missing measurements remain unknown. Simulated values are labelled and run in a separate pool.

A node must report an approved model and usable capacity. The scheduler considers priority, free slots, load, health and requested VRAM. Reports expire after 90 seconds. A draining node finishes current allocations and rejects new work. A revoked credential cannot send new reports. Model changes update intended allocation. Operators install weights on a worker separately.

**Reservations account for capacity only.** No tenant prompt is dispatched to a remote node by the scheduler. The model service adapters are independent. Connect a real worker through private authenticated networking only after exercising cancellation, expiry, data handling and recovery. The [compute guide](../docs/COMPUTE.md) describes the endpoints and local telemetry reporter.

## Revenue and infrastructure choices

The customer dashboard shows the subscription, metered activity and available credits. The owner sees configured recurring revenue, organisation totals, usage, available cost inputs, incidents and capacity. Configured monthly amounts are hypotheses. The application cannot collect money.

| Vietnam pilot tier | Monthly assumption | Included successful requests | Storage cap |
| --- | --- | --- | --- |
| Starter | 299,000 VND | 1,000 | 100 MiB |
| Professional | 999,000 VND | 10,000 | 1 GiB |
| Business | 2,999,000 VND | 100,000 | 5 GiB |
| Enterprise | Custom | 500,000 by default | 10 GiB by default |

Subscriptions preserve a snapshot of rates and limits. The server generates usage IDs and records successful requests, token counts or estimates, uploaded and deleted bytes, elapsed time and compute measurements when available. Estimated tokens incur no token charge. Credits are accounting entries. Billing data and simulated node metrics have separate sources. Model performance groups completed replies in retained chats by the recorded final route. Deleting a chat removes it from that view. Lifetime request counts come from the ledger.

The [financial model](../docs/ECONOMICS.md) compares external APIs, rented GPUs, private servers, colocation and a data centre across three demand assumptions. Change electricity, cooling, capacity, hardware life, maintenance, acquisition cost and demand before using projections. Compare operating profit, break-even utilisation, cash flow and payback using measured demand and quotes. An unavailable value means there is insufficient data.

## Scaling decisions

Keep one process and a local database while evaluating the pilot. The rate limits and in-flight reservations are process-local. A shared network drive, multiple workers or replicas would invalidate assumptions in this design.

1. When rebuilding a knowledge base dominates latency, add incremental indexing with organisation and knowledge-base keys. Exercise concurrent updates, deletes and full reindexing against the leakage tests.
2. Before horizontal scaling, migrate to PostgreSQL and pgvector with composite constraints and row-level policies. Shadow-read both stores, compare tenant counts and retrieval results, rehearse a restore and preserve a rollback point.
3. Move rate limits and reservations into shared transactional state. Use Redis only where distributed coordination is needed. Namespace cache entries and invalidate on every source, permission or model change.
4. Add encrypted object storage if originals must be retained. Authorise every read and delete, including background processing, exports and backups.
5. Evaluate a managed scheduler or Kubernetes after observed demand exceeds what a single node and a supervised queue can serve. Follow the [commercial roadmap](../docs/ROADMAP.md) before any capital purchase.
