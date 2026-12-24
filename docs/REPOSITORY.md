# Atlas developer map

Start with the application that received the question. The public site and personal Atlas each define their own `POST /api/ask` route.

| Application | Entry point | Where the answer comes from |
| --- | --- | --- |
| Public Atlas | [Web client](../deploy/play/) → [FastAPI service](../deploy/online.py) | Packaged public sources. The browser sends the selected game or topic and up to three recent turns for follow-ups. |
| Personal Atlas | [serve.py](../serve.py) → [web/server.py](../rag_agent/web/server.py) | **My files** searches the local library. **LangChain** fetches five configured guides. **Chat** uses Gemini for general conversation and returns no document citations. |
| Read-only Space demo | [web/demo.py](../rag_agent/web/demo.py) | A fixed selection of public files with temporary visitor sessions. Uploads and PC search are disabled. |
| Atlas AI Cloud pilot | [cloud.py](../cloud.py) → [atlas_cloud/app.py](../atlas_cloud/app.py) | The authenticated user’s selected knowledge base. This service has its own database, [API](CLOUD_API.md) and [deployment guide](../deploy/cloud/README.md). |

## Follow a game question

Ask **“How do I craft torches?”** on the public site with **All sources** selected. Atlas asks which game you mean. Answer **“Terraria”** and check that the recipe cites Terraria. [The API test](../tests/web/test_public_atlas.py) covers both turns.

```mermaid
flowchart TD
    Q[Question and recent turns] --> S{Game clear?}
    S -->|Ambiguous recipe| A[Ask which game]
    A --> Q
    S -->|Yes| R[Search the selected guide]
    R --> P[Read and rank the original passages]
    P --> G{Evidence supports the question?}
    G -->|Weak match and retries left| R
    G -->|Yes| V[Verify the quote and cite the guide]
    G -->|No match after retries| N[Explain that evidence is missing]
```

## Where to change behavior

| Task | Start here |
| --- | --- |
| Ingest public sources | [public_bundle.py](../deploy/public_bundle.py) packages [game guides](../game_guides/) and [Emberfall](../examples/emberfall.md) from Git. The [Wikidata](../rag_agent/ingestion/wikidata.py) and [Wikipedia](../rag_agent/ingestion/wikipedia.py) importers supply [licensed references](../public_sources/) to the [public index](../rag_agent/retrieval/reference.py). Personal **My files** can query the same data with `/reference`. |
| Read personal files | [Library](../rag_agent/retrieval/library.py) reads folder documents and SQLite uploads. [sources.py](../rag_agent/retrieval/sources.py) converts structured files into searchable text. [facets.py](../rag_agent/retrieval/facets.py) handles `/find`, including whole-row CSV lookups. [knowledge.py](../rag_agent/retrieval/knowledge.py) refreshes the personal Wikidata collection separately. |
| Build the index | [indexing.py](../rag_agent/retrieval/indexing.py) splits documents. [context.py](../rag_agent/retrieval/context.py) preserves headings. [hierarchy.py](../rag_agent/retrieval/hierarchy.py) maps short search results back to the original passages that can be quoted. |
| Rank results | [search.py](../rag_agent/retrieval/search.py) implements local search. [ranking/](../rag_agent/ranking/) contains scoring and training code. [reranking.py](../rag_agent/retrieval/reranking.py) reorders candidates before grading. |
| Decide what to do next | [chat.py](../rag_agent/assistant/chat.py) routes personal requests. [agent.py](../rag_agent/assistant/agent.py) runs the LangGraph workflow. [grading.py](../rag_agent/assistant/grading.py) checks the subject and requested fact before retrying or selecting quotes. |
| Run a tool | [commands.py](../rag_agent/assistant/commands.py) routes research and analysis requests. [tools/](../rag_agent/tools/) contains the calculator, forecasting and tutoring logic. |
| Check the answer | [security/](../rag_agent/security/) screens retrieved text. [evidence.py](../rag_agent/retrieval/evidence.py) verifies complete quotes. [coordinator.py](../rag_agent/assistant/coordinator.py) attaches source names, reports conflicts or declines unsupported questions. |

## Clients and integrations

- The [personal browser](../rag_agent/web/static/) streams progress from `/api/ask/stream`. [main.py](../main.py) calls the router directly in interactive mode. [open_pc.py](../open_pc.py) unlocks [PC search](../rag_agent/retrieval/pc.py), which uses its own local index.
- The [Telegram bot](../rag_agent/integrations/telegram.py) polls for the owner’s private messages and calls the personal API. The optional [Redis cache](../rag_agent/integrations/cache.py) stores quote positions that Atlas checks against current passages. See [integration setup](TELEGRAM.md).
- The [public client](../deploy/play/app.js) requests reference topics through `GET /api/library`. If the API is unavailable, [browser search](../deploy/play/retrieval.js) handles game guides only.

## Root scripts, models and evaluation

[Requirements](../requirements.txt) cover the core runtime. For personal document answers, [gemini.py](../rag_agent/assistant/gemini.py) selects local extraction, [local Qwen](../rag_agent/llm/local.py) or Gemini. With Gemini enabled, the question and selected passages can leave the machine.

| Goal | Files |
| --- | --- |
| Measure answer quality | [evaluate.py](../evaluate.py) measures retrieval, answers and latency. [qa_check.py](../qa_check.py) uses independent questions from [evals/](../evals/). Keep these outside the search index and training data. |
| Check a specific failure | [check_chat.py](../check_chat.py) validates reasoning examples. [check_retrieval.py](../check_retrieval.py) trains and evaluates a separate search candidate. |
| Train search models | [download_model.py](../download_model.py) fetches pinned assets. [train.py](../train.py) and [finetune.py](../finetune.py) train weights or adapters. [lab.py](../lab.py) launches the [ranking lab](../rag_agent/ranking/lab.py). It and [lab3.py](../lab3.py) run experiments. |
| Tune ranking and filtering | [finetune_reranker.py](../finetune_reranker.py) trains the reranker. [calibrate_cross_encoder.py](../calibrate_cross_encoder.py) sets its acceptance threshold. [train_guard.py](../train_guard.py) starts the [security trainer](../rag_agent/security/train_guard.py). |
| Tune a quote selector | [finetune_llm.py](../finetune_llm.py) trains Qwen locally. [make_gemini_tuning_data.py](../make_gemini_tuning_data.py) prepares examples locally. [tune_gemini.py](../tune_gemini.py) can start a paid Vertex AI job. |

See [model workflows](WORKFLOW.md) and [measured results](TRAINING_RESULTS.md) before changing installed weights. Use separate training environments for [Qwen](../requirements-llm.txt) and [reranking](../requirements-reranker.txt).

## Run focused checks

After [Windows setup](../README.md), run these from the repository root in PowerShell. The [test folders](../tests/) mirror the application modules. These checks use synthetic examples and bundled guides.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-test.txt
& $python -m unittest tests.retrieval.test_evidence tests.ranking.test_ranking_math -q
& $python -m unittest tests.assistant.test_retrieval_techniques tests.web.test_public_atlas -q
& $python -m deploy.evaluate_guides
```

[Guide evaluation](../deploy/evaluate_guides.py) scores exact answers with citations and checks whether Atlas declines unsupported questions. For the personal browser, run `node --test tests/web/preview.test.js tests/web/stream.test.js` with Node.js.

For deployment changes, check the relevant packager. The [public site build](../deploy/public_bundle.py), [Space bundle](../deploy/build_bundle.py) and [cloud image context](../deploy/cloud/stage.py) select different files. The [manual verification workflow](../.github/workflows/cloud.yml) runs tests and checks the cloud build without publishing it.
