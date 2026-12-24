# Atlas

**Ask a question, open the citation and check the answer against its source.** Atlas combines a searchable reference collection with a game guide assistant. The personal app also searches your own documents and supports optional Gemini, Telegram and Redis integrations.

[Open Atlas](https://atlas-rag-play.vercel.app) · [Explore the repository](docs/REPOSITORY.md) · [Source provenance](public_sources/README.md) · [Personal setup](docs/PERSONAL_ATLAS.md)

## Try it online

| Ask Atlas | What to check |
| --- | --- |
| What is machine learning? | Open the quoted introduction and its exact English Wikipedia revision. |
| What is the capital of France? | The citation opens the Wikidata item for Paris. |
| How do I craft a torch? | Atlas asks which game. Choose Minecraft or Terraria to see the correct recipe. |
| How do I make a bed in Terraria? | The Terraria guide has no such recipe. Atlas should decline. |

The [public library](https://atlas-rag-play.vercel.app/api/library) contains **6,937 short Wikidata descriptions** and **188 English Wikipedia introductory excerpts**. The four game guides cover Minecraft, Stardew Valley, Terraria and the fictional game Emberfall. These 7,129 entries include multiple sources about some of the same subjects. The reference collection contains no full Wikipedia articles.

Use **Library** to search by keyword or filter by topic. Ask for a subject by name or item ID for a precise citation. The public server uses an offline snapshot and makes no Gemini or live search requests. It receives the question, selected scope and up to three recent turns. Keep personal information out of the public chat.

## How the document agent works

```mermaid
flowchart TD
    Q["Question in the browser"] --> API["FastAPI · POST /api/ask"]
    API --> G{"Validate input and choose a source"}
    G -->|Reference| R["Look up a subject, item ID or supported capital relationship"]
    R --> V{"Does the evidence answer the question?"}
    G -->|Game| P["LangGraph plans up to four parts"]
    P --> S["Search short statements and read their parent passages"]
    S --> D{"Relevant evidence?"}
    D -->|Weak match and budget left| T["Rewrite the query"]
    T --> S
    D -->|Candidate| V
    D -->|No match| N["Ask for clarification or decline"]
    V -->|Yes| A["Quote the source and attach a citation"]
    V -->|No| N
```

The game agent decides whether to clarify, search again, quote or stop. Reference lookup uses a narrower set of checks. It favors a matching article excerpt and can retrieve a specific short description by ID. Personal **My files** has its own document agent. [Read about the retrieval techniques and their limits](docs/RAG_TECHNIQUES.md).

## System architecture

| Layer | Atlas implementation |
| --- | --- |
| Ingestion | [Public importers](rag_agent/ingestion/) collect licensed text, dates, item URLs and hashes. The [personal importer](rag_agent/retrieval/knowledge.py) refreshes the local Wikidata topics separately. |
| Storage and search | [Reference lookup](rag_agent/retrieval/reference.py) indexes public records. [Game retrieval](rag_agent/retrieval/hierarchy.py) connects short search results to their original text. Personal uploads stay in local SQLite. |
| Agent and evidence | [LangGraph](rag_agent/assistant/agent.py) coordinates document searches. [Grading](rag_agent/assistant/grading.py) checks relevance and [verification](rag_agent/retrieval/evidence.py) checks quotations. |
| Clients | The [public browser](deploy/play/) calls [public FastAPI](deploy/online.py). The [personal browser](rag_agent/web/) and [owner-only Telegram bot](rag_agent/integrations/telegram.py) call the local server. |
| Models and cache | Public games use TF-IDF. Personal Atlas offers local embeddings, optional Gemini or Qwen quote selection and an optional [Redis cache](rag_agent/integrations/cache.py). |

### Architecture diagrams

These supplied reference diagrams show the design ideas behind the system. The [repository map](docs/REPOSITORY.md) identifies the components Atlas runs today. The research-paper example includes Airflow, OpenSearch, PostgreSQL, Ollama and Langfuse. Those services are outside the public Atlas deployment.

**1. Retrieval and query rewriting**

Follow the loop from the guardrail through retrieval, grading and a possible rewrite.

![LangGraph retrieval loop with guardrail, tool retrieval, grading and query rewrite](docs/diagrams/langgraph-mermaid.png)

**2. Ingestion and retrieval**

The animation follows a paper from ingestion through indexing, retrieval and answer generation. Atlas imports a reviewed public snapshot before serving queries.

![Animated reference architecture for document ingestion, indexing, retrieval and evaluation](docs/diagrams/rag-architecture.gif)

**3. Telegram and the agent layer**

The example connects a messaging client, API, cache and search tools. In Atlas, Telegram and Redis are optional features of the personal server. See the [course project](https://github.com/jamwithai/production-agentic-rag-course) for the broader architecture.

![Reference architecture connecting Telegram, Redis, FastAPI and an agentic retrieval pipeline](docs/diagrams/telegram-agentic-ai.png)

## Start on Windows

From the project root, create a Python environment for a fresh checkout.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Run the public library locally** with no API key.

```powershell
.\.venv\Scripts\python.exe -m uvicorn deploy.online:app --host 127.0.0.1 --port 8766
```

Open [the local reference app](http://127.0.0.1:8766/). The checked-in snapshots supply the same references as the online release.

**Run personal Atlas** in a separate terminal.

```powershell
.\.venv\Scripts\python.exe serve.py
```

Open [personal Atlas](http://127.0.0.1:8765/), choose **My files** and ask `/reference What is Jupiter?`. This explicit command searches the public snapshot offline. Ordinary questions use your personal collection. To search a specific file, try `/find file="guide.md" :: What is the access code?` after adding that file.

### Try a game walkthrough

In the public app, select **Emberfall** and ask “What is the Tidegate access code?” Open the citation to check the exact line. To repeat the exercise in personal Atlas, add the [Emberfall guide](examples/emberfall.md) to **My files** first.

### Telegram and Redis

Follow [the integration guide](docs/TELEGRAM.md) to configure an owner-only bot and optional cache. With the bot in `/files` mode, send `/reference What is Jupiter?`. Telegram receives your message and the answer. Keep credentials in an ignored local environment file.

### Terminal and tests

```powershell
.\.venv\Scripts\python.exe main.py --stage offline --source local --question "/reference What is Jupiter?"
.\.venv\Scripts\python.exe -m deploy.evaluate_guides
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
node --test tests/web/preview.test.js tests/web/stream.test.js
```

If the public snapshot is missing, restore both JSONL files from [public_sources](public_sources/). If a search finds no evidence, check the selected topic and search the library for the subject. For optional models, troubleshooting and private PC search, see the [personal manual](docs/PERSONAL_ATLAS.md).

## More documentation

[API and module reference](docs/COMPONENTS.md) · [Personal agent walkthrough](docs/WORKFLOW.md) · [Training results](docs/TRAINING_RESULTS.md) · [Source collection and licensing](public_sources/README.md) · [Public deployment](deploy/PUBLIC.md) · [Space demo](deploy/DEPLOY.md)
