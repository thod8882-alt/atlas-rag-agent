# Personal Atlas

[Setup](#start-on-windows) · [Architecture](#system-architecture) · [Telegram and Redis](#telegram-and-redis) · [Agent workflow](#how-the-document-agent-works) · [Components and integrations](#components-and-integrations) · [AI models](#ai-models-and-search-methods) · [Game example](#try-a-game-walkthrough) · [Privacy](#privacy)

Use **Chat** for general conversation. **My files** and **LangChain** use agentic retrieval-augmented generation (RAG) to search documents, check the evidence and cite the passages that answer your question. Ask in English or Vietnamese. Switching modes starts a new conversation and keeps the previous chat in the sidebar.

**Project guide** · [Trace a question through Atlas](WORKFLOW.md) · [Find a component, endpoint or setting](COMPONENTS.md) · [Train and check a model locally](WORKFLOW.md#change-a-local-model) · [Review measured results](TRAINING_RESULTS.md)

The packaged copy includes a searchable offline guide at `output/Atlas-Guide.html`. In a source checkout, build it with `.\.venv\Scripts\python.exe -m pip install -r requirements-docs.txt` and `.\.venv\Scripts\python.exe -X utf8 docs/build_guide.py` after the setup below. The **Print guide** button includes the contents page and all four request paths.

| Mode | What it does | Try asking |
| --- | --- | --- |
| **Chat** | Uses Gemini for conversation, explanations, writing and troubleshooting. No files are required. | Explain how Wi-Fi works in simple terms. |
| **My files** | Searches your documents and quotes matching passages with citations. | Which file formats does Atlas support? |
| **LangChain** | Searches the public pages selected in [config.py](../rag_agent/config.py). | How do Deep Agents use subagents? |

## Start on Windows

Use PowerShell in the project directory. For a fresh setup with Python 3.14, run the following commands.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To enable **Chat**, copy [.env.example](../.env.example) to `.env` if the file does not already exist. Set `GEMINI_API_KEY` in your local editor. You can also set `GEMINI_MODEL`. Restart Atlas after changing these settings.

```powershell
.\.venv\Scripts\python.exe serve.py
```

Open [Atlas on this computer](http://127.0.0.1:8765/). Atlas starts in **Chat** when Gemini credentials are configured. Otherwise it opens **My files**. Document search and basic arithmetic work offline. Use Ctrl+C to stop the server.

While the server starts, it loads the search models in the background, and the status shows **Warming up…** until they are ready, so the first answer isn't slow. While Atlas answers, the reply shows what it is doing and for how long. Press **Esc** or the stop button to stop waiting. Atlas still finishes that answer and saves it to the chat. To install Atlas as an app, use your browser's **Install** option (in Edge or Chrome, the icon in the address bar). The installed app opens in its own window. If the server isn't running, it shows the page and keeps trying to reconnect. Only the page itself is cached for offline use, never your questions, answers or documents. When `ATLAS_PASSWORD` is set, the app is not cached at all.

## System architecture

Atlas runs a Python server on your PC. The browser, optional Telegram bot and interactive terminal use the same chat logic. The mode you choose determines which sources Atlas can use and how it answers.

```mermaid
flowchart TD
    Web["Browser or installed app"] --> API["FastAPI on localhost"]
    Phone["Private Telegram chat"] -->|Long polling| Bot["Owner check and bot commands"]
    Bot -->|POST /api/ask| API
    API --> Router["Conversation router"]
    CLI["Interactive terminal"] --> Router
    Router -->|Chat| Chat["Gemini conversation"]
    Router -->|My files or LangChain| Agent["LangGraph document agent"]
    Files["My files · uploads and data folder"] --> Search["Local document index"]
    Guides["LangChain · selected public guides"] --> Search
    Search -->|Selected collection only| Agent
    Agent <-->|Optional quote positions| Redis["Redis cache"]
    Agent --> Check["Check quotes and attach citations"]
    Check --> Save["Save turn in SQLite and return reply"]
    Chat --> Save
```

**My files** searches uploads and files under `data/`. **LangChain** fetches the [configured documentation pages](../rag_agent/config.py) and searches them locally. Each mode has its own conversations. Recognized calculations run locally. [Private Windows drive search](#private-windows-drive-search) has its own controls and index.

## Telegram and Redis

Atlas can answer a private Telegram message through the same FastAPI server as the browser. It uses the [course project's](https://github.com/jamwithai/production-agentic-rag-course) ideas for mobile access and caching. Both integrations are optional.

### Start the private bot

1. Use [BotFather](https://t.me/BotFather) to create a bot. Put the token in `TELEGRAM_BOT_TOKEN` in your local `.env`. Keep it out of Git and chat messages.
2. Start Atlas with `.\.venv\Scripts\python.exe serve.py`. In another PowerShell window, run the first command below. Send the exact one-time command it prints to your bot in a private chat.
3. Confirm the displayed numeric user ID is yours. Set `TELEGRAM_OWNER_ID` in `.env`, then run the second command. Only that account's private chat can request answers.

```powershell
.\.venv\Scripts\python.exe -m rag_agent.integrations.telegram --identify
.\.venv\Scripts\python.exe -m rag_agent.integrations.telegram
```

Send `/start`, then `/files` and “Which file formats does Atlas support?” Send `/trace` to see search counts. Use `/guides` for public LangChain documentation, `/chat` for Gemini, `/new` for a fresh conversation or `/status` for cache activity.

**Privacy.** The bot can quote your personal library. Telegram receives your messages and the answers, including cited text and source names, even when `ANSWER_LLM=off`. The bot polls outbound, so FastAPI stays on localhost. Keep both processes running while you use it.

### Enable Redis for repeat questions

With Docker Compose installed, run these commands from the repository root.

```powershell
docker compose -f compose.redis.yaml up -d --wait
.\.venv\Scripts\python.exe -m pip install -r requirements-redis.txt
```

Set `ATLAS_REDIS_URL=redis://127.0.0.1:6379/0` in `.env` and restart `serve.py`. An existing local Redis server also works. Repeat the same document question after `/new`. If the graded passages match, Atlas checks the saved quote positions against the current text and skips quote selection. The default expiry is five minutes. If Redis is unavailable, Atlas continues without it.

See [setup, privacy and troubleshooting](TELEGRAM.md) for the full flow, cache limits, Windows options and shutdown.

## How the document agent works

Try **My files** with the bundled Atlas guide. Ask “Which file formats does Atlas support?” Open **How Atlas answered** below the reply to follow the search.

```mermaid
flowchart TD
    Q["Question and local chat context"] --> P["Plan up to four tasks"]
    P --> D{"What does this task need?"}
    D -->|More detail| Ask["Ask for clarification"]
    Ask -->|Your next reply| Q
    D -->|Calculation| Math["Calculate locally"]
    D -->|Documents| Search["Find excerpts and open their full passages"]
    Search --> Grade{"Do the passages support the question?"}
    Grade -->|Weak match| Retry["Refine the query if a retry remains"]
    Retry --> Search
    Grade -->|Relevant| Select["Select exact quotes locally or with a model"]
    Select -->|Gemini requests another search| Search
    Select -->|Proposed quotes| Check["Check wording, facts and sources"]
    Grade -->|Conflict or no usable match| Missing["Show disagreement or decline"]
    Check -->|Unsupported| Missing
    Check -->|Verified| Answer["Combine results in question order"]
    Missing --> Answer
    Math --> Answer
```

1. **Plan.** Atlas uses recent turns and a short topic summary to resolve follow-ups. Independent parts of a question can run in parallel.
2. **Retrieve and grade.** Atlas searches short excerpts, then reads the surrounding text. It checks that the passage covers both the subject and the requested fact. Up to four passages per part reach quote selection.
3. **Retry selectively.** A weak result can trigger a new query for just that part. Standard local search combines the revised results with a BM25 keyword search over full passages. Reciprocal rank fusion rewards passages that rank highly in both lists.
4. **Verify and cite.** Atlas checks that each proposed quote appears in its source and meets the requested fact checks. A citation lets you review the original passage. The checks can still miss a paraphrase or accept a near match.

**Limits per turn** · Up to four question parts · Three search rounds per part · Two answer-model calls shared across all parts.

### Try a game walkthrough

Upload the [fictional Emberfall guide](../examples/emberfall.md) in **My files**. Try these messages in order in a new conversation.

| You ask | What to look for |
| --- | --- |
| What is the code? | Atlas asks which location you mean. |
| Tidegate | The answer cites the guide and gives **CORAL-72**. |
| When does it open? | Atlas remembers Tidegate and finds **10:00**. |
| What is the Rivergate access code? | The guide has no Rivergate entry. Atlas should decline after a second search. |

Expand **How Atlas answered** to see search rounds, passages read, weak matches removed, passages kept and model calls. The guide stays outside the default library until you add it.

### Check the workflow offline

To see the steps without sending passages to a provider, run this after setup.

```powershell
.\.venv\Scripts\python.exe -X utf8 main.py --stage offline --source local --embedding local-tfidf --trace --question "Which file formats does Atlas support?"
```

## Components and integrations

| Component | What it connects | Where to look |
| --- | --- | --- |
| Browser and FastAPI | The web app sends a question to `POST /api/ask/stream`. The server sends progress events followed by the complete reply. `POST /api/ask` returns the result in one response. | [Browser](../rag_agent/web/static/app.js) · [Server](../rag_agent/web/server.py) |
| Telegram | A private long-polling client checks the sender and calls the local `/api/ask` route. The bot remembers the current chat across restarts. | [Bot client](../rag_agent/integrations/telegram.py) |
| Redis | Caches verified quote positions for matching single-part questions. The agent still retrieves and grades the current passages. | [Cache](../rag_agent/integrations/cache.py) · [Compose service](../compose.redis.yaml) |
| Document library | `POST /api/documents` imports an upload and refreshes search on the next lookup. SQLite stores extracted uploads, conversations and citations locally. | [Library](../rag_agent/retrieval/library.py) |
| Public knowledge | **LangChain** loads selected guides on demand. Separately, the Wikidata importer refreshes configured topics as Markdown for **My files**. | [Guide loader](../rag_agent/retrieval/indexing.py) · [Wikidata importer](../rag_agent/retrieval/knowledge.py) |
| LangGraph | The agent schedules searches, grades the evidence, handles retries and combines answers. Chat memory lets a short reply resume a paused question. | [Agent](../rag_agent/assistant/agent.py) · [Memory](../rag_agent/assistant/memory.py) |
| Search and ranking | LangChain splitters create searchable excerpts. Atlas maps each hit to its full passage, removes duplicates and ranks candidates. | [Passage index](../rag_agent/retrieval/hierarchy.py) · [Reranking](../rag_agent/retrieval/reranking.py) |
| Evidence checks | Local checks screen text for sensitive values and embedded instructions, grade relevance and verify proposed quotations. | [Guard](../rag_agent/security/guard.py) · [Grader](../rag_agent/assistant/grading.py) · [Quote checks](../rag_agent/retrieval/evidence.py) |
| Answer models | The coordinator sends numbered passages to the configured selector. It checks the returned quotes and adds source names locally. | [Gemini and Vertex AI](../rag_agent/assistant/gemini.py) · [Local Qwen](../rag_agent/llm/local.py) · [Coordinator](../rag_agent/assistant/coordinator.py) |
| Monitoring | `GET /health` reports server health and model warm-up status. `GET /api/metrics` reports activity and model usage. The `quote_cache` counters report hits, misses, writes and errors when enabled. | [Metrics](../rag_agent/web/monitor.py) · [API reference](COMPONENTS.md#http-routes) |

## AI models and search methods

**Search** finds passages. **Reranking** decides which ones to read first. **Quote selection** chooses what to cite. You can change each stage independently in [`.env`](../.env.example) and restart Atlas.

| Job | Model or method | When Atlas uses it |
| --- | --- | --- |
| General conversation | Gemini, default `gemini-3.5-flash-lite` | **Chat** requires Gemini credentials. `GEMINI_MODEL` selects the standard API model. A configured Vertex AI endpoint takes precedence. |
| Keyword retrieval | [TF-IDF or BM25](../rag_agent/retrieval/search.py) | `EMBEDDING_MODEL=local-tfidf` is the default. `local-bm25` is another local option. Both work without downloading model weights. |
| Semantic and hybrid retrieval | Model2Vec `potion-base-8M` | Optional. `local-semantic` finds similar meanings. `local-hybrid` combines those matches with keywords. Trained, advanced and neural ranking also use Model2Vec. |
| Multilingual retrieval | [BGE-M3](../rag_agent/retrieval/bge.py) or a custom adapter | Optional. Use `bge-m3` directly or `my-model` with a trained adapter based on BGE-M3 or Qwen3-Embedding-0.6B. |
| Reranking and grading | [`bge-reranker-v2-m3`](../rag_agent/retrieval/cross_encoder.py) | This optional local model scores a question and passage together. Set `ATLAS_CROSS_ENCODER=false` to use local text rules instead. |
| Document answers | Gemini, tuned Qwen3-0.6B or local extraction | `ANSWER_LLM` controls this stage for **My files** and **LangChain**. See the choices below. |

### Choosing an answer model

| Setting | Behavior | What leaves your PC for quote selection |
| --- | --- | --- |
| `ANSWER_LLM=off` | Atlas selects supporting sentences locally. This is also the fallback when Gemini credentials are absent. | Nothing |
| `ANSWER_LLM=local` | A locally trained Qwen3-0.6B export selects quotes. If unavailable, Atlas uses local extraction. | Nothing |
| `ANSWER_LLM=gemini` | Default when configured. The standard Gemini API can select quotes, request another search or ask for clarification. A tuned Vertex endpoint selects quotes only in this workflow. | The question parts and candidate passages sent to the configured Google service |

These settings apply to document answers. **Chat** uses its own Gemini connection, and **LangChain** needs network access to fetch its guides. See [model installation](#optional-search-models), [all search settings](COMPONENTS.md#search-methods) and [measured results](TRAINING_RESULTS.md).

## Reasoning and search checks

**Chat** requests medium thinking on Gemini 3.5 Flash-Lite, 3.1 Flash-Lite and 3.6 Flash. Set `GEMINI_THINKING_LEVEL=default` in `.env` and restart to use the provider's own setting. Medium can use more tokens and take longer. Document evidence selection has a separate budget. Local training covers search, passage reranking and optional Qwen quote selection. The training runs leave the general Gemini model unchanged.

Run `.\.venv\Scripts\python.exe check_chat.py` to validate the 12 bilingual reasoning fixtures offline. The optional `--live` runs below consume Gemini quota and send synthetic prompts individually without chat history. Live scoring requires an exact match after trimming outer whitespace.

```powershell
.\.venv\Scripts\python.exe check_chat.py --live --effort default
.\.venv\Scripts\python.exe check_chat.py --live --effort medium
```

The retrieval check needs BGE-M3. Install its optional runtime and download the weights once.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-bge.txt
.\.venv\Scripts\python.exe download_model.py --model bge-m3
.\.venv\Scripts\python.exe check_retrieval.py
```

The retrieval check trains a separate BGE-M3 adapter on the five bundled Atlas guides. Claude supplied 48 English and Vietnamese paraphrases for the glossary. Each stays with its original entry when splitting the examples. Challenge entries remain searchable, and their questions and positive labels are withheld from training. The check compares the candidate with BGE-M3 on 12 questions and saves weights and a report under `output/retrieval-check/`. It leaves the active model unchanged.

## Private Windows drive search

Double-click **Open Atlas PC.cmd** in the project folder. It starts Atlas if needed, then opens **Ask this PC** in a tab authorized by your Windows profile. Use the **This PC** sidebar button to reopen the panel in that tab. Closing the panel clears the displayed conversation. Reloading or closing the tab ends its access. Reopen the launcher to get a new tab. The normal localhost page has no access to the PC index.

To enable this on a fresh install, set `ATLAS_PC_DRIVES=C:,D:` in `.env` and restart the server. Only fixed local drives are accepted. Atlas scans at startup and checks for changes five minutes after each scan. Questions use the available index while scanning. Each question is independent. A matching document is reopened before Atlas quotes it. Click a citation to see the matching passage.

- The scanner reads TXT, Markdown, RST, HTML, JSON, CSV, TSV, text-based PDF, DOCX, PPTX and XLSX files up to 5 MiB and 200,000 extracted characters. PDFs are limited to 150 pages. Spreadsheets use stored values. Atlas does not run macros or evaluate formulas.
- Atlas skips hidden and system files, links, offline placeholders, other private Windows profiles, application caches, common dependency folders and likely credential files. Files can also be skipped if locked, encrypted, too large or unreadable. The sensitive-data checks are heuristics, so keep the index private.
- The index uses SQLite full-text search to shortlist documents. When available, BGE-M3 ranks matching passages locally. PC questions, excerpts and answers are separate from Gemini, the Wikidata feed, uploads and saved chats.
- The local index in `%LOCALAPPDATA%\AtlasRAG\pc-search.sqlite3` stores filenames, paths and searchable terms. It is unencrypted. Leave `ATLAS_PC_DRIVES` empty and restart the server to disable PC access. To remove the index, stop Atlas and delete the `pc-search.sqlite3` file and any accompanying `-wal` and `-shm` files from that folder.

## Ask about your files

For the same licensed records as [public Atlas](https://atlas-rag-play.vercel.app), use **My files** and type `/reference What is Jupiter?` or `/reference Q319`. This command searches only the [reference snapshot](../public_sources/). It saves the answer and attribution to this local chat. Personal documents, model selectors and the Redis cache stay out of this lookup.


Open **My files** in the sidebar, add a PDF, DOCX, TXT, Markdown, HTML or JSON file, then choose **Ask about my files**. JSON files can hold FAQs, glossaries or records. [Knowledge source examples](../data/Atlas/knowledge-sources.html) explain each format. The [Atlas folder](../data/Atlas/) contains the help file and sample data.

You can also put files directly in folders under `data/`, for example `data/Projects/notes.md`. Atlas picks up additions, edits and removals on the next library search. Reopen **Library** to refresh the list. Filter by filename or folder name and open a citation to preview the exact relative path. Keep private files outside this folder. The scanner skips names starting with a dot, symbolic links and junctions. A Windows hidden attribute alone does not exclude a document.

Atlas can show up to four verified excerpts per question in **My files** and **LangChain**. Each excerpt names its source. Identical quotes appear once with all supporting filenames. Open any citation to check the context. Try **What are CSV files used for?** to see several sources together. Quotes stay in the original language. When a configured selector fails, Atlas tries local extraction for the unresolved parts. **Chat** answers come from the model and do not carry document citations.

In **My files**, type `/help` for additional commands. Use `/find file="inventory.csv" :: What is the price of Red Torch?` for a local, cited row lookup in a file you supply. CSV uploads are also used for local analysis with `/forecast` and `/simulate`. Use `/tutor` for practice questions.

## Automatic knowledge collection

Atlas downloads short English and Vietnamese descriptions, where available, for the [Wikidata](https://www.wikidata.org/wiki/Wikidata:Data_access) items selected in [knowledge.json](../knowledge.json). The initial selection covers 134 items in 14 topics. This is a curated reference collection. It does not crawl the web or retrain Gemini.

Open **My files** in the sidebar to see the last sync and browse **Knowledge** folders. Select **Ask about my files** and try **What is machine learning?** or **Sao Mộc là hành tinh thứ mấy?**. Each topic preview links to the original Wikidata entries. Wikidata is community-edited and its structured data is available under CC0.

While the server runs, Atlas refreshes the configured Wikidata entries once per minute. Only public item IDs and request options go to Wikidata. If a download takes longer than a minute, Atlas skips missed runs to avoid overlapping downloads. Failed downloads leave the previous files available. Unchanged topic files remain untouched. The selected search method indexes changed content on the next search.

To add a subject, edit the `topics` mapping in `knowledge.json`. Use a `Folder/Topic` key and a list of Wikidata IDs such as `["Q2", "Q405"]`. Set `refresh_minutes` to a whole number of minutes, or `0` to disable background downloads. To fetch immediately, run the command below.

```powershell
.\.venv\Scripts\python.exe -m rag_agent.retrieval.knowledge
```

The generated Markdown and sync state live under `data/Knowledge/` and stay out of Git. Keep custom notes in a separate folder. If a generated file has local edits, the importer stops before replacing it. Removing a topic from the configuration stops updates for that file. Move the file outside `data/` to remove it from search.

## Privacy

- In **Chat**, Gemini receives your question and up to three recent exchanges from that conversation. Each prior message is capped at 4,000 characters. Atlas excludes slash commands, library files and saved notes.
- In **My files** and **LangChain**, the default selector can send the current question and relevant passages to Gemini. Set `ANSWER_LLM=off` for local extraction or `ANSWER_LLM=local` for the optional local Qwen selector. Both settings keep document quote selection on this PC even if **Chat** has a Gemini key. **LangChain** still downloads public guides. Conversation history and notes used to resolve document follow-ups stay local.
- The server listens on localhost. Set `ATLAS_PASSWORD` to require sign-in as `atlas`. Chats and uploads are stored unencrypted in `output/`. Keep that directory, `data/` and `.env` private.

## Terminal and tests

```powershell
.\.venv\Scripts\python.exe main.py --stage check
.\.venv\Scripts\python.exe main.py --stage chat
.\.venv\Scripts\python.exe main.py --stage chat --source local
.\.venv\Scripts\python.exe main.py --stage offline --question "Which file formats does Atlas support?"
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -q
```

The interactive chat shares the browser library. The one-shot offline command reads searchable documents recursively from `data/`. Tests use mocked Gemini responses. Run `node --test tests/web/preview.test.js` to check browser preview behavior with Node.js.

### Evaluate the whole pipeline

[evaluate.py](../evaluate.py) scores retrieval, answer quality and latency using the current FAQ, glossary and record files. The default run stays local and uses the same held-out entry groups as `finetune.py`. Atlas skips a custom adapter when it cannot verify the split. For a nondefault run, pass the same `--seed` and `--holdout` to both commands.

**Before testing a remote selector**, check which files are in the library. `--gemini` sends each question and retrieved passages to Gemini even when `ANSWER_LLM=off` or `local`. Leave out that flag for an offline test.

```powershell
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate.py --all
# Optional remote evaluation with provider usage
.\.venv\Scripts\python.exe evaluate.py --gemini --report output/gemini-evaluation.json
```

| Metric | Meaning |
| --- | --- |
| Hit@1 and Hit@4 | Fraction of questions with the expected passage first or among the first four. |
| Recall@4 | Fraction of all relevant chunks found in the first four. |
| Precision@4 | Relevant chunks divided by four, even if the search returned fewer. |
| Mean reciprocal rank (MRR) | Average reciprocal rank of the first relevant passage. A missing match earns zero. |
| Answered and right source | Fraction with a cited reply and fraction citing the expected file. |
| Expected answer and exact answer | A faithful quote from the expected file covers the reference wording approximately or reproduces the full answer after whitespace normalization. |
| Faithful | Fraction of cited answers whose quotes occur in every source they cite. This checks attribution. A true quote can still be irrelevant. |
| Declined unanswerable | Fraction of 30 unsupported prompts explicitly declined. Errors are recorded separately. |
| p50 and p95 ms | Median and 95th-percentile latency per answerable question. |

`--all` evaluates every structured question and excludes `my-model` from both retrieval and answer checks. `--local-llm` checks the trained quote selector offline on held-out examples. `--gemini` sends questions and matching passages to the configured provider. The default report is `output/rag-eval-report.json`. Use `--report PATH` to keep separate runs and protect the files as private library data.

### Check independent questions offline

Run `.\.venv\Scripts\python.exe -X utf8 qa_check.py` to test the configured search method against a separate set of English and Vietnamese questions. Keep this set out of training, calibration and model selection.

Check `output/qa/test-v2-report.json` for incorrect answers and skipped questions. After scoring, `qa_check.py` saves the report and returns exit code 1 if any question raised an execution error or no questions were usable. **Exit code 0 can still include wrong answers.** See [how to interpret the report](WORKFLOW.md#read-the-independent-qa-report).

## Optional search models

### BGE-M3 multilingual embeddings

Use the [Xenova ONNX export](https://huggingface.co/Xenova/bge-m3) of [BAAI BGE-M3](https://huggingface.co/BAAI/bge-m3) to search local documents and public guides by meaning. The installer checks the tokenizer and INT8 model against pinned SHA-256 hashes. The two files total about 586 MB.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-bge.txt
.\.venv\Scripts\python.exe download_model.py --model bge-m3
.\.venv\Scripts\python.exe main.py --stage offline --embedding bge-m3 --question "Which file formats does Atlas support?"
```

Set `EMBEDDING_MODEL=bge-m3` in `.env` and restart Atlas. Choose **My files** and **BGE-M3 search**. **Chat** continues to use Gemini. To return to keyword search, set `EMBEDDING_MODEL=local-tfidf` and restart.

Atlas runs dense embedding inference on the CPU, with a limit of 512 tokens per passage or query. It normalizes the 1,024 numbers from the first token and compares vectors by cosine similarity. The first search loads the model and indexes your documents. Atlas reuses the stored document vectors until the collection or encoder changes. Embedding runs locally. Document answers can still use Gemini as described above.

### Your own search model

[finetune.py](../finetune.py) trains a search model on your library. It keeps a base model unchanged and learns one 1,024 × 1,024 matrix that moves each question's vector toward the passage that answers it. Passages keep their base-model vectors. A penalty keeps the matrix close to the identity, so a few dozen examples cannot undo what the base model already knows. Training uses NumPy on the CPU and does not need PyTorch.

The base is BGE-M3 or, if installed, [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) in Qdrant's [INT8 ONNX export](https://huggingface.co/Qdrant/Qwen3-Embedding-0.6B-onnx). The Qwen3 embedding download is about 1.1 GB. It reads the vector from the last token and adds a short task instruction to each question. The installer checks both files against pinned SHA-256 hashes.

```powershell
.\.venv\Scripts\python.exe download_model.py --model qwen3-embedding
```

Training uses only labeled passages from the training groups. Every passage stays searchable during validation and testing. Entries with shared aliases stay together. By default Atlas reserves 25% of independent groups, tests regularization and encoder choices on up to four training folds, then measures the selected model on the reserved questions and a separate [fictional benchmark](../ranking_models/).

When fitting the cutoff, Atlas scores each question with a model trained on the other folds. It applies that same cutoff to the final retrieval tests and the separate benchmark.

The default installer keeps BGE-M3 when it wins validation. Otherwise the candidate must match or beat BGE-M3 on held-out MRR and Recall@4, with a maximum MRR loss of 0.02 on the fictional benchmark. The decision is recorded in `output/my-model-report.json`. Use [candidate mode](WORKFLOW.md#change-a-local-model) to compare models without replacing the installed weights.

```powershell
.\.venv\Scripts\python.exe finetune.py --dry-run
.\.venv\Scripts\python.exe finetune.py
# Optional Qwen-only trial, separate from the installed search adapter
.\.venv\Scripts\python.exe finetune.py --base qwen3-embedding --candidate-dir output/qwen-search-trial
```

Install BGE-M3 first so Atlas can measure every model against the same reference. The Qwen-only trial restricts validation to Qwen and uses BGE-M3 for the held-out comparison. Check `installed` in the normal run’s report before setting `EMBEDDING_MODEL=my-model`. Exit code 2 leaves any existing installation in place. After switching, restart Atlas. The next search rebuilds the index with the selected encoder.

### Cross-encoder reranker

A cross-encoder reads the question and a passage together and scores whether the passage answers the question, instead of comparing separate vectors or counting shared words. Atlas uses the INT8 ONNX export of [BAAI bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) from [onnx-community](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX), which handles English and Vietnamese. The installer checks the tokenizer and model (about 588 MB together) against pinned SHA-256 hashes.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-bge.txt
.\.venv\Scripts\python.exe download_model.py --model bge-reranker
.\.venv\Scripts\python.exe calibrate_cross_encoder.py
```

Atlas uses the installed reranker by default. It reorders candidate passages even when Gemini selects the quotes. During local extraction it scores individual sentences with their section headings. [Calibration](../calibrate_cross_encoder.py) sets the sentence cutoff in `output/models/bge-reranker/atlas-threshold.json`. The cutoff maximizes the lower of two rates, keeping correct top sentences and declining unsupported questions. A higher cutoff can also reject valid paraphrases. Compare this with `evaluate.py --no-cross-encoder`.

For a four-passage request Atlas normally rescores four candidates with BGE-M3 or a custom adapter and up to 16 with other search modes. Set `ATLAS_CROSS_CANDIDATES` to change that number. It scores one pair at a time. Measure actual latency on your hardware using `evaluate.py`. To disable the cross-encoder, set `ATLAS_CROSS_ENCODER=false` in `.env` and restart Atlas.

### Train document answering locally

The [reranker workflow](WORKFLOW.md#train-and-check-the-reranker) trains a model to recognize relevant passages and sentences. The [Qwen workflow](WORKFLOW.md#train-and-check-the-local-quote-selector) trains Qwen3-0.6B to select exact quotes from retrieved passages. Both workflows keep training examples on this PC and use separate Python environments for PyTorch.

Compare the [measured results and limitations](TRAINING_RESULTS.md) before changing models. The independent question set exposed cases where Atlas quoted a real source for a question the library could not answer. Open the citation and check the requested fact.

### Fine-tune Gemini on Vertex AI (optional, uploads data)

**This is a separate cloud workflow.** A live `evaluate.py --gemini` call sends questions and matching passages even if local document selection is enabled. A tuning job uses the files you upload to Cloud Storage. Check the [available models and regions](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/models/gemini-supervised-tuning) and [Google Cloud pricing](https://cloud.google.com/vertex-ai/generative-ai/pricing) before proceeding. Keep the original model available for comparison.

1. Build examples locally. For the five project guides, use the following command. Omit `--bundled-only` only if you have permission to include the entire library, including uploads.

   ```powershell
   .\.venv\Scripts\python.exe -X utf8 make_gemini_tuning_data.py --bundled-only --output-dir output/vertex-data
   ```

2. Review **both** JSONL files in `output/vertex-data/` before any upload. Each example includes the system prompt, questions, candidate passages and expected quote selections. The builder excludes held-out entries and filters likely secrets. The checks cannot establish that every remaining passage is safe to share. `stats.json` contains counts and run settings.
3. For an authorized project with Vertex AI and billing enabled, install the optional SDK with `.\.venv\Scripts\python.exe -m pip install google-genai==3.11.1`. Use your existing [Application Default Credentials](https://docs.cloud.google.com/docs/authentication/provide-credentials-adc) or set them up for the environment you are using. The client uses your project ID and region.
4. Upload only the reviewed training and validation files to a suitable Cloud Storage bucket. Replace the project, region, model and file placeholders below. The first command submits a paid job. The second checks its status. Keep the region the same in both.

   ```powershell
   .\.venv\Scripts\python.exe tune_gemini.py --project YOUR_PROJECT_ID --location YOUR_REGION --base-model YOUR_MODEL --train-uri gs://YOUR_BUCKET/train.jsonl --validation-uri gs://YOUR_BUCKET/validation.jsonl --i-understand-data-is-uploaded
   .\.venv\Scripts\python.exe tune_gemini.py --project YOUR_PROJECT_ID --location YOUR_REGION --status JOB_NAME
   ```

5. If the job succeeds, use the project ID, location and full endpoint printed by `--status` for the three `GEMINI_VERTEX_*` settings in `.env`. Restart Atlas. Both general Chat and Gemini document selection use this endpoint. An endpoint trained to emit quote arrays can be a poor choice for general Chat. Evaluate both behaviors before relying on it. Remove all three settings and restart to return to the API key.

### Other search models

Standard document search uses TF-IDF and passage reranking. To enable trained, advanced and neural search and the `/research` command, install the optional dependencies and download the encoder, then restart Atlas.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe download_model.py
```

See [assistant](../rag_agent/assistant/) for chat routing and evidence selection, [retrieval](../rag_agent/retrieval/) for indexing and quote checks, [ranking](../rag_agent/ranking/) for model training, and [web](../rag_agent/web/) for the FastAPI server and browser interface. Fictional training fixtures in [ranking_models](../ranking_models/) stay separate from the chat library.

Atlas is a learning project that includes AI-generated code and tests.

### Check document filtering

`ATLAS_GUARD=on` is the default. Atlas screens library passages for credentials and embedded instructions before using them as evidence. `ATLAS_GUARD=off` restores the earlier pattern checks. Restart after changing it. See [what the filter covers](WORKFLOW.md#check-sensitive-text).

Run `.\.venv\Scripts\python.exe -m rag_agent.security.redteam` to compare both settings on offline fixtures. To retrain the separate text detector, `.\.venv\Scripts\python.exe train_guard.py` writes `rag_agent/security/guard_model.npz`. Back up that file first if you want to preserve its weights. The trainer uses the optional public training data only when present locally.
