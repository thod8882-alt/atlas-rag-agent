# How Atlas works

For a one-page picture, see the [workflow map](WORKFLOW_MAP.md).

Atlas has three conversation sources and a separate Windows file search. **Chat** asks a language model to write an answer. **My files** and **LangChain** retrieve text first and quote evidence from the selected collection. **This PC** searches configured drives locally in a tab opened by the Windows launcher.

Use this page to trace a question, understand what gets saved and choose a command. The [component reference](COMPONENTS.md) maps each stage to source files, HTTP routes, settings and stored data. See the [README](../README.md) for installation.

- [Choose a path](#choose-a-path) · [Start the server](#start-the-server) · [Install the web app](#install-the-web-app) · [Follow a chat turn](#follow-a-chat-turn)
- [Build the document index](#build-the-document-index) · [Verify an answer](#verify-an-answer) · [Use the calculator](#use-the-calculator) · [Use document commands](#use-document-commands)
- [Search this PC](#search-this-pc) · [Review answers and save notes](#review-answers-and-save-notes)
- [Use the terminal](#use-the-terminal) · [Evaluate and train](#evaluate-and-train) · [Troubleshoot](#troubleshoot)

## Choose a path

| Goal | Entry point | Data used | What leaves the computer |
| --- | --- | --- | --- |
| Explain or draft something | **Chat** · `general` | Current question and up to three recent exchanges in this chat | Gemini receives that context for generated replies. Recognized calculations run locally. |
| Quote your documents | **My files** · `local` | Searchable files in `data/` plus uploads in the saved library | Gemini can receive question parts and matching passages when selected. Local extraction and local Qwen keep those inputs here. |
| Quote the selected public guides | **LangChain** · `web` | The Markdown pages named in [config.py](../rag_agent/config.py) | Atlas retrieves the pages over HTTPS. The same quote-selection settings apply as for **My files**. |
| Find evidence on a drive | **This PC** · separate panel | Eligible files on selected fixed Windows drives | The PC question and matching text stay local. |
| Check a document answer without provider calls | `main.py --stage offline --source local` | For an ordinary question, searchable files under `data/` | The command uses local search and local quote selection. |

**The server has its own background traffic.** [Wikidata refresh](#refresh-public-knowledge) runs independently of chat when enabled. For a disconnected browser workflow, leave both Gemini credential paths unset, set `refresh_minutes` to `0` in [knowledge.json](../knowledge.json), restart Atlas and use **My files**. Install any optional models in advance. The one-shot local command can run without starting the server.

```mermaid
flowchart TD
    Web["Browser"] --> API["FastAPI · /api/ask/stream or /api/ask"]
    API --> Turn["answer_question"]
    CLI["Interactive CLI"] --> Turn
    Turn --> Route{"Question type"}
    Route -->|Recognized command| Tools["Command handler"]
    Route -->|Local greeting| Greeting["Short reply"]
    Route -->|General| Chat["Calculator or Gemini"]
    Route -->|Document| Collect["Read selected collection"]
    Once["One-shot document answer"] --> Collect
    Collect --> Index["Split and index passages"]
    Index --> Verify["Retrieve, check and quote"]
    Tools --> Save["Save interactive turn"]
    Greeting --> Save
    Chat --> Save
    Verify -->|Interactive| Save
    Verify -->|One-shot| Print["Print answer"]
    Save --> Show["Return answer and sources"]
    Web --> PC["Authorized PC panel"]
    PC --> FTS["Drive index and file recheck"]
    FTS --> Local["Local answer with excerpts"]
```

## Start the server

Run commands from the repository root in PowerShell 7. These examples assume the project environment and [base requirements](../requirements.txt) are installed.

```powershell
.\.venv\Scripts\python.exe main.py --stage check
.\.venv\Scripts\python.exe serve.py
```

Open [Atlas on localhost](http://127.0.0.1:8765/). Stop the foreground server with Ctrl+C. From another terminal, `.\.venv\Scripts\python.exe serve.py --status` probes the port without starting a second instance.

1. [serve.py](../serve.py) checks the requested loopback port. It recognizes an existing Atlas page or Basic authentication challenge. An unidentified listener triggers an error. Use `--port 8766` for a different port.
2. The launcher loads `.env`, turns off LangSmith and LangChain tracing, builds the FastAPI application and starts Uvicorn on `127.0.0.1` with access logs and proxy headers disabled.
3. [create_app](../rag_agent/web/server.py) opens the SQLite library, registers routes and creates a request token. It sets up separate locks for library writes and PC questions, tracks failed sign-ins and question counts, and initializes process-local metrics. At startup it schedules knowledge refresh, starts the configured PC scan and launches local model warm-up in a background thread. An injected test library skips the scheduled jobs and defaults to warm-up off. Shutdown signals the scanner and cancels the scheduled tasks.
4. [The browser](../rag_agent/web/static/app.js) loads `/api/state` for the request token, provider configuration, available rankers, documents, chats and job status. The initial tab is **Chat** when Gemini is configured and **My files** otherwise. Configuration alone does not test the provider connection. If initialization fails, use **Retry now** or wait for automatic retries. The delay starts at two seconds and doubles up to 30 seconds.
5. The **Search settings** control under **My files** reflects the available methods. The browser remembers the choice in `sessionStorage` for both document tabs. Changing source starts a fresh conversation while keeping the previous one in the sidebar.

[The HTTP reference](COMPONENTS.md#http-routes) describes authentication, request limits and every endpoint. Only the PC panel requires a launcher ticket.

### Check startup progress

The server can respond while [warm-up](../rag_agent/web/warmup.py) is still running. Atlas prepares the standard **My files** index and tries a local query, scores a sample pair if the cross-encoder is enabled and loads the selected local Qwen model without generating a reply. Advanced and neural indexes are built on demand. This startup step does not call Gemini.

While the browser says **Warming up…**, it polls `/health` about every 1.5 seconds. The `ok` field indicates that the server responds. The separate `warm` field can be `warming`, `ready`, `failed` or `off`. For duration, check `warm.seconds` in `/api/state` after completion. A failed warm-up leaves the server available to try loading models on demand.

Both `/api/ask` and `/api/ask/stream` skip the warm-up wait for **Chat** and prompts beginning with `/`. Other document requests, including calculations in document tabs, can wait up to ten minutes for startup. This wait holds the library write lock and is excluded from the answer time in `/api/metrics`. **This PC** waits separately using its own lock. If a document changes during a cold build, Atlas discards the stale index cache.

### Install the web app

Open Atlas with the server running. If your browser offers **Install**, use it to open Atlas in its own window. Installation is optional. The [manifest](../rag_agent/web/static/manifest.webmanifest) sets the start page to `/`. You still need the Windows launcher to authorize **This PC**.

On a supported secure origin, the browser requests [the service worker](../rag_agent/web/static/sw.js). Without `ATLAS_PASSWORD`, the worker remembers successful requests for the home page, script, stylesheet, manifest and three icons as you use the app. With a password, the server supplies a cleanup worker that unregisters itself. The browser's ordinary HTTP cache for versioned scripts and styles is separate.

**A cached window still needs the local server.** The worker skips API requests, including chats, documents, tokens, answers and PC results. If the server is stopped, an already cached interface may open and show **Disconnected**. Start `serve.py` and reconnect. For use without internet access, follow the [local setup](#choose-a-path).

## Follow a chat turn

Suppose you choose **My files** and ask which formats Atlas supports. The browser requests progress from `POST /api/ask/stream`. The single-response route `POST /api/ask` takes the same JSON body and request token.

```json
{
  "source": "local",
  "chat_id": null,
  "question": "Which file formats does Atlas support?",
  "trained": false
}
```

1. Both routes enforce the [request rules](COMPONENTS.md#request-rules), validate the payload, take the shared write lock and count accepted questions against the rate limit. `trained: false` means the standard browser search method. See the [method table](COMPONENTS.md#search-methods) for other choices.
2. [answer_question](../rag_agent/assistant/chat.py) trims the question, checks for 1–2,000 characters and recognizable credentials, then confirms that an existing `chat_id` belongs to this source. Recognized commands take priority. In a document conversation or **Chat** without Gemini, recognized greetings, thanks and other small talk get a short local reply in English or Vietnamese. These turns use `mode: smalltalk` and skip document retrieval.
3. For ordinary questions it reads the conversation, excluding previous turns that began with `/`. The next step depends on the source.
   - **Chat** tries the [calculator](../rag_agent/tools/calculator.py) first. Otherwise [Gemini](../rag_agent/assistant/gemini.py) receives the current prompt and up to six previous messages, each previous message capped at 4,000 characters. A missing provider or failed generation yields an error. General replies have no document citations.
   - **My files** and **LangChain** run the [document agent](#verify-an-answer). It loads the [selected index](#build-the-document-index) when a part needs a search. For this example, the answer should be checked against the source named in the result, such as [the bundled help guide](../data/Atlas/atlas-help.md).
4. [Library.save_numbered_turn](../rag_agent/retrieval/library.py) creates or updates the source-specific chat. A single SQLite transaction saves the question, answer and sources and assigns the one-based `turn`. Feedback uses that number so two browser tabs cannot mistake one another’s replies. New titles use up to 80 characters from the first question.
5. The response includes `answer`, `sources`, `chat_id`, `turn`, `mode`, `search` and `elapsed` in seconds. Document replies can also include `checks`, a nullable `confidence` and an `agent` trace. Expand **How Atlas answered** to inspect that trace on a new reply. The browser displays citations and refreshes state. Reopening a saved chat reconstructs the message text and citations. Timing, checks and the trace belong to the original response.

**Checking a citation.** A local citation opens the current extracted text through `/api/source`. A guide citation opens its HTTPS page. Changes to a file can make an old quote differ from today's preview. PC citations open the excerpts returned with that answer.

### Read progress and stop waiting

The stream sends one JSON object per line. You may see `warming` before `working`. The final `done` event contains the complete reply in `result`. An `error` event carries a status and explanation. Text appears when the answer is complete. The [stream reference](COMPONENTS.md#streamed-questions) explains how a client should handle errors.

**Stop** or **Esc** ends the browser’s wait. An accepted request can still contact the provider, finish and save a reply. Atlas checks for a matching turn in that conversation and source for up to about two minutes. While the server is writing, other writes may receive a `409`. If the answer appears, Atlas restores the saved chat. If two idle checks find no answer, Atlas restores the question to an empty composer. A draft you have started typing takes priority. Check saved chats before resending if the server is unreachable.

## Build the document index

### Collect readable text

| Source | How Atlas obtains it | Limits and handling |
| --- | --- | --- |
| Files under `data/` | [Library](../rag_agent/retrieval/library.py) walks folders on demand and uses relative paths as source labels. | It skips dot-prefixed paths, symlinks and junctions. Invalid files can appear as **Unreadable** and are omitted from search. |
| Uploaded files | **My files** accepts one file per upload. Atlas validates the plain filename and stores extracted text, its type and original size in SQLite. | A 5 MiB file limit and 200,000 extracted characters per document also apply to folder files. All uploads together can hold 1 MiB of UTF-8 text. |
| Public guides | [load_web_docs](../rag_agent/retrieval/indexing.py) requests the five configured LangChain paths with `.md` appended and redirects disabled. | It strips front matter and the repeated index, skips failed, empty or HTML responses, and requires at least one usable page. Each new document request can fetch the guides again. |

Text and Markdown use UTF-8. HTML becomes visible text with headings and list items. DOCX extraction reads body XML, including table paragraphs. PDF extraction needs readable text, at most 150 pages and an unencrypted file. Scans need OCR before import. The local library lists and previews CSV files for analysis commands and excludes them from ordinary document search.

[Structured JSON](../rag_agent/retrieval/sources.py) needs a `type` and an `items` list with 1–2,000 entries. An FAQ uses `question` and `answer`, a glossary uses `term` and `definition` with optional `aliases`, and records use a name field chosen by `key`, defaulting to `name`. The renderer writes a heading per entry and sentences that can be cited. The [sample schema guide](../data/Atlas/knowledge-sources.html) shows each format. Quotes refer to this rendered text.

The renderer stops if the expanded document exceeds 200,000 characters. It skips record fields whose labels look like credentials, but the selected name still becomes a heading. Remove private values before import.

### Refresh public knowledge

[The importer](../rag_agent/retrieval/knowledge.py) reads topics and item IDs from [knowledge.json](../knowledge.json). The supplied schedule is one minute. The server checks when the next refresh is due, skips missed intervals during a slow download and retries failures. Setting `refresh_minutes` to `0` disables automatic downloads. To request a one-time download even with the schedule disabled, run the following command.

```powershell
.\.venv\Scripts\python.exe -m rag_agent.retrieval.knowledge
```

Atlas sends batches of up to 40 public item IDs with English and Vietnamese label and description options to Wikidata. It prepares all topics before publishing changed Markdown files under `data/Knowledge/`. The hidden `.sync.json` records hashes and timing. A fetch failure preserves the previous documents. The importer stops if replacing a topic would overwrite an unrecognized local edit. Removing a topic from the configuration leaves its existing file searchable until moved outside `data/`.

### Split and index the collection

1. Each LangChain `Document` carries text and a source label. [The standard splitter](../rag_agent/retrieval/indexing.py) targets 1,000 characters with up to 200 characters of overlap. It separates structured entries before splitting and gives each an entry identifier. Generated Wikidata topics split by item, keeping bilingual descriptions together and leaving URL headings out of embeddings.
2. Advanced and neural search instead use [semantic_chunk](../rag_agent/retrieval/advanced_search.py). It groups adjacent sentences by heading, length and similarity, preserving source offsets. These two modes build an `EnhancedStore` for the request.
3. Other modes use [LocalIndex](../rag_agent/retrieval/search.py). It computes sparse term weights and, when needed, local dense vectors. The cache fingerprint includes the mode, model or adapter version, source labels and passage text. For `my-model`, a change to the base encoder’s text encoding can also invalidate the cache. A matching snapshot avoids document re-encoding. An unreadable or stale snapshot is rebuilt.
4. Uploading or deleting a document invalidates the local chat cache immediately. Folder and knowledge changes are reflected on the next collection read. A cached web index still needs the current pages to calculate the fingerprint. Interactive and one-shot runs use [different cache files](COMPONENTS.md#stored-data).

## Verify an answer

Atlas uses a [LangGraph document agent](../rag_agent/assistant/agent.py) in **My files**, **LangChain** and the document CLI. Its design draws on [Agentic RAG for Dummies](https://github.com/GiovanniPasq/agentic-rag-for-dummies) and the grading and adaptive retrieval workflow in [arXiv Paper Curator](https://github.com/jamwithai/arxiv-paper-curator). The graph can change the search after reading the results. A retry repeats only the affected part and preserves the others.

```mermaid
flowchart TD
    Q[Read the question and local chat context] --> Plan[Plan up to four parallel tasks]
    Plan --> Task{What does each task need?}
    Task -->|Missing subject| Clarify[Ask for clarification]
    Task -->|Arithmetic| Math[Calculate locally]
    Task -->|Documents| Search[Search child excerpts]
    Search --> Read[Open parent passages and filter evidence]
    Read --> Grade[Grade passages against the question]
    Grade --> Route{What did Atlas find?}
    Route -->|Conflicting claims| Pair[Show both sources]
    Route -->|Weak match and retry available| Revise[Rewrite and combine rankings or try related concepts]
    Revise --> Search
    Route -->|Candidates| Select[Review evidence across tasks]
    Select -->|Gemini requests another search| Search
    Select -->|Gemini needs a detail| Clarify
    Select -->|Proposed quotes| Check[Verify wording and requested facts]
    Route -->|No match| Missing[Check shared evidence or abstain]
    Check -->|Unsupported| Missing
    Check -->|Supported| Cite[Attach source names]
    Math --> Out[Combine results in question order]
    Cite --> Out
    Missing --> Out
    Pair --> Out
    Clarify --> Out
```

### From question to candidate passages

1. **Understand the question.** [Local memory](../rag_agent/assistant/memory.py) uses two recent relevant exchanges and a short topic summary from older turns in this chat. If you ask “What is the code?” and then supply “Archive room”, Atlas can resume the lookup even after reopening the chat. A new question can supersede a pending clarification.
2. **Divide the work.** [The coordinator](../rag_agent/assistant/coordinator.py) splits a question into up to four parts using punctuation and common English and Vietnamese phrases. “Where is the workshop, and can I park there?” can launch two searches. Each part has its own evidence. [Calculations](#use-the-calculator) run locally.
3. **Find the surrounding text.** The [document index](../rag_agent/retrieval/hierarchy.py) separates Markdown sections at headings of levels 1–3. It searches excerpts of up to 360 characters with up to 60 characters of overlap. Each excerpt points back to the larger passage it came from. Atlas opens each matching passage once per part, checks for unsafe text, [reranks](../rag_agent/retrieval/reranking.py) results and keeps up to four passages per part.
4. **Grade the passages locally.** After the [evidence filter](../rag_agent/retrieval/evidence.py) checks the requested field, [the grader](../rag_agent/assistant/grading.py) looks for the subject and at least half the question concepts within a sentence and its heading. It uses English and Vietnamese aliases. If installed, the local cross-encoder can rescue paraphrases above its calibrated threshold. Code questions and direct “Where is …?” questions require a closer subject match. This check can still miss a synonym or accept a near match. Check the citation.
5. **Change the search when the evidence is weak.** Atlas can rephrase a query once using missing terms. With a standard local index, the retry also runs BM25 keyword search on full passages using the original question. Reciprocal rank fusion combines the two lists by passage ID, rewarding passages high in both lists and skipping passages already read. Atlas builds the keyword index on demand for that collection snapshot. Advanced and neural modes use their own ranking and can search related concepts. The standard Gemini API can also request one related query for a single part, or request clarification on a single-part question. Atlas validates the query and searches only the selected collection. [Conflicting facts](../rag_agent/retrieval/critique.py) are flagged for review.
6. **Check the answer.** Each part allows up to three search rounds. A round can combine several rankings. All parts share two answer-model calls, including any retry. The local Qwen selector and tuned Vertex model select quotes only. With `ANSWER_LLM=off` or `--stage offline`, local rules handle both routing and quote selection. The `--trace` option reports step names and counts without copying passages or chat history into the trace.

The [Emberfall example](../examples/emberfall.md) has two locations. A question about Rivergate matches the words “access code” in both entries, but neither entry names Rivergate. The agent can reject both passages locally without sending them to a model. In the trace, grades count passages that reached the relevance check. Earlier filtering, duplicate removal and the four-passage limit mean these counts can differ from the number read.

### Check sensitive text

Interactive chat and PC search check questions for recognizable credentials. General Chat also checks the provider’s reply before showing it or saving a turn. A blocked reply returns a generic warning. When Atlas assembles document evidence, it also checks the candidate text and source labels for embedded instructions. By default, the [guard](../rag_agent/security/guard.py) checks normalized versions of the text and applies local rules. If the detector weights are present, a high score can also flag text containing a command. Setting `ATLAS_GUARD=off` restores the original pattern checks.

These checks can miss secrets or hide a useful passage. They do not remove text from the original file, library, source preview or saved conversation. Review sensitive documents before importing them and keep credentials out of prompts and command lines. For a local check without sending excerpts to a provider, use [`--stage offline --source local`](#use-the-terminal).

### From evidence to a cited reply

| Response mode | Selection behavior |
| --- | --- |
| `verified` | Atlas sends eligible parts and numbered passages to the selected model. This can be Gemini or the local Qwen quote selector. An invalid selection can trigger one retry. An empty array or omitted part signals abstention. |
| `extractive` | With provider selection disabled, Atlas scores verifiable sentences locally. A ready cross-encoder considers headings and glossary aliases and can decline below its threshold. Otherwise local term matching selects sentences. |
| `fallback` | A handled provider error sends only the parts pending in that request to local selection. Previously completed calculations and accepted quotes remain available. |

Atlas checks a proposed quote against the indicated passage for the same part. A quote must be 4–600 characters, appear literally as a complete span such as a sentence or line and satisfy the requested field checks. Atlas supplies the source name. A local review can replace a weak keyword match with a stronger exact sentence. Verified Gemini and Qwen quotes and sentences selected by the cross-encoder skip this revision.

**Check the requested fact.** Atlas tests both the candidate passage and the proposed quote for cues about the requested attribute. English and Vietnamese rules cover counts, measurements, years, creators, capitals, currencies, languages, office holders, defaults, instructions for changing limits and elapsed time. For instance, a file size alone cannot establish how long a download takes. A rule may miss an unusual phrasing or accept an unrelated number. Check the cited source for the specific claim.

### Combine multipart answers

Each part can cite up to four quotes. Atlas groups identical text with its sources within that part. It then checks for overlap between parts.

- If another part’s quote could answer an unresolved question, the quote must pass that question’s own field checks. Atlas scores the sentence alone against the same cross-encoder cutoff. Without a usable cross-encoder score, the sentence must cover every requested concept. A covered part needs no separate refusal.
- If all the quotes for a part already appeared earlier, Atlas usually skips that block. A supported duration or conversion can still appear after an arrow. A conversion referring to “it” can use the immediately preceding unambiguous answer.
- A genuinely unsupported part can receive a refusal alongside cited answers. Multiple blocks keep their original part numbers and order. A single remaining block appears without a number. The citation scorer skips explicit refusal blocks when checking the other quotes. Independent QA still requires evidence for every answerable part.

## Use the calculator

In **Chat**, Atlas first tries the [local calculator](../rag_agent/tools/calculator.py). In a document conversation it tries each part after loading the collection. If a prompt falls outside the calculator’s syntax, normal routing resumes. In **Chat**, that can send the prompt to Gemini.

| Input | Interpretation |
| --- | --- |
| `12.5% of 1,200` | Percentage calculation yielding 150. Use a decimal point and groups of three digits after a thousands comma. |
| `17 % 5` | Remainder after division, yielding 2. |
| `mean of 1000,2000,3000` | Three values with mean 2000. Commas separate list items, so omit thousands separators in statistics. |
| `12 / 4 / 3` | Successive division yielding 1. Without spaces, `12/4/3` looks like a date. Date-like strings, phone numbers and identifiers such as `2026-12-25` and `0412-345-678` skip arithmetic. |

Arithmetic and percentages use fractions. For example, `0.1 * 3 - 0.3` gives zero. Long decimal literals can lose precision during parsing. List statistics use floating-point numbers, and `stdev` and `variance` use sample formulas. Noninteger answers display up to 12 significant digits.

Keep the normalized expression within 240 characters. Values and intermediate arithmetic results are bounded by 10¹⁵ in magnitude, with at most 2,048 bits for each numerator or denominator. Powers use `**` with an integer exponent from −12 to 12. Overly complex expressions and division by zero produce an error.

## Use document commands

Enter these in a document conversation. [The command router](../rag_agent/assistant/commands.py) handles recognized commands before normal retrieval. In **Chat**, slash commands return usage guidance. In a document tab, an unknown path-like prompt such as `/status` can pass through to ordinary search.

| Command | Scope and effect |
| --- | --- |
| `/help` or `/atlas` | Lists the document tools. |
| `/research How does RAG work?` | Searches the selected collection using several local retrieval strategies. Can add details from up to three supporting excerpts per topic. |
| `/debate How does RAG work?` | Shows each strategy's proposed excerpt and the comparison. |
| `/conflicts When does the office open?` | Checks retrieved statements from different sources for discrepancies. A clean result covers only the evidence examined. |
| `/confidence When does the office open?` | Summarizes evidence and can report estimated retrieval success when the selected neural model matches the routing policy's reference. |
| `/forecast 10,12,14,16,18,20 steps=3` | **My files** only. Compares simple forecasts using rolling mean absolute error. A CSV example is `/forecast sales.csv column=units steps=3`. Use 6–10,000 ordered, evenly spaced observations and 1–24 steps. |
| `/simulate stock=100 inflow=20 outflow=15 target=outflow change=+5 steps=4` | **My files** only. Compares the baseline to a changed stock flow or time series. Optional `start` and `end` bound the change. |
| `/tutor math` or `/tutor linear algebra` | **My files** only. Starts or resumes practice. Use `/tutor hint`, `/tutor answer 12`, `/tutor status` or `/tutor reset`. Vietnamese prompts include `/tutor toán` and `/tutor đại số tuyến tính`. |

The four [research commands](../rag_agent/assistant/research.py) require the optional Model2Vec encoder. They build a fresh index over the selected collection, independent of the browser's search choice. Three parallel strategies compare BM25 keywords, graph search and either the ready neural ranker or rank fusion. A local policy helps order the strategies. A second search can fill gaps without adding an extra vote. Atlas checks that quotes occur in the selected collection and reports disagreements. Multiple strategies can pick the same source. The commands use no Gemini generation, although **LangChain** still fetches public guides.

## Search this PC

1. On Windows, set `ATLAS_PC_DRIVES` to the fixed drive letters you want to index, such as `D:` or `D:,E:`, and restart Atlas. Each entry selects a whole drive. [The scanner](../rag_agent/retrieval/pc.py) starts with the server, even before anyone opens the panel. It checks again five minutes after each scan. It can serve questions from a partial index.
2. Double-click [Open Atlas PC.cmd](../Open%20Atlas%20PC.cmd). It starts or recognizes the server on port 8765. [open_pc.py](../open_pc.py) writes a one-use ticket in the user's local profile and opens a tab with the ticket in the URL fragment. The browser removes the fragment, exchanges the ticket within 90 seconds and keeps the session token in memory.
3. The scanner skips hidden, system, linked, offline and likely sensitive paths, as well as selected cache and application folders. It supports the library file extensions plus `.markdown`, `.rst`, `.tsv`, `.pptx` and `.xlsx`. Here CSV and JSON are searchable text. Files are limited to 5 MiB and 200,000 extracted characters, with up to 150 pages for PDFs. PowerPoint and Excel extraction reads up to 16 MiB of expanded XML per file. Spreadsheets use stored cell values.
4. The scanner reuses entries with unchanged size and modification time. It commits changes in batches and removes missing paths after a completed scan. A question searches SQLite FTS5 with up to 32 distinct terms and shortlists up to 20 files by BM25. Atlas reopens and checks each file before quoting it.
5. Name filtering and a keyword shortlist reduce large results to at most 32 chunks. BGE-M3 runs if ready, otherwise TF-IDF runs. The coordinator selects local evidence and returns excerpts. Each question is independent. There is no chat save or feedback step.

**Sessions and limits.** Each unlock lasts up to eight hours. The server keeps at most 16 sessions, retiring the oldest when another opens. Closing the panel clears displayed questions and answers but keeps access in that tab. Reloading the tab or restarting the server ends access. Use the launcher again after a session expires.

Ask one PC question at a time, with up to 2,000 characters. A PC question can run alongside a chat. The [three question routes](COMPONENTS.md#request-rules) together allow ten questions per minute across all tabs.

**What stays on disk.** Clearing the drive setting and restarting disables PC access. The [unencrypted index](COMPONENTS.md#stored-data) remains on disk. Filename and content filters can miss private files, so choose drives accordingly.

## Review answers and save notes

**Review answers** lists up to 20 turns at a time. The queue prioritizes pending or changed corrections, disputed replies and missing citations. For recent local turns it can compare TF-IDF and BM25 to flag close or conflicting results. Open a turn to see its full answer and choose a rating or supporting source.

1. Save a rating of `up`, `down` or `unsure`. A local correction records a digest of the document text. Editing a review replaces its key and clears approval.
2. Approve a local source correction separately. [The feedback code](../rag_agent/web/feedback.py) checks the current document against the saved digest. Changed, missing or conflicting labels are excluded from eligible training examples.
3. Only an explicit `lab.py train --feedback` or `lab3.py train --feedback` uses these corrections in the corresponding experiments. Approval alone leaves the active model unchanged. Deleting the chat removes its turns and feedback. Previously trained weights persist independently.

**Memory** stores up to 50 user-written notes of 1–400 characters per document source. Relevant notes are selected locally for advanced or neural follow-ups. General chat and PC search do not read these notes. Tutor progress is another independent record shared across chats in the library. Resetting a topic leaves the saved conversations intact.

## Use the terminal

[main.py](../main.py) exposes nine checkpoints. Run `.\.venv\Scripts\python.exe main.py --help` for the available flags. The table describes ordinary prompts. Slash commands are handled separately.

| `--stage` | What runs | Result |
| --- | --- | --- |
| `check` | Imports and package availability, readable folder files, provider configuration and selected model checks | Diagnostic summary. Default when the flag is omitted. |
| `load` | Load the chosen document source | Document count and source labels |
| `split` | Load then split | Chunk count and first chunk size |
| `index` | Build the selected index | Initialization or cache reuse |
| `search` | Retrieve and rerank | Up to four source labels and matching passages, without answer generation |
| `offline` | Select evidence without Gemini or Qwen | One extractive answer with citations when supported |
| `agent` | Route one general or document question | General generation uses Gemini. Documents use the configured quote selector or local extraction. |
| `chat` | Interactive conversation with the shared library and saved history | Repeated replies until `/exit`, EOF or interruption |
| `research` | Route a command, adding `/research` to a plain topic | Report over the selected collection |

```powershell
.\.venv\Scripts\python.exe main.py --stage load --source local
.\.venv\Scripts\python.exe main.py --stage search --embedding local-bm25 --question "Which file formats does Atlas support?"
.\.venv\Scripts\python.exe main.py --stage offline --source local --question "Which file formats does Atlas support?"
.\.venv\Scripts\python.exe main.py --stage chat --source local
```

- `check` inspects the saved configuration and environment without making a provider request. It returns before processing source, embedding and reranking overrides. To test a search method, run `index` or `search` with `--embedding`.
- For questions, `--source general` is available with `chat` and `agent` only. Those stages default to `general` when Gemini is configured. Other source defaults are `local`. Explicit `--source web` fetches the configured guides even with `--stage offline`.
- `search`, `agent`, `offline` and `research` use a sample question for the selected source when you omit `--question`. An explicitly blank value is rejected. Interactive `chat` reads prompts from the terminal and starts a new conversation each time.
- `agent` and `offline` trim each question, enforce 1–2,000 characters and reject recognizable credentials before processing commands or retrieving documents. Interactive `chat` applies the same checks. Standalone `search` and `research` skip this prompt credential check. The 2,000-character limit for `research` includes the added `/research ` prefix.
- Local one-shot document questions read `data/` directly. Interactive chat, local research and recognized local slash commands can also read uploads. One-shot replies do not create chat turns. A tutor command can still change practice progress.
- `--embedding` chooses a [search method](COMPONENTS.md#search-methods) for ordinary document queries. Research commands select their own methods. `--no-rerank` preserves first-stage order. The optional cross-encoder can still score sentences for local answers. Use `ATLAS_CROSS_ENCODER=false` to disable that step too.

**Keep terminal output private.** The `search` stage prints matching passages without running the answer verifier. With `--no-rerank`, it also bypasses the reranker’s text screening. Document answers still check candidate passages before quote selection.

## Evaluate and train

Use [requirements-test.txt](../requirements-test.txt) for the Python tests. Choose a check based on the question you want to answer. The default checks below leave the active model selection unchanged. The evaluation report can contain questions, filenames and quoted text from the library. Keep it private.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t . -q
.\.venv\Scripts\python.exe check_chat.py
.\.venv\Scripts\python.exe evaluate.py --embedding local-tfidf
```

**Check memory on Windows**

Use this read-only snapshot before starting CPU training or converting a model. The OS counters are in KiB. Dividing by 1,048,576 gives GiB.

```powershell
$os = Get-CimInstance -ClassName Win32_OperatingSystem
$total = [double] $os.TotalVisibleMemorySize
$free = [double] $os.FreePhysicalMemory
[pscustomobject]@{
    UsedPercent = [math]::Round(100 * ($total - $free) / $total, 2)
    AvailableGiB = [math]::Round($free / 1MB, 2)
}
```

The packaged guide also includes `output/Get-AtlasMemory.ps1`. Pass `-IncludePython` to list the resident memory of Python processes. The process figures include shared pages and will not add up to the system total. If little memory is available, run training, model conversion and evaluation one at a time. The ONNX files can be much smaller than the working memory required for training.

### Measure behavior

| Check | Inputs and interpretation |
| --- | --- |
| [check_chat.py](../check_chat.py) | Validates the 12 bilingual reasoning fixtures offline. `--live` calls the general reply path with empty history and consumes provider quota where used. `--effort default` and `--effort medium` select the requested thinking setting. Scores require exact text after stripping surrounding whitespace. |
| [check_retrieval.py](../check_retrieval.py) | Trains a separate BGE-M3 adapter on the five bundled guides. It excludes the challenge entries and associated aliases from training, keeps them searchable and scores 12 questions. Choose a separate `--output-dir` or use `output/retrieval-check/`. |
| [evaluate.py](../evaluate.py) | Compares retrieval before reranking, then scores complete answers for the selected method. Default scoring uses offline extraction. Try `--no-cross-encoder` to measure the reranker’s contribution, or `--local-llm` to measure the tuned Qwen selector offline. Only `--gemini` requests remote selections. |
| [qa_check.py](../qa_check.py) | Runs independent questions offline against the current library or just the five bundled guides. Use `--calibration FILE` for a compatible cutoff or `--local-llm` for the local selector. [Choose the set and read the report](#read-the-independent-qa-report) to distinguish incorrect answers from execution errors. |
| [lab.py](../lab.py) `rerank` or `stress` | Compares ranking before and after reranking on the bilingual benchmark, or runs an in-process synthetic workload with mocked answers. |

[Evaluation metrics](../rag_agent/ranking/evaluation.py) distinguish finding the answer from quoting it. Hit@1 and Hit@4 count questions with any matching chunk in the first one or four positions. Recall@4 measures the share of matching chunks retrieved, precision@4 uses four slots, and mean reciprocal rank (MRR) rewards the earliest match.

In `evaluate.py`, the approximate check looks for an exact substring or at least 60% word coverage within one verified quote from the expected source. It also compares numbers and basic negations. The exact check requires the entire quote to match the reference after whitespace normalization. These checks do not establish semantic correctness. Faithfulness measures verbatim attribution over cited answers. Only explicit refusals earn credit on the separate set of 30 unsupported questions. Errors, fallbacks and latency are reported separately.

`evaluate.py` compares the saved split fingerprint with the current examples. It skips adapters with missing or mismatched metadata. An explicit incompatible request for `my-model` fails. With a different split seed or share, pass matching `--seed` and `--holdout` values. Keep the default split for comparisons involving the standard calibration or quote-selection datasets.

`--all` includes training questions, so use it only for a diagnostic check. It excludes the search adapter even when `.env` selects it. Use the held-out run for `--embedding my-model`, `--candidate-dir`, `--local-llm` or a trained reranker. If `ATLAS_CROSS_ENCODER_DIR` points to a trained reranker, use `--all --no-cross-encoder` to run the diagnostic without it.

### Read the independent QA report

Run `.\.venv\Scripts\python.exe -X utf8 qa_check.py` to score the current library using local extraction. The default [library test](../evals/test-v2.json) contains 56 answerable and 15 unsupported questions. The default report is `output/qa/test-v2-report.json`. Treat it as a regression check. Some questions informed rule development.

For a comparison independent of uploads and Wikidata refreshes, use the [guide test](../evals/guide-questions.json). Its 40 questions include 24 answerable and 16 unsupported requests. The set covers English and Vietnamese.

```powershell
.\.venv\Scripts\python.exe -X utf8 qa_check.py --bundled-only --set evals/guide-questions.json --report output/qa/guide.json
```

`--bundled-only` selects the five files in `data/Atlas/` without opening the upload database. `--set` chooses the questions independently. Use a separate `--report` for each run, since changing the set alone leaves the default report path unchanged. When comparing runs, check `test_set_sha256`, `bundled_only`, `documents` and `split_fingerprint`. Keep both sets out of training, calibration and model selection.

| Report field | How to interpret it |
| --- | --- |
| `stale_labels` and `skipped_stale` | Atlas checks the named source, entry and expected text against the current library. A question is skipped only if a required part has no valid alternative left. Skipped questions do not enter the scores. |
| `summary`, `by_category` and `by_split` | Compare citation coverage, verbatim attribution, expected evidence and correct refusals. Expected evidence requires a faithful quote from a matching entry for every part. The split breakdown covers answerable questions. Overall latency includes unsupported questions too. |
| `failures` and `rows` | Inspect each missed question, cited sources, answer preview and any execution error. An unsupported request earns credit only for an explicit refusal. |

**Check both the exit code and the report.** After writing the report, the command returns 1 if `summary.errors` is nonzero or no questions could be scored. A completed run with wrong answers, fallbacks or some skipped questions can return 0. A setup error can stop the command before it writes anything. Check the report’s `created` timestamp before relying on an existing file.

**Compare saved runs.** The command below pairs questions by ID and excludes 26 items whose text or failures informed rule development. It reads the two saved reports without loading the models. The remaining 41 answerable and four unsupported questions give a useful cross-check, though four cases cannot support a reliable refusal estimate.

```powershell
.\.venv\Scripts\python.exe -X utf8 qa_check.py --compare output/reranker-tuning/base-qa.json output/reranker-tuning/qa.json --exclude evals/test-v2-exposed.json
```

The `intervals` field reports uncertainty around each rate. For `evaluate.py`, the bootstrap groups questions by entry. For the guide and regression reports, Wilson intervals count individual questions. Questions about the same fact may be correlated. Keep the blind guide file out of development, and collect new questions for any later round of rule changes.

### Change a local model

| Goal | Procedure and effect |
| --- | --- |
| Adapt embeddings to the library | [finetune.py](../finetune.py) `--dry-run` prints the proposed train and test questions locally. A normal run may replace `output/models/my-model/`. Use `--candidate-dir` for experiments. Only select `EMBEDDING_MODEL=my-model` after a successful installation. Restart to load it. |
| Calibrate sentence selection | [calibrate_cross_encoder.py](../calibrate_cross_encoder.py) selects the cutoff that maximizes the weaker of two rates, keeping correct top sentences and declining unsupported questions. Balanced accuracy breaks ties. A plain run replaces the reranker’s `atlas-threshold.json`. Use `--report` or `--candidate-dir` to test a cutoff separately. |
| Tune a cross-encoder | Follow [the reranker workflow](#train-and-check-the-reranker) to label examples, fit a LoRA adapter, export a separate INT8 model, calibrate its cutoff and test it alongside the original. |
| Replace the linear search weights | [train.py](../train.py) fits TF-IDF, BM25 and semantic weights using the specified dataset, defaulting to the fictional [Atlas examples](../ranking_models/atlas.json). A successful run replaces `ranking_models/ranker.json` and writes a metrics report. |
| Try a neural ranker | [lab.py](../lab.py) `train` saves a candidate under `output/runs/`. Use `status`, `exam [version]`, `promote VERSION` or `rollback`. Selection checks validation metrics and benchmark compatibility. |
| Try a research routing policy | [lab3.py](../lab3.py) `train` saves a candidate under `output/adaptive/`. Use `status`, `inspect "question"`, `promote VERSION`, `exam` or `rollback`. The exam measures the active policy against the frozen benchmark routes. |

**How the embedding adapter is chosen**

[Pair generation](../rag_agent/ranking/finetuning.py) uses FAQ questions, glossary terms, aliases, bilingual paraphrases and record fields. All questions from one entry stay together. Entries sharing a normalized question also stay together, including chains of aliases. The defaults reserve 25% of groups with seed 42. The remaining groups supply up to four validation folds. The optimizer contrasts only labeled training passages. Validation and test retrieval still search the entire collection.

The trainer compares regularization strengths and installed bases on validation MRR. BGE-M3 is the required reference. Qwen3-Embedding is optional. Passage vectors stay fixed while a 1,024 × 1,024 matrix transforms questions. Atlas computes updates in the space spanned by the training vectors and reconstructs the complete matrix for inference. Query embeddings are computed individually to reproduce live INT8 inference. Ties favor an unchanged encoder. Plain Qwen can be packaged with an identity matrix.

For each adapter, Atlas measures how closely questions match the correct passages in folds that were excluded from fitting. It takes the second percentile of these similarities, subtracts 0.05 and enforces a minimum of 0.30. The reference BGE-M3 search uses its live cutoff of 0.30. Validation applies the search cutoff before ranking so weak matches cannot inflate the score.

By default a candidate must beat BGE-M3 on validation to qualify for automatic installation. With `--base qwen3-embedding`, only Qwen and its adapter compete in validation. In both cases the winner must match or exceed BGE-M3 on held-out MRR and Recall@4 and lose at most 0.02 MRR on the fictional benchmark. Exit code 2 can indicate a deliberate decision to skip installation. `--force` bypasses these checks. The installer stages the model, writes its settings last, and tries to restore the previous model if moving the new directory fails.

**Compare candidates without changing the running model**

Choose a new directory for each adapter trial. Compare the candidate and BGE-M3 with their own calibration reports. These commands require BGE-M3 and the cross-encoder. Keep the library, split and reranking settings fixed. The evaluation checks the search method, reranker revision, candidate count and any recorded split fingerprint. An adapter calibration must also match the adapter version. For a controlled comparison, unset `ATLAS_CROSS_ENCODER_DIR` and enable both `ATLAS_CROSS_ENCODER` and `ATLAS_RERANK`.

```powershell
.\.venv\Scripts\python.exe -X utf8 finetune.py --candidate-dir output/trial-01
.\.venv\Scripts\python.exe -X utf8 calibrate_cross_encoder.py --candidate-dir output/trial-01
.\.venv\Scripts\python.exe -X utf8 evaluate.py --candidate-dir output/trial-01 --calibration output/trial-01/calibration.json --report output/trial-01/evaluation.json
.\.venv\Scripts\python.exe -X utf8 calibrate_cross_encoder.py --embedding bge-m3 --report output/trial-01/bge-calibration.json
.\.venv\Scripts\python.exe -X utf8 evaluate.py --embedding bge-m3 --calibration output/trial-01/bge-calibration.json --report output/trial-01/bge-evaluation.json
```

The trial directory contains `adapter.npz`, `atlas-model.json` and `report.json`. Check `chosen`, `candidate`, `eligible` and `installed` separately. A trial can contain a trained challenger even when the unadapted reference wins. To return to the reference after a normal installation, set `EMBEDDING_MODEL=bge-m3` and restart. Use `local-tfidf` if no dense encoder is available.

### Train and check the reranker

The cross-encoder reads each question together with one passage or sentence. It can reorder a shortlist and decide when the strongest evidence is still too weak to quote. It cannot recover a document that the first search missed.

**Set up once**

These downloads need network access. Use the project environment for inference and a separate environment for PyTorch. The [training manifest](../rag_agent/ranking/reranker_base.json) records the expected file sizes and hashes.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-bge.txt
.\.venv\Scripts\python.exe download_model.py --model bge-m3
.\.venv\Scripts\python.exe download_model.py --model bge-reranker
.\.venv\Scripts\python.exe download_model.py --model bge-reranker-train
.\.venv\Scripts\python.exe -m venv output\venvs\reranker
.\output\venvs\reranker\Scripts\python.exe -m pip install -r requirements-reranker.txt
```

**Train locally**

Leave `ATLAS_CROSS_ENCODER_DIR` unset for all base-model commands and enable both `ATLAS_CROSS_ENCODER` and `ATLAS_RERANK`. Keep the library and search settings fixed. Only include material you are authorized to train on. The local pairs file contains original text. Save any earlier trial you need before using the standard output folders again.

```powershell
.\.venv\Scripts\python.exe -X utf8 finetune_reranker.py data
.\output\venvs\reranker\Scripts\python.exe -X utf8 -u finetune_reranker.py train --threads 6 --epochs 2 --accumulate 4 --rank 16 --lr 0.0001 --max-group 8 --eval-every 50
.\output\venvs\reranker\Scripts\python.exe -X utf8 finetune_reranker.py export --threads 6
```

1. `data` collects real passage and sentence candidates from BGE-M3 and BM25. It sets aside whole entries for validation. It discards ambiguous labels and keeps withheld entries out of training negatives. Check the counts and split identifier in `output/reranker-tuning/data.json`.
2. `train` fits low-rank updates to the frozen encoder. The loss rewards correct labels and placing answering texts above competing passages. Each validation check measures how often the model both ranks the right sentence first and clears the cutoff, and how often it declines unsupported requests. The average of those rates selects the checkpoint. Sentence Hit@1 and passage MRR break ties. Step zero can win.
3. Track `output/reranker-tuning/train-log.jsonl`. The final `train.json` records the selected step, settings and hashes. `export` verifies the checkpoint, merges the weights, checks ONNX scores against PyTorch and builds a separate INT8 model in `output/models/bge-reranker-atlas/`. The original download stays in place.

**Calibrate and test the two models**

Quantization can change scores. The `threshold` command verifies the saved split and replays the same validation questions through BGE-M3 retrieval and each INT8 reranker. Each model can select different candidate sentences. Keep the original model’s trial cutoff in a separate report so the running app keeps its existing settings.

```powershell
.\.venv\Scripts\python.exe -X utf8 finetune_reranker.py threshold --model-dir output/models/bge-reranker --report output/reranker-tuning/base-threshold.json
.\.venv\Scripts\python.exe -X utf8 finetune_reranker.py threshold
.\.venv\Scripts\python.exe -X utf8 finetune_reranker.py check --base-calibration output/reranker-tuning/base-threshold.json
```

Read `output/reranker-tuning/check.json` for the held-out passage and sentence scores, correct answers, refusals and latency. Test the full chat pipeline separately, using the same library and retrieval settings for both runs.

```powershell
$saved = $env:ATLAS_CROSS_ENCODER_DIR
try {
    $env:ATLAS_CROSS_ENCODER_DIR = ""
    $base = "output/reranker-tuning/base-threshold.json"
    .\.venv\Scripts\python.exe -X utf8 evaluate.py --embedding bge-m3 --calibration $base --report output/reranker-tuning/base-evaluation.json
    .\.venv\Scripts\python.exe -X utf8 qa_check.py --embedding bge-m3 --calibration $base --report output/reranker-tuning/base-qa.json

    $env:ATLAS_CROSS_ENCODER_DIR = "output/models/bge-reranker-atlas"
    $trial = "output/models/bge-reranker-atlas/atlas-threshold.json"
    .\.venv\Scripts\python.exe -X utf8 evaluate.py --embedding bge-m3 --calibration $trial --report output/reranker-tuning/evaluation.json
    .\.venv\Scripts\python.exe -X utf8 qa_check.py --embedding bge-m3 --calibration $trial --report output/reranker-tuning/qa.json
} finally {
    $env:ATLAS_CROSS_ENCODER_DIR = $saved
}
```

The temporary override ends with the block. To try a calibrated candidate in the app, set `ATLAS_CROSS_ENCODER_DIR=output/models/bge-reranker-atlas` with `EMBEDDING_MODEL=bge-m3` and restart. Remove the override and restart to return to the download. Never adjust training labels or thresholds to fit the held-out reports.

### Prepare quote-selection data

[make_gemini_tuning_data.py](../make_gemini_tuning_data.py) builds examples locally for Qwen or optional Gemini tuning. Use `--bundled-only` to restrict inputs to the five guides in `data/Atlas/`. Without it, even passages that are only competing candidates can come from the full library, including uploads. Review both JSONL files before sharing them. The separate `evaluate.py --gemini` command also sends excerpts, even with local document settings.

Before retrieval, Atlas groups entries with their aliases and reserves 25% of groups for testing using seed 42. The builder’s `--seed` and `--validation-share` control the subsequent validation split. The training index excludes validation and test entries. The validation index excludes test entries. Both filter copies of excluded answer text. Only verified quotes can become positive labels. Unsupported parts target an empty selection.

`--practice-negatives` requires `--bundled-only` and adds 40 bilingual practice questions. `--augment` keeps the original examples and adds a second example for half the eligible training positives, rounded up. Each extra example swaps the correct passage with another candidate and updates its index. Validation keeps the original order.

`output/gemini-tuning/` contains `train.jsonl`, `validation.jsonl` and `stats.json`. Use `--output-dir` for a separate audit copy. Keep the exact files used for a model. Evaluation checks their combined digest and looks for held-out questions and answers in the examples. Filters can miss sensitive data and paraphrased facts.

Cloud tuning is a separate, billable operation. [tune_gemini.py](../tune_gemini.py) reads existing Cloud Storage URIs and requires `--i-understand-data-is-uploaded` to submit a Vertex AI job. `--status JOB` checks it. Configuring the returned endpoint changes the shared Gemini client for **both** general replies and quote selection. The [README](../README.md) explains the cloud setup.

### Train and check the local quote selector

Qwen3-0.6B selects evidence from passages that retrieval has already found. This is a separate model from Qwen3-Embedding. Use a fresh training environment for PyTorch and keep the lighter inference packages in the Atlas environment.

**Prepare the environments once**

The comparison below uses the downloaded BGE-M3 encoder and the original cross-encoder. Use the setup below on a fresh installation. Keep `ATLAS_CROSS_ENCODER_DIR` unset, `ATLAS_CROSS_ENCODER=true`, `ATLAS_RERANK=true` and `ATLAS_CROSS_CANDIDATES=4`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-bge.txt -r requirements-local-llm.txt
.\.venv\Scripts\python.exe download_model.py --model bge-m3
.\.venv\Scripts\python.exe download_model.py --model bge-reranker
.\.venv\Scripts\python.exe download_model.py --model qwen3-0.6b
.\.venv\Scripts\python.exe -m venv output\venvs\llm
.\output\venvs\llm\Scripts\python.exe -m pip install -r requirements-llm.txt
```

These installation and download commands need network access. The remaining steps use the local library and downloaded weights. For a fresh run, preserve any earlier training files, reports and model folders you want to compare before using the standard output paths.

**Prepare the examples and measure the base**

```powershell
.\.venv\Scripts\python.exe -X utf8 make_gemini_tuning_data.py --bundled-only --practice-negatives --augment --embedding bge-m3
.\.venv\Scripts\python.exe -X utf8 calibrate_cross_encoder.py --embedding bge-m3 --report output/local-llm/bge-calibration.json
.\output\venvs\llm\Scripts\python.exe -X utf8 finetune_llm.py --export-base
.\.venv\Scripts\python.exe -X utf8 -m rag_agent.llm.evaluate --model output/models/local-llm-base --threads 4
```

**Train, validate and compare**

```powershell
.\output\venvs\llm\Scripts\python.exe -X utf8 finetune_llm.py --epochs 3 --threads 8
.\.venv\Scripts\python.exe -X utf8 -m rag_agent.llm.evaluate --threads 4
.\.venv\Scripts\python.exe -X utf8 -m rag_agent.llm.evaluate --threads 4 --rotate
.\.venv\Scripts\python.exe -X utf8 evaluate.py --local-llm --embedding bge-m3 --calibration output/local-llm/bge-calibration.json --report output/llm-held-out.json
.\.venv\Scripts\python.exe -X utf8 qa_check.py --local-llm --embedding bge-m3 --calibration output/local-llm/bge-calibration.json --report output/llm-independent.json
```

1. The loader verifies that targets are literal spans in their numbered passages. It rejects overlapping training and validation questions and training passages containing a full validation answer. The trainer skips examples above 2,048 tokens and logs the counts.
2. The trainer freezes Qwen’s original weights and fits small LoRA matrices on its attention and feed-forward projections. The loss covers answer tokens only. Follow `output/local-llm/train.log` for progress. `--time-only` estimates the runtime from a few examples.
3. After each epoch the trainer checks validation loss. If no epoch improves on the base, it keeps the previous export. The default command runs fitting, merging and export in separate processes so Windows can release the weights between stages. `--adapter-only` stops after fitting. To retry a failed merge, use `--merge-only` with the same Python environment. It checks the saved LoRA weights, settings and base revision. `--export-only` rebuilds `output/models/local-llm/` from a successful merge without retraining.
4. Compare the untuned and tuned validation reports in `output/local-llm/`. Inspect exact quote matches, valid responses, copied text and correct refusals. The validation set helped choose the epoch. Use the separate held-out pipeline report to assess new questions, including retrieval, checks, fallbacks and latency. The optional `--rotate` check moves each leading passage to the end without changing the expected quote. A large score drop points to dependence on passage order.
5. Set `ANSWER_LLM=local` in `.env` and restart to try the exported selector. When the selector is unavailable, Atlas can fall back to local extraction. Set `ANSWER_LLM=off` to use extraction directly. Remove the setting to restore Gemini when configured. **Chat** still uses Gemini for general generated replies. **This PC** always uses offline extraction. An explicit `evaluate.py --gemini` run sends questions and candidate passages to Gemini.

**Identify the export you tested.** New base and tuned exports include [`atlas-runtime.json`](COMPONENTS.md#stored-data). It records the precision and file hashes. The selector validation report records these under `runtime` and includes `validation_sha256`. For current tuned exports, the pipeline reports include `local_run.runtime`. If the recorded hashes disagree with the files, evaluation stops. Keep the export together with its matching metadata and dataset. The app’s initial readiness check only checks for the required files and runtime package.

### Check whether the selector relies on passage order

Leave `ATLAS_LOCAL_SELECTOR=standard` for the first run. The optional position trial starts from that adapter and keeps the same training and validation files. It rearranges the training passages and records new passage indices for the same quotes. It checks the mean loss per target token over two presentations of each validation example, once in its original order and once with the first passage moved to the end. These are the same 32 examples, so the combined check still has 32 independent rows at most.

```powershell
.\output\venvs\llm\Scripts\python.exe -X utf8 finetune_llm.py --position-trial --epochs 1 --threads 8 --seed 42 --lr 0.00005
$trial = "output/local-llm/position-trial/onnx"
.\.venv\Scripts\python.exe -X utf8 -m rag_agent.llm.evaluate --model $trial --threads 4 --report output/local-llm/position-trial/ordinary.json
.\.venv\Scripts\python.exe -X utf8 -m rag_agent.llm.evaluate --model $trial --threads 4 --rotate --report output/local-llm/position-trial/rotated.json
```

The trial writes separate adapter, merged and ONNX folders under `output/local-llm/position-trial/`. Check the exit status and timestamps before using them. A failed trial leaves previous files intact. Select an export based on validation before running the held-out checks. To test the second export, set `$env:ATLAS_LOCAL_SELECTOR = "position-trial"` in PowerShell and repeat the two `--local-llm` checks above with new report filenames. Return to `standard` afterwards. For the web app, the same selector setting only applies with `ANSWER_LLM=local`. Restart after a change.

## Troubleshoot

| Observation | Where to look first |
| --- | --- |
| Server appears unavailable | Run `serve.py --status` with the same port. The Windows PC launcher uses port 8765. Its hidden server logs errors to `output/atlas-server.log`. |
| Sign-in or a question returns `429` | Wait 60 seconds before retrying. The server has [separate limits](COMPONENTS.md#request-rules) for failed sign-ins and questions. After ten failed sign-ins, even valid credentials have to wait. During that pause `serve.py --status` can fail to identify Atlas while `/health` remains available. |
| Browser shows local answers or a provider error | Run `main.py --stage check`. Verify the [provider settings](COMPONENTS.md#configuration), restart and refresh the browser. Check model access and quota separately. |
| A file is listed but absent from results | Check readability, format, size and extraction limits. CSV is for analysis. For an upload, use interactive chat. A one-shot local search only sees folder files. |
| A matching passage appears in `search` but the answer declines | Check complete sentences, requested fields, provenance and conflicting sources. The chat pipeline can expand queries and apply stricter evidence checks than passage search. |
| A search method is absent or slow | Check the [dependencies and model files](COMPONENTS.md#search-methods). First use can include model loading and document encoding. The cross-encoder scores pairs individually. |
| A PC request is refused | For `403`, confirm fixed drives are configured, restart after changes and open a fresh tab with the launcher. For `409`, wait for the current PC question to finish. Files changed since the last scan may need the next scan. |
| A correction is missing from training | Check the local source, saved approval and current text. Repeated or conflicting labels and overlaps with benchmark questions are filtered. |
| A knowledge refresh fails | Check the topic mapping, public IDs, connectivity and locally edited output files. Preserve custom notes outside the managed knowledge folder. |

[Back to the overview](#how-atlas-works) · [Component reference](COMPONENTS.md) · [Project README](../README.md)
