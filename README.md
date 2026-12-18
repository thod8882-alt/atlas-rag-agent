# Atlas

Atlas answers English and Vietnamese questions about local documents or selected public LangChain guides. It searches locally, reranks passages and checks each proposed quote against the source before showing a citation. The included documents are fictional. This learning project uses AI-generated code and tests.

## Run on Windows

Use PowerShell in the project folder. The following setup was tested with 64-bit Python 3.14.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe serve.py
```

Open [Atlas on this computer](http://127.0.0.1:8765/) and ask **What is the archive room access code?** The answer should include `ATLAS-742` and cite [atlas_lab.md](data/atlas_lab.md). Try **Phòng lưu trữ mở cửa lúc nào?** or type `/help`. Use Ctrl+C to stop the server.

## Enable Gemini

Standard search works offline without a key. To let Gemini select quotes, copy [.env.example](.env.example) to `.env` if that file does not exist. Set `GEMINI_API_KEY` in your local editor and restart the server. You can change `GEMINI_MODEL` to a supported Gemini model ID. The default is `gemini-3.5-flash-lite`.

During document chat, Atlas can send your current question and matching excerpts to Gemini. It uses history and saved notes locally to find relevant passages. If the provider is unavailable, Atlas labels the local fallback. Quotes preserve the source language. Check that each quote answers the question.

The server listens on localhost. Set `ATLAS_PASSWORD` to require sign-in as `atlas`. Chats and uploads are stored unencrypted in `output/`. Keep that directory and `.env` private. Use documents you have permission to process. Web search downloads the configured public guides.

## Search and reranking

The default search uses TF-IDF. For four results, the [reranker](rag_agent/knowledge/reranking.py) considers up to 16 passages. It combines the original rank with concept and phrase matches in the strongest sentence. Disable it with `--no-rerank` for one CLI run or `ATLAS_RERANK=false` in `.env` for the server.

```powershell
.\.venv\Scripts\python.exe main.py --stage check
.\.venv\Scripts\python.exe main.py --stage offline --question "Who coordinates training?"
.\.venv\Scripts\python.exe main.py --stage chat
.\.venv\Scripts\python.exe lab.py rerank --embedding local-bm25 --split test
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

The comparison measures first-source accuracy, recall and abstentions on a [fictional benchmark](training/benchmark.json). It uses the same candidate pool for both orders. The tests use mock Gemini responses.

## Optional search models

For trained, advanced and neural search, install the optional packages and download the verified encoder. Restart the server to enable these modes and `/research`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe download_model.py
```

The repository includes trained weights. Use `train.py` for the hybrid ranker, `lab.py` for neural ranking and `lab3.py` for routing experiments. Model training runs locally. Approved corrections are included only when you use `--feedback` with the experiment scripts.

## Code map

| Directory | Purpose |
| --- | --- |
| [assistant](rag_agent/assistant/) | Chat, Gemini requests, answer verification and research |
| [knowledge](rag_agent/knowledge/) | Document loading, indexing, retrieval and reranking |
| [ml](rag_agent/ml/) | Ranking models, training and evaluation |
| [web](rag_agent/web/) | FastAPI, browser UI, feedback and usage counters |
| [tools](rag_agent/tools/) | Local calculations, CSV analysis and tutoring |
| [tests](tests/) | Offline tests for each component |
