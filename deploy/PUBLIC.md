# Deploying the Atlas public library

[Production app](https://atlas-rag-play.vercel.app) · [Health and counts](https://atlas-rag-play.vercel.app/api/health) · [Public references](https://atlas-rag-play.vercel.app/api/library)

The [public FastAPI app](online.py) and [browser](play/) are independent of the personal server. No personal database, bot token, model key, Redis connection or private index is required. Serve the app through FastAPI to enable reference lookup. Static hosting alone can only run the game fallback.

## Prepare the release

Run from a clean checkout of the reviewed revision. Install the [base dependencies](../requirements.txt) in a virtual environment as described in the [README](../README.md#start-on-windows).

```powershell
.\.venv\Scripts\python.exe -m rag_agent.ingestion.wikidata check
.\.venv\Scripts\python.exe -m deploy.evaluate_guides
.\.venv\Scripts\python.exe -m deploy.public_bundle
.\.venv\Scripts\python.exe -B -m uvicorn app:app --app-dir output/public-atlas --host 127.0.0.1 --port 8766
```

The [builder](public_bundle.py) checks source metadata and hashes, scans text, and writes an explicit file list. It takes the four Markdown guides from Git HEAD. If those source files change, use `python -m deploy.public_bundle --guides` to update the browser's checked-in copy after the guide commit.

Inspect [the local health endpoint](http://127.0.0.1:8766/api/health) and compare the counts with the [snapshot inventory](../public_sources/README.md). Open [the browser](http://127.0.0.1:8766/), ask about Jupiter, and check the cited passage and license. Use **Library** to check topic filtering. Test an unsupported recipe such as a bed in Terraria. Stop the local server with Ctrl+C.

## Publish and verify

Use only the reviewed contents of `output/public-atlas/` as the Vercel FastAPI project root. The build includes `app.py`, a Python runtime selection and the public assets. Keep deployment credentials in the hosting account. The public site has no dependency on a running personal server. A Git branch update and a production deployment are separate operations.

| Request | Expected behavior |
| --- | --- |
| `GET /api/health` | Reports separate counts for descriptions, excerpts and guides, with external models disabled. |
| `GET /api/library?q=Jupiter&scope=Space&limit=10` | Returns a filtered page of records with evidence, links, credits and license details. |
| `POST /api/ask` with JSON `{"question":"What is the capital of France?"}` | The answer names Paris, links to Wikidata item Q90 and carries the precise source text. |
| `GET /api/documents` and `GET /api/state` | Return HTTP 404. These personal endpoints are absent. |

The server reads a compressed snapshot into memory on first use. Topic and title lookup uses a shared read-only index. The browser requests only a page at a time. The game index is cached per selected game. A per-instance burst limit is best effort and does not guarantee a global quota. Browser fallback is limited to downloaded game guides.

For the independent Hugging Face Space demo, see [Space deployment](DEPLOY.md). For the separate cloud pilot, see [cloud deployment](cloud/README.md).
