# Atlas security review

Date: 2026-12-22. Scope: the whole repository, with fixes limited to `rag_agent/web/`.
Method: code reading of every route and data flow, a git-history secret scan, a dependency
audit (pip-audit against the exact `.venv` versions), and live probes of the real server on
`127.0.0.1:8799` with a scratch library, both without and with `ATLAS_PASSWORD`.

Threat model: Atlas binds to `127.0.0.1`, so attackers are (a) web pages open in your browser
(cross-site requests, DNS rebinding), (b) other programs or Windows accounts on the same PC, and
(c) untrusted content Atlas reads (uploads, Wikidata, LangChain docs, files on your PC).

## Summary

| # | Severity | Status | Finding |
|---|---|---|---|
| S1 | Medium | Fixed | A PC question held the global write lock, so one slow PC search blocked every chat and upload |
| S2 | Medium | Fixed | The "Ask this PC" session token never expired and was shared by every unlocked tab |
| S3 | Medium | Open (main session) | Known-vulnerable indirect dependencies in `.venv`, plus unused LLM SDKs |
| S4 | Low | Fixed | Error messages could show absolute file paths |
| S5 | Low | Fixed | No limit on `ATLAS_PASSWORD` guesses |
| S6 | Low | Fixed | Missing `Cross-Origin-Opener-Policy` and `Permissions-Policy` headers |
| S7 | Low | Open (Codex/user) | `knowledge.json` refreshes Wikidata every minute |
| S8 | Low | Open (Codex, Algorithms lane) | Wikidata and LangChain responses are read without a byte cap |
| S9 | Low | Open (docs) | Without `ATLAS_PASSWORD`, any program or Windows account on the PC can use Atlas |
| S10 | Info | Check | `.env` grants Modify to two unrecognised Windows accounts |
| S11 | Info | Note | Chats are stored in plain text in `output/library.sqlite3` |

No critical or high-severity issues were found. Git history (5 commits) contains no keys,
tokens or private keys, and `.env` was never committed.

## Fixed in this review (server.py, tests in tests/web/test_security.py)

**S1 — PC questions no longer block the app** (`rag_agent/web/server.py`, middleware and `ask_pc`).
`POST /api/pc/ask` went through the library's single write lock. A PC answer reads up to 20
files and runs the embedding model and the cross-encoder, so the whole app answered 409 until it
finished; anyone holding a PC session could keep it busy. PC routes now skip the library lock and
use their own lock (one PC question at a time, others get 409). The question rate limit is now
counted under a lock, because chats and PC questions can run together. A PC question also waits for
the startup model load instead of loading the models a second time.
Test: `test_a_slow_pc_question_does_not_block_chat_or_uploads`.

**S2 — PC sessions expire** (`unlock_pc`, `authorized_pc`). One token was created at start-up and
handed to every unlocked tab for the life of the server (days). Each unlock now gets its own
random session that expires after 8 hours (`PC_SESSION_SECONDS`); at most 16 are kept, and checks
compare against every live session. After expiry the tab shows "Use Open Atlas PC.cmd to unlock
this tab." Test: `test_pc_sessions_expire_and_each_unlock_gets_its_own`.

**S4 — No paths in error messages** (`safe_detail`). `ValueError` text was returned to the browser
as-is, so an error from a library or PC read could include `C:\Users\...` paths. Absolute Windows,
UNC and POSIX paths are now replaced with `[path]` and messages are capped at 300 characters, in
both the JSON and the streamed routes. Normal messages, relative names and URLs are unchanged.
Tests: `test_error_details_never_reveal_absolute_paths`, `test_streamed_errors_never_reveal_absolute_paths`.

**S5 — Password guessing is throttled** (`_check_request`). After 10 wrong Basic-auth attempts in a
minute (`FAILED_SIGNINS_PER_MINUTE`), every sign-in check answers 429 with `Retry-After: 60` until
the window passes. The correct password waits too, otherwise 429-vs-200 would still confirm a guess.
A browser's first request without credentials is not counted, and `/health` stays open.
Test: `test_repeated_wrong_passwords_are_throttled`.

**S6 — Isolation headers.** Added `Cross-Origin-Opener-Policy: same-origin` and a
`Permissions-Policy` that turns off camera, microphone, geolocation, payment, USB, serial and
Bluetooth. Test: `test_isolation_headers_are_sent`.

## Open items for other owners

**S3 — Dependencies (main session / user).** pip-audit on the installed `.venv` (93 packages):

| Package | Installed | Fixed in | Pulled in by | Relevance to Atlas |
|---|---|---|---|---|
| urllib3 | 2.6.3 | 2.8.0 | requests | Redirect header leak and decompression-bomb issues in streaming; Atlas mostly disables redirects, and model downloads cap size and check sha256 |
| anyio | 4.13.0 | 4.14.2 | starlette, fastapi | IDN TLS and process-pool issues; not on Atlas's code paths |
| cryptography | 46.0.6 | 50.0.0 | google-auth | Bundled OpenSSL and certificate-verifier issues; Vertex AI path only |
| pyasn1 | 0.6.3 | 0.6.5 | google-auth | CPU blow-ups decoding hostile ASN.1; only your own key file is decoded |
| orjson | 3.11.7 | none yet | langgraph-sdk | Memory-safety bugs; nothing in Atlas imports it |

Fix, when no other job is running tests:

    .venv\Scripts\python.exe -m pip install "urllib3>=2.8.0" "anyio>=4.14.2" "cryptography>=50.0.0" "pyasn1>=0.6.5"

Also remove packages that are installed but neither listed in `requirements*.txt` nor imported
(`deepagents`, `langchain`, `langgraph`, `langgraph-sdk`, `langchain-anthropic`, `langchain-openai`,
`anthropic`, `openai`), or rebuild `.venv` from the requirements files. Then pin the fixed versions of
urllib3 and anyio in `requirements.txt`. `httpx2` (in `requirements-test.txt`) looked like a possible
typosquat of `httpx`; its metadata points at the pydantic organisation and Tom Christie, and the
Anthropic, Google GenAI and Hugging Face SDKs depend on it, so it appears genuine.

**S7 — Wikidata polling (Codex / user, `knowledge.json`).** `refresh_minutes: 1` re-checks
141 items every minute: 1,440 refreshes a day at 4 batched requests each, about 5,800 requests a day. That risks being
rate-limited or blocked by Wikimedia and is needless traffic. Use `1440` (daily) or the old 7-day default.

**S8 — Response size caps (Codex for `knowledge.py`, Algorithms lane for `indexing.py`).**
`knowledge._fetch` and `indexing.load_web_docs` call `response.json()` / `response.text` on the whole
body. Use `stream=True`, refuse a `Content-Length` over a few MB, and stop reading past the cap. HTTPS
and fixed hosts make this low risk.

**S9 — No password by default (docs).** Loopback is shared by every Windows account and every program on
the PC. Without `ATLAS_PASSWORD`, they can read chats, documents and memory notes and upload files
(PC search still needs a ticket from your own profile). Recommend setting `ATLAS_PASSWORD` on shared
or managed PCs; the README should say so in its setup section.

**S10 — `.env` permissions.** Besides you, SYSTEM and Administrators, two accounts shown only as SIDs
(`S-1-5-21-1198889819-…` and `S-1-5-21-3076661787-…`) can modify `.env`. They are probably sandbox
accounts used by coding agents. If you don't recognise them, remove them in the file's Security tab.

**S11 — Chat storage.** Questions and answers are kept in plain text in `output/library.sqlite3`
(ignored by git). Don't paste secrets into chats; Gemini requests already refuse credential-like text.

## Verified as sound

- **Network exposure:** `serve.py` binds `127.0.0.1` only, with no proxy headers. Host must be
  `localhost`/`127.0.0.1`, so DNS rebinding and look-alike hosts get 400 (probed).
- **Cross-site requests:** foreign `Origin` or `Sec-Fetch-Site: cross-site|same-site` gets 403. Every
  POST/DELETE needs the per-process CSRF token (probed).
- **Request framing and size:** Content-Length is required and chunked bodies get 411. JSON is capped
  at 32 KiB before parsing and uploads at 5 MiB (probed).
- **Static files:** an allow-list. `/static/../server.py`, encoded traversal and `.env` all get 404
  (probed). `/api/source` resolves names only through the library catalogue or the uploads table
  (`../../.env` and `C:\Windows\win.ini` get 400).
- **Uploads:**
  - Names are validated (no folders, dot-files, devices or other extensions; Windows paths are
    reduced to the bare name) and stored in SQLite. Nothing is written to disk.
  - HTML is reduced to text, and a `<script>` upload stores only its visible text (probed). Word
    files are size-checked inside the zip. PDFs are capped at 150 pages and 200,000 characters, with
    encryption refused.
- **Browser side:**
  - Strict CSP with no inline scripts or styles and no `unsafe-*`. `app.js` uses no `innerHTML`/`eval`.
  - Citation links must be `https:` and open with `noopener noreferrer`.
  - The service worker caches only the app shell, never `/api/` data, and removes itself when a
    password is set.
- **PC search (Codex):**
  - Answers are offline only, never sent to Gemini.
  - The ticket is single-use, valid for 90 s, read from the URL fragment and cleared from history.
  - Hidden, system, reparse-point, cloud-placeholder and secret-named files are skipped, links are
    not followed, and every read re-checks the path, root and file identity. The index stores tokens
    only (contentless FTS5).
- **Code execution:**
  - No pickle: `np.load(..., allow_pickle=False)`, with models as ONNX or safetensors.
  - Subprocesses use argument lists, never a shell.
  - Model downloads pin a revision, cap size and verify sha256.
- **Outgoing requests:** the Gemini key goes in a header, never the URL. Errors are generic, and
  credential-like text is refused before sending. Wikidata uses fixed IDs, no redirects, filters
  descriptions with `safe_text`, writes atomically and refuses links.
- **Secrets in git:** no secrets in git history or tracked files. `.env`, `output/` and `.venv/` are ignored.

## Re-running the checks

- Unit tests: `.venv\Scripts\python.exe -m unittest tests.web.test_security`
- Dependency audit: `pip-audit -r <(pip freeze) --no-deps --disable-pip`, from `output\venvs\tools`
- Live probes: start the app on a spare port with a scratch `Library`, then send requests with forged
  `Host`/`Origin` headers, chunked bodies, traversal paths and hostile upload names, without and with
  `ATLAS_PASSWORD`.
