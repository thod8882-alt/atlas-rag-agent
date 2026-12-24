# Chat harness

The harness lets **Chat** use tools. Gemini chooses the next step. Atlas checks it, runs it and sends back the result until Gemini answers. **My files** keeps its own [document agent](WORKFLOW.md#verify-an-answer), which the harness calls as one of its tools.

## Turn it on

Set `ATLAS_CHAT_TOOLS` in `.env` and restart Atlas.

| Value | Chat can use | Sent to Gemini |
| --- | --- | --- |
| `off` (default) | Nothing. The original conversation. | Your question and up to three recent exchanges |
| `on` | Calculator, forecasts, offline reference library, proposals to save a memory or file. The reference library is offered only when installed. | The above, short copies of up to eight older questions, tool results, Chat memories and the outcome of recent proposals |
| `files` | The above, plus searching, listing and reading Atlas files | The above, plus file names and the passages Gemini asks for |

`ANSWER_LLM=local` or `off` keeps files out of Chat even with `files` selected. Chat cannot reach **This PC**, the web or a shell, and no tool can save anything by itself. A tuned Vertex endpoint always uses the original conversation. To roll back, set `off` and restart.

## How one question runs

1. [context.py](../rag_agent/harness/context.py) selects recent turns and shortens older ones. Answers that cited files are left out when file access is off.
2. [prompts.py](../rag_agent/harness/prompts.py) builds the system prompt from sections. It describes files only when Chat can read them.
3. [model.py](../rag_agent/harness/model.py) sends the request. Gemini's messages go back unchanged because they carry signatures.
4. [tools.py](../rag_agent/harness/tools.py) checks the arguments and the permission, runs the tool and withholds text that looks like a credential.
5. [loop.py](../rag_agent/harness/loop.py) repeats this. It allows six requests to Gemini and four calls per round. After 90 seconds the next request must answer.

Each tool is marked `allow`, `ask` or `never`. An `ask` tool can only return a proposal.

## Saving with approval

Ask Chat to remember something or to create a file. The reply shows a card with the exact text and the files Atlas had read. **Approve** saves it and **Discard** closes it. Cards stay with the chat after a reload.

- **Memories** are one line of up to 400 characters. Chat uses them in later conversations, up to 3,000 characters at a time. See, add or delete them under **More → Memory → Chat**.
- **Files** are `.md` or `.txt`, up to 12,000 characters, and go into **My files** with a `chat-` prefix. They never replace a file. Delete them there like any upload.
- One question can make three proposals. Text with credentials or hidden characters is refused.
- Only the browser can approve. If you asked from another client, open the same chat in the browser.
- The public demo has none of this.

[actions.py](../rag_agent/harness/actions.py) holds the rules. The design and threat model are in [HARNESS_PLAN.md](HARNESS_PLAN.md).

To add a tool, add a `Tool` in `catalogue`, a label in [app.js](../rag_agent/web/static/app.js) and a task in [harness-tasks.json](../evals/harness-tasks.json).

## Check it

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests/harness -t . -q
.\.venv\Scripts\python.exe check_harness.py
```

The second command runs 35 English and Vietnamese tasks against a simulated Gemini. That verifies the tools and limits. It does not measure whether Gemini picks the right tool. `check_harness.py --live` measures that with synthetic files and uses your Gemini quota.

## My files

With `ATLAS_CHAT_TOOLS=files`, **My files** uses the same loop. It searches the files first and then answers in normal prose. For public subjects the files do not cover, it uses general knowledge and says so. It does not guess private facts. If Gemini fails, Atlas returns checked quotes instead. `/find`, `/hyde` and the settings `on` and `off` keep the strict quotes.

`search_open_library` reads the SQLite index of the installed Open Library directly. It checks each article against its hash before quoting it.

Atlas waits up to 30 seconds, once per question, when Gemini is busy or limits requests.

## Backup model

Set `ATLAS_LOCAL_MODEL=qwen3.5:4b` to keep answering when Gemini is offline, busy or out of quota. [Ollama](https://docs.ollama.com/windows) runs the model on this PC. Install it, then run `ollama pull qwen3.5:4b` (3.3 GB).

- Gemini always goes first. If it fails, [local.py](../rag_agent/harness/local.py) continues the same question with the tool results so far. The answer is labelled **Backup model on this PC**.
- Atlas only contacts Ollama on this computer and refuses hosted `cloud` models.
- It needs about 5 GB of free memory to load and unloads after two minutes. With less, Atlas skips it. **My files** then returns checked quotes, and **Chat** shows the Gemini error.
- It is slower and makes more mistakes than Gemini. Check important answers.
- It covers **Chat** and **My files** with `ATLAS_CHAT_TOOLS` set to `on` or `files`. `GEMINI_API_KEY` must still be set. `ANSWER_LLM` and the strict quote search are unchanged.

## Known limits

- Atlas checks the quotes returned by file search. It does not check the sentence Gemini writes from them.
- **Sources** lists every file that supplied text, even if the answer used only some of it.
- File text is screened for embedded instructions, but no filter catches all of them. Approval limits the harm, so read the card before you approve.
- **Stop** stops waiting. As in the other modes, Atlas finishes and saves the answer in the background, within the limits above.
- Turning tools off removes memories from new requests, but an earlier answer in the same chat may repeat one.
- File search can make up to two more Gemini requests to select quotes.
