# Private Telegram and Redis setup

With the bot in `/files` mode, send `/reference What is Jupiter?` to look up the public snapshot. Telegram receives the cited excerpt and source links.

Start with the [Windows installation](../README.md#start-on-windows). Run commands from the project root. The [Telegram client](../rag_agent/integrations/telegram.py) is a separate process. Starting the browser server alone never starts a Telegram bot.

## Message flow

```mermaid
sequenceDiagram
    participant T as Telegram
    participant B as Private bot
    participant F as FastAPI
    participant A as Document agent
    participant R as Redis
    B->>T: getUpdates with saved offset
    T-->>B: Private message
    B->>B: Check owner, chat type and update ID
    B->>F: GET /api/state for request token
    B->>F: POST /api/ask with source and chat ID
    F->>A: Plan, search and grade
    opt Redis enabled and one eligible question
        A->>R: Look up exact evidence key
        R-->>A: Signed positions or miss
    end
    A->>A: Recheck positions or select and verify quotes
    opt New verified selection
        A->>R: Save positions with expiry
    end
    A-->>F: Answer, citations and trace
    F->>F: Save conversation in SQLite
    F-->>B: Result and chat ID
    B->>T: sendMessage with cited answer
```

## First connection

1. Start `.\.venv\Scripts\python.exe serve.py`. If a server was running before the update, restart it.
2. In another window, run `.\.venv\Scripts\python.exe -m rag_agent.integrations.telegram --check`. This checks the local FastAPI connection and reports cache settings without contacting Telegram. If you use `serve.py --port 8766`, add `--port 8766` to each bot command.
3. Create a dedicated bot using [BotFather](https://t.me/BotFather). Paste its token into the ignored local `.env` as `TELEGRAM_BOT_TOKEN`. Keep the example file blank. Run `.\.venv\Scripts\python.exe -m rag_agent.integrations.telegram --identify` and send the displayed one-time command to the bot privately. This mode reads updates, prints the matching numeric sender ID locally and exits. It neither grants access nor sends an answer.
4. Set `TELEGRAM_OWNER_ID` to your verified numeric user ID in `.env`. Use a single positive ID. Group chats, other accounts, bot senders and forwarded messages are ignored.
5. Run `.\.venv\Scripts\python.exe -m rag_agent.integrations.telegram`. Send `/start` and try the [Emberfall example](../README.md#try-a-game-walkthrough) after uploading the guide in the browser.

The client uses the configured local `ATLAS_PASSWORD` if set, obtains a fresh request token from FastAPI and refuses public demo mode. The Bot API and localhost use separate HTTP sessions. Run one poller per token. [Telegram long polling](https://core.telegram.org/bots/api#getupdates) cannot run while a webhook is configured.

| Message | Action |
| --- | --- |
| `/start` or `/help` | Show commands and the current mode. |
| `/files` | Start a new conversation about the personal library. This is the initial mode. |
| `/guides` | Start a conversation about the selected public LangChain pages. |
| `/chat` | Start a general conversation using configured Gemini credentials. |
| `/new` | Reset the current chat reference. The earlier conversation remains in Atlas. |
| `/trace` | Show the previous document turn's search rounds, passages and answer-model calls. |
| `/status` | Check FastAPI access and read process-level cache statistics. |
| Plain text | Ask up to 2,000 characters. The client splits long replies into plain-text messages. |

The bot supports text only. Upload documents in the browser. The bot does not forward arbitrary slash commands, access PC search or expose the server on the internet.

## What gets stored

- Telegram receives the incoming question and outgoing response. Use a dedicated bot with a private account you control. Stop the bot with Ctrl+C and revoke its token in BotFather if the token is exposed.
- SQLite stores bot turns in the same personal library as browser turns. The bot keeps its mode, current chat ID, numeric update offset and a short count summary under `output/telegram/`. A filename includes the bot and owner IDs. It reserves an update before asking Atlas to avoid duplicate model requests. If delivery fails, check the saved chat in the browser. The bot does not automatically replay that turn.
- The [optional cache](../rag_agent/integrations/cache.py) records a keyed digest and signed quote positions. It stores no document text, prompts, source names or completed answers. A key depends on the library, source mode, retrieval and answer settings, question, resolved context and ordered candidate passages. A fresh process uses a fresh signing key. Restarting the server makes old entries unusable until they expire.
- Redis does not replace retrieval. Atlas checks the current passages on every turn and validates the exact spans on each hit. Multi-part requests, general Chat, PC search, model-requested extra searches, conflicts, abstentions and provider failures do not populate the cache. Redis is disabled in the public demo.

## Redis on Windows

Use [the included Compose service](../compose.redis.yaml) or an existing Redis server on localhost. The Compose service publishes only `127.0.0.1:6379`, disables disk snapshots and append-only persistence, and caps memory at 64 MB. On Windows with Ubuntu in WSL, an existing Redis instance reachable at `127.0.0.1:6379` can use the same settings.

```powershell
docker compose -f compose.redis.yaml up -d --wait
.\.venv\Scripts\python.exe -m pip install -r requirements-redis.txt
```

Set these values in `.env`, then restart the FastAPI server.

```dotenv
ATLAS_REDIS_URL=redis://127.0.0.1:6379/0
ATLAS_REDIS_TTL=300
```

The [Redis client](https://redis.io/docs/latest/develop/clients/redis-py/) accepts `redis://` and `rediss://` here. Leave query parameters out. The expiry must be 1–86,400 seconds. The server uses [SET with an expiry](https://redis.io/docs/latest/commands/set/). Clear the URL and restart to disable caching.

## Troubleshooting

- **Cache off** — Check the optional Python dependency, URL and expiry. `--check` reads configuration and counters. To test the connection, ask the same question in two fresh chats and inspect `/status`. An enabled cache with rising errors indicates a connection or validation problem. Answers still work.
- **No Telegram answers** — Check that both processes are running, the token belongs to your bot, and the private sender ID matches `TELEGRAM_OWNER_ID`. Use `/new` if you deleted the active conversation in the browser.
- **Chat needs credentials** — Switch to `/files`. Set `ANSWER_LLM=off` to select quotes on your PC. Telegram still receives the question and reply.
- **Stop** — Press Ctrl+C in each terminal. If you started the bundled Redis service, run `docker compose -f compose.redis.yaml down`.

The [integration tests](../tests/assistant/test_integrations.py) run offline with synthetic messages, an isolated library and test doubles for Redis and Telegram.
