# Atlas · Video game guide chatbot

Ask Atlas a gameplay question in English or Vietnamese. It searches a small collection of guides, quotes the relevant sentence and links to the source. **Local guides work offline with no API key.**

> **You** — How do I craft a bed in Minecraft?
>
> **Atlas** — To craft a bed in Minecraft, put three wool blocks of the same color in one row and three wooden planks in the row below. ([minecraft.md](game_guides/minecraft.md))

## Start on Windows

Open PowerShell in the project folder. These commands use 64-bit Python 3.14.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe serve.py
```

Open [Atlas at localhost:8765](http://127.0.0.1:8765/), keep **Local guides** selected and try a question below. Click the filename under **Sources** to check the answer. Press Ctrl+C in PowerShell to stop the server.

| Guide | Try asking |
| --- | --- |
| [Minecraft survival](game_guides/minecraft.md) | How do I survive my first night in Minecraft? |
| [Terraria crafting and housing](game_guides/terraria.md) | How do I make a Work Bench in Terraria? |
| [Stardew Valley farming](game_guides/stardew_valley.md) | How long do parsnips take to grow in Stardew Valley? |

Try **Làm sao để chế tạo giường trong Minecraft?** for a Vietnamese question. Quotes stay in the guide’s original language.

## How a question becomes an answer

```mermaid
flowchart TD
    Q["Ask in the browser or terminal"] --> G{"Which guides did you select?"}
    G -->|Local guides| L["Read the included guides and your game uploads"]
    G -->|Bedrock add-ons| W["Download selected Minecraft creator guides"]
    L --> I["Split the guides into passages and index them locally"]
    W --> I
    I --> T["Identify the game and split multi-part questions"]
    T -->|Game unclear| A["Ask which game you mean"]
    T -->|Ready to search| R["Find and rerank passages for each question"]
    R --> E{"Supporting evidence?"}
    E -->|Missing| M["Explain what could not be verified"]
    E -->|Conflicting| C["Show both sources and flag the conflict"]
    E -->|Found| P["Choose a quote locally or with Gemini"]
    P --> V{"Does the quote match the source and topic?"}
    V -->|Yes| S["Show the quote and its citation"]
    V -->|No| M
```

For example, ask **How do I make torches?** Both Minecraft and Terraria have a recipe, so Atlas asks which game you mean. Reply **Terraria** and it finds the recipe using Gel and Wood. If you choose **Minecraft**, the recipe uses coal and a stick.

This approach is called *retrieval-augmented generation* (RAG). Standard search uses keyword matching (TF-IDF), then compares the strongest sentences in up to 16 passages to choose four candidates. Atlas checks that the selected quote appears in a retrieved passage. A matching quote can still be incomplete or out of date, so check the guide for your game version.

## Add a game or change sources

- Choose **Local guides** to search the three starter guides and your game uploads. Open **Game guides** to add a Markdown, TXT, PDF or DOCX file. For another game, include a heading such as `# Game guide for Moon Tides` in the text. Add short, self-contained tips and include the game title in your question.
- **Bedrock add-ons** searches selected [Microsoft Minecraft creator guides](https://github.com/MicrosoftDocs/minecraft-creator/tree/main/creator/Documents) online. Try **What is a behavior pack?** Changing sources starts a new chat.

Atlas focuses on game guides. It has limited coverage, and it can miss game titles or subjects. Type `/help` for the available commands.

## Optional settings

**Gemini** can select quotes from matching passages. If you want to enable it, copy [.env.example](.env.example) to `.env` only if the file doesn’t exist, set `GEMINI_API_KEY` and restart Atlas. If Gemini is unavailable, Atlas tries local quote selection.

**Privacy** — Gemini can receive the current question, the game title and matching excerpts. Chat history and notes stay local. Chats and uploads are stored unencrypted in `output/`. Keep that folder and `.env` private. The server listens on localhost. Set `ATLAS_PASSWORD` to require sign-in with username `atlas`.

**Extra search models** enable trained, advanced and neural ranking and the `/research` command. Install them and restart the server.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe download_model.py
```

## Run from the terminal

```powershell
# Check installed packages and settings
.\.venv\Scripts\python.exe main.py --stage check

# Ask once using the Markdown guides in game_guides/
.\.venv\Scripts\python.exe main.py --stage offline --question "How do I craft a bed in Minecraft?"

# Start a saved conversation with access to uploads. Type /exit to finish.
.\.venv\Scripts\python.exe main.py --stage chat

# Run the tests with mocked Gemini responses
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

## Find your way around the repository

| Folder | What’s inside |
| --- | --- |
| [game_guides/](game_guides/) | Starter guides that Atlas searches |
| [rag_agent/assistant/](rag_agent/assistant/) | Chat, question handling, quote selection and research |
| [rag_agent/retrieval/](rag_agent/retrieval/) | Game matching, document loading, search and citation checks |
| [rag_agent/web/](rag_agent/web/) | Browser interface, FastAPI server, memory and feedback |
| [rag_agent/ranking/](rag_agent/ranking/) | Code for training and evaluating search models |
| [ranking_models/](ranking_models/) | Saved ranking weights, benchmarks and fictional training examples kept out of chat |
| [tests/](tests/) | Automated checks, including [game chat examples](tests/assistant/test_games.py) |

The starter guides draw on [Minecraft’s first-night guide](https://www.minecraft.net/en-us/article/how-survive-your-first-night-minecraft), [Minecraft crafting basics](https://www.minecraft.net/en-us/article/how-minecraft), the [Official Terraria Wiki](https://terraria.wiki.gg/wiki/Beginners) and the [Stardew Valley Wiki](https://stardewvalleywiki.com/Getting_Started).

Atlas is a learning project that includes AI-generated code and tests.
