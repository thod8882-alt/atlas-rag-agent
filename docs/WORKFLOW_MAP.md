# Atlas workflow map

Atlas drawn the way [n8n](https://docs.n8n.io/) draws an automation: a trigger on the left, an agent in the middle with its model, memory and tools attached, and the result on the right. Atlas does not use n8n. Everything here is Python in this repository. [WORKFLOW.md](WORKFLOW.md) explains each part in detail.

The map assumes `ATLAS_CHAT_TOOLS=files` and a backup model in `ATLAS_LOCAL_MODEL`.

## 1. Answer a question

```mermaid
flowchart LR
    subgraph Triggers
        web["Browser message"]
        tg["Telegram message<br/>optional"]
    end
    check["Check input<br/>length, passwords and keys"]
    route{"What is it?"}
    cmd["Run command<br/>/find /forecast /tutor …"]
    sum["Calculate<br/>plain arithmetic"]
    agent["<b>Atlas agent</b><br/>up to 6 rounds"]
    strict["Strict quote search<br/>workflow 3"]
    save["Save the chat<br/>SQLite"]
    show["Show answer,<br/>sources and steps"]

    web --> check
    tg --> check
    check --> route
    route -->|"starts with /"| cmd --> save
    route -->|sum| sum --> save
    route -->|"Chat or My files"| agent --> save
    route -->|LangChain guides| strict --> save
    agent -.->|"both models fail, My files"| strict
    save --> show

    gemini(["Model: Gemini"])
    qwen(["Backup: Qwen in Ollama"])
    mem(["Memory: 3 recent exchanges<br/>and approved notes"])
    tools(["Tools: workflow 2"])
    agent -.- gemini
    gemini -.->|"offline, busy or limited"| qwen
    agent -.- mem
    agent -.- tools
```

## 2. Use tools and ask for approval

```mermaid
flowchart LR
    think["Model chooses<br/>the next step"]
    gate{"Atlas checks<br/>the request"}
    read["Run it now<br/>calculate · forecast<br/>look up a reference<br/>search the Open Library<br/>search, list or open files"]
    ask["Only propose<br/>save a memory<br/>create a file"]
    no["Refuse<br/>unknown, invalid,<br/>repeated or over limit"]
    answer["Write the answer"]
    card{"You decide<br/>on the card"}
    saved["Save exactly<br/>what was shown"]
    drop["Discard"]

    think --> gate
    gate -->|read only| read -->|result| think
    gate -->|changes something| ask -->|waiting| think
    gate -->|not allowed| no -->|reason| think
    think -->|enough information| answer
    ask --> card
    card -->|Approve| saved
    card -->|Discard| drop
```

## 3. Strict quote search

```mermaid
flowchart LR
    plan["Split into<br/>up to 4 parts"] --> search["Search<br/>passages"] --> open["Read the<br/>surrounding text"] --> grade{"Relevant?"}
    grade -->|"no, reword"| search
    grade -->|yes| pick["Pick quotes<br/>Gemini or local rules"] --> verify{"Exact words<br/>in the file?"}
    verify -->|yes| reply["Quotes with sources"]
    verify -->|no| none["I couldn't verify this"]
    grade -->|"still no"| none
```

## 4. Background and separate workflows

```mermaid
flowchart LR
    start["Atlas starts"] --> warm["Load search models"]
    timer["Schedule<br/>checks every minute"] --> wiki["Refresh Wikidata notes"] --> data["data/Knowledge"]
    upload["You add a file"] --> text["Extract text"] --> lib["My files"]
    pc["Question in This PC"] --> drive["Search the drive index"] --> local["Local answer<br/>nothing leaves the PC"]
```

## The same parts in n8n

| Atlas | n8n | Difference |
| --- | --- | --- |
| Browser or Telegram message | Chat Trigger, Telegram Trigger | |
| [loop.py](../rag_agent/harness/loop.py) | AI Agent node, with Max Iterations | Atlas stops after 6 rounds |
| Gemini, then [local.py](../rag_agent/harness/local.py) | Chat Model sub-node | Atlas continues the same question on the backup |
| [context.py](../rag_agent/harness/context.py) and approved notes | Memory sub-node | Atlas adds a lasting note only after you approve it |
| [tools.py](../rag_agent/harness/tools.py) | Tool sub-nodes | |
| [actions.py](../rag_agent/harness/actions.py) | Human review for tool calls | n8n pauses the run. Atlas finishes the answer and keeps the card waiting |
| [agent.py](../rag_agent/assistant/agent.py) | A sub-workflow called as a tool | Built with LangGraph |

n8n would mainly add ready-made connections, such as calendar, email and Slack, and scheduled jobs. It could reach Atlas through the local API, or Atlas could call an n8n workflow as another approved tool. Neither is built.
