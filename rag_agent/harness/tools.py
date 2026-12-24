"""The tools Chat can use. Each has a schema, a permission and limits. An ask tool can only return a proposal."""
from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal

from rag_agent.assistant import gemini
from rag_agent.config import LOCAL_EMBEDDING_MODEL
from rag_agent.harness import actions
from rag_agent.harness.context import RESULT_CHARS, clip
from rag_agent.retrieval.evidence import contains_secret, safe_text
from rag_agent.retrieval.library import Library
from rag_agent.tools.calculator import calculate

Permission = Literal["allow", "ask", "never"]
PAGE_CHARS = 5_000
LISTED = 40
WITHHELD = "Withheld: this text may contain a credential."


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    properties: dict[str, dict[str, Any]]
    required: tuple[str, ...]
    run: Callable[..., Result]
    permission: Permission = "allow"
    limit: int = 4  # Calls per question.

    def declaration(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"name": self.name, "description": self.description}
        if self.properties:
            # Lengths are checked here. The API expects them as strings, so do not send them.
            fields = {name: {k: v for k, v in item.items() if k != "maxLength"}
                      for name, item in self.properties.items()}
            spec["parameters"] = {"type": "OBJECT", "properties": fields, "required": list(self.required)}
        return spec


@dataclass(frozen=True)
class Result:
    text: str
    sources: list[str] = field(default_factory=list)
    ok: bool = True
    proposal: actions.Proposal | None = None


def access() -> str:
    """off keeps the original Chat, on adds tools without file access, files also reads the library."""
    choice = os.getenv("ATLAS_CHAT_TOOLS", "").strip().lower() or "off"
    if choice not in {"off", "on", "files"}:
        raise ValueError("Set ATLAS_CHAT_TOOLS to off, on or files in .env.")
    return choice


def files_allowed() -> bool:
    """ANSWER_LLM=local or off promises that documents stay on this PC, so it wins over the Chat setting."""
    return access() == "files" and gemini.document_model() == "gemini"


def chat_tools() -> str:
    """What Chat can really use now, for the privacy notice: off, on or files."""
    from rag_agent.harness import loop
    return "off" if not loop.enabled() else "files" if files_allowed() else "on"


def problem(tool: Tool, args: Any) -> str | None:
    """Check model-written arguments against the schema. Return what to fix, or None."""
    if not isinstance(args, dict):
        return "Arguments must be an object."
    if unknown := set(args) - set(tool.properties):
        return "Unknown argument: " + ", ".join(sorted(map(str, unknown)))[:100]
    if missing := [name for name in tool.required if name not in args]:
        return "Missing argument: " + ", ".join(missing)
    for name, value in args.items():
        spec = tool.properties[name]
        if spec["type"] == "STRING":
            if not isinstance(value, str) or not value.strip() or len(value) > spec.get("maxLength", 500):
                return f"{name} must be text of 1 to {spec.get('maxLength', 500)} characters."
        elif spec["type"] == "INTEGER":
            # JSON numbers can arrive as 2.0.
            if not _number(value) or value != int(value) or not spec["minimum"] <= value <= spec["maximum"]:
                return f"{name} must be a whole number from {spec['minimum']} to {spec['maximum']}."
        elif not isinstance(value, list) or not 1 <= len(value) <= 500 or not all(map(_number, value)):
            return f"{name} must be a list of 1 to 500 numbers."
    return None


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _calculate(expression: str) -> Result:
    answer = calculate(expression)
    if answer is None:
        return Result("Use only numbers, parentheses and + - * / **.", ok=False)
    return Result(answer)


def _forecast(values: list[float], steps: float = 3) -> Result:
    from rag_agent.tools.insights import analyze
    series = ",".join(f"{value:.15g}" for value in values)
    text = analyze(f"/forecast {series} steps={int(steps)}") or ""
    # The command answers bad input with a message and its help text instead of raising.
    return Result(text, ok="Step |" in text)


def _reference(question: str) -> Result:
    from rag_agent.assistant.commands import command_reply
    reply = command_reply("/reference " + question, "local")
    return Result(reply["answer"] if reply else "No result.")


def catalogue(library: Library | None = None, progress: Callable[[str], None] | None = None,
              search_mode: str | None = None) -> dict[str, Tool]:
    """Offer file tools only when the user has allowed them. The model never hears about the others."""
    text = {"type": "STRING"}
    tools = [
        Tool("calculate", "Exact arithmetic. Use it for any sum the user relies on, including money and percentages.",
             {"expression": {**text, "description": "Numbers and operators only, such as (70 + 85) / 2 or 80 * 0.15"}},
             ("expression",), _calculate, limit=8),
        Tool("forecast", "Project a series of equally spaced numbers, with a backtest and error bands. "
             "It needs at least a few observations.",
             {"values": {"type": "ARRAY", "items": {"type": "NUMBER"}, "description": "Observations, oldest first"},
              "steps": {"type": "INTEGER", "minimum": 1, "maximum": 12, "description": "Periods ahead. Default 3"}},
             ("values",), _forecast),
    ]
    # The public reference library is an optional part of Atlas.
    if find_spec("rag_agent.retrieval.reference"):
        tools.append(Tool("lookup_reference", "Look up one named subject in the offline public reference library (short encyclopedia "
             "entries with a source). Use it when the user asks for a source or a looked-up definition.",
             {"question": {**text, "description": "One short question naming the subject, such as What is Jupiter?"}},
             ("question",), _reference))
    if library is not None and files_allowed():
        tools += _file_tools(library, progress, search_mode)
        # The installed Open Library has its own full-text SQLite index.
        if find_spec("rag_agent.retrieval.open_library"):
            from rag_agent.retrieval import open_library
            if root := open_library.collection(getattr(library, "data_dir", None)):
                tools.append(_knowledge_tool(root))
    if library is not None and actions.available(library):
        tools += _action_tools(library)
    return {tool.name: tool for tool in tools}


def _knowledge_tool(root: Path) -> Tool:
    def search(query: str) -> Result:
        from rag_agent.retrieval import open_library
        items = open_library.search(root, query)
        if not items:
            return Result("No article matches all of these words. Try fewer words or another name.")
        return Result("\n\n".join(f"{item['title']} ({item['file']})\n{item['quote']}" for item in items),
                      [item["file"] for item in items])

    return Tool("search_open_library", "Search the full text of the user's Open Library: 10,000 public English articles, "
                "mostly encyclopedia entries, plus the Python manual. Faster than search_files for general subjects. "
                "Returns up to three passages. Use open_file with the returned name to read the whole article.",
                {"query": {"type": "STRING", "description": "One to four English keywords, such as black hole"}},
                ("query",), search, limit=4)


def _file_tools(library: Library, progress: Callable[[str], None] | None, search_mode: str | None) -> list[Tool]:
    def search(question: str) -> Result:
        from rag_agent.assistant.chat import document_reply
        model = search_mode or os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
        reply = document_reply(library, question, "local", model, progress=progress)
        return Result(reply["answer"], reply["sources"])

    def listing(contains: str = "") -> Result:
        key = contains.casefold()
        names = [row["name"] for row in library.list_documents() if key in row["name"].casefold()]
        # File names come from outside too, so they get the same check as file text.
        shown = [name for name in names[:LISTED] if safe_text(name)]
        if not shown:
            return Result("No matching files.")
        more = f"\n{len(names)} files match. Narrow the name to see others." if len(names) > LISTED else ""
        return Result("\n".join(shown) + more)

    def read(name: str, page: float = 1) -> Result:
        try:
            body = library.document_text(name)
        except ValueError:
            return Result("File not found. Use list_files for the exact name.", ok=False)
        if contains_secret(body):
            return Result(WITHHELD, ok=False)
        pages = max(1, math.ceil(len(body) / PAGE_CHARS))
        if page > pages:
            return Result(f"This file has {pages} page(s).", ok=False)
        start = (int(page) - 1) * PAGE_CHARS
        # Screen whole paragraphs of the file, so a page break cannot hide half of an instruction.
        shown, position, dropped = [], 0, False
        for piece in re.split(r"(\n\s*\n)", body):
            end = position + len(piece)
            if end > start and position < start + PAGE_CHARS:
                if not piece.strip() or safe_text(piece):
                    shown.append(piece[max(0, start - position):start + PAGE_CHARS - position])
                else:
                    dropped = True
            position = end
        note = "\n[Atlas removed a passage that tried to give instructions.]" if dropped else ""
        return Result(f"{name}, page {int(page)} of {pages}\n\n{''.join(shown).strip()}{note}", [name])

    text = {"type": "STRING"}
    return [
        Tool("search_files", "Find a fact in the user's own files. Returns checked quotes with file names, or says that "
             "nothing was found. Start here for any question about the user's documents. Files under "
             "Knowledge/Open Library are public English articles, so search for those subjects in English.",
             {"question": {**text, "description": "One complete question with its subject named, in the files' language"}},
             ("question",), search, limit=3),
        Tool("list_files", "List the user's file names. Use it to find an exact name before open_file.",
             {"contains": {**text, "description": "Optional part of the file name"}}, (), listing),
        Tool("open_file", "Read one file page by page. Use it for a summary, or when a quote needs its surroundings.",
             {"name": {**text, "description": "Exact name from list_files or search_files"},
              "page": {"type": "INTEGER", "minimum": 1, "maximum": 1000, "description": "Default 1"}},
             ("name",), read),
    ]


def _action_tools(library: Library) -> list[Tool]:
    def waiting(proposal: actions.Proposal) -> Result:
        return Result("Waiting for the user's approval. Nothing is saved yet.", proposal=proposal)

    text = {"type": "STRING"}
    return [
        Tool("save_memory", "Only when the user asks you to remember something: propose keeping it for future chats. Write one short, "
             "self-contained sentence about the user, in their language.",
             {"text": {**text, "description": "One sentence"}}, ("text",),
             lambda text: waiting(actions.memory(text)), "ask"),
        Tool("create_file", "Propose a new text file in the Atlas library. Write the complete content. It cannot replace "
             "an existing file.",
             {"name": {**text, "description": "Short file name ending in .md or .txt"},
              "content": {**text, "description": "The whole file", "maxLength": actions.FILE_CHARS}},
             ("name", "content"), lambda name, content: waiting(actions.file(library, name, content)), "ask"),
    ]


def execute(tool: Tool, args: dict[str, Any]) -> Result:
    """Run one permitted call. Nothing that looks like a credential reaches the model."""
    try:
        result = tool.run(**args)
    except (ValueError, OSError) as exc:
        # OSError messages contain local paths.
        result = Result(str(exc)[:300] if isinstance(exc, ValueError) else "This tool failed.", ok=False)
    if contains_secret(result.text):
        return Result(WITHHELD, ok=False)
    return Result(clip(result.text, RESULT_CHARS), result.sources, result.ok, result.proposal)
