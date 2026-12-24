"""The agent loop: ask the model, run the tools it picks, return the results, and repeat until it answers."""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from datetime import date
from time import monotonic, sleep
from typing import Any

from rag_agent.assistant import gemini
from rag_agent.harness import actions, context, local, model
from rag_agent.harness.prompts import FINISH, system_prompt
from rag_agent.harness.tools import Result, access, catalogue, execute, problem
from rag_agent.retrieval.evidence import contains_secret
from rag_agent.retrieval.library import Library

MAX_ROUNDS = 6
MAX_CALLS = 4  # Per round.
MAX_SECONDS = 90  # After this, the next request must answer.
LOCAL_SECONDS = 240  # The backup model on this PC is slower.
MAX_WAIT = 30  # Longest pause for Gemini's rate limit, once per question.


def enabled() -> bool:
    """A tuned Vertex endpoint was trained without tools, so it keeps the plain conversation."""
    return access() != "off" and gemini.general_configured() and gemini.vertex_settings() is None


def run(question: str, history: list[dict[str, Any]], library: Library | None = None, *,
        progress: Callable[[str], None] | None = None, chat_id: str | None = None,
        files_first: bool = False, search_mode: str | None = None) -> dict[str, Any]:
    """Answer one Chat message. Raises RuntimeError when the provider fails."""
    emit = progress or (lambda _stage: None)
    tools = catalogue(library, progress, search_mode)
    declarations = [tool.declaration() for tool in tools.values()]
    messages, earlier = context.prepare(question, history, "search_files" in tools)
    reads_files = "search_files" in tools
    system = system_prompt(list(tools), date.today(), earlier, memory=actions.memories(library, question),
                           proposals=actions.recent(library, chat_id, reads_files), files_first=files_first)
    if contains_secret(system):
        # Background text must never stop the user from asking a question.
        system = system_prompt(list(tools), date.today(), files_first=files_first)
    used: Counter[str] = Counter()
    seen: set[str] = set()
    trace: list[dict[str, str]] = []
    sources: list[str] = []
    # Recent answers can still carry text from files opened earlier in this chat.
    influences = [name for _, reply in context.turns(history, reads_files)[-context.RECENT_TURNS:]
                  for name in reply.get("sources", [])]
    proposals: list[actions.Proposal] = []
    started = monotonic()
    force = waited = on_pc = False
    for number in range(1, MAX_ROUNDS + 1):
        emit("thinking")
        final = force or number == MAX_ROUNDS or monotonic() - started > (LOCAL_SECONDS if on_pc else MAX_SECONDS)
        prompt = f"{system}\n\n{FINISH}" if final else system
        try:
            if on_pc:
                step = local.request(messages, prompt, declarations, final=final)
            else:
                try:
                    try:
                        step = model.request(messages, prompt, declarations, final=final)
                    except model.RateLimited as limit:
                        if waited or limit.wait is None or not 0 <= limit.wait <= MAX_WAIT:
                            raise
                        waited = True
                        emit("waiting")
                        sleep(limit.wait + 1)
                        step = model.request(messages, prompt, declarations, final=final)
                except (model.BadCall, model.ToolsUnsupported):
                    raise
                except RuntimeError as failure:
                    if not local.name():
                        raise
                    # Continue the same question on this PC, with the tool results collected so far.
                    emit("local")
                    try:
                        step = local.request(messages, prompt, declarations, final=final)
                    except RuntimeError as problem_here:
                        raise failure from problem_here
                    on_pc = True
        except model.BadCall:
            if final:
                raise
            force = True
            continue
        if final and step.calls:
            # Gemini can ignore mode NONE. Without declared tools it has nothing left to call.
            number += 1
            step = (local if on_pc else model).request(messages, prompt, [], final=True)
            if step.calls and not on_pc and local.name():
                emit("local")
                on_pc = True
                step = local.request(messages, prompt, [], final=True)
            if step.calls:
                raise RuntimeError("Gemini did not complete the answer.")
        if not step.calls:
            return {"answer": step.text, "sources": list(dict.fromkeys(sources)), "mode": "agent" if trace else "general",
                    "agent": {"model_calls": number, "tools": trace} | ({"local": True} if on_pc else {}),
                    "proposals": proposals}
        messages.append(step.message)
        replies = []
        for index, call in enumerate(step.calls):
            name, args = call["name"], call.get("args") or {}
            tool = tools.get(name)
            signature = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
            status, result = "refused", None
            if tool is None or tool.permission == "never":
                result = Result("This tool is unavailable.", ok=False)
            elif index >= MAX_CALLS or used[name] >= tool.limit:
                result = Result("Call limit reached. Answer with what you have.", ok=False)
            elif error := problem(tool, args):
                result = Result(error, ok=False)
            elif signature in seen:
                result = Result("You already made this call. Use the earlier result.", ok=False)
            elif tool.permission == "ask" and len(proposals) >= actions.MAX_PROPOSALS:
                result = Result("Proposal limit reached. Wait for the user's decision.", ok=False)
            else:
                emit("tool_" + name)
                used[name] += 1
                seen.add(signature)
                result = execute(tool, args)
                if tool.permission == "ask" and result.ok and result.proposal:
                    proposals.append(result.proposal.read_after(influences + sources))
                    status = "proposed"
                else:
                    status = "done" if result.ok else "failed"
                sources.extend(result.sources)
            # Names come from the model. Show only those that exist.
            trace.append({"tool": name if tool else "unknown", "status": status})
            response = {"name": name, "response": {"result": result.text}}
            if "id" in call:
                response["id"] = call["id"]
            replies.append({"functionResponse": response})
        messages.append({"role": "user", "parts": replies})
        context.compact(messages)
    raise RuntimeError("Gemini did not complete the answer.")
