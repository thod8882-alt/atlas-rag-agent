"""Run a private Telegram long-polling client for the local Atlas FastAPI server."""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import secrets
import time
from base64 import b64encode
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

from rag_agent.config import ROOT

MODES = {"/files": "local", "/guides": "web", "/chat": "general"}
LABELS = {"local": "My files", "web": "LangChain guides", "general": "Chat"}
HELP = """Atlas answers in English and Vietnamese. Send a question or choose a mode.
/files — your Atlas documents
/reference What is Jupiter? — search the public snapshot in /files
/guides — selected LangChain guides
/chat — general Gemini conversation
/new — start over in the current mode
/trace — last document search summary
/status — current mode and cache activity
Telegram receives messages, answers and citations. Avoid sending secrets."""


class Unavailable(Exception):
    """Only show controlled error messages. Telegram request URLs contain the bot token."""


def session() -> requests.Session:
    client = requests.Session()
    client.trust_env = False
    return client


class Atlas:
    def __init__(self, port: int, password: str):
        self.base = f"http://127.0.0.1:{port}"
        self.client = session()
        if password:
            basic = b64encode(f"atlas:{password}".encode()).decode()
            self.client.headers["Authorization"] = "Basic " + basic

    def request(self, route: str, **options: Any) -> dict:
        method = "POST" if "json" in options else "GET"
        try:
            response = self.client.request(method, self.base + route, timeout=(3, 180),
                                           allow_redirects=False, **options)
            if response.status_code == 200:
                return response.json()
            if response.status_code in {409, 429, 503}:
                raise Unavailable("Atlas is busy. Please try again shortly.")
            if response.status_code in {400, 422}:
                raise Unavailable("Atlas could not use this question. Check the mode or try /new.")
        except (requests.RequestException, ValueError):
            pass
        raise Unavailable("Could not reach Atlas. Check serve.py and the local settings.")

    def state(self) -> dict:
        data = self.request("/api/state")
        if data.get("demo") or not data.get("csrf"):
            raise Unavailable("The bot needs a personal Atlas server.")
        return data

    def ask(self, text: str, source: str, chat_id: str | None) -> dict:
        data = self.state()
        if source == "general" and not data.get("ready"):
            raise Unavailable("Chat needs Gemini credentials. Use /files for document questions.")
        body = {"question": text, "source": source, "chat_id": chat_id}
        return self.request("/api/ask", json=body, headers={"X-CSRF-Token": data["csrf"]})

    def status(self) -> str:
        self.state()
        info = self.request("/api/metrics").get("quote_cache", {})
        if not info.get("enabled"):
            return "Atlas connected. Redis cache off."
        return (f"Atlas connected. Redis cache enabled. Hits {info['hits']}, "
                f"misses {info['misses']}, errors {info['errors']}.")


class Telegram:
    def __init__(self, token: str):
        self.client = session()
        self.base = f"https://api.telegram.org/bot{token}/"

    def call(self, method: str, **payload: Any) -> Any:
        try:
            response = self.client.post(self.base + method, json=payload, timeout=(5, 40),
                                        allow_redirects=False)
            if response.status_code == 409:
                raise Unavailable("Another poller or webhook is active. Use one bot process.")
            if response.status_code in (401, 404):
                raise Unavailable("Telegram rejected the bot token. Check your local settings.")
            if response.status_code == 429:
                delay = response.json().get("parameters", {}).get("retry_after", 5)
                time.sleep(max(1, min(int(delay), 120)))
            elif response.status_code == 200:
                body = response.json()
                if body.get("ok"):
                    return body["result"]
        except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
            pass
        raise Unavailable("Telegram request failed. Check connectivity and bot settings.")

    def updates(self, offset: int) -> list[dict]:
        return self.call("getUpdates", offset=offset, timeout=25, allowed_updates=["message"], limit=20)

    def send(self, owner: int, text: str) -> None:
        # Plain text avoids entity parsing. Count UTF-16 code units conservatively.
        for chunk in chunks(text):
            self.call("sendMessage", chat_id=owner, text=chunk, protect_content=True,
                      link_preview_options={"is_disabled": True})


def chunks(text: str):
    start = units = 0
    for pos, char in enumerate(text):
        width = 2 if ord(char) > 0xFFFF else 1
        if units + width > 4000:
            yield text[start:pos]
            start, units = pos, 0
        units += width
    if start < len(text):
        yield text[start:]


def sender(message: dict) -> int | None:
    chat, author = message.get("chat", {}), message.get("from", {})
    user = author.get("id")
    if (chat.get("type") == "private" and type(user) is int and user > 0
            and chat.get("id") == user and not author.get("is_bot") and not message.get("via_bot")):
        return user
    return None


def trace_summary(result: dict) -> str:
    trace = result.get("agent")
    if not trace:
        return "No document search for this turn."
    if "parts" not in trace:  # Chat with tools.
        steps = [f"{item['tool']} · {item['status']}" for item in trace["tools"]]
        return "\n".join([f"Answer model calls {trace['model_calls']}", *(steps or ["No tools used."])])
    parts = trace["parts"]
    lines = [f"Answer model calls {trace['model_calls']}"]
    for part in parts:
        cache = " · cached quotes rechecked" if "cache_hit" in part["steps"] else ""
        lines.append(f"Part {part['part']} · searches {part['searches']} · "
                     f"passages read {part['parents']} · kept {part['retained']}{cache}")
    return "\n".join(lines)


@dataclass
class Conversation:
    offset: int = 0
    source: str = "local"
    chat_id: str | None = None
    trace: str = "Ask a document question first."

    def answer(self, text: str, atlas: Atlas) -> str:
        text = text.strip()
        if not text or len(text) > 2000:
            return "Send a question of 1–2,000 characters."
        if text.startswith("/"):
            command = text.split()[0].split("@")[0].lower()
            if command in MODES or command == "/new":
                self.source = MODES.get(command, self.source)
                self.chat_id = None
                self.trace = "Ask a document question first."
                return f"New conversation in {LABELS[self.source]}."
            if command == "/trace":
                return self.trace
            if command == "/status":
                return LABELS[self.source] + "\n" + atlas.status()
            if command != "/reference" or self.source != "local":
                return LABELS[self.source] + "\n" + HELP
            text = "/reference " + text.partition(" ")[2]
        result = atlas.ask(text, self.source, self.chat_id)
        self.chat_id = result["chat_id"]
        self.trace = trace_summary(result)
        return result["answer"]

    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True, parents=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(asdict(self)), encoding="utf-8")
        temporary.replace(path)

    def process(self, update: dict, owner: int, atlas: Atlas, telegram: Telegram, path: Path) -> None:
        uid = update["update_id"]
        if uid < self.offset:
            return
        self.offset = uid + 1
        message = update.get("message") or {}
        if sender(message) != owner or message.get('forward_origin') or message.get('forward_date'):
            self.save(path)
            return
        # Reserve the update before calling Atlas. Do not repeat a billable turn
        # when Telegram retries after a disconnect or an interrupted delivery.
        self.save(path)
        try:
            reply = self.answer(message.get("text", ""), atlas)
        except Unavailable as exc:
            reply = str(exc)
        self.save(path)
        telegram.send(owner, reply)


def poll(bot: Telegram, owner: int, atlas: Atlas, path: Path) -> None:
    state = Conversation(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else Conversation()
    delay = 1
    while True:
        try:
            for update in bot.updates(state.offset):
                state.process(update, owner, atlas, bot, path)
            delay = 1
        except Unavailable as exc:
            print(exc, flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 60)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765, help="Local Atlas port")
    parser.add_argument("--check", action="store_true", help="Check FastAPI and cache settings without Telegram")
    parser.add_argument("--identify", action="store_true", help="Print private /id sender IDs locally, then exit")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port.")
    load_dotenv(ROOT / ".env")
    logging.getLogger("urllib3").setLevel(logging.ERROR)
    atlas = Atlas(args.port, os.getenv("ATLAS_PASSWORD", ""))
    if args.check:
        print(atlas.status())
        return
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]{20,}", token):
        parser.error("Set TELEGRAM_BOT_TOKEN in .env.")
    bot = Telegram(token)
    if args.identify:
        challenge = "/id " + secrets.token_hex(5)
        print(f"Send {challenge} to your bot in a private chat. Check the ID locally.", flush=True)
        offset = 0
        while True:
            for update in bot.updates(offset):
                offset = update["update_id"] + 1
                message = update.get("message", {})
                if message.get("text") == challenge and (user := sender(message)):
                    print(f"Private sender ID {user}. Confirm this is your account before configuring it.")
                    return
    raw = os.getenv("TELEGRAM_OWNER_ID", "").strip()
    if not re.fullmatch(r"[1-9][0-9]{0,15}", raw):
        parser.error("Set TELEGRAM_OWNER_ID to your numeric Telegram user ID. Use --identify to look it up.")
    print(atlas.status(), flush=True)
    path = ROOT / "output" / "telegram" / f"{token.split(':')[0]}-{raw}.json"
    poll(bot, int(raw), atlas, path)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except Unavailable as error:
        raise SystemExit(str(error)) from None
