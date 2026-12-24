"""Personal FastAPI, Telegram and cache integration tests using synthetic data."""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import requests
from fastapi.testclient import TestClient

from rag_agent.assistant.chat import answer_question
from rag_agent.integrations import cache
from rag_agent.integrations.telegram import Atlas, Conversation, Telegram, Unavailable, chunks, sender
from rag_agent.retrieval.library import Library
from rag_agent.web.server import create_app


class MemoryRedis:
    def __init__(self):
        self.values = {}

    def set(self, key, value, ex):
        self.ttl = ex
        self.values[key] = value

    def get(self, key):
        return self.values.get(key)


def message(text, uid=1, user=123):
    return {"update_id": uid, "message": {"chat": {"type": "private", "id": user},
                                        "from": {"id": user}, "text": text}}


class IntegrationTests(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"ANSWER_LLM": "off", "ATLAS_CROSS_ENCODER": "false",
                                                 "EMBEDDING_MODEL": "local-tfidf"}, clear=True))
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.state = self.root / "state.json"
        self.library = Library(self.root / "atlas.db", self.root / "data")
        self.library.upload("guide.md", b"The Tidegate access code is CORAL-72. The Tidegate opens at 10:00.")
        self.backend = MemoryRedis()
        self.cache = cache.QuoteCache(self.backend, 123)
        self.config = self.enterContext(patch.object(cache, "configured", return_value=self.cache))
        self.bot = Mock(spec=Telegram)
        self.atlas = Mock(spec=Atlas)
        self.chat = Conversation()
        self.question = "What is the Tidegate access code?"

    def ask(self):
        return answer_question(self.library, self.question, "local")

    def test_actual_routes_and_owner_conversation(self):
        with patch.dict(os.environ, {"ATLAS_PASSWORD": "synthetic"}):
            api = Atlas(8765, "synthetic")
            web = self.enterContext(TestClient(create_app(self.library), base_url=api.base))

        def dispatch(method, url, **kwargs):
            # Requests and TestClient name their redirect options differently.
            self.assertFalse(kwargs.pop("allow_redirects"))
            kwargs.pop("timeout")
            headers = {**api.client.headers, **kwargs.pop("headers", {})}
            return web.request(method, url, headers=headers, **kwargs)

        api.client.request = dispatch
        self.assertIn("Redis cache enabled", api.status())
        for i, text in enumerate(["What is the code?", "Tidegate", "When does it open?", "/trace"], 1):
            self.chat.process(message(text, i), 123, api, self.bot, self.state)
        answers = [call.args[1] for call in self.bot.send.call_args_list]
        self.assertIn("Which code", answers[0])
        self.assertIn("CORAL-72", answers[1])
        self.assertIn("guide.md", answers[1])
        self.assertIn("10:00", answers[2])
        self.assertIn("searches", answers[3])
        self.assertEqual(len(self.library.history(self.chat.chat_id)), 6)
        self.assertNotIn("Tidegate", self.state.read_text())
        restored = Conversation(**json.loads(self.state.read_text()))
        restored.process(message("duplicate", 4), 123, api, self.bot, self.state)
        self.assertEqual(self.bot.send.call_count, 4)
        restored.process(message("/new", 5), 123, api, self.bot, self.state)
        self.assertIsNone(restored.chat_id)

    def test_rejects_strangers_groups_and_forwarded_messages(self):
        for uid, change in enumerate([{"from": {"id": 42}}, {"chat": {"type": "group", "id": 123}},
                                      {"from": {"id": 123, "is_bot": True}}, {"forward_origin": {"type": "user"}},
                                      {"via_bot": {"id": 11}}, {"from": {"id": 123}, "chat": {"id": 45}}], 1):
            item = message(self.question, uid)
            item["message"].update(change)
            self.chat.process(item, 123, self.atlas, self.bot, self.state)
        self.assertIsNone(sender({}))
        self.assertEqual(self.atlas.mock_calls, [])
        self.bot.send.assert_not_called()

    def test_commands_stay_on_bot_and_reset_mode(self):
        for command, mode in [("/chat", "general"), ("/guides", "web"), ("/files", "local")]:
            self.chat.chat_id = "old"
            self.chat.answer(command, self.atlas)
            self.assertEqual(mode, self.chat.source)
            self.assertIsNone(self.chat.chat_id)
        self.chat.answer("/unknown", self.atlas)
        self.chat.answer("x" * 2001, self.atlas)
        self.atlas.ask.assert_not_called()

    def test_no_duplicate_post_after_send_error(self):
        self.atlas.ask.return_value = {"chat_id": "c", "answer": "text"}
        self.bot.send.side_effect = Unavailable("disconnect")
        update = message("question")
        with self.assertRaises(Unavailable):
            self.chat.process(update, 123, self.atlas, self.bot, self.state)
        restored = Conversation(**json.loads(self.state.read_text()))
        restored.process(update, 123, self.atlas, self.bot, self.state)
        self.atlas.ask.assert_called_once()

    def test_telegram_transport_and_safe_errors(self):
        telegram = Telegram("fake-token")
        telegram.client.post = Mock(return_value=Mock(status_code=200, json=lambda: {"ok": True, "result": []}))
        self.assertEqual(telegram.updates(71), [])
        request = telegram.client.post.call_args
        self.assertEqual(request.kwargs["json"]["offset"], 71)
        self.assertFalse(request.kwargs["allow_redirects"])
        text = "😃" * 2200 + " abc" * 500
        self.assertEqual("".join(chunks(text)), text)
        telegram.send(123, text)
        for call in telegram.client.post.call_args_list[1:]:
            body = call.kwargs["json"]
            self.assertLessEqual(len(body["text"].encode("utf-16-le")), 8000)
            self.assertTrue(body["protect_content"])
            self.assertNotIn("parse_mode", body)
        telegram.client.post.side_effect = requests.ConnectionError("url contains fake-token")
        with self.assertRaises(Unavailable) as ctx:
            telegram.updates(0)
        self.assertNotIn("fake-token", str(ctx.exception))

    def test_refuses_demo_and_missing_credentials(self):
        api = Atlas(8765, "")
        api.request = Mock(return_value={"csrf": "abc", "demo": True})
        with self.assertRaises(Unavailable):
            api.ask("hello", "local", None)
        api.request.return_value = {"csrf": "abc", "ready": False}
        with self.assertRaises(Unavailable):
            api.ask("hello", "general", None)
        self.assertEqual(api.request.call_count, 2)

    def test_repeat_uses_verified_offsets_and_saves_new_turn(self):
        a, b = self.ask(), self.ask()
        self.assertEqual(a["answer"], b["answer"])
        self.assertNotEqual(a["chat_id"], b["chat_id"])
        self.assertIn("cache_hit", b["agent"]["parts"][0]["steps"])
        self.assertEqual(self.backend.ttl, 123)
        self.assertEqual(self.cache.stats()["hits"], 1)
        self.assertNotIn("Tidegate", str(self.backend.values))
        self.assertNotIn("CORAL", str(self.backend.values))
        self.assertNotIn("guide.md", str(self.backend.values))

    def test_cache_hit_avoids_a_second_provider_request(self):
        selected = [{"part": 1, "passage": 0, "quote": "The Tidegate access code is CORAL-72."}]
        with patch.dict(os.environ, {"ANSWER_LLM": "gemini", "GEMINI_API_KEY": "dummy"}), \
                patch("rag_agent.assistant.gemini.generate", return_value=json.dumps(selected)) as model:
            a, b = self.ask(), self.ask()
            model.assert_called_once()
            self.assertEqual(b["agent"]["model_calls"], 0)
            self.assertEqual(a["answer"], b["answer"])
        self.assertNotIn("cache_hit", self.ask()["agent"]["parts"][0]["steps"])

    def test_changed_passage_and_cache_corruption(self):
        self.ask()
        key = next(iter(self.backend.values))
        self.backend.values[key] = b"tampered" * 10
        self.assertIn("CORAL-72", self.ask()["answer"])
        self.assertEqual(self.cache.stats()["errors"], 1)
        self.library.delete_document(self.library.list_documents()[0]["id"])
        self.library.upload("guide.md", b"The Tidegate access code is JADE-99.")
        response = self.ask()
        self.assertIn("JADE-99", response["answer"])
        self.assertNotIn("cache_hit", response["agent"]["parts"][0]["steps"])

    def test_unavailable_cache_does_not_break_chat(self):
        self.cache.client = Mock()
        self.cache.client.get.side_effect = OSError("down")
        self.cache.client.set.side_effect = OSError("down")
        self.assertIn("CORAL-72", self.ask()["answer"])
        self.assertEqual(self.cache.stats()["errors"], 2)

    def test_bypasses_unverified_and_multi_part_turns(self):
        answer_question(self.library, "What is the Moonkeep access code?", "local")
        answer_question(self.library, "What is the code?", "local")
        answer_question(self.library, self.question + " Calculate 2+2", "local")
        self.assertFalse(self.backend.values)
