"""Public demo mode (ATLAS_DEMO=1): what anonymous visitors can and cannot reach."""

import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from rag_agent.retrieval.library import Library
from rag_agent.web import demo, server

HOST = "atlas-demo.hf.space"


def demo_env(directory: Path, **extra: str) -> dict[str, str]:
    return {"ATLAS_DEMO": "1", "ATLAS_ALLOWED_HOSTS": HOST, "ATLAS_DEMO_DIR": str(directory), **extra}


class SettingsTests(unittest.TestCase):
    def test_demo_is_off_unless_asked_for(self) -> None:
        for value in ("", "0", "false", "no"):
            with self.subTest(value=value), patch.dict(os.environ, {"ATLAS_DEMO": value}, clear=True):
                self.assertIsNone(demo.settings())

    def test_settings_come_from_the_environment_and_are_validated(self) -> None:
        env = {"ATLAS_DEMO": "1", "SPACE_HOST": "User-Space.hf.space", "ATLAS_PROXY_HOPS": "2"}
        with patch.dict(os.environ, env, clear=True):
            config = demo.settings()
        self.assertEqual(config.allowed_hosts, {"user-space.hf.space"})
        self.assertEqual(config.proxy_hops, 2)
        for bad in ({"ATLAS_PROXY_HOPS": "9"}, {"ATLAS_DEMO_CONCURRENT": "x"},
                    {"ATLAS_FRAME_ANCESTORS": "http://evil.example"}):
            with self.subTest(bad=bad), patch.dict(os.environ, {"ATLAS_DEMO": "1", **bad}, clear=True):
                with self.assertRaises(ValueError):
                    demo.settings()


class RequestHelperTests(unittest.TestCase):
    def test_client_address_ignores_entries_a_visitor_prepends(self) -> None:
        spoofed = {"x-forwarded-for": "1.2.3.4, 9.9.9.9, 203.0.113.7"}
        self.assertEqual(demo.client_address(spoofed, "10.0.0.1", 1), "203.0.113.7")
        self.assertEqual(demo.client_address(spoofed, "10.0.0.1", 2), "9.9.9.9")
        self.assertEqual(demo.client_address(spoofed, "10.0.0.1", 0), "10.0.0.1")
        self.assertEqual(demo.client_address({}, "10.0.0.1", 1), "10.0.0.1")

    def test_host_allow_list(self) -> None:
        allowed = frozenset({HOST})
        for host in (HOST, HOST + ":443", "localhost:7860", "127.0.0.1"):
            self.assertTrue(demo.host_allowed(host, allowed), host)
        for host in ("evil.example", "atlas-demo.hf.space.evil.example", HOST + ":x", ""):
            self.assertFalse(demo.host_allowed(host, allowed), host)

    def test_commands_web_mode_and_search_options_are_limited(self) -> None:
        config = demo.Settings()
        self.assertIsNone(demo.check_question(config, "/help", "local", None, None))
        self.assertIsNone(demo.check_question(config, "What is BM25?", "local", False, None))
        for args in (("/tutor algebra", "local", None, None), ("/forecast 1,2,3", "local", None, None),
                     ("What is RAG?", "web", None, None), ("What is RAG?", "local", True, None),
                     ("What is RAG?", "local", None, "neural"), ("x" * 1001, "local", None, None)):
            with self.subTest(args=args[:2]):
                self.assertIsNotNone(demo.check_question(config, *args))

    def test_rate_limiter_windows_and_key_cap(self) -> None:
        limiter = demo.RateLimiter(2, max_keys=2)
        self.assertTrue(limiter.allow("a", 0))
        self.assertTrue(limiter.allow("a", 1))
        self.assertFalse(limiter.allow("a", 2))
        self.assertTrue(limiter.allow("a", 61))  # the first hit left the window
        limiter.allow("b", 61)
        limiter.allow("c", 61)
        self.assertEqual(len(limiter._hits), 2)

    def test_gate_counts_slots_and_reports_only_the_callers_session(self) -> None:
        gate = demo.Gate(2)
        token = demo.current_session.set("visitor-a")
        try:
            self.assertTrue(gate.acquire(blocking=False))
            self.assertTrue(gate.locked())
            demo.current_session.set("visitor-b")
            self.assertFalse(gate.locked())
            self.assertTrue(gate.acquire(blocking=False))
            self.assertFalse(gate.acquire(blocking=False))
            gate.release()
            demo.current_session.set("visitor-a")
            gate.release()
            self.assertFalse(gate.locked())
        finally:
            demo.current_session.reset(token)


class SessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = replace(demo.Settings(), max_sessions=2, max_chats_per_session=2, max_turns_per_chat=2,
                              session_idle_seconds=100)
        self.sessions = demo.Sessions(self.config)

    def as_session(self, token: str):
        reset = demo.current_session.set(token)
        self.addCleanup(demo.current_session.reset, reset)

    def test_unknown_tokens_get_a_fresh_session_and_known_ones_are_kept(self) -> None:
        token, new = self.sessions.resolve("forged-token-that-was-never-issued", now=0)
        self.assertTrue(new)
        self.assertEqual(self.sessions.resolve(token, now=1), (token, False))

    def test_idle_and_excess_sessions_are_dropped(self) -> None:
        first, _ = self.sessions.resolve("", now=0)
        self.sessions.resolve("", now=1)
        self.sessions.resolve("", now=2)
        self.assertEqual(len(self.sessions), 2)  # the oldest went
        self.assertTrue(self.sessions.resolve(first, now=3)[1])
        late, _ = self.sessions.resolve("", now=500)
        self.assertEqual(len(self.sessions), 1)
        self.assertFalse(self.sessions.resolve(late, now=501)[1])

    def test_chats_are_capped_and_never_shared(self) -> None:
        a, _ = self.sessions.resolve("", now=0)
        b, _ = self.sessions.resolve("", now=0)
        self.as_session(a)
        chat, turn = self.sessions.save(None, "q1", "a1", [], "general")
        self.assertEqual(turn, 1)
        self.sessions.save(chat, "q2", "a2", [], "general")
        with self.assertRaises(ValueError):
            self.sessions.save(chat, "q3", "a3", [], "general")
        self.sessions.save(None, "q4", "a4", [], "local")
        self.sessions.save(None, "q5", "a5", [], "local")
        self.assertEqual(len(self.sessions.list_chats()), 2)  # the oldest chat was dropped
        demo.current_session.set(b)
        self.assertEqual(self.sessions.list_chats(), [])
        self.assertEqual(self.sessions.history(chat), [])
        self.assertFalse(self.sessions.delete(chat))
        with self.assertRaises(ValueError):
            self.sessions.save(chat, "q", "a", [], "general")


class DemoLibraryTests(unittest.TestCase):
    def test_only_public_sources_are_listed_searched_or_read(self) -> None:
        directory = Path(self.enterContext(TemporaryDirectory()))
        store = demo.DemoLibrary(replace(demo.Settings(), directory=directory))
        # A file that is not on the public list never appears, even if it lands in the folder.
        (directory / "data" / "Private").mkdir()
        (directory / "data" / "Private" / "notes.md").write_text("secret plans", encoding="utf-8")
        names = {row["name"] for row in store.list_documents()}
        self.assertEqual(names, set(demo.PUBLIC_SOURCES.values()))
        self.assertEqual({doc.metadata["source"] for doc in store.documents()}, names)
        with self.assertRaises(ValueError):
            store.document_text("Private/notes.md")
        self.assertIn("Minecraft", store.document_text("Game guides/minecraft.md"))
        with self.assertRaises(ValueError):
            store.upload("x.md", b"hello")
        self.assertFalse(store.delete_document("anything"))


class DemoServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, demo_env(self.directory), clear=True))
        self.enterContext(patch.object(server, "trained_ready", return_value=False))
        self.enterContext(patch("rag_agent.ranking.neural.readiness", return_value=(False, False)))
        self.app = server.create_app(warm=False)

    def visitor(self, **headers: str) -> TestClient:
        client = self.enterContext(TestClient(self.app, base_url=f"https://{HOST}"))
        client.headers.update(headers)
        state = client.get("/api/state")
        self.assertEqual(state.status_code, 200, state.text)
        body = state.json()
        self.assertTrue(body["demo"])
        client.headers["X-CSRF-Token"] = body["csrf"]
        client.headers["X-Atlas-Session"] = state.headers["X-Atlas-Session"]
        self.assertEqual(body["session"], state.headers["X-Atlas-Session"])
        return client

    def test_local_only_routes_are_unreachable(self) -> None:
        client = self.visitor()
        for method, path in (("POST", "/api/documents"), ("DELETE", "/api/documents/abc"),
                             ("GET", "/api/pc/status"), ("POST", "/api/pc/unlock"), ("POST", "/api/pc/ask"),
                             ("POST", "/api/feedback"), ("GET", "/api/memory"), ("POST", "/api/memory"),
                             ("POST", "/api/actions/x/approve"),
                             ("GET", "/api/review"), ("GET", "/api/metrics")):
            with self.subTest(path=path, method=method):
                response = client.request(method, path, json={} if method == "POST" else None)
                self.assertEqual(response.status_code, 404, response.text)
        names = {doc["name"] for doc in client.get("/api/state").json()["documents"]}
        self.assertEqual(names, set(demo.PUBLIC_SOURCES.values()))
        self.assertEqual(client.get("/api/state").json()["knowledge"]["status"], "disabled")
        self.assertFalse(client.get("/api/state").json()["pc_enabled"])

    def test_visitors_never_see_each_others_chats(self) -> None:
        alice, bob = self.visitor(), self.visitor()
        self.assertNotEqual(alice.headers["X-Atlas-Session"], bob.headers["X-Atlas-Session"])
        reply = alice.post("/api/ask", json={"source": "general", "question": "2 + 2"})
        self.assertEqual(reply.status_code, 200, reply.text)
        chat_id = reply.json()["chat_id"]
        self.assertEqual([c["id"] for c in alice.get("/api/state").json()["chats"]], [chat_id])
        self.assertEqual(bob.get("/api/state").json()["chats"], [])
        self.assertEqual(bob.get(f"/api/chats/{chat_id}").status_code, 404)
        self.assertEqual(bob.delete(f"/api/chats/{chat_id}").status_code, 404)
        follow = bob.post("/api/ask", json={"source": "general", "question": "3 + 3", "chat_id": chat_id})
        self.assertEqual(follow.status_code, 400)
        self.assertEqual(len(alice.get(f"/api/chats/{chat_id}").json()["messages"]), 2)
        # Nothing was written to the demo database.
        self.assertEqual(Library(self.directory / "library.sqlite3", self.directory / "data").list_chats(), [])

    def test_streamed_answers_are_saved_to_the_visitors_own_session(self) -> None:
        alice, bob = self.visitor(), self.visitor()
        with alice.stream("POST", "/api/ask/stream", json={"source": "general", "question": "6 * 7"}) as response:
            lines = [line for line in response.iter_lines() if line]
        self.assertIn('"done"', lines[-1])
        self.assertEqual(len(alice.get("/api/state").json()["chats"]), 1)
        self.assertEqual(bob.get("/api/state").json()["chats"], [])

    def test_each_visitor_is_rate_limited_by_the_proxys_address(self) -> None:
        client = self.visitor(**{"X-Forwarded-For": "198.51.100.1, 203.0.113.9"})
        for _ in range(10):
            self.assertEqual(client.post("/api/ask", json={"source": "general", "question": "1 + 1"}).status_code, 200)
        # Prepending a different address doesn't help: only the proxy's entry counts.
        client.headers["X-Forwarded-For"] = "192.0.2.55, 203.0.113.9"
        limited = client.post("/api/ask", json={"source": "general", "question": "1 + 1"})
        self.assertEqual(limited.status_code, 429)
        self.assertEqual(limited.headers["Retry-After"], "60")
        other = self.visitor(**{"X-Forwarded-For": "203.0.113.10"})
        self.assertEqual(other.post("/api/ask", json={"source": "general", "question": "1 + 1"}).status_code, 200)

    def test_refused_questions_and_chat_without_a_key(self) -> None:
        client = self.visitor()
        for request in ({"source": "web", "question": "What is RAG?"},
                        {"source": "local", "question": "/tutor algebra"},
                        {"source": "local", "question": "What is RAG?", "trained": True},
                        {"source": "local", "question": "x" * 1500}):
            with self.subTest(request=str(request)[:40]):
                self.assertEqual(client.post("/api/ask", json=request).status_code, 400)
        chat = client.post("/api/ask", json={"source": "general", "question": "Tell me a story"})
        self.assertEqual(chat.status_code, 400)
        self.assertIn("isn't available in this public demo", chat.json()["detail"])

    def test_hosts_origins_and_headers(self) -> None:
        client = self.visitor()
        self.assertEqual(client.get("/health", headers={"Host": "evil.example"}).status_code, 400)
        self.assertEqual(client.get("/health", headers={"Host": "localhost:7860"}).status_code, 200)
        cross = client.post("/api/ask", json={"source": "general", "question": "1 + 1"},
                            headers={"Origin": "https://evil.example"})
        self.assertEqual(cross.status_code, 403)
        # Behind the proxy the app sees http, but the browser's origin is https.
        proxied = client.post("/api/ask", json={"source": "general", "question": "1 + 1"},
                              headers={"Origin": f"https://{HOST}", "X-Forwarded-Proto": "https"})
        self.assertEqual(proxied.status_code, 200, proxied.text)
        page = client.get("/", headers={"X-Forwarded-Proto": "https"})
        self.assertNotIn("X-Frame-Options", page.headers)
        self.assertIn("frame-ancestors https://huggingface.co", page.headers["Content-Security-Policy"])
        self.assertEqual(page.headers["Strict-Transport-Security"], "max-age=31536000")
        self.assertEqual(page.headers["X-Content-Type-Options"], "nosniff")

    def test_two_answers_at_once_then_busy(self) -> None:
        client = self.visitor()
        # Both answer slots taken (the Gate itself is tested above): a visitor gets 503 and a retry hint.
        with patch.object(demo.Gate, "acquire", return_value=False):
            busy = client.post("/api/ask", json={"source": "general", "question": "1 + 1"})
        self.assertEqual(busy.status_code, 503)
        self.assertEqual(busy.headers["Retry-After"], "5")


class NonDemoUnchangedTests(unittest.TestCase):
    """With ATLAS_DEMO unset the app is exactly the local app."""

    def setUp(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = Library(root / "test.sqlite3", root)
        self.enterContext(patch.object(server, "trained_ready", return_value=False))
        self.enterContext(patch("rag_agent.ranking.neural.readiness", return_value=(False, False)))

    def routes(self, app) -> list[tuple[str, tuple[str, ...]]]:
        return sorted((r.path, tuple(sorted(getattr(r, "methods", ()) or ()))) for r in app.routes)

    def test_demo_adds_no_routes_and_local_behaviour_is_unchanged(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            local = server.create_app(self.store, warm=False)
            client = self.enterContext(TestClient(local, base_url="http://localhost"))
            state = client.get("/api/state")
            self.assertNotIn("demo", state.json())
            self.assertNotIn("session", state.json())
            self.assertNotIn("X-Atlas-Session", state.headers)
            self.assertEqual(state.headers["X-Frame-Options"], "DENY")
            self.assertIn("frame-ancestors 'none'", state.headers["Content-Security-Policy"])
            self.assertNotIn("Strict-Transport-Security", state.headers)
            # Public host names stay refused, and local-only routes stay registered and reachable.
            self.assertEqual(client.get("/health", headers={"Host": HOST}).status_code, 400)
            self.assertEqual(client.get("/api/review").status_code, 200)
            csrf = state.json()["csrf"]
            reply = client.post("/api/ask", headers={"X-CSRF-Token": csrf},
                                json={"source": "general", "question": "2 + 2"})
            self.assertEqual(reply.status_code, 200)
            self.assertEqual(len(self.store.list_chats()), 1)  # saved to the real library
        directory = Path(self.enterContext(TemporaryDirectory()))
        with patch.dict(os.environ, demo_env(directory), clear=True):
            public = server.create_app(warm=False)
        self.assertEqual(self.routes(local), self.routes(public))


if __name__ == "__main__":
    unittest.main()
