"""Exercise the production request paths using a fresh, offline database."""

import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from fastapi.testclient import TestClient

from atlas_cloud.app import create_app

PASSWORD = "Test fixture only 314!"
QUESTION = "When does the archive open?"


class CloudCase(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.app = create_app(self.home / "test.db")
        self.owner = self.client()
        self.login(self.owner, "root", new=True)
        self.ids = {}
        for name in ("red", "blue"):
            r = self.owner.post(
                "/v1/owner/orgs",
                json=dict(name=name, email=name + "@example.org", password=PASSWORD, plan="starter"),
            )
            self.assertEqual(r.status_code, 200, r.text)
            self.ids[name] = r.json()["id"]
            c = self.client()
            self.login(c, name)
            setattr(self, name, c)

    def client(self):
        return self.enterContext(TestClient(self.app, base_url="http://localhost"))

    def login(self, c, user, new=False):
        r = c.post(
            "/v1/bootstrap" if new else "/v1/login",
            json={"email": user + "@example.org", "password": PASSWORD},
        )
        self.assertEqual(r.status_code, 200, r.text)
        c.headers["x-csrf-token"] = r.json()["csrf"]

    def upload(self, c, text, kb="General", name="hours.txt"):
        return c.post("/v1/documents", data={"kb": kb}, files={"file": (name, text, "text/plain")})

    def test_revoked_browser_cannot_commit_a_late_response(self):
        from atlas_cloud.inference import Answer

        def revoke(*args):
            # Simulate a second tab ending this session while a model is computing.
            with self.app.state.database() as db:
                db.execute(
                    "DELETE FROM sessions WHERE user_id IN (SELECT id FROM users WHERE org_id=?)",
                    (self.ids["red"],),
                )
            return Answer("late reply", [], "extractive")

        with patch("atlas_cloud.inference.infer", side_effect=revoke):
            res = self.red.post("/v1/ask", json={"question": QUESTION})
        self.assertIn(res.status_code, (401, 403))
        with self.app.state.database() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM turns").fetchone()[0], 0)

    def test_parallel_requests_do_not_spend_the_last_slot_twice(self):
        from atlas_cloud.inference import Answer

        with self.app.state.database() as db:
            db.execute("UPDATE subscriptions SET request_limit=1 WHERE org_id=?", (self.ids["red"],))
        other_tab = self.client()
        self.login(other_tab, "red")
        nested = []

        def compete(*args):
            if not nested:
                nested.append(None)
                nested[0] = other_tab.post("/v1/ask", json={"question": "3+3"}).status_code
            return Answer("4", [], "calculator")

        with patch("atlas_cloud.inference.infer", side_effect=compete) as model:
            res = self.red.post("/v1/ask", json={"question": "2+2"})
        self.assertEqual(nested, [429])
        self.assertEqual(model.call_count, 1)
        self.assertEqual(res.status_code, 200)
        self.blue.post("/v1/ask", json={"question": "2+2"}).raise_for_status()

    def test_cache_and_credential_boundaries(self):
        from rag_agent.security import guard

        before = guard.check.cache_info()
        self.upload(self.red, "The red library has 491 titles.").raise_for_status()
        self.blue.post("/v1/ask", json={"question": "Where is the blue library?"}).raise_for_status()
        self.assertEqual(guard.check.cache_info(), before)
        for token in ("atlas_" + "a" * 43, "atlas_node_" + "y" * 43):
            self.assertEqual(self.upload(self.red, token).status_code, 422)
            self.assertGreaterEqual(self.upload(self.red, "text", name=token + ".txt").status_code, 400)
            self.assertEqual(self.red.post("/v1/ask", json={"question": token}).status_code, 422)
            self.assertEqual(self.red.post("/v1/keys", json={"name": token}).status_code, 422)
            self.assertNotIn(token, self.red.get("/v1/export").text)

    def test_revocations_cross_user_history_and_scanner(self):
        self.red.post(
            "/v1/team", json={"email": "other@example.org", "role": "member", "password": PASSWORD}
        ).raise_for_status()
        c = self.client()
        self.login(c, "other")
        chat = self.red.post("/v1/ask", json={"question": "2+2"}).json()["chat_id"]
        self.assertEqual(c.get("/v1/chats/" + chat).status_code, 404)
        self.assertEqual(c.delete("/v1/chats/" + chat).status_code, 404)
        self.assertEqual(c.post("/v1/ask", json={"question": "3+3", "chat_id": chat}).status_code, 404)
        key = self.red.post("/v1/keys", json={"name": "test"}).json()
        self.assertEqual(self.blue.post("/v1/keys/" + key["id"] + "/rotate").status_code, 404)
        self.assertEqual(
            self.blue.get("/v1/workspace", headers={"Authorization": "Bearer " + key["key"]}).status_code, 403
        )
        with (
            patch.dict("os.environ", {"ATLAS_CLOUD_CLAMD_PORT": "1234"}),
            patch("atlas_cloud.files.socket.create_connection", side_effect=OSError),
        ):
            self.assertEqual(self.upload(c, "Benign content.").status_code, 503)
        self.assertEqual(c.get("/v1/documents").json()["documents"], [])

    def test_boundaries(self):
        for c, time in ((self.red, "09:15"), (self.blue, "17:45")):
            r = self.upload(c, f"The archive opens at {time} every morning.")
            self.assertEqual(r.status_code, 200, r.text)
        one = self.red.post("/v1/ask", json={"question": QUESTION}).json()
        self.assertIn("09:15", one["answer"])
        self.assertNotIn("17:45", one["answer"])
        self.assertIn("17:45", self.blue.post("/v1/ask", json={"question": QUESTION}).json()["answer"])
        self.assertEqual(self.blue.get("/v1/chats/" + one["chat_id"]).status_code, 404)
        self.assertEqual(
            self.blue.post("/v1/ask", json={"question": QUESTION, "chat_id": one["chat_id"]}).status_code, 404
        )
        data = self.red.get("/v1/workspace").json()
        self.assertEqual(self.blue.delete("/v1/documents/" + data["documents"][0]["id"]).status_code, 404)
        self.assertNotIn("09:15", self.blue.get("/v1/export").text)
        overview = self.owner.get("/v1/owner/overview")
        self.assertNotIn("09:15", overview.text)
        self.assertNotIn(QUESTION, overview.text)
        by_model = overview.json()["models"]
        self.assertEqual([(r["provider"], r["requests"]) for r in by_model], [("extractive", 2)])
        self.assertGreaterEqual(by_model[0]["avg_ms"], 0)
        self.assertEqual(self.owner.get("/v1/workspace").status_code, 403)
        self.assertEqual(self.red.get("/v1/owner/overview").status_code, 403)
        self.assertTrue(
            self.red.post("/v1/ask", json={"question": QUESTION, "kb": "Empty"}).json()["refused"]
        )

    def test_agents_keys_and_ledger(self):
        self.upload(self.red, "The archive opens at 08:30 on Monday.")
        self.red.post(
            "/v1/agents", json={"name": "Compare", "workflow": "research", "kb": "General"}
        ).raise_for_status()
        agent = self.red.get("/v1/workspace").json()["agents"][0]["id"]
        self.assertEqual(
            self.blue.post("/v1/ask", json={"agent_id": agent, "question": QUESTION}).status_code, 404
        )
        self.assertEqual(
            self.red.post("/v1/agents", json={"workflow": "shell", "name": "no"}).status_code, 422
        )
        key = self.red.post("/v1/keys", json={"name": "cli"}).json()
        api = self.client()
        api.headers["Authorization"] = "Bearer " + key["key"]
        self.assertEqual(api.get("/v1/export").status_code, 403)
        self.assertIn(
            "08:30", api.post("/v1/ask", json={"question": QUESTION, "agent_id": agent}).json()["answer"]
        )
        self.assertEqual(self.red.get("/v1/billing").json()["requests"], 1)
        self.assertEqual(self.blue.get("/v1/billing").json()["requests"], 0)
        path = "/v1/keys/" + key["id"]
        replacement = self.red.post(path + "/rotate").json()
        self.assertEqual(api.get("/v1/documents").status_code, 401)
        api.headers["Authorization"] = "Bearer " + replacement["key"]
        self.assertEqual(api.get("/v1/documents").status_code, 200)
        self.red.delete(path).raise_for_status()
        self.assertEqual(api.get("/v1/documents").status_code, 401)
        self.assertNotIn(key["key"], self.red.get("/v1/export").text)

    def test_password_change_revokes_all_browser_sessions(self):
        other_tab = self.client()
        self.login(other_tab, "red")
        new = "new synthetic pass 2026"
        route = "/v1/password"
        for old, proposed in [
            ("incorrect synthetic password", new),
            (PASSWORD, PASSWORD),
            (PASSWORD, " " * 21),
        ]:
            res = self.red.post(route, json={"current_password": old, "new_password": proposed})
            self.assertIn(res.status_code, (403, 422))
            self.assertNotIn(proposed, res.text)
        self.red.post(route, json={"current_password": PASSWORD, "new_password": new}).raise_for_status()
        for c in (self.red, other_tab):
            self.assertEqual(c.get("/v1/workspace").status_code, 401)
        self.blue.get("/v1/workspace").raise_for_status()
        self.assertEqual(
            self.red.post("/v1/login", json={"email": "red@example.org", "password": PASSWORD}).status_code,
            401,
        )
        self.red.post("/v1/login", json={"email": "red@example.org", "password": new}).raise_for_status()
        self.assertNotIn(new, self.red.get("/v1/export").text)

    def test_passwords_and_roles(self):
        self.assertEqual(
            self.red.post("/v1/keys", json={"name": "app"}, headers={"X-CSRF-Token": "wrong"}).status_code,
            403,
        )
        self.assertEqual(self.red.get("/v1/workspace", headers={"Host": "bad.invalid"}).status_code, 400)
        self.assertEqual(
            self.red.post(
                "/v1/ask", json={"question": QUESTION}, headers={"Origin": "https://bad.invalid"}
            ).status_code,
            403,
        )
        self.assertEqual(self.client().get("/v1/workspace").status_code, 401)
        self.red.post(
            "/v1/team", json={"email": "test@example.org", "password": PASSWORD, "role": "member"}
        ).raise_for_status()
        c = self.client()
        self.login(c, "test")
        self.assertEqual(c.post("/v1/keys", json={"name": "app"}).status_code, 403)
        self.assertEqual(c.get("/v1/workspace").json()["team"], [])
        self.assertNotIn(PASSWORD, self.red.get("/v1/export").text)
        self.owner.patch("/v1/owner/orgs/" + self.ids["red"], json={"status": "suspended"}).raise_for_status()
        self.assertGreaterEqual(c.get("/v1/workspace").status_code, 400)
        self.assertEqual(self.blue.get("/v1/workspace").status_code, 200)

    def test_invalid_calculation_is_unbilled_and_releases_capacity(self):
        for _ in range(3):
            reply = self.red.post("/v1/ask", json={"question": "15/0"})
            self.assertEqual(reply.status_code, 422)
            self.assertNotIn("15/0", reply.text)
        self.assertFalse(self.red.get("/v1/export").json()["usage_ledger"])
        self.red.post("/v1/ask", json={"question": "5+2"}).raise_for_status()

    def test_invalid_files_and_org_deletion(self):
        for name in ["../../private.txt", "file.html", "demo.exe", "fake.pdf"]:
            self.assertIn(self.upload(self.red, "bad", name=name).status_code, (400, 415, 422))
        self.assertGreaterEqual(self.upload(self.red, "X" * (2 * 1024 * 1024 + 1)).status_code, 400)
        self.upload(self.blue, "Private blue entry.").raise_for_status()
        self.assertGreaterEqual(
            self.red.request(
                "DELETE", "/v1/organisation", json={"confirm": "blue", "password": PASSWORD}
            ).status_code,
            400,
        )
        self.red.request(
            "DELETE", "/v1/organisation", json={"confirm": "red", "password": PASSWORD}
        ).raise_for_status()
        self.assertEqual(self.red.get("/v1/workspace").status_code, 401)
        self.assertIn("Private blue entry", self.blue.get("/v1/export").text)
