"""Offline node, capacity and provider acceptance checks."""

from contextlib import contextmanager
import json
import os
import sqlite3
import unittest
from unittest.mock import Mock, patch

from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from atlas_cloud import compute, providers


class ComputeTests(unittest.TestCase):
    base = "/v1/owner/nodes"

    def setUp(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(compute.SCHEMA)
        self.db.executescript(compute.SCHEMA)
        self.addCleanup(self.db.close)

        @contextmanager
        def database():
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                yield self.db

        def owner(x_admin: str = Header("")):
            if x_admin != "ok":
                raise HTTPException(403, "Owner only")
            return {"id": "owner"}

        app = FastAPI()
        compute.install(app, database, owner)
        self.client = self.enterContext(TestClient(app, headers={"X-Admin": "ok"}))
        self.clock = self.enterContext(patch.object(compute, "time", return_value=1000))

    def post(self, path, **fields):
        response = self.client.post(self.base + path, json=fields)
        self.assertLess(response.status_code, 300, response.text)
        return response.json()

    def register(self, name="alpha", kind="simulated", **options):
        values = {"models": ["demo-model"], "slots": 1, **options}
        return self.post("", name=name, kind=kind, **values)

    def inventory(self):
        response = self.client.get(self.base)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def beat(self, registration, *, token=None, status=200, **values):
        headers = {"Authorization": "Bearer " + (token or registration["token"])}
        path = "/v1/nodes/" + registration["node"]["id"] + "/heartbeat"
        result = self.client.post(path, headers=headers, json={"models": ["demo-model"], **values})
        self.assertEqual(result.status_code, status, result.text)
        return result.json()

    def test_owner_auth_and_one_time_node_token(self):
        routes = self.client.app.openapi()["paths"]
        for operation in ("drain", "resume", "rotate", "revoke"):
            self.assertIn(self.base + "/{node_id}/" + operation, routes)
        r = self.register(kind="private")
        denied = {"X-Admin": "no", "Authorization": "Bearer " + r["token"]}
        self.assertEqual(self.client.get(self.base, headers=denied).status_code, 403)
        self.assertEqual(self.client.post(self.base, json={"name": "x"}, headers=denied).status_code, 403)
        self.assertEqual(r["node"]["status"], "pending")
        self.assertNotIn(r["token"], json.dumps(self.inventory()))
        self.assertNotIn(r["token"], " ".join(self.db.iterdump()))
        other = self.register("bravo", "rented")
        self.beat(r, token=other["token"], status=401)
        path = "/" + r["node"]["id"]
        rotated = self.post(path + "/rotate")
        self.beat(r, status=401)
        self.beat(r, token=rotated["token"])
        self.post(path + "/revoke")
        self.beat(r, token=rotated["token"], status=401)
        self.assertEqual(self.client.post(self.base + path + "/resume").status_code, 409)

    def test_simulation_cannot_change_measured_totals(self):
        r = self.register()
        self.assertIsNone(r["token"])
        self.assertTrue(r["node"]["simulated"])
        self.post("/simulate", model="demo-model")
        summary = self.inventory()["summary"]
        self.assertEqual(summary["simulated_nodes"], 1)
        self.assertEqual(summary["simulated"]["active_requests"], 1)
        self.assertEqual((summary["gpu_count"], summary["active_requests"]), (0, 0))
        self.assertIsNone(summary["gpu_utilization_pct"])
        measured = self.register("real", "private", gpu_count=2, gpu_model="GPU", vram_total_gb=24)
        self.beat(measured, gpu_utilization_pct=33, vram_used_gb=8, temp_c=58, latency_ms=4)
        summary = self.inventory()["summary"]
        self.assertEqual((summary["gpu_count"], summary["gpu_utilization_pct"]), (2, 33))
        self.assertEqual(summary["active_requests"], 0)

    def test_worker_slots_and_expiry_are_separate_from_reported_inference(self):
        r = self.register(kind="local")
        self.beat(r, active_requests=1)
        job = self.post("/reservations", model="demo-model", duration_seconds=2)
        self.assertEqual(job["status"], "queued")
        self.beat(r, active_requests=0)
        snapshot = self.inventory()["summary"]
        self.assertEqual((snapshot["reserved_slots"], snapshot["active_requests"]), (1, 0))
        self.clock.return_value += 3
        self.assertEqual(self.inventory()["jobs"][0]["status"], "expired")
        self.assertEqual(self.inventory()["summary"]["available_slots"], 1)

    def test_queue_cap_and_cancellation(self):
        self.register()
        job = self.post("/simulate", model="demo-model")
        with patch.object(compute, "MAX_QUEUE", 1):
            self.post("/simulate", model="demo-model")
            result = self.client.post(self.base + "/simulate", json={"model": "demo-model"})
            self.assertEqual(result.status_code, 409)
        self.assertEqual(self.post(f"/jobs/{job['id']}/cancel")["status"], "cancelled")
        self.assertEqual(self.inventory()["summary"]["simulated"]["queue_length"], 0)

    def test_opaque_model_ids_disallow_paths_urls_and_credential_query_strings(self):
        for model in ("vendor/../model", "http://other", "model?a=b"):
            status = self.client.post(
                self.base, json={"name": "sample", "kind": "simulated", "models": [model]}
            ).status_code
            self.assertEqual(status, 422)

    def test_worker_credentials_cannot_be_stored_as_inventory_labels(self):
        registered = self.register(kind="local")
        for secret in (registered["token"], "atlas_" + "a" * 43):
            for value in ({"name": secret}, {"gpu_model": secret}, {"models": [secret]}):
                body = {"name": "node", "kind": "private", "models": [], **value}
                self.assertEqual(self.client.post(self.base, json=body).status_code, 422)
            deploy = f"{self.base}/{registered['node']['id']}/deploy"
            self.assertEqual(self.client.post(deploy, json={"models": [secret]}).status_code, 422)
            self.assertEqual(
                self.client.post(self.base + "/reservations", json={"model": secret}).status_code, 422
            )
            self.beat(registered, models=[secret], status=422)
            self.assertNotIn(secret, " ".join(self.db.iterdump()))

    def test_monitor_heartbeat_does_not_offer_capacity_or_accept_jobs(self):
        registered = self.register(kind="local")
        self.beat(registered, models=[], disk_free_gb=23, disk_total_gb=45)
        self.assertEqual(self.post("/reservations", model="demo-model")["status"], "queued")
        self.assertEqual(self.beat(registered, models=[])["reservations"], [])
        summary = self.inventory()["summary"]
        self.assertEqual((summary["healthy_nodes"], summary["slots"], summary["available_slots"]), (1, 0, 0))

    def test_simulated_jobs_obey_priority_recover_from_drain_and_survive_restart(self):
        first = self.register()["node"]["id"]
        self.post("/simulate", model="demo-model", duration_seconds=10)
        self.post("/simulate", model="demo-model", priority=1)
        high = self.post("/simulate", model="demo-model", priority=9)
        self.post("/" + first + "/drain")
        self.clock.return_value += 11
        view = self.inventory()
        self.assertEqual(view["summary"]["simulated"]["queue_length"], 2)
        self.assertEqual(view["nodes"][0]["status"], "draining")
        self.post("/" + first + "/resume")
        self.db.executescript(compute.SCHEMA)
        running = [j for j in self.inventory()["jobs"] if j["status"] == "running"]
        self.assertEqual([j["id"] for j in running], [high["id"]])

    def test_scheduling_is_capacity_aware_and_honours_gpu_memory(self):
        small = self.register("small", slots=2, vram_total_gb=4)["node"]["id"]
        big = self.register("big", slots=2, vram_total_gb=24)["node"]["id"]
        self.assertEqual(self.post("/simulate", model="demo-model", vram_gb=20)["node_id"], big)
        self.assertEqual(self.post("/simulate", model="demo-model", vram_gb=2)["node_id"], small)
        self.assertEqual(self.post("/simulate", model="demo-model", vram_gb=5)["status"], "queued")
        for node in (small, big):
            self.assertEqual(
                self.client.post(
                    self.base + "/" + node + "/deploy", json={"models": ["incompatible"]}
                ).status_code,
                409,
            )

    def test_stale_unhealthy_and_revoked_workers_cannot_hold_or_complete_reservations(self):
        a = self.register("a", "local")
        b = self.register("b", "private")
        self.register("mock")
        self.beat(a)
        self.beat(b, healthy=False)
        job = self.post("/reservations", model="demo-model", duration_seconds=300)
        self.assertEqual(job["node_id"], a["node"]["id"])
        self.assertEqual(self.beat(a)["reservations"][0]["id"], job["id"])
        self.clock.return_value += compute.HEARTBEAT_TTL + 1
        self.beat(b)
        view = self.inventory()
        self.assertEqual(view["jobs"][0]["node_id"], b["node"]["id"])
        self.assertEqual(view["summary"]["healthy_nodes"], 1)
        self.assertTrue(view["summary"]["alerts"])
        for worker, status in [(a, 409), (b, 200), (b, 409)]:
            path = f"/v1/nodes/{worker['node']['id']}/jobs/{job['id']}/complete"
            response = self.client.post(path, headers={"Authorization": "Bearer " + worker["token"]})
            self.assertEqual(response.status_code, status, response.text)
        self.assertEqual(self.inventory()["jobs"][0]["status"], "completed")

    def test_model_deployments_require_worker_confirmation(self):
        r = self.register(kind="rented")
        self.beat(r)
        self.post("/" + r["node"]["id"] + "/deploy", models=["new"])
        self.assertEqual(self.post("/reservations", model="new")["status"], "queued")
        self.assertEqual(self.beat(r)["desired_models"], ["new"])
        self.assertEqual(len(self.beat(r, models=["new"])["reservations"]), 1)
        self.post("/" + r["node"]["id"] + "/revoke")
        self.assertEqual(self.inventory()["jobs"][0]["status"], "queued")

    def test_invalid_inventory_or_measurements_and_payloads_are_rejected(self):
        r = self.register(kind="rented", vram_total_gb=16)
        for values in [
            {"cpu_pct": 101},
            {"models": ["bad\nmodel"]},
            {"disk_free_gb": 5, "disk_total_gb": 1},
            {"active_requests": -1},
            {"url": "ignored"},
            {"vram_used_gb": 17},
        ]:
            self.beat(r, status=422, **values)
        self.assertEqual(self.inventory()["nodes"][0]["status"], "pending")
        for fields in [{"priority": 10}, {"duration_seconds": 0}, {"question": "private"}]:
            response = self.client.post(self.base + "/simulate", json={"model": "demo-model", **fields})
            self.assertEqual(response.status_code, 422)


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.http = self.enterContext(patch("atlas_cloud.providers.http.client.HTTPConnection"))
        self.https = self.enterContext(patch("atlas_cloud.providers.http.client.HTTPSConnection"))

    def configure(self, name="OLLAMA", **environment):
        os.environ.update(
            {
                f"ATLAS_CLOUD_{name}_{k}": v
                for k, v in dict(MODEL="tiny", APPROVED="yes", **environment).items()
            }
        )

    def response(self, body, status=200):
        reply = Mock(status=status)
        reply.read.return_value = body
        self.http.return_value.getresponse.return_value = reply
        self.https.return_value.getresponse.return_value = reply

    def test_no_provider_or_egress_without_explicit_approval(self):
        self.assertEqual(providers.available(), [])
        self.configure()
        os.environ["ATLAS_CLOUD_OLLAMA_MODEL"] = "atlas_node_" + "a" * 43
        self.assertEqual(providers.available(), [])
        self.configure("EXTERNAL", TOKEN="test-token", URL="https://api.example.org/v1/chat/completions")
        with self.assertRaises(RuntimeError):
            providers.answer("external", "test", [])
        self.assertNotIn("external", providers.available())
        for endpoint in (
            "http://api.example.org/api/chat",
            "http://test@127.0.0.1:80/api/chat",
            "http://127.0.0.1/api/chat?private=1",
            "file://localhost/api/chat",
        ):
            self.configure(URL=endpoint)
            with self.assertRaises(RuntimeError):
                providers.answer("ollama", "test", [])
        self.assertFalse(self.http.called or self.https.called)

    def test_loopback_protocol_and_metering(self):
        self.configure()
        self.assertEqual(providers.available(), ["ollama"])
        self.response(b'{"message":{"content":"text"},"prompt_eval_count":2,"eval_count":1}')
        self.assertEqual(providers.metered_answer("ollama", "q", ["text"]), ("text", 2, 1))
        args = self.http.return_value.request.call_args
        self.assertEqual(args.args[:2], ("POST", "/api/chat"))
        payload = json.loads(args.kwargs["body"])
        self.assertEqual(payload["model"], "tiny")
        self.assertFalse(payload["stream"])
        self.http.return_value.close.assert_called_once()

    def test_openai_compatible_provider_never_guesses_tokens(self):
        self.configure("VLLM")
        self.response(b'{"choices":[{"message":{"content":"hello"}}]}')
        self.assertEqual(providers.metered_answer("vllm", "q", []), ("hello", None, None))
        os.environ["ATLAS_CLOUD_ALLOW_EGRESS"] = "yes"
        self.configure("EXTERNAL", TOKEN="dummy", URL="https://api.example.org/v1/chat/completions")
        self.response(
            b'{"choices":[{"message":{"content":"hello"}}],"usage":{"prompt_tokens":9,"completion_tokens":4}}'
        )
        self.assertEqual(providers.metered_answer("external", "q", []), ("hello", 9, 4))
        self.assertEqual(
            self.https.return_value.request.call_args.kwargs["headers"]["Authorization"], "Bearer dummy"
        )

    def test_failures_are_bounded_and_never_reveal_credentials(self):
        self.configure("HUGGINGFACE")
        for status, body in [
            (302, b"secret"),
            (401, b"secret"),
            (200, b"bad"),
            (200, b"{}"),
            (200, b'{"choices":[{"message":{"content":"a"}}]}' + b" " * 200000),
        ]:
            self.response(body, status)
            with self.assertRaisesRegex(RuntimeError, "provider") as error:
                providers.answer("huggingface", "q", [])
            self.assertNotIn("secret", str(error.exception))
        with self.assertRaises(ValueError):
            providers.answer("huggingface", "q", [], timeout=float("nan"))
