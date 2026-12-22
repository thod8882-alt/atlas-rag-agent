"""Isolated tests for Atlas Cloud pricing. No provider credentials required."""

import json
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from atlas_cloud import economics as eco


def stamp(month: int) -> int:
    return int(datetime(2026, month, 1, tzinfo=timezone.utc).timestamp())


class CostAccessTests(TestCase):
    def test_authenticated_reconciliation_preserves_customer_export(self):
        from atlas_cloud.app import create_app

        db = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pilot.db"
        app = create_app(db)
        owner = self.enterContext(TestClient(app, base_url="http://localhost"))
        customer = self.enterContext(TestClient(app, base_url="http://localhost"))
        password = "Billing test fixture 314!"
        login = owner.post("/v1/bootstrap", json={"email": "owner@example.org", "password": password})
        owner.headers["X-CSRF-Token"] = login.json()["csrf"]
        account = {"email": "admin@example.org", "password": password}
        org = owner.post("/v1/owner/orgs", json={"name": "Private", **account}).json()["id"]
        customer.headers["X-CSRF-Token"] = customer.post("/v1/login", json=account).json()["csrf"]
        reply = customer.post("/v1/ask", json={"question": "2 + 2", "provider": "extractive"})
        reply.raise_for_status()
        path = f"/v1/owner/costs/{org}/" + reply.json()["request_id"]
        line = {"reference": "private-allocation", "cost_vnd": 7}
        self.assertEqual(customer.put(path, json=line).status_code, 403)
        self.assertEqual(owner.put(path, json=line, headers={"X-CSRF-Token": "invalid"}).status_code, 403)
        self.assertIsNone(owner.get("/v1/owner/finance").json()["cost_per_success_vnd"])
        owner.put(path, json=line).raise_for_status()
        self.assertEqual(owner.get("/v1/owner/finance").json()["cost_per_success_vnd"], 7)
        export = customer.get("/v1/export")
        export.raise_for_status()
        self.assertNotIn("cost_vnd", export.text)
        self.assertNotIn(line["reference"], export.text)
        self.assertNotIn(line["reference"], owner.get("/v1/owner/overview").text)


class BillingTests(TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE orgs(id TEXT PRIMARY KEY, name TEXT, status TEXT, created INTEGER, provider TEXT);
            INSERT INTO orgs VALUES ('a', 'Alpha', 'active', 1, 'local'), ('b', 'Beta', 'active', 1, 'local');
        """)
        self.db.executescript(eco.SCHEMA)
        self.db.executescript(eco.SCHEMA)
        self.clock = self.enterContext(patch.object(eco, "now", return_value=stamp(1)))
        eco.subscribe(self.db, "a")
        eco.subscribe(self.db, "b", "professional")
        self.db.commit()

        @contextmanager
        def database():
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                yield self.db

        self.actor = {"id": "operator", "role": "owner", "org_id": None}

        def owner():
            if self.actor["role"] != "owner":
                raise HTTPException(403)
            return self.actor

        def member():
            if self.actor["role"] == "owner":
                raise HTTPException(403)
            return self.actor

        app = FastAPI()
        eco.install(app, database, owner, member)
        self.client = self.enterContext(TestClient(app))

    def terms(self, **kwargs):
        res = self.client.put("/v1/owner/subscriptions/a", json={"plan": "starter", **kwargs})
        self.assertEqual(res.status_code, 200, res.text)
        return res.json()

    def record(self, event="req1", kind="ask", org="a", **kwargs):
        with self.db:
            eco.record(self.db, org, request_id=event, kind=kind, **kwargs)

    def summary(self):
        return eco.summary(self.db, "a")

    def test_isolation_idempotence_conflicts_and_erasure(self):
        self.record(input_tokens=8)
        self.record(input_tokens=8)
        self.record(org="b", input_tokens=41)
        self.assertEqual(self.summary()["requests"], 1)
        self.assertEqual(self.summary()["input_tokens"], 8)
        with self.assertRaises(HTTPException) as mismatch:
            self.record(input_tokens=9)
        self.assertEqual(mismatch.exception.status_code, 409)
        self.assertEqual(eco.summary(self.db, "b")["input_tokens"], 41)
        self.db.execute("DELETE FROM orgs WHERE id='a'")
        rows = self.db.execute("SELECT org_id FROM usage_ledger").fetchall()
        self.assertEqual([r[0] for r in rows], ["b"])
        with self.assertRaises(HTTPException):
            self.summary()

    def test_storage_persists_quota_resets_at_utc_month_boundary(self):
        self.terms(request_limit=1, storage_limit_bytes=5)
        self.record("object", "upload", storage_delta=5)
        with self.assertRaises(HTTPException):
            eco.check_quota(self.db, "a", add_bytes=1)
        self.record("first", "agent")
        with self.assertRaises(HTTPException):
            self.record("second")
        self.assertEqual(self.summary()["requests"], 1)
        self.clock.return_value = stamp(2)
        self.record("second")
        self.assertEqual(self.summary()["period_start"], stamp(2))
        self.assertEqual(self.summary()["storage_bytes"], 5)
        with self.assertRaises((HTTPException, ValueError)):
            self.record("oops", "delete", storage_delta=-6)
        self.record("gone", "delete", storage_delta=-5)
        self.assertEqual(self.summary()["storage_bytes"], 0)
        self.assertEqual(self.summary()["requests"], 1)

    def test_failed_attempts_preserve_cost_without_customer_charge(self):
        self.terms(request_limit=1, request_vnd=2)
        self.record("error", success=False, cost_vnd=5, latency_ms=23)
        self.record("ok", cost_vnd=7, latency_ms=9)
        info = eco.overview(self.db)
        self.assertEqual(info["requests"], 2)
        self.assertEqual(info["successful_requests"], 1)
        self.assertEqual(info["cost_vnd"], 12)
        self.assertEqual(info["cost_per_request_vnd"], 6)
        self.assertEqual(info["cost_per_success_vnd"], 12)
        self.assertEqual(self.summary()["usage_vnd"], 2)

    def test_metered_rates_and_fractional_carry_survive_a_plan_change(self):
        self.terms(
            request_vnd=1,
            input_million_vnd=500000,
            output_million_vnd=200000,
            gpu_hour_vnd=3600,
            storage_gib_vnd=1024,
        )
        self.record("upload", "upload", storage_delta=1024 * 1024)
        self.record("x", input_tokens=1, output_tokens=10, estimated_tokens=False, gpu_ms=1000)
        self.assertEqual(self.summary()["usage_vnd"], 5)
        self.terms(request_vnd=3)
        self.record("y", input_tokens=1, estimated_tokens=False)
        self.assertEqual(self.summary()["usage_vnd"], 9)
        self.record("z", input_tokens=10)  # Numeric estimates must never be charged as exact tokens.
        self.assertTrue(self.summary()["estimated_tokens"])
        self.assertEqual(self.summary()["usage_vnd"], 12)
        self.record("remove", "delete", storage_delta=-1024 * 1024)
        self.assertEqual(self.summary()["usage_vnd"], 12)
        ledger = self.db.execute("SELECT terms_json FROM usage_ledger WHERE request_id='x'").fetchone()
        self.assertEqual(json.loads(ledger[0])["request_vnd"], 1)

    def test_credit_grants_are_idempotent_never_payments_and_never_negative(self):
        self.terms(request_vnd=5)
        credit = {"amount_vnd": 7, "reference": "approved-test-1"}
        path = "/v1/owner/credits/a"
        for _ in range(2):
            self.assertEqual(self.client.post(path, json=credit).json()["credits_vnd"], 7)
        self.assertEqual(self.client.post(path, json=dict(credit, amount_vnd=8)).status_code, 409)
        self.assertEqual(self.client.post(path, json=dict(credit, amount_vnd=-1)).status_code, 422)
        self.record("1")
        self.assertEqual(self.summary()["credits_vnd"], 2)
        self.clock.return_value = stamp(2)
        self.record("2")
        self.assertEqual(self.summary()["credits_used_vnd"], 2)
        self.assertEqual(self.summary()["credits_vnd"], 0)
        self.assertEqual(self.summary()["due_usage_vnd"], 3)
        self.assertEqual(eco.summary(self.db, "b")["credits_vnd"], 0)
        self.assertFalse(self.summary()["payments_enabled"])

    def test_owner_totals_and_unknown_costs(self):
        baseline = self.client.get("/v1/owner/finance").json()
        self.assertEqual(baseline["mrr_vnd"], 1_298_000)
        self.assertIsNone(baseline["gross_margin_pct"])
        self.record("a1", cost_vnd=1)
        self.record("a2")
        info = eco.overview(self.db)
        self.assertIsNone(info["cost_vnd"])
        self.assertEqual(info["known_cost_vnd"], 1)
        self.assertIsNone(info["gross_margin_pct"])
        self.assertIsNone(info["cost_per_request_vnd"])
        self.assertEqual(
            self.client.put("/v1/owner/subscriptions/a", json={"plan": "enterprise"}).status_code, 422
        )
        self.terms(plan="enterprise", monthly_vnd=25_000_000)
        self.assertEqual(eco.overview(self.db)["mrr_vnd"], 25_999_000)
        self.db.execute("UPDATE orgs SET status='suspended' WHERE id='b'")
        self.assertEqual(eco.overview(self.db)["active_organisations"], 1)
        self.assertEqual(eco.overview(self.db)["mrr_vnd"], 25_000_000)

    def test_owner_cost_coverage_and_idempotent_reconciliation(self):
        def finance():
            return self.client.get("/v1/owner/finance").json()

        self.assertIsNone(finance()["cost_coverage_pct"])
        self.terms(request_vnd=5)
        self.record("done", "agent")
        self.record("done", org="b", success=False)
        self.record("provider", cost_vnd=3)
        self.record("up", "upload", storage_delta=9)
        before = self.db.execute("SELECT * FROM usage_ledger ORDER BY seq").fetchall()
        customer = self.summary()
        path = "/v1/owner/costs/a/done"
        body = {"cost_vnd": 7, "reference": "line-001"}
        original = self.client.put(path, json=body)
        self.assertEqual(original.status_code, 200, original.text)
        self.clock.return_value += 45
        self.assertEqual(self.client.put(path, json=body).json(), original.json())
        for change in ({"cost_vnd": 9}, {"reference": "line-002"}):
            self.assertEqual(self.client.put(path, json={**body, **change}).status_code, 409)
        self.assertEqual(self.client.put("/v1/owner/costs/b/done", json=body).status_code, 409)
        partial = finance()
        self.assertEqual(partial["costed_requests"], 2)
        self.assertEqual(partial["uncosted_requests"], 1)
        self.assertEqual(partial["cost_coverage_pct"], 66.67)
        self.assertEqual(partial["known_cost_vnd"], 10)
        self.assertEqual(partial["customers"][0]["cost_per_success_vnd"], 5)
        self.assertIsNone(partial["customers"][1]["cost_vnd"])
        for key in ("cost_vnd", "cost_per_request_vnd", "cost_per_success_vnd", "gross_margin_pct"):
            self.assertIsNone(partial[key])

        other = {"cost_vnd": 2, "reference": "line-002"}
        self.client.put("/v1/owner/costs/b/done", json=other).raise_for_status()
        complete = finance()
        self.assertEqual(complete["cost_coverage_pct"], 100)
        self.assertEqual(complete["cost_vnd"], 12)
        self.assertEqual(complete["cost_per_request_vnd"], 4)
        self.assertEqual(complete["cost_per_success_vnd"], 6)
        self.assertIsNone(complete["customers"][1]["cost_per_success_vnd"])
        self.assertIsNotNone(complete["gross_margin_pct"])
        self.assertEqual(self.db.execute("SELECT * FROM usage_ledger ORDER BY seq").fetchall(), before)
        self.assertEqual(self.summary(), customer)
        self.assertEqual(self.db.execute("SELECT count(*) FROM inference_costs").fetchone()[0], 2)
        self.assertEqual(
            set(r[0] for r in self.db.execute("SELECT actor FROM inference_costs")), {"operator"}
        )
        self.db.execute("DELETE FROM orgs WHERE id='a'")
        self.assertEqual([r[0] for r in self.db.execute("SELECT org_id FROM inference_costs")], ["b"])

    def test_cost_reconciliation_is_owner_only_and_scoped_to_inference(self):
        self.record("known", cost_vnd=0)
        self.record("ok")
        self.record("file", "upload", storage_delta=1)
        self.record("other", org="b")
        path = "/v1/owner/costs/a"
        body = {"cost_vnd": 0, "reference": "zero-cost-1"}
        for event in ("file", "other", "missing"):
            self.assertEqual(self.client.put(path + "/" + event, json=body).status_code, 404)
        self.assertEqual(self.client.put(path + "/known", json=body).status_code, 409)
        for bad in (-1, 0.1, True, "1", 10**12 + 1):
            self.assertEqual(self.client.put(path + "/ok", json=dict(body, cost_vnd=bad)).status_code, 422)
        for extra in ({"reference": ""}, {"reference": "has whitespace"}, {"org_id": "b"}):
            self.assertEqual(self.client.put(path + "/ok", json={**body, **extra}).status_code, 422)
        pending = self.client.get(path + "?missing_only=true").json()["events"]
        self.assertEqual([r["request_id"] for r in pending], ["ok"])
        self.assertIsNone(pending[0]["cost_vnd"])
        self.client.put(path + "/ok", json=body).raise_for_status()
        events = self.client.get(path).json()["events"]
        self.assertEqual([r["cost_source"] for r in events], ["operator", "meter"])
        self.assertEqual([r["cost_vnd"] for r in events], [0, 0])
        self.assertEqual(self.client.get(path + "?missing_only=true").json()["events"], [])
        self.assertEqual(self.client.get(path + "?limit=201").status_code, 422)
        self.assertEqual(self.client.get(path + "?offset=-1").status_code, 422)
        for role in ("admin", "member"):
            self.actor = {"id": "tenant", "role": role, "org_id": "a"}
            self.assertEqual(self.client.get(path).status_code, 403)
            self.assertEqual(self.client.put(path + "/ok", json=body).status_code, 403)
            for endpoint in ("/v1/billing", "/v1/billing/ledger"):
                text = self.client.get(endpoint).text
                for private in ("zero-cost-1", "cost_vnd", "cost_coverage_pct", "uncosted_requests"):
                    self.assertNotIn(private, text)

    def test_cost_table_is_additive_and_late_entries_keep_original_month(self):
        # Recreate a pre-reconciliation database in memory and upgrade it twice.
        self.db.execute("DROP TABLE inference_costs")
        self.record("old")
        self.db.executescript(eco.SCHEMA)
        self.clock.return_value = stamp(2)
        self.record("new", cost_vnd=9)
        self.client.put(
            "/v1/owner/costs/a/old", json={"cost_vnd": 11, "reference": "late-arrival"}
        ).raise_for_status()
        self.db.executescript(eco.SCHEMA)
        self.assertEqual(eco.overview(self.db)["cost_vnd"], 9)
        cost = self.db.execute("SELECT cost_vnd,created FROM inference_costs").fetchone()
        self.assertEqual(tuple(cost), (11, stamp(2)))
        self.assertEqual(self.db.execute("SELECT count(*) FROM usage_ledger").fetchone()[0], 2)
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_subscription_lifecycle_and_non_metered_deletion(self):
        self.record("up", "upload", storage_delta=17)
        self.terms(status="suspended")
        with self.assertRaises(HTTPException):
            eco.check_quota(self.db, "a", requests=1)
        self.record("del", "delete", storage_delta=-17)
        self.terms(status="active")
        self.record("a")
        self.terms(status="cancelled")
        with self.assertRaises(HTTPException):
            self.record("b")
        self.assertEqual(eco.overview(self.db)["mrr_vnd"], 999_000)

    def test_customer_scope_comes_from_identity_only(self):
        self.record("private-b", org="b", input_tokens=904)
        self.record("visible-a")
        self.actor = {"id": "member", "role": "member", "org_id": "a"}
        self.assertEqual(self.client.get("/v1/billing?org_id=b").json()["input_tokens"], 0)
        events = self.client.get("/v1/billing/ledger?org_id=b").json()
        self.assertIn("visible-a", str(events))
        self.assertNotIn("private-b", str(events))
        self.assertEqual(self.client.get("/v1/owner/finance").status_code, 403)
        self.assertEqual(self.client.get("/v1/owner/scenarios").status_code, 403)
        self.assertEqual(
            self.client.put("/v1/owner/subscriptions/a", json={"plan": "business"}).status_code, 403
        )
        self.assertEqual(self.client.post("/v1/owner/credits/b", json={}).status_code, 403)

    def test_invalid_quantities_cannot_change_the_ledger(self):
        for bad in (-1, True, 2.4):
            with self.assertRaises((HTTPException, ValueError)):
                self.record(input_tokens=bad)
        with self.assertRaises((HTTPException, ValueError)):
            self.record("unknown", "nonbillable")
        self.assertEqual(self.summary()["requests"], 0)

    def test_scenario_matrix_is_labeled_and_does_not_touch_the_ledger(self):
        route = "/v1/owner/scenarios"
        request = {
            "gpus": 2,
            "monthly_hours": 100,
            "utilisation_pct": 50,
            "hardware_vnd": 12000,
            "watts_per_gpu": 1000,
            "idle_watts_per_gpu": 200,
            "electricity_per_kwh_vnd": 2,
            "pue": 1.5,
            "life_months": 12,
            "revenue_per_gpu_hour_vnd": 100,
            "maintenance_pct": 0,
            "api_per_hour_vnd": 100,
            "rental_per_hour_vnd": 40,
            "new_customers": 2,
            "cac_vnd": 5,
            "overhead_monthly_vnd": 30,
            "colocation_monthly_vnd": 80,
            "facility_capex_vnd": 12000,
            "facility_monthly_vnd": 180,
        }
        data = self.client.post(route, json=request).json()
        self.assertTrue(data["simulated"])
        self.assertEqual(len(data["results"]), 15)
        rows = {x["mode"]: x for x in data["results"] if x["scenario"] == "baseline"}
        own = rows["owned"]
        self.assertEqual(own["gpu_hours"], 100)
        self.assertEqual(own["electricity_vnd"], 240)
        self.assertEqual(own["cooling_vnd"], 120)
        self.assertEqual(own["depreciation_vnd"], 1000)
        self.assertEqual(own["operating_profit_vnd"], 8600)
        self.assertEqual(own["cash_flow_vnd"][:3], [-12000, -2400, 7200])
        self.assertAlmostEqual(own["break_even_utilisation_pct"], 100 * 1160 / (200 * (100 - 2.4)), places=2)
        self.assertEqual(own["payback_months"], 1.25)
        self.assertEqual(own["roi_pct"], 860)
        self.assertEqual(rows["colocation"]["cost_vnd"], own["cost_vnd"] + 80)
        self.assertEqual(rows["data_centre"]["cost_vnd"], own["cost_vnd"] + 1180)
        self.assertIsNone(rows["api"]["break_even_utilisation_pct"])
        self.assertEqual(rows["rented"]["cloud_vnd"], 4000)
        self.assertEqual(rows["rented"]["electricity_vnd"], 0)
        self.assertEqual(self.summary()["requests"], 0)

    def test_zero_demand_and_invalid_assumptions(self):
        route = "/v1/owner/scenarios"
        data = self.client.post(route, json={"utilisation_pct": 0, "hardware_vnd": 300}).json()
        for row in data["results"]:
            self.assertIsNone(row["cost_per_gpu_hour_vnd"])
            self.assertIsNone(row["gross_margin_pct"])
            self.assertIsNone(row["payback_months"])
        for bad in [
            {"unknown": 1},
            {"idle_watts_per_gpu": 600},
            {"gpus": 0},
            {"gpus": True},
            {"pue": 0.9},
            {"utilisation_pct": 101},
            {"life_months": 1},
            {"cac_vnd": -1},
        ]:
            self.assertEqual(self.client.post(route, json=bad).status_code, 422)

    def test_tiny_positive_demand_and_deep_offsets_are_safe(self):
        for demand in (1e-40, 1e-310):
            response = self.client.post(
                "/v1/owner/scenarios",
                json={"utilisation_pct": demand, "hardware_vnd": 500000, "revenue_per_gpu_hour_vnd": 1},
            )
            self.assertEqual(response.status_code, 200)
            json.dumps(response.json(), allow_nan=False)
        self.actor = {"id": "member", "role": "member", "org_id": "a"}
        self.assertEqual(self.client.get("/v1/billing/ledger?offset=9999999999999999999999").status_code, 422)
