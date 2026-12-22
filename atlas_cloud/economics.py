"""Subscription hypotheses and a tenant-scoped, append-only usage ledger in VND.

The caller holds one BEGIN IMMEDIATE transaction for each state change. These
functions never commit, call a payment provider or collect financial credentials.
"""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from .db import now
from .finance import Assumptions, scenarios

SCHEMA = """
CREATE TABLE IF NOT EXISTS subscriptions(
 org_id TEXT PRIMARY KEY REFERENCES orgs(id) ON DELETE CASCADE,
 plan TEXT NOT NULL CHECK(plan IN ('starter','professional','business','enterprise')),
 status TEXT NOT NULL CHECK(status IN ('active','suspended','cancelled')),
 monthly_vnd INTEGER CHECK(monthly_vnd>=0), request_limit INTEGER NOT NULL CHECK(request_limit>0),
 storage_limit_bytes INTEGER NOT NULL CHECK(storage_limit_bytes>0),
 request_vnd INTEGER NOT NULL CHECK(request_vnd>=0),
 input_million_vnd INTEGER NOT NULL CHECK(input_million_vnd>=0),
 output_million_vnd INTEGER NOT NULL CHECK(output_million_vnd>=0),
 gpu_hour_vnd INTEGER NOT NULL CHECK(gpu_hour_vnd>=0),
 storage_gib_vnd INTEGER NOT NULL CHECK(storage_gib_vnd>=0),
 updated INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS credit_events(
 org_id TEXT NOT NULL REFERENCES orgs(id) ON DELETE CASCADE, reference TEXT NOT NULL,
 amount_vnd INTEGER NOT NULL CHECK(amount_vnd>0), actor TEXT NOT NULL, created INTEGER NOT NULL,
 PRIMARY KEY(org_id,reference));
CREATE TABLE IF NOT EXISTS usage_ledger(
 seq INTEGER PRIMARY KEY, org_id TEXT NOT NULL REFERENCES orgs(id) ON DELETE CASCADE,
 request_id TEXT NOT NULL, kind TEXT NOT NULL, created INTEGER NOT NULL,
 success INTEGER NOT NULL CHECK(success IN (0,1)), requests INTEGER NOT NULL CHECK(requests IN (0,1)),
 input_tokens INTEGER NOT NULL CHECK(input_tokens>=0), output_tokens INTEGER NOT NULL CHECK(output_tokens>=0),
 estimated_tokens INTEGER NOT NULL CHECK(estimated_tokens IN (0,1)), gpu_ms INTEGER NOT NULL CHECK(gpu_ms>=0),
 storage_delta INTEGER NOT NULL, cost_vnd INTEGER CHECK(cost_vnd>=0),
 latency_ms INTEGER NOT NULL CHECK(latency_ms>=0), fee_vnd INTEGER NOT NULL CHECK(fee_vnd>=0),
 credit_vnd INTEGER NOT NULL CHECK(credit_vnd BETWEEN 0 AND fee_vnd),
 fraction INTEGER NOT NULL CHECK(fraction>=0), terms_json TEXT NOT NULL,
 UNIQUE(org_id,request_id));
CREATE INDEX IF NOT EXISTS ledger_period ON usage_ledger(org_id,created);
CREATE TABLE IF NOT EXISTS inference_costs(
 org_id TEXT NOT NULL, request_id TEXT NOT NULL,
 cost_vnd INTEGER NOT NULL CHECK(cost_vnd BETWEEN 0 AND 1000000000000),
 reference TEXT NOT NULL UNIQUE, actor TEXT NOT NULL, created INTEGER NOT NULL,
 PRIMARY KEY(org_id,request_id),
 FOREIGN KEY(org_id,request_id) REFERENCES usage_ledger(org_id,request_id) ON DELETE CASCADE);
"""

GiB = 1 << 30
# All catalog prices, included quantities and limits are configurable pilot hypotheses.
_CATALOG = {
    "starter": (299_000, 1_000, 100 * 2**20),
    "professional": (999_000, 10_000, GiB),
    "business": (2_999_000, 100_000, 5 * GiB),
    "enterprise": (None, 500_000, 10 * GiB),
}
PLANS = [
    dict(plan=name, monthly_vnd=fee, request_limit=limit, storage_limit_bytes=storage)
    for name, (fee, limit, storage) in _CATALOG.items()
]
RATES = ("request_vnd", "input_million_vnd", "output_million_vnd", "gpu_hour_vnd", "storage_gib_vnd")
REQUESTS = {"ask", "agent", "chat", "inference", "playground", "api", "query", "completion"}
# One common denominator represents all rates exactly, including sub-dong usage.
_SCALE = math.lcm(1_000_000, 3_600_000, GiB)
Price = Annotated[int, Field(ge=0, le=10**12)]


class Terms(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    plan: Literal["starter", "professional", "business", "enterprise"]
    status: Literal["active", "suspended", "cancelled"] | None = None
    monthly_vnd: Price | None = None
    request_limit: int | None = Field(None, ge=1, le=10**8)
    storage_limit_bytes: int | None = Field(None, ge=1, le=10**14)
    request_vnd: Price | None = None
    input_million_vnd: Price | None = None
    output_million_vnd: Price | None = None
    gpu_hour_vnd: Price | None = None
    storage_gib_vnd: Price | None = None


class Grant(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    amount_vnd: int = Field(gt=0, le=10**12)
    reference: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,63}$")


class InferenceCost(BaseModel):
    """One verified internal allocation line. Never submit credentials or raw invoices."""

    model_config = ConfigDict(extra="forbid", strict=True)
    cost_vnd: Price
    reference: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.:-]{7,63}$")


def _start(timestamp: int) -> int:
    dt = datetime.fromtimestamp(timestamp, timezone.utc)
    return int(dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp())


def _terms(db: sqlite3.Connection, org_id: str) -> dict:
    row = db.execute(
        """SELECT s.*, o.status AS organisation_status FROM subscriptions s
                       JOIN orgs o ON o.id=s.org_id WHERE s.org_id=?""",
        (org_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Subscription not found.")
    return dict(row)


def _defaults(plan: str) -> dict:
    if plan not in _CATALOG:
        raise HTTPException(422, "Unknown plan.")
    fee, limit, storage = _CATALOG[plan]
    return dict(
        plan=plan,
        monthly_vnd=fee,
        request_limit=limit,
        storage_limit_bytes=storage,
        **dict.fromkeys(RATES, 0),
    )


def subscribe(db: sqlite3.Connection, org_id: str, plan: str = "starter") -> None:
    """Start an organisation on its own snapshot of the proposed terms."""
    db.execute(
        """
        INSERT INTO subscriptions(org_id,plan,status,monthly_vnd,request_limit,storage_limit_bytes,
            request_vnd,input_million_vnd,output_million_vnd,gpu_hour_vnd,storage_gib_vnd,updated)
        VALUES(:org_id,:plan,'active',:monthly_vnd,:request_limit,:storage_limit_bytes,
            :request_vnd,:input_million_vnd,:output_million_vnd,:gpu_hour_vnd,:storage_gib_vnd,:updated)
        """,
        dict(org_id=org_id, updated=now(), **_defaults(plan)),
    )


def _balance(db, org_id: str) -> tuple[int, int]:
    """Storage and remaining grants carry across months."""
    row = db.execute(
        """
        SELECT COALESCE(SUM(storage_delta),0),
            (SELECT COALESCE(SUM(amount_vnd),0) FROM credit_events WHERE org_id=?)
            - COALESCE(SUM(credit_vnd),0)
        FROM usage_ledger WHERE org_id=?""",
        (org_id, org_id),
    ).fetchone()
    return row[0], row[1]


def _quantity(value: int, limit: int = 10**12) -> None:
    if type(value) is not int or not 0 <= value <= limit:
        raise ValueError("Expected a non-negative integer meter reading within the permitted range.")


def _check(db, terms: dict, period: int, storage: int, add_bytes: int, requests: int) -> None:
    if terms["status"] != "active" or terms["organisation_status"] != "active":
        raise HTTPException(403, "An active organisation and subscription are required.")
    if add_bytes and storage + add_bytes > terms["storage_limit_bytes"]:
        raise HTTPException(413, "Storage limit reached.")
    if requests:
        used = db.execute(
            """SELECT COUNT(*) FROM usage_ledger
            WHERE org_id=? AND requests=1 AND success=1 AND created>=?""",
            (terms["org_id"], period),
        ).fetchone()[0]
        if used + requests > terms["request_limit"]:
            raise HTTPException(429, "Monthly request quota reached.")


def check_quota(db, org_id: str, *, add_bytes: int = 0, requests: int = 0) -> None:
    """Preflight only. record() checks again when committing successful work."""
    _quantity(add_bytes)
    _quantity(requests)
    _check(db, _terms(db, org_id), _start(now()), _balance(db, org_id)[0], add_bytes, requests)


def _charge(terms: dict, event: dict, carry: int) -> tuple[int, int]:
    """Floor once per month's running balance. Unmeasured tokens incur no token charge."""
    if not event["success"]:
        return 0, carry
    units = terms["request_vnd"] * event["requests"] * _SCALE
    if not event["estimated_tokens"]:
        units += (
            terms["input_million_vnd"] * event["input_tokens"]
            + terms["output_million_vnd"] * event["output_tokens"]
        ) * (_SCALE // 1_000_000)
    units += terms["gpu_hour_vnd"] * event["gpu_ms"] * (_SCALE // 3_600_000)
    units += terms["storage_gib_vnd"] * max(event["storage_delta"], 0) * (_SCALE // GiB)
    return divmod(units + carry, _SCALE)


def record(
    db,
    org_id: str,
    *,
    request_id: str,
    kind: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    storage_delta: int = 0,
    gpu_ms: int = 0,
    cost_vnd: int | None = None,
    success: bool = True,
    latency_ms: int = 0,
    estimated_tokens: bool = True,
) -> None:
    """Append once per organisation and request ID. Never accept client-supplied counters."""
    if (
        not isinstance(request_id, str)
        or not 1 <= len(request_id) <= 128
        or kind not in REQUESTS | {"upload", "delete"}
    ):
        raise ValueError("Invalid usage event.")
    for value in (input_tokens, output_tokens, gpu_ms, latency_ms):
        _quantity(value, 10**9)
    if cost_vnd is not None:
        _quantity(cost_vnd)
    if type(success) is not bool or type(estimated_tokens) is not bool:
        raise ValueError("Invalid usage flags.")
    if type(storage_delta) is not int or abs(storage_delta) > 10**12:
        raise ValueError("Invalid storage quantity.")
    if storage_delta and (not success or kind != ("upload" if storage_delta > 0 else "delete")):
        raise ValueError("Only successful document changes may change storage.")
    if kind not in REQUESTS and (input_tokens or output_tokens or gpu_ms or cost_vnd):
        raise ValueError("Only inference events may include compute measurements.")
    event = dict(
        org_id=org_id,
        request_id=request_id,
        kind=kind,
        requests=int(kind in REQUESTS),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        storage_delta=storage_delta,
        gpu_ms=gpu_ms,
        cost_vnd=cost_vnd,
        success=int(success),
        latency_ms=latency_ms,
        estimated_tokens=int(estimated_tokens and input_tokens + output_tokens > 0),
    )
    previous = db.execute(
        "SELECT * FROM usage_ledger WHERE org_id=? AND request_id=?", (org_id, request_id)
    ).fetchone()
    if previous:
        if any(previous[key] != value for key, value in event.items()):
            raise HTTPException(409, "A different usage event already has this request ID.")
        return
    created = now()
    period = _start(created)
    terms = _terms(db, org_id)
    storage, credits = _balance(db, org_id)
    if storage + storage_delta < 0:
        raise HTTPException(409, "Storage cannot fall below zero.")
    if success and kind != "delete":
        _check(db, terms, period, storage, storage_delta, event["requests"])
    previous = db.execute(
        """SELECT fraction FROM usage_ledger WHERE org_id=? AND created>=?
                             ORDER BY seq DESC LIMIT 1""",
        (org_id, period),
    ).fetchone()
    fee, fraction = _charge(terms, event, previous[0] if previous else 0)
    event.update(
        created=created,
        fee_vnd=fee,
        credit_vnd=min(credits, fee),
        fraction=fraction,
        terms_json=json.dumps(terms, sort_keys=True, separators=(",", ":")),
    )
    db.execute(
        """
        INSERT INTO usage_ledger(org_id,request_id,kind,created,success,requests,input_tokens,output_tokens,
            estimated_tokens,gpu_ms,storage_delta,cost_vnd,latency_ms,fee_vnd,credit_vnd,fraction,terms_json)
        VALUES(:org_id,:request_id,:kind,:created,:success,:requests,:input_tokens,:output_tokens,
            :estimated_tokens,:gpu_ms,:storage_delta,:cost_vnd,:latency_ms,:fee_vnd,:credit_vnd,:fraction,:terms_json)
        """,
        event,
    )


def _month(db, org_id: str, period: int) -> dict:
    terms = _terms(db, org_id)
    storage, credits = _balance(db, org_id)
    usage = dict(
        db.execute(
            """
        SELECT COALESCE(SUM(requests),0) AS requests, COALESCE(SUM(success*requests),0) AS successful_requests,
          COALESCE(SUM(input_tokens),0) AS input_tokens, COALESCE(SUM(output_tokens),0) AS output_tokens,
          COALESCE(MAX(estimated_tokens),0) AS estimated_tokens, COALESCE(SUM(gpu_ms),0) AS gpu_ms,
          COALESCE(SUM(fee_vnd),0) AS usage_vnd, COALESCE(SUM(credit_vnd),0) AS credits_used_vnd,
          COALESCE(SUM(COALESCE(l.cost_vnd,c.cost_vnd)),0) AS known_cost_vnd,
          COALESCE(SUM(requests=1 AND l.cost_vnd IS NULL AND c.cost_vnd IS NULL),0) AS uncosted_requests
        FROM usage_ledger l LEFT JOIN inference_costs c USING(org_id,request_id)
        WHERE l.org_id=? AND l.created>=?""",
            (org_id, period),
        ).fetchone()
    )
    usage["estimated_tokens"] = bool(usage["estimated_tokens"])
    return {
        **terms,
        **usage,
        "period_start": period,
        "storage_bytes": storage,
        "credits_vnd": credits,
        "due_usage_vnd": usage["usage_vnd"] - usage["credits_used_vnd"],
        "currency": "VND",
        "payments_enabled": False,
        "pricing_hypothesis": True,
    }


def summary(db, org_id: str) -> dict:
    item = _month(db, org_id, _start(now()))
    # Keep vendor costs and operating margin visible only to the platform owner.
    for key in ("known_cost_vnd", "uncosted_requests"):
        item.pop(key)
    return {**item, "plans": PLANS}


def _cost_metrics(item: dict) -> dict:
    """Missing costs must never be averaged as zeroes, even on failed attempts."""
    attempts = item["requests"]
    covered = attempts - item["uncosted_requests"]
    cost = item["known_cost_vnd"] if attempts and covered == attempts else None
    coverage = round(100 * covered / attempts, 2) if attempts else None
    if covered < attempts:
        coverage = min(coverage, 99.99)

    def average(count):
        return round(cost / count, 4) if cost is not None and count else None

    return {
        "costed_requests": covered,
        "cost_coverage_pct": coverage,
        "cost_vnd": cost,
        "cost_per_request_vnd": average(attempts),
        "cost_per_success_vnd": average(item["successful_requests"]),
    }


def overview(db) -> dict:
    period = _start(now())
    customers = []
    for row in db.execute("SELECT id,name FROM orgs ORDER BY name"):
        item = _month(db, row["id"], period)
        active = item["status"] == item["organisation_status"] == "active"
        item["mrr_vnd"] = item["monthly_vnd"] if active else 0
        customers.append({**dict(row), **item, **_cost_metrics(item), "active": active})

    totals = {
        key: sum(c[key] for c in customers)
        for key in (
            "requests",
            "successful_requests",
            "known_cost_vnd",
            "uncosted_requests",
            "due_usage_vnd",
            "gpu_ms",
        )
    }
    mrr = sum(c["mrr_vnd"] or 0 for c in customers)
    unknown = sum(c["mrr_vnd"] is None for c in customers)
    totals.update(_cost_metrics(totals))
    cost = totals["cost_vnd"]
    projected = mrr + totals["due_usage_vnd"]
    margin = None
    if cost is not None and projected and totals["requests"] and not unknown:
        margin = round(100 * (projected - cost) / projected, 2)

    return {
        **totals,
        "customers": customers,
        "plans": PLANS,
        "period_start": period,
        "mrr_vnd": mrr,
        "unpriced_organisations": unknown,
        "active_organisations": sum(c["active"] for c in customers),
        "gross_margin_pct": margin,
        "pricing_hypothesis": True,
        "payments_enabled": False,
        "currency": "VND",
    }


def install(app: FastAPI, database, owner, member) -> None:
    @app.get("/v1/billing")
    def billing(actor=Depends(member)):
        with database() as db:
            return summary(db, actor["org_id"])

    @app.get("/v1/billing/ledger")
    def ledger(
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0, le=2**31 - 1),
        actor=Depends(member),
    ):
        with database() as db:
            rows = db.execute(
                """SELECT request_id,kind,created,success,input_tokens,output_tokens,
                                     estimated_tokens,gpu_ms,storage_delta,latency_ms,fee_vnd,credit_vnd,terms_json
                                 FROM usage_ledger WHERE org_id=? ORDER BY seq DESC LIMIT ? OFFSET ?""",
                (actor["org_id"], limit, offset),
            )
            events = []
            for row in rows:
                event = dict(row)
                event["terms"] = json.loads(event.pop("terms_json"))
                events.append(event)
            return {"events": events}

    @app.get("/v1/owner/finance")
    def finance(_=Depends(owner)):
        with database() as db:
            return overview(db)

    @app.get("/v1/owner/costs/{org_id}")
    def costs(
        org_id: str,
        missing_only: bool = False,
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0, le=2**31 - 1),
        _=Depends(owner),
    ):
        with database() as db:
            _terms(db, org_id)
            rows = db.execute(
                """
                SELECT l.request_id,l.kind,l.created,l.success,COALESCE(l.cost_vnd,c.cost_vnd) AS cost_vnd,
                       CASE WHEN l.cost_vnd IS NOT NULL THEN 'meter'
                            WHEN c.cost_vnd IS NOT NULL THEN 'operator' END AS cost_source,
                       c.reference,c.created AS reconciled_at
                FROM usage_ledger l LEFT JOIN inference_costs c USING(org_id,request_id)
                WHERE l.org_id=? AND l.requests=1 AND (?=0 OR (l.cost_vnd IS NULL AND c.cost_vnd IS NULL))
                ORDER BY l.seq DESC LIMIT ? OFFSET ?""",
                (org_id, missing_only, limit, offset),
            )
            return {"org_id": org_id, "events": [dict(row) for row in rows]}

    @app.put("/v1/owner/costs/{org_id}/{request_id}")
    def reconcile(org_id: str, request_id: str, body: InferenceCost, actor=Depends(owner)):
        with database() as db:
            key = (org_id, request_id)
            event = db.execute(
                """SELECT cost_vnd FROM usage_ledger
                WHERE org_id=? AND request_id=? AND requests=1""",
                key,
            ).fetchone()
            if not event:
                raise HTTPException(404, "Inference event not found.")
            if event["cost_vnd"] is not None:
                raise HTTPException(409, "The inference meter already supplied a cost.")
            db.execute(
                """INSERT INTO inference_costs(org_id,request_id,cost_vnd,reference,actor,created)
                          VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
                (*key, body.cost_vnd, body.reference, actor["id"], now()),
            )
            saved = db.execute(
                """SELECT org_id,request_id,cost_vnd,reference,created AS reconciled_at
                                 FROM inference_costs WHERE org_id=? AND request_id=?""",
                key,
            ).fetchone()
            if not saved or saved["cost_vnd"] != body.cost_vnd or saved["reference"] != body.reference:
                raise HTTPException(
                    409, "A different cost already uses this request or allocation reference."
                )
            return dict(saved)

    @app.put("/v1/owner/subscriptions/{org_id}")
    def subscription(org_id: str, body: Terms, _=Depends(owner)):
        with database() as db:
            terms = _terms(db, org_id)
            if terms["plan"] != body.plan:
                terms.update(_defaults(body.plan))
            terms.update(body.model_dump(exclude_none=True))
            if terms["monthly_vnd"] is None:
                raise HTTPException(422, "Set the enterprise monthly contract amount.")
            db.execute(
                """
                UPDATE subscriptions SET plan=:plan,status=:status,monthly_vnd=:monthly_vnd,
                    request_limit=:request_limit,storage_limit_bytes=:storage_limit_bytes,
                    request_vnd=:request_vnd,input_million_vnd=:input_million_vnd,
                    output_million_vnd=:output_million_vnd,gpu_hour_vnd=:gpu_hour_vnd,
                    storage_gib_vnd=:storage_gib_vnd,updated=:updated WHERE org_id=:org_id
                """,
                {**terms, "updated": now()},
            )
            return summary(db, org_id)

    @app.post("/v1/owner/credits/{org_id}")
    def grant(org_id: str, body: Grant, actor=Depends(owner)):
        with database() as db:
            _terms(db, org_id)
            params = (org_id, body.reference)
            prior = db.execute(
                "SELECT amount_vnd FROM credit_events WHERE org_id=? AND reference=?", params
            ).fetchone()
            if prior and prior[0] != body.amount_vnd:
                raise HTTPException(409, "Credit reference already used for a different amount.")
            if not prior:
                db.execute(
                    """INSERT INTO credit_events(org_id,reference,amount_vnd,actor,created)
                              VALUES(?,?,?,?,?)""",
                    (*params, body.amount_vnd, actor["id"], now()),
                )
            return summary(db, org_id)

    @app.get("/v1/owner/scenarios")
    def assumptions(_=Depends(owner)):
        return scenarios(Assumptions())

    @app.post("/v1/owner/scenarios")
    def simulate(body: Assumptions, _=Depends(owner)):
        return scenarios(body)
