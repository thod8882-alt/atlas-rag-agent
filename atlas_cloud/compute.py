"""Authenticated node inventory and capacity reservations. No tenant prompts enter this queue."""

from __future__ import annotations

import json
import secrets
import sqlite3
from hashlib import sha256
from time import time
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from atlas_cloud import providers
from rag_agent.retrieval.evidence import contains_secret

HEARTBEAT_TTL = 90
MAX_NODES = 64
MAX_QUEUE = 128
SCHEMA = """
CREATE TABLE IF NOT EXISTS compute_nodes(
 id TEXT PRIMARY KEY, name TEXT NOT NULL COLLATE NOCASE, kind TEXT NOT NULL,
 mode TEXT NOT NULL DEFAULT 'enabled', slots INTEGER NOT NULL, gpu_model TEXT,
 gpu_count INTEGER NOT NULL, vram_total_gb REAL NOT NULL, desired TEXT NOT NULL,
 token_hash TEXT, created INTEGER NOT NULL, last_seen INTEGER, telemetry TEXT NOT NULL DEFAULT '{}'
);
CREATE UNIQUE INDEX IF NOT EXISTS active_node_name ON compute_nodes(name) WHERE mode != 'revoked';
CREATE TABLE IF NOT EXISTS compute_jobs(
 id TEXT PRIMARY KEY, model TEXT NOT NULL, simulated INTEGER NOT NULL,
 priority INTEGER NOT NULL, vram_gb REAL NOT NULL, duration_seconds INTEGER NOT NULL,
 status TEXT NOT NULL DEFAULT 'queued', node_id TEXT REFERENCES compute_nodes(id),
 created INTEGER NOT NULL, started INTEGER, finished INTEGER
);
CREATE INDEX IF NOT EXISTS scheduling ON compute_jobs(status, priority DESC, created);
"""


def _public_label(value: str) -> str:
    if not value.isprintable() or contains_secret(value):
        raise ValueError("Use a non-sensitive label.")
    return value


Label = Annotated[str, AfterValidator(_public_label)]
Model = Annotated[str, Field(pattern=providers.MODEL_PATTERN, max_length=80), AfterValidator(_public_label)]
Models = Annotated[list[Model], Field(max_length=16)]
Percent = Annotated[float, Field(ge=0, le=100)]
GB = Annotated[float, Field(ge=0, le=1_000_000)]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)


class Deployment(_Input):
    models: Models
    slots: int | None = Field(default=None, ge=1, le=64)


class Registration(Deployment):
    name: Label = Field(pattern=r"^[\w][\w. -]{0,63}$")
    kind: Literal["simulated", "local", "rented", "private"]
    slots: int = Field(default=1, ge=1, le=64)
    gpu_model: Label | None = Field(default=None, min_length=1, max_length=100)
    gpu_count: int | None = Field(default=None, ge=0, le=256)
    vram_total_gb: GB | None = None


class Heartbeat(_Input):
    models: Models
    healthy: bool = True
    gpu_utilization_pct: Percent | None = None
    vram_used_gb: GB | None = None
    cpu_pct: Percent | None = None
    ram_pct: Percent | None = None
    ram_total_gb: GB | None = None
    temp_c: float | None = Field(default=None, ge=-100, le=300)
    power_w: float | None = Field(default=None, ge=0, le=1_000_000)
    latency_ms: float | None = Field(default=None, ge=0, le=600000)
    disk_total_gb: GB | None = None
    disk_free_gb: GB | None = None
    active_requests: int = Field(default=0, ge=0, le=1_000_000)
    queue_length: int = Field(default=0, ge=0, le=1_000_000)
    uptime_seconds: int | None = Field(default=None, ge=0, le=10**10)

    @model_validator(mode="after")
    def check_disk(self):
        if self.disk_total_gb is not None and (self.disk_free_gb or 0) > self.disk_total_gb:
            raise ValueError("Free storage exceeds total storage.")
        return self


class Reservation(_Input):
    model: Model
    priority: int = Field(default=5, ge=0, le=9)
    vram_gb: GB = 0
    duration_seconds: int = Field(default=60, ge=1, le=3600)


def _inventory(db: sqlite3.Connection, now: int) -> dict[str, dict]:
    """Simulation is clock-driven. Workers must give us a recent, affirmative health report."""
    nodes = {}
    for row in db.execute("SELECT * FROM compute_nodes ORDER BY created, rowid"):
        item = dict(row)
        item.pop("token_hash")
        mode, desired = item.pop("mode"), json.loads(item.pop("desired"))
        report = json.loads(item.pop("telemetry"))
        simulated = item["kind"] == "simulated"
        if simulated:
            report = Heartbeat(
                models=desired,
                uptime_seconds=max(0, now - item["created"]),
                disk_total_gb=256,
                disk_free_gb=192,
                latency_ms=16,
                ram_total_gb=64,
            ).model_dump()
        elif not report:
            report = Heartbeat(models=[]).model_dump()
        item.update(report)
        item["models"] = [model for model in desired if model in report["models"]]
        if mode == "revoked":
            status = "revoked"
        elif not simulated and item["last_seen"] is None:
            status = "pending"
        elif not simulated and now - item["last_seen"] >= HEARTBEAT_TTL:
            status = "stale"
        elif not report["healthy"]:
            status = "unhealthy"
        else:
            status = "healthy"
        item.update(
            simulated=simulated,
            desired_models=desired,
            status=mode if mode == "draining" else status,
            healthy=status == "healthy",
            reserved_slots=0,
            reserved_vram_gb=0.0,
        )
        nodes[item["id"]] = item
    return nodes


def _reserve(node, job):
    node["reserved_slots"] += 1
    node["reserved_vram_gb"] += job["vram_gb"]


def _eligible(node, job):
    if (
        node["status"] != "healthy"
        or node["simulated"] != job["simulated"]
        or job["model"] not in node["models"]
        or node["active_requests"] + node["reserved_slots"] >= node["slots"]
    ):
        return False
    if not job["vram_gb"]:
        return True
    used = 0 if node["simulated"] else node["vram_used_gb"]
    return (
        used is not None
        and node["gpu_count"] > 0
        and used + node["reserved_vram_gb"] + job["vram_gb"] <= node["vram_total_gb"]
    )


def _load(node):
    committed = node["active_requests"] + node["reserved_slots"] + node["queue_length"]
    latency = node["latency_ms"]
    return committed / node["slots"], latency if latency is not None else float("inf"), node["id"]


def _reconcile(db: sqlite3.Connection, now: int) -> dict[str, dict]:
    """Advance leases in the caller's write transaction, including after a process restart."""
    nodes = _inventory(db, now)
    db.execute(
        """UPDATE compute_jobs SET finished=started+duration_seconds,
                  status=CASE WHEN simulated THEN 'completed' ELSE 'expired' END
                  WHERE status='running' AND started+duration_seconds<=?""",
        (now,),
    )
    db.execute(
        """UPDATE compute_jobs SET status='expired', finished=?
                  WHERE status='queued' AND created<=?""",
        (now, now - 86400),
    )
    for job in db.execute("SELECT * FROM compute_jobs WHERE status='running'").fetchall():
        node = nodes[job["node_id"]]
        if node["healthy"]:  # Draining nodes may still finish their current work.
            _reserve(node, job)
        else:
            db.execute(
                "UPDATE compute_jobs SET status='queued', node_id=NULL, started=NULL WHERE id=?", (job["id"],)
            )

    # Do not let a large, unschedulable request block unrelated models or smaller jobs.
    pending = db.execute("""SELECT * FROM compute_jobs WHERE status='queued'
                            ORDER BY priority DESC, created, rowid""").fetchall()
    for job in pending:
        target = min((n for n in nodes.values() if _eligible(n, job)), key=_load, default=None)
        if target:
            db.execute(
                "UPDATE compute_jobs SET status='running', node_id=?, started=? WHERE id=?",
                (target["id"], now, job["id"]),
            )
            _reserve(target, job)

    for node in nodes.values():
        used = node["active_requests"] + node["reserved_slots"]
        accepting = node["status"] == "healthy" and node["models"]
        node["available_slots"] = max(node["slots"] - used, 0) if accepting else 0
        if node["simulated"]:
            # Deliberately synthetic example values. Never used to bill a request or size a real node.
            fraction = node["reserved_slots"] / node["slots"]
            gpu = node["gpu_count"] > 0
            node.update(
                active_requests=node["reserved_slots"],
                cpu_pct=10 + 55 * fraction,
                ram_pct=25 + 40 * fraction,
                temp_c=35 + 35 * fraction,
                power_w=50 + 230 * fraction,
                vram_used_gb=node["reserved_vram_gb"],
                gpu_utilization_pct=round(100 * fraction, 1) if gpu else None,
            )
    return nodes


def _jobs(db, condition, args=()):
    return [
        {**dict(row), "simulated": bool(row["simulated"])}
        for row in db.execute("SELECT * FROM compute_jobs WHERE " + condition, args)
    ]


def _totals(db, nodes):
    def pool(simulated):
        group = [n for n in nodes if n["simulated"] == simulated and n["status"] != "revoked"]
        healthy = [n for n in group if n["status"] == "healthy"]
        live = [n for n in group if n["healthy"]]
        measured = [n for n in live if n["gpu_utilization_pct"] is not None]
        count = sum(n["gpu_count"] for n in measured)
        usage = sum(n["gpu_count"] * n["gpu_utilization_pct"] for n in measured)
        pending = db.execute(
            "SELECT count(*) FROM compute_jobs WHERE status='queued' AND simulated=?", (simulated,)
        ).fetchone()[0]
        return {
            "node_count": len(group),
            "healthy_nodes": len(healthy),
            "gpu_count": sum(n["gpu_count"] for n in group),
            "gpu_utilization_pct": round(usage / count, 1) if count else None,
            "reporting_gpus": count,
            "slots": sum(n["slots"] for n in healthy if n["models"]),
            "available_slots": sum(n["available_slots"] for n in healthy),
            "active_requests": sum(n["active_requests"] for n in live),
            "reserved_slots": sum(n["reserved_slots"] for n in live),
            "queue_length": pending + sum(n["queue_length"] for n in live),
        }

    simulated = pool(True)
    return {
        **pool(False),
        "simulated_nodes": simulated["node_count"],
        "simulated": simulated,
        "alerts": [
            f"{n['name']} is {n['status']}" for n in nodes if n["status"] in ("stale", "unhealthy", "pending")
        ],
    }


def summary(db: sqlite3.Connection) -> dict:
    """Owner metrics. The outer pool never contains synthetic measurements."""
    return _totals(db, _reconcile(db, int(time())).values())


def _credential() -> tuple[str, str]:
    token = "atlas_node_" + secrets.token_urlsafe(32)
    return token, sha256(token.encode()).hexdigest()


def _authorize(db, node_id, header):
    row = db.execute("SELECT token_hash,vram_total_gb FROM compute_nodes WHERE id=?", (node_id,)).fetchone()
    scheme, _, token = header.partition(" ")
    digest = sha256(token.encode()).hexdigest()
    if (
        scheme.lower() != "bearer"
        or not row
        or not row["token_hash"]
        or not secrets.compare_digest(row["token_hash"], digest)
    ):
        raise HTTPException(401, "Invalid node credential.")
    return row


def install(app: FastAPI, database, owner) -> None:
    """Register owner and node routes separately so neither credential can substitute for the other."""
    admin = APIRouter(prefix="/v1/owner/nodes", dependencies=[Depends(owner)])
    workers = APIRouter(prefix="/v1/nodes")

    @admin.get("")
    def inventory():
        configured = providers.available()
        with database() as db:
            nodes = list(_reconcile(db, int(time())).values())
            return {
                "nodes": nodes,
                "summary": _totals(db, nodes),
                "jobs": _jobs(db, "1 ORDER BY created DESC, rowid DESC LIMIT 128"),
                "providers": [{"id": p, "enabled": p in configured} for p in providers.PROVIDERS],
            }

    @admin.post("", status_code=201)
    def register(data: Registration):
        now, node_id = int(time()), uuid4().hex
        simulated = data.kind == "simulated"
        token, token_hash = (None, None) if simulated else _credential()
        gpu_count = (
            data.gpu_count if data.gpu_count is not None else int(simulated or bool(data.vram_total_gb))
        )
        vram = (
            data.vram_total_gb if data.vram_total_gb is not None else (24 if simulated and gpu_count else 0)
        )
        if not gpu_count and vram:
            raise HTTPException(422, "VRAM requires a GPU.")
        with database() as db:
            if db.execute("SELECT COUNT(*) FROM compute_nodes").fetchone()[0] >= MAX_NODES:
                raise HTTPException(409, "Node inventory is full.")
            try:
                db.execute(
                    """INSERT INTO compute_nodes(id,name,kind,slots,gpu_model,gpu_count,vram_total_gb,
                              desired,token_hash,created) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (
                        node_id,
                        data.name,
                        data.kind,
                        data.slots,
                        data.gpu_model or ("Simulation" if simulated and gpu_count else None),
                        gpu_count,
                        vram,
                        json.dumps(list(dict.fromkeys(data.models))),
                        token_hash,
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                raise HTTPException(409, "An active node already uses this name.") from None
            return {"node": _reconcile(db, now)[node_id], "token": token}

    def enqueue(data, simulated):
        now, job_id = int(time()), uuid4().hex
        with database() as db:
            nodes = _reconcile(db, now).values()
            if not any(
                n["simulated"] == simulated and n["status"] != "revoked" and data.model in n["desired_models"]
                for n in nodes
            ):
                raise HTTPException(409, "No node in this pool is configured for the requested model.")
            if (
                db.execute(
                    "SELECT COUNT(*) FROM compute_jobs WHERE status='queued' AND simulated=?", (simulated,)
                ).fetchone()[0]
                >= MAX_QUEUE
            ):
                raise HTTPException(409, "The reservation queue is full.")
            db.execute(
                """INSERT INTO compute_jobs(id,model,simulated,priority,vram_gb,duration_seconds,created)
                          VALUES(?,?,?,?,?,?,?)""",
                (job_id, data.model, simulated, data.priority, data.vram_gb, data.duration_seconds, now),
            )
            _reconcile(db, now)
            return _jobs(db, "id=?", (job_id,))[0]

    @admin.post("/simulate")
    def simulate(data: Reservation):
        return enqueue(data, True)

    @admin.post("/reservations")
    def reserve_capacity(data: Reservation):
        return enqueue(data, False)

    @admin.post("/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        with database() as db:
            now = int(time())
            _reconcile(db, now)
            result = db.execute(
                """UPDATE compute_jobs SET status='cancelled',finished=?
                                   WHERE id=? AND status IN ('queued','running')""",
                (now, job_id),
            )
            if not result.rowcount:
                raise HTTPException(409, "No active reservation found.")
            _reconcile(db, now)
            return _jobs(db, "id=?", (job_id,))[0]

    @admin.post("/{node_id}/deploy")
    def deploy(node_id: str, data: Deployment):
        with database() as db:
            now = int(time())
            node = _reconcile(db, now).get(node_id)
            if not node or node["status"] == "revoked":
                raise HTTPException(404, "Node not found.")
            if node["reserved_slots"] or node["active_requests"]:
                raise HTTPException(409, "Drain existing work before changing deployed models.")
            db.execute(
                "UPDATE compute_nodes SET desired=?,slots=? WHERE id=?",
                (json.dumps(list(dict.fromkeys(data.models))), data.slots or node["slots"], node_id),
            )
            return _reconcile(db, now)[node_id]

    def change_state(node_id: str, action: Literal["drain", "resume", "rotate", "revoke"]):
        with database() as db:
            now = int(time())
            node = _reconcile(db, now).get(node_id)
            if not node:
                raise HTTPException(404, "Node not found.")
            if node["status"] == "revoked":
                raise HTTPException(409, "This node has been revoked.")
            token = None
            if action == "rotate":
                if node["simulated"]:
                    raise HTTPException(409, "Simulated nodes have no worker credentials.")
                token, digest = _credential()
                db.execute("UPDATE compute_nodes SET token_hash=? WHERE id=?", (digest, node_id))
            elif action == "revoke":
                db.execute("UPDATE compute_nodes SET token_hash=NULL,mode='revoked' WHERE id=?", (node_id,))
            else:
                db.execute(
                    "UPDATE compute_nodes SET mode=? WHERE id=?",
                    ("draining" if action == "drain" else "enabled", node_id),
                )
            return {"node": _reconcile(db, now)[node_id], "token": token}

    # The audit middleware records the route template. Keep credential and scheduling operations distinct.
    @admin.post("/{node_id}/drain")
    def drain(node_id: str):
        return change_state(node_id, "drain")

    @admin.post("/{node_id}/resume")
    def resume(node_id: str):
        return change_state(node_id, "resume")

    @admin.post("/{node_id}/rotate")
    def rotate(node_id: str):
        return change_state(node_id, "rotate")

    @admin.post("/{node_id}/revoke")
    def revoke(node_id: str):
        return change_state(node_id, "revoke")

    @workers.post("/{node_id}/heartbeat")
    def heartbeat(node_id: str, data: Heartbeat, authorization: str = Header("")):
        with database() as db:
            row = _authorize(db, node_id, authorization)
            if (data.vram_used_gb or 0) > row["vram_total_gb"]:
                raise HTTPException(422, "Reported VRAM exceeds registered capacity.")
            now = int(time())
            _reconcile(db, now)
            db.execute(
                "UPDATE compute_nodes SET last_seen=?,telemetry=? WHERE id=?",
                (now, data.model_dump_json(), node_id),
            )
            node = _reconcile(db, now)[node_id]
            return {
                "status": node["status"],
                "desired_models": node["desired_models"],
                "reservations": _jobs(db, "node_id=? AND status='running'", (node_id,)),
            }

    @workers.post("/{node_id}/jobs/{job_id}/complete")
    def complete(node_id: str, job_id: str, authorization: str = Header("")):
        with database() as db:
            _authorize(db, node_id, authorization)
            now = int(time())
            _reconcile(db, now)
            result = db.execute(
                """UPDATE compute_jobs SET status='completed',finished=?
                                   WHERE id=? AND node_id=? AND status='running'""",
                (now, job_id, node_id),
            )
            if not result.rowcount:
                raise HTTPException(409, "No active reservation for this node.")
            _reconcile(db, now)
            return {"ok": True}

    app.include_router(admin)
    app.include_router(workers)
