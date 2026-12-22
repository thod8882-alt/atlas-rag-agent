"""Owner and customer control planes. Owner access does not imply content access."""

import json
import secrets
from typing import Literal

from fastapi import Depends, HTTPException, Response
from pydantic import Field

from . import economics, inference
from .auth import Body, Credentials, Label, Password, add_user, digest, hash_password, matches
from .db import audit, now, rows, uid
from .documents import install_documents


class Organisation(Credentials):
    name: Label
    plan: Literal["starter", "professional", "business", "enterprise"] = "starter"


class Status(Body):
    status: Literal["active", "suspended"]


class Settings(Body):
    provider: str = "auto"
    context_limit: int = Field(default=4000, ge=500, le=8000)


class Delete(Body):
    confirm: Label
    password: Password


class Teammate(Credentials):
    role: Literal["admin", "member"] = "member"


class Key(Body):
    name: Label


def found(row):
    if not row:
        raise HTTPException(404, "Item not found.")
    return row


def documents(db, org):
    return rows(
        db, "SELECT id,name,kb,bytes,created FROM documents WHERE org_id=? ORDER BY created DESC", (org,)
    )


def issue(db, actor, key_id, name=None):
    raw = "atlas_" + secrets.token_urlsafe(32)
    prefix = raw[:12]
    org = actor["org_id"]
    if name is not None:
        db.execute(
            "INSERT INTO api_keys VALUES(?,?,?,?,?,?)", (key_id, org, name, digest(raw), prefix, now())
        )
    else:
        found(
            db.execute(
                "UPDATE api_keys SET token_hash=?,prefix=?,created=? WHERE org_id=? AND id=?",
                (digest(raw), prefix, now(), org, key_id),
            ).rowcount
        )
    audit(db, actor, "key.create" if name is not None else "key.rotate")
    return {"key": raw, "id": key_id, "prefix": prefix}


def install(app, database, identity, owner, member):
    admin = identity.allowed("admin")
    infer = identity.allowed("admin", "member", "key")

    @app.get("/v1/owner/overview")
    def overview(actor=Depends(owner)):
        with database() as db:
            orgs = rows(
                db,
                """SELECT o.*,s.plan,(SELECT COUNT(*) FROM users u WHERE u.org_id=o.id) users,
                (SELECT COUNT(*) FROM documents d WHERE d.org_id=o.id) documents
                FROM orgs o JOIN subscriptions s ON s.org_id=o.id ORDER BY o.created DESC""",
            )
            stats = dict(
                db.execute("""SELECT COUNT(*) AS requests,COALESCE(SUM(1-success),0) AS errors,
                         ROUND(AVG(latency_ms),1) AS avg_ms FROM usage_ledger WHERE requests=1""").fetchone()
            )
            models = rows(
                db,
                """SELECT t.provider,COUNT(*) AS requests,
                    ROUND(AVG(l.latency_ms),1) AS avg_ms FROM turns t
                    JOIN usage_ledger l ON t.org_id=l.org_id AND t.request_id=l.request_id
                    WHERE l.success=1 GROUP BY t.provider ORDER BY requests DESC, t.provider""",
            )
            incidents = db.execute("SELECT COUNT(*) FROM audit WHERE incident=1").fetchone()[0]
            events = rows(db, "SELECT action,at,org_id FROM audit ORDER BY id DESC LIMIT 40")
            alerts = []
            if stats["errors"]:
                alerts.append("Some inference attempts failed. Check the request logs.")
            if incidents:
                alerts.append("Review denied requests in the audit log.")
            return {
                "orgs": orgs,
                "performance": stats,
                "models": models,
                "incidents": incidents,
                "audit": events,
                "alerts": alerts,
            }

    @app.post("/v1/owner/orgs")
    def create(data: Organisation, actor=Depends(owner)):
        org = uid()
        encoded = hash_password(data.password)
        with database() as db:
            db.execute("INSERT INTO orgs(id,name,created) VALUES(?,?,?)", (org, data.name, now()))
            add_user(db, data.email, encoded, org, "admin")
            economics.subscribe(db, org, data.plan)
            audit(db, actor, "organisation.create", org_id=org)
        return {"id": org, "name": data.name}

    @app.patch("/v1/owner/orgs/{org_id}")
    def set_status(org_id: str, data: Status, actor=Depends(owner)):
        with database() as db:
            found(db.execute("UPDATE orgs SET status=? WHERE id=?", (data.status, org_id)).rowcount)
            if data.status == "suspended":
                db.execute(
                    "DELETE FROM sessions WHERE user_id IN (SELECT id FROM users WHERE org_id=?)", (org_id,)
                )
            audit(db, actor, "organisation." + data.status, org_id=org_id)
        return {"ok": True}

    @app.get("/v1/documents")
    def list_docs(actor=Depends(infer)):
        with database() as db:
            return {"documents": documents(db, actor["org_id"])}

    @app.get("/v1/workspace")
    def workspace(actor=Depends(member)):
        org = actor["org_id"]
        with database() as db:
            docs = documents(db, org)
            agents = rows(db, "SELECT id,name,workflow,kb FROM agents WHERE org_id=? ORDER BY name", (org,))
            info = dict(
                found(
                    db.execute(
                        "SELECT id,name,provider,context_limit FROM orgs WHERE id=?", (org,)
                    ).fetchone()
                )
            )
            result = {
                "org": info,
                "documents": docs,
                "agents": agents,
                "kbs": sorted({"General", *(r["kb"] for r in docs + agents)}),
                "chats": rows(
                    db,
                    """SELECT id,title,created,kb,agent_id,provider FROM chats
                      WHERE org_id=? AND actor=? ORDER BY created DESC,rowid DESC LIMIT 100""",
                    (org, actor["id"]),
                ),
                "keys": [],
                "team": [],
                "audit": [],
            }
            if actor["role"] == "admin":
                result.update(
                    team=rows(db, "SELECT id,email,role FROM users WHERE org_id=? ORDER BY email", (org,)),
                    keys=rows(db, "SELECT id,name,prefix,created FROM api_keys WHERE org_id=?", (org,)),
                    audit=rows(
                        db, "SELECT action,at FROM audit WHERE org_id=? ORDER BY id DESC LIMIT 40", (org,)
                    ),
                )
            return result

    @app.patch("/v1/settings")
    def settings(data: Settings, actor=Depends(admin)):
        if data.provider not in inference.available():
            raise HTTPException(422, "Provider is not configured.")
        with database() as db:
            db.execute(
                "UPDATE orgs SET provider=?,context_limit=? WHERE id=?",
                (data.provider, data.context_limit, actor["org_id"]),
            )
            audit(db, actor, "settings.update")
        return {"ok": True}

    @app.post("/v1/team")
    def invite(data: Teammate, actor=Depends(admin)):
        encoded = hash_password(data.password)
        with database() as db:
            add_user(db, data.email, encoded, actor["org_id"], data.role)
            audit(db, actor, "team.add")
        return {"ok": True}

    @app.delete("/v1/team/{user_id}")
    def remove(user_id: str, actor=Depends(admin)):
        if user_id == actor["id"]:
            raise HTTPException(409, "You cannot remove your own account.")
        org = actor["org_id"]
        with database() as db:
            found(db.execute("DELETE FROM users WHERE id=? AND org_id=?", (user_id, org)).rowcount)
            db.execute("DELETE FROM chats WHERE org_id=? AND actor=?", (org, user_id))
            audit(db, actor, "team.remove")
        return {"ok": True}

    @app.post("/v1/keys")
    def key(data: Key, actor=Depends(admin)):
        with database() as db:
            return issue(db, actor, uid(), data.name)

    @app.post("/v1/keys/{key_id}/rotate")
    def rotate(key_id: str, actor=Depends(admin)):
        with database() as db:
            return issue(db, actor, key_id)

    @app.delete("/v1/keys/{key_id}")
    def revoke(key_id: str, actor=Depends(admin)):
        with database() as db:
            found(
                db.execute("DELETE FROM api_keys WHERE org_id=? AND id=?", (actor["org_id"], key_id)).rowcount
            )
            audit(db, actor, "key.revoke")
        return {"ok": True}

    @app.get("/v1/export")
    def export(actor=Depends(admin)):
        org = actor["org_id"]
        with database() as db:
            data = {
                "organisation": dict(db.execute("SELECT * FROM orgs WHERE id=?", (org,)).fetchone()),
                "users": rows(db, "SELECT email,id,role,created FROM users WHERE org_id=?", (org,)),
            }
            columns = {
                "documents": "id,kb,name,body,bytes,created",
                "agents": "id,name,workflow,kb,created",
                "chats": "id,actor,title,kb,agent_id,provider,created",
                "turns": "chat_id,question,answer,sources,request_id,provider,created",
                "audit": "action,at,incident",
                "usage_ledger": "request_id,kind,created,success,requests,input_tokens,output_tokens,"
                "estimated_tokens,gpu_ms,storage_delta,latency_ms,fee_vnd,credit_vnd",
                "credit_events": "amount_vnd,created",
            }
            for table, fields in columns.items():
                data[table] = rows(db, f"SELECT {fields} FROM {table} WHERE org_id=?", (org,))
            data["subscription"] = economics.summary(db, org)
            audit(db, actor, "organisation.export")
        return Response(
            json.dumps(data, ensure_ascii=False),
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="atlas-export.json"'},
        )

    @app.delete("/v1/organisation")
    def erase(data: Delete, response: Response, actor=Depends(admin)):
        identity.limit.check(("erase", actor["id"]), 5)
        with database() as db:
            encoded = found(
                db.execute(
                    "SELECT password FROM users WHERE id=? AND org_id=?", (actor["id"], actor["org_id"])
                ).fetchone()
            )[0]
        if data.confirm != actor["org_name"] or not matches(data.password, encoded):
            raise HTTPException(403, "Check the organisation name and password.")
        with database() as db:
            found(
                db.execute("DELETE FROM orgs WHERE id=? AND name=?", (actor["org_id"], data.confirm)).rowcount
            )
            audit(db, None, "organisation.deleted")
        response.delete_cookie("atlas_cloud_session")
        return {"ok": True}

    install_documents(app, database, identity, member, infer)
