"""Browser sessions and scoped service keys. Tenant identity comes from the database."""

import hashlib
import hmac
import os
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict, deque
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Response
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator

from rag_agent.retrieval.evidence import contains_secret

from .db import audit, now, uid

COOKIE = "atlas_cloud_session"
TTL = 8 * 3600
ROUNDS = 600_000


def public_label(value: str) -> str:
    if not value.strip() or contains_secret(value):
        raise ValueError("Choose a nonempty label without credentials.")
    return value.strip()


Label = Annotated[
    str, Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f<>/\\]+$"), AfterValidator(public_label)
]
Password = Annotated[str, Field(min_length=12, max_length=128)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Credentials(Body):
    email: str = Field(min_length=5, max_length=254, pattern=r"^[^\s@]+@[^\s@]+\.[^\s@]+$")
    password: Password

    @field_validator("email")
    @classmethod
    def no_secrets(cls, value):
        return public_label(value)

    @field_validator("password")
    @classmethod
    def valid(cls, value):
        if len(value.strip()) < 12:
            raise ValueError("Use at least twelve characters.")
        return value


class PasswordChange(Body):
    current_password: Password
    new_password: Password

    @field_validator("new_password")
    @classmethod
    def valid(cls, value):
        return Credentials.valid(value)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ROUNDS)
    return "$".join(["pbkdf2-sha256", str(ROUNDS), salt, key.hex()])


def matches(password: str, stored: str) -> bool:
    return hmac.compare_digest(hash_password(password, stored.split("$")[2]), stored)


def add_user(db, email, encoded, org_id, role):
    user_id = uid()
    try:
        db.execute(
            "INSERT INTO users VALUES(?,?,?,?,?,?)", (user_id, org_id, email.casefold(), encoded, role, now())
        )
    except sqlite3.IntegrityError:
        raise HTTPException(409, "This account cannot be created.") from None
    return user_id


class RateLimit:
    """Bounded, process-local sliding windows for a single-worker deployment."""

    def __init__(self):
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def check(self, key, limit, seconds=60):
        t = time.monotonic()
        with self.lock:
            q = self.entries.setdefault(key, deque())
            self.entries.move_to_end(key)
            while len(self.entries) > 4096:
                self.entries.popitem(last=False)
            while q and q[0] <= t - seconds:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(
                    429, "Too many requests. Try again later.", headers={"Retry-After": str(seconds)}
                )
            q.append(t)


class Identity:
    def __init__(self, db):
        self.db = db
        self.limit = RateLimit()

    @staticmethod
    def lookup(db, request):
        auth = request.headers.get("authorization")
        cookie = request.cookies.get(COOKIE)
        if auth:
            key = auth.removeprefix("Bearer ")
            row = (
                None
                if key == auth
                else db.execute(
                    """SELECT k.id,k.org_id,'key' AS role,o.name AS org_name,o.status,NULL AS email
                   FROM api_keys k JOIN orgs o ON o.id=k.org_id WHERE k.token_hash=?""",
                    (digest(key),),
                ).fetchone()
            )
        elif cookie:
            row = db.execute(
                """SELECT u.id,u.email,u.role,u.org_id,s.csrf,o.name AS org_name,o.status
                   FROM sessions s JOIN users u ON s.user_id=u.id LEFT JOIN orgs o ON o.id=u.org_id
                   WHERE s.token_hash=? AND s.expires>?""",
                (digest(cookie), now()),
            ).fetchone()
        else:
            row = None
        return row

    def revalidate(self, db, request):
        # No authority has been established yet for login or first-time setup.
        actor = getattr(request.state, "actor", None)
        if actor is None:
            return
        row = self.lookup(db, request)
        if (
            not row
            or row["status"] == "suspended"
            or any(row[k] != actor[k] for k in ("id", "role", "org_id"))
        ):
            raise HTTPException(401, "Access changed during the request. Sign in again.")

    def resolve(self, request: Request, optional=False):
        auth = request.headers.get("authorization")
        with self.db() as db:
            row = self.lookup(db, request)
        if not row or row["status"] == "suspended":
            if optional:
                return None
            raise HTTPException(401, "Sign in with an active account.")
        actor = dict(row)
        request.state.actor = actor
        if not auth and request.method not in {"GET", "HEAD"}:
            supplied = request.headers.get("x-csrf-token", "")
            if not hmac.compare_digest(supplied.encode(), actor["csrf"].encode()):
                raise HTTPException(403, "Refresh this page and retry.")
        return actor

    def allowed(self, *roles):
        def dependency(request: Request):
            actor = self.resolve(request)
            if actor["role"] not in roles:
                raise HTTPException(403, "Insufficient permissions.")
            return actor

        return dependency

    def install(self, app, providers):
        signed_in = self.allowed("owner", "admin", "member")
        dummy = hash_password(secrets.token_hex(16))

        def state(actor, bootstrap=False):
            return {
                "bootstrap": bootstrap,
                "providers": providers(),
                "csrf": actor.get("csrf") if actor else None,
                "user": {key: actor[key] for key in ("id", "org_id", "role", "org_name", "email")}
                if actor
                else None,
            }

        @app.get("/v1/session")
        def session(request: Request):
            actor = self.resolve(request, optional=True)
            if actor and actor["role"] == "key":
                raise HTTPException(403, "Sign in with a browser account.")
            with self.db() as db:
                return state(actor, not db.execute("SELECT 1 FROM users LIMIT 1").fetchone())

        def start(request, response, data, bootstrap):
            ip = request.client.host if request.client else "unknown"
            self.limit.check(("login", ip), 15)
            email = data.email.casefold()
            if bootstrap:
                if ip not in {"127.0.0.1", "::1", "testclient"}:
                    raise HTTPException(403, "Initialise the owner from the local console.")
                encoded = hash_password(data.password)
                with self.db() as db:
                    if db.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                        raise HTTPException(409, "An owner already exists.")
                    add_user(db, email, encoded, None, "owner")
            with self.db() as db:
                user = db.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
            if not matches(data.password, user["password"] if user else dummy) or not user:
                raise HTTPException(401, "Invalid email or password.")
            token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
            with self.db() as db:
                row = db.execute(
                    """SELECT u.id,u.org_id,u.role,u.email,o.name AS org_name,o.status
                    FROM users u LEFT JOIN orgs o ON o.id=u.org_id WHERE u.id=? AND u.password=?""",
                    (user["id"], user["password"]),
                ).fetchone()
                if not row or row["status"] == "suspended":
                    raise HTTPException(401, "Invalid email or password.")
                actor = dict(row, csrf=csrf)
                db.execute(
                    "DELETE FROM sessions WHERE expires<=? OR token_hash=?",
                    (now(), digest(request.cookies.get(COOKIE, ""))),
                )
                db.execute(
                    "INSERT INTO sessions VALUES(?,?,?,?)", (digest(token), row["id"], csrf, now() + TTL)
                )
                audit(db, actor, "owner.bootstrap" if bootstrap else "session.login")
            secure = request.url.scheme == "https" or os.getenv("ATLAS_CLOUD_HTTPS") == "1"
            response.set_cookie(COOKIE, token, httponly=True, samesite="strict", secure=secure, max_age=TTL)
            return state(actor)

        @app.post("/v1/bootstrap")
        def bootstrap(request: Request, response: Response, data: Credentials):
            return start(request, response, data, True)

        @app.post("/v1/login")
        def login(request: Request, response: Response, data: Credentials):
            return start(request, response, data, False)

        @app.post("/v1/password")
        def change_password(data: PasswordChange, response: Response, actor=Depends(signed_in)):
            self.limit.check(("password", actor["id"]), 5)
            user_id = actor["id"]
            with self.db() as db:
                stored = db.execute("SELECT password FROM users WHERE id=?", (user_id,)).fetchone()[0]
            if not matches(data.current_password, stored):
                raise HTTPException(403, "Current password is incorrect.")
            if data.new_password == data.current_password:
                raise HTTPException(422, "Choose a different password.")
            encoded = hash_password(data.new_password)
            with self.db() as db:
                if not db.execute(
                    "UPDATE users SET password=? WHERE id=? AND password=?", (encoded, user_id, stored)
                ).rowcount:
                    raise HTTPException(409, "Account changed. Sign in again.")
                db.execute("DELETE FROM sessions WHERE user_id=?", (user_id,))
                audit(db, actor, "password.changed")
            response.delete_cookie(COOKIE)
            return {"ok": True}

        @app.post("/v1/logout")
        def logout(request: Request, response: Response, actor=Depends(signed_in)):
            with self.db() as db:
                db.execute("DELETE FROM sessions WHERE token_hash=?", (digest(request.cookies[COOKIE]),))
                audit(db, actor, "session.logout")
            response.delete_cookie(COOKIE)
            return {"ok": True}
