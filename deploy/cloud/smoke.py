"""Exercise only staged code and synthetic data in a temporary database, with no model downloads."""

import json
import logging.config
import os
from pathlib import Path
import secrets
import sys
import tempfile

from fastapi.testclient import TestClient


def check():
    build = Path(__file__).resolve().parents[2] / "output" / "cloud-context"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(build))
    for name in list(os.environ):
        if name.startswith(("ATLAS_", "GEMINI_", "LANGCHAIN_", "LANGSMITH_")):
            os.environ.pop(name)
    logging.config.dictConfig(json.loads((build / "logging.json").read_bytes()))
    from atlas_cloud.app import factory
    from atlas_cloud.providers import available
    from rag_agent.security.guard import detector

    if available() or detector() is None:
        raise RuntimeError("Expected the bundled local guard and no model endpoints.")
    with tempfile.TemporaryDirectory() as temp:
        os.environ["ATLAS_CLOUD_DB"] = str(Path(temp) / "fixture.db")
        app = factory()
        with (
            TestClient(app, base_url="http://localhost") as owner,
            TestClient(app, base_url="http://localhost") as user,
            TestClient(app, base_url="http://localhost") as worker,
        ):
            for path in ("/health", "/ready", "/", "/static/style.css", "/static/app.js"):
                owner.get(path).raise_for_status()
            credentials = {"email": "owner@example.org", "password": secrets.token_urlsafe(24)}
            login = owner.post("/v1/bootstrap", json=credentials)
            login.raise_for_status()
            owner.headers["X-CSRF-Token"] = login.json()["csrf"]
            new_user = {"email": "admin@example.org", "password": secrets.token_urlsafe(24)}
            owner.post(
                "/v1/owner/orgs", json={**new_user, "name": "Sample", "plan": "starter"}
            ).raise_for_status()
            login = user.post("/v1/login", json=new_user)
            login.raise_for_status()
            user.headers["X-CSRF-Token"] = login.json()["csrf"]
            user.post(
                "/v1/documents",
                data={"kb": "General"},
                files={"file": ("hours.txt", "The archive opens at 09:15 every morning.", "text/plain")},
            ).raise_for_status()
            reply = user.post("/v1/ask", json={"question": "When does the archive open?"})
            reply.raise_for_status()
            if "09:15" not in reply.json()["answer"] or reply.json()["sources"] != ["hours.txt"]:
                raise RuntimeError("Staged application failed the cited-answer check.")
            if user.get("/v1/owner/nodes").status_code != 403:
                raise RuntimeError("Customer accounts must not read operator infrastructure.")
            registration = owner.post(
                "/v1/owner/nodes", json={"name": "Fixture", "kind": "local", "models": []}
            )
            registration.raise_for_status()
            worker.headers["Authorization"] = "Bearer " + registration.json()["token"]
            node_id = registration.json()["node"]["id"]
            beat = worker.post(f"/v1/nodes/{node_id}/heartbeat", json={"models": []})
            beat.raise_for_status()
            if beat.json()["status"] != "healthy" or beat.json()["reservations"]:
                raise RuntimeError("The reporting worker must be healthy and idle.")
            if worker.get("/v1/owner/nodes").status_code not in (401, 403):
                raise RuntimeError("A node credential must not grant owner access.")
    for name, module in list(sys.modules.items()):
        if name.split(".")[0] in ("atlas_cloud", "rag_agent") and not Path(module.__file__).is_relative_to(
            build
        ):
            raise RuntimeError(f"{name} did not come from the staged build.")
    print(
        "Staged CPU path passed readiness, isolation, sign-in, upload, retrieval, citation and heartbeat checks."
    )


if __name__ == "__main__":
    check()
