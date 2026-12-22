"""Stage an allowlisted CPU build context without sending the working tree to Docker."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import stat

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "output" / "cloud-context"
PACKAGES = {
    "atlas_cloud": "app auth backup compute db documents economics files finance inference pdf_reader providers workspace",
    "rag_agent": "config model_release",
    "rag_agent/assistant": "coordinator followup gemini",
    "rag_agent/llm": "local",
    "rag_agent/ranking": "learning neural ranker ranking_math splits",
    "rag_agent/retrieval": "advanced_search bge critique cross_encoder custom evidence indexing library qwen "
    "reranking search sources",
    "rag_agent/security": "guard model normalize rules",
    "rag_agent/tools": "calculator",
    "rag_agent/web": "monitor",
}
STATIC = "api.js app.js finance.js icon.svg index.html owner.js style.css terrain.svg ui.js workspace.js"
FIXED = (
    "cloud.py",
    "requirements.txt",
    "rag_agent/security/guard_model.npz",
    "ranking_models/adaptive.json",
    "ranking_models/neural.json",
    "ranking_models/ranker.json",
)
SECRET = re.compile(
    rb"atlas_(?:node_)?[A-Za-z0-9_-]{43}|-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    rb"AIza[A-Za-z0-9_-]{35}|sk-[a-zA-Z0-9_-]{40,}"
)
MARKER = "atlas-context.sha256"


def _regular(path: Path) -> None:
    """Reject redirected paths and hard links, even when they lead back to this repository."""
    if path.resolve() != path.absolute():
        raise ValueError(f"Unexpected redirect at {path.name}.")
    if path.exists():
        info = path.lstat()
        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or (
            not path.is_dir() and (not path.is_file() or info.st_nlink != 1)
        ):
            raise ValueError(f"Unexpected file type at {path.name}.")


def manifest(root: Path) -> dict[str, bytes]:
    paths = {name: name for name in FIXED}
    for package, modules in PACKAGES.items():
        for module in ["__init__", *modules.split()]:
            path = f"{package}/{module}.py"
            paths[path] = path
    for asset in STATIC.split():
        path = f"atlas_cloud/static/{asset}"
        paths[path] = path
    paths.update({"Dockerfile": "deploy/cloud/Dockerfile", "logging.json": "deploy/cloud/logging.json"})
    result = {}
    for name, source in sorted(paths.items()):
        path = root / source
        _regular(path)
        if path.stat().st_size > 5_000_000:
            raise ValueError(f"Unexpectedly large build file {name}.")
        raw = path.read_bytes()
        if SECRET.search(raw):
            raise ValueError(f"Review {name} for possible credentials.")
        result[name] = raw
    # Exclude late additions even if someone copies private files into a staged directory.
    patterns = ["**", *("!" + name for name in sorted(result))]
    result[".dockerignore"] = ("\n".join(patterns) + "\n").encode("ascii")
    hashes = [f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in result.items()]
    result[MARKER] = "".join(hashes).encode("ascii")
    return result


def stage(root: Path, build: Path, *, check: bool) -> str:
    files = manifest(root)
    _regular(build)
    if build.exists():
        entries = list(build.rglob("*"))
        if entries and not (build / MARKER).is_file():
            raise ValueError("Build directory contains unrelated files.")
        allowed = {build / name for name in files}
        folders = {part for path in allowed for part in path.parents}
        for item in entries:
            _regular(item)
            if item not in allowed and item not in folders:
                raise ValueError(f"Unexpected build entry {item.name}. Use a fresh staging directory.")
    for name, content in files.items():
        target = build / name
        if not check:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        if target.read_bytes() != content:
            raise ValueError(f"Stale build entry {name}. Run stage.py again.")
    return hashlib.sha256(files[MARKER]).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="verify the existing build context without writing"
    )
    args = parser.parse_args()
    print("Verified cloud context SHA-256", stage(ROOT, BUILD, check=args.check))
