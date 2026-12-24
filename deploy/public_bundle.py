"""Prepare a minimal public Atlas build from a reviewed set of code and guide files."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from deploy.build_bundle import scan
from rag_agent.ingestion.store import PACK, package, snapshot

ROOT = Path(__file__).resolve().parents[1]
PLAY = ROOT / "deploy" / "play"
TITLES = {
    "Minecraft": "game_guides/minecraft.md",
    "Stardew Valley": "game_guides/stardew_valley.md",
    "Terraria": "game_guides/terraria.md",
    "Emberfall": "examples/emberfall.md",
}
MODULES = {
    "": "config model_release",
    "assistant": "agent coordinator grading memory gemini followup",
    "integrations": "cache",
    "ingestion": "schema store",
    "llm": "local",
    "ranking": "learning neural ranker ranking_math splits",
    "retrieval": "advanced_search bge context critique cross_encoder custom evidence game_checks hierarchy indexing qwen reference reranking search",
    "security": "guard model normalize rules",
    "tools": "calculator",
    "web": "monitor",
}


def public_guides() -> str:
    docs = []
    for title, path in TITLES.items():
        # The four sources are already public on the Atlas branch. Local edits never enter the demo.
        body = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=ROOT).decode("utf-8")
        if scan(body):
            raise ValueError(f"Review public guide {path}.")
        docs.append({"source": title, "text": body})
    return json.dumps(docs, ensure_ascii=False, indent=2) + "\n"


def bundle() -> dict[str, str]:
    files = {"play/guides.json": public_guides(), "app.py": (ROOT / "deploy/online.py").read_text("utf-8")}
    for name in ("app.js", "retrieval.js", "index.html", "style.css"):
        files["play/" + name] = (PLAY / name).read_text("utf-8").replace('data-backend="local"', 'data-backend="api"')
    for subdir, names in MODULES.items():
        for name in ["__init__", *names.split()]:
            path = Path("rag_agent") / subdir / (name + ".py")
            files[path.as_posix()] = (ROOT / path).read_text("utf-8")
    files["requirements.txt"] = (ROOT / "requirements.txt").read_text("utf-8")
    files[".python-version"] = "3.12\n"
    files["vercel.json"] = json.dumps({"framework": "fastapi", "functions": {"app.py": {"maxDuration": 30}}})
    for path, content in files.items():
        if issues := scan(content):
            raise ValueError(f"Review {path} before publication: {issues}")
    if issues := scan(snapshot().decode("utf-8")):
        raise ValueError(f"Review reference snapshot before publication: {issues}")
    files["public_sources/" + PACK] = package()
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guides", action="store_true", help="Refresh public game text from committed files")
    args = parser.parse_args()
    if args.guides:
        (PLAY / "guides.json").write_text(public_guides(), encoding="utf-8", newline="\n")
        return
    files = bundle()
    target = ROOT / "output" / "public-atlas"
    unexpected = [p.relative_to(target) for p in target.rglob("*") if p.is_file()
                  and p.relative_to(target).as_posix() not in files]
    if unexpected:
        raise ValueError(f"Unreviewed files in output directory: {unexpected}")
    for path, content in files.items():
        file = target / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8", newline="\n")
    print(f"Built {len(files)} reviewed text files in {target}")


if __name__ == "__main__":
    main()
