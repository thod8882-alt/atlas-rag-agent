"""Assemble exactly the files to push to the Hugging Face Space into output/space-bundle/.

Usage:  .venv\\Scripts\\python.exe deploy\\build_bundle.py [--target DIR]

Everything comes from an explicit allow-list. The script refuses anything that looks private
(.env files, databases, keys, logs, output/, evals/, tests, the synced Knowledge folder), checks
the public guides are tracked by git, scans every text file for secrets and prints the list.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag_agent.web.demo import PUBLIC_SOURCES  # noqa: E402

DEFAULT_TARGET = ROOT / "output" / "space-bundle"
MARKER = ".atlas-space-bundle"
# Bundle path -> repository path, for files that move or are renamed.
FIXED = {
    "Dockerfile": "deploy/Dockerfile",
    "README.md": "deploy/space-README.md",
    "start.sh": "deploy/start.sh",
    "requirements.txt": "requirements.txt",
    "requirements-bge.txt": "requirements-bge.txt",
    "download_model.py": "download_model.py",
    "rag_agent/ranking/reranker_base.json": "rag_agent/ranking/reranker_base.json",
    "rag_agent/security/guard_model.npz": "rag_agent/security/guard_model.npz",
    # Scores and counts only: the decline threshold calibrated for the cross-encoder.
    "models/bge-reranker/atlas-threshold.json": "output/models/bge-reranker/atlas-threshold.json",
}
DENIED_NAMES = (".env", ".env.*", "*.sqlite*", "*.db", "*.key", "*.pem", "*.p12", "*.log", "*.zip",
                "*.onnx", "*.safetensors", "credentials*.json", "token*.json", "*.part")
DENIED_DIRS = ("output/", "evals/", "tests/", "data/Knowledge/", "training/", "ranking_models/",
               ".venv/", ".git/", "lessons/", "releases/")
TEXT_SUFFIXES = {".py", ".md", ".json", ".txt", ".sh", ".js", ".css", ".html", ".webmanifest", ".svg", ""}
SECRETS = {
    "Google API key": re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "OpenAI/Anthropic-style key": re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_\-]{20,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "assigned API key": re.compile(r"(?i)\b[A-Z_]*API_KEY\s*=\s*['\"]?[A-Za-z0-9_\-]{16,}"),
    "e-mail address": re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.)[A-Za-z0-9-]+\.[A-Za-z0-9.-]*[A-Za-z]{2,}"),
    "Windows user folder": re.compile(r"(?i)[A-Z]:[\\/]+Users[\\/]+[^\\/\s\"']+"),
}


def _code_files(root: Path) -> dict[str, str]:
    files = {}
    for path in sorted((root / "rag_agent").rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(root).as_posix()
        if path.suffix == ".py" or relative.startswith("rag_agent/web/static/"):
            files[relative] = relative
    return files


def plan(root: Path = ROOT) -> dict[str, str]:
    """Bundle path -> repository path, for every file that will be pushed."""
    files = _code_files(root)
    files.update({path: path for path in PUBLIC_SOURCES})
    files.update(FIXED)
    return dict(sorted(files.items()))


def denied(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return any(fnmatch(name, pattern) for pattern in DENIED_NAMES) or any(
        path.startswith(prefix) for prefix in DENIED_DIRS)


def _tracked(root: Path, paths: list[str]) -> set[str] | None:
    try:
        result = subprocess.run(["git", "ls-files", "--", *paths], cwd=root, capture_output=True,
                                text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return set(result.stdout.split())


def scan(text: str) -> list[str]:
    return [label for label, pattern in SECRETS.items() if pattern.search(text)]


def check(files: dict[str, str], root: Path = ROOT) -> list[str]:
    """Return every problem found; an empty list means the bundle is safe to assemble."""
    problems = []
    for bundle_path, source in files.items():
        if denied(bundle_path):
            problems.append(f"{bundle_path}: not allowed in the public bundle")
        if denied(source) and source not in FIXED.values():
            problems.append(f"{source}: private location")
        path = root / source
        if not path.is_file():
            problems.append(f"{source}: missing")
            continue
        if path.suffix in TEXT_SUFFIXES:
            found = scan(path.read_text(encoding="utf-8", errors="replace"))
            problems += [f"{source}: looks like it contains a {label}" for label in found]
    tracked = _tracked(root, list(PUBLIC_SOURCES))
    if tracked is not None:
        problems += [f"{path}: public guide is not tracked by git" for path in PUBLIC_SOURCES if path not in tracked]
    return problems


def assemble(target: Path = DEFAULT_TARGET, root: Path = ROOT) -> list[tuple[str, int]]:
    files = plan(root)
    problems = check(files, root)
    if problems:
        raise ValueError("Refusing to build the bundle:\n  " + "\n  ".join(problems))
    if target.exists():
        if not (target / MARKER).is_file():
            raise ValueError(f"{target} exists and wasn't made by this script; choose another --target.")
        shutil.rmtree(target)
    target.mkdir(parents=True)
    (target / MARKER).write_text("Made by deploy/build_bundle.py. Safe to delete.\n", encoding="utf-8")
    written = []
    for bundle_path, source in files.items():
        destination = target / bundle_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = (root / source).read_bytes()
        if bundle_path in {"Dockerfile", "start.sh"}:
            data = data.replace(b"\r\n", b"\n")  # Linux shells reject CRLF scripts.
        destination.write_bytes(data)
        written.append((bundle_path, len(data)))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    args = parser.parse_args()
    try:
        written = assemble(args.target.resolve())
    except ValueError as error:
        raise SystemExit(str(error)) from None
    for path, size in written:
        print(f"{size:>10,}  {path}")
    total = sum(size for _, size in written)
    print(f"{len(written)} files, {total / 1024:,.0f} KiB -> {args.target}")
    print("The Space downloads BGE-M3 and the reranker (about 1.1 GB) itself while it builds.")


if __name__ == "__main__":
    main()
