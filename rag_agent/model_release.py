"""Publish a complete offline model only after its builder has succeeded."""
from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Publish one complete UTF-8 report in either the app or training environment."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def staged_model(destination: Path) -> Iterator[Path]:
    """Build in a fresh sibling directory and recover the prior model on a failed swap."""
    run = uuid4().hex
    staging = destination.with_name(f"{destination.name}.{run}.new")
    previous = destination.with_name(f"{destination.name}.{run}.old")
    try:
        yield staging
        if not staging.is_dir() or not any(staging.iterdir()):
            raise ValueError("The model builder did not produce any files.")
        if destination.exists():
            destination.rename(previous)
        try:
            staging.rename(destination)
        except OSError:
            if previous.exists() and not destination.exists():
                previous.rename(destination)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(previous, ignore_errors=True)
