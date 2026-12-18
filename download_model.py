"""Install the optional static embedding weights, without a Hugging Face login."""

import hashlib
from pathlib import Path

import requests

from rag_agent.config import MODEL_DIR, MODEL_REVISION

# Git blob IDs for the two JSON files and the LFS SHA-256 for the weights.
FILES = {
    "config.json": (202, "7df26884a1aaaefbd7a30b37c32a25477cfb4c0e"),
    "tokenizer.json": (683666, "3e511f68ccf95c33b9ffd214a94c6d25bdb3034f"),
    "model.safetensors": (30236760, "f65d0f325faadc1e121c319e2faa41170d3fa07d8c89abd48ca5358d9a223de2"),
}


def verified(path: Path, size: int, digest: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    data = path.read_bytes()
    if len(digest) == 40:
        return hashlib.sha1(f"blob {size}\0".encode() + data).hexdigest() == digest
    return hashlib.sha256(data).hexdigest() == digest


def install() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        path = MODEL_DIR / name
        if not verified(path, size, digest):
            tmp = path.with_suffix(".part")
            url = f"https://huggingface.co/minishlab/potion-base-8M/resolve/{MODEL_REVISION}/{name}"
            with requests.get(url, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with tmp.open("wb") as handle:
                    for block in response.iter_content(1024 * 128):
                        if handle.tell() + len(block) > size:
                            raise ValueError(f"Unexpected size for {name}.")
                        handle.write(block)
            if not verified(tmp, size, digest):
                raise ValueError(f"Integrity check failed for {name}. Rerun to retry.")
            tmp.replace(path)
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    try:
        install()
    except requests.RequestException as error:
        status = error.response.status_code if error.response is not None else type(error).__name__
        raise SystemExit(f"Download failed ({status}). Retry or use local-tfidf.") from None
