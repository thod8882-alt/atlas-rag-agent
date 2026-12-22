"""Accept bounded document content. Never use a client filename as an on-disk path."""

import os
import socket
import struct
import subprocess
import sys
import unicodedata
from pathlib import Path

from fastapi import HTTPException, UploadFile

from rag_agent.retrieval.evidence import contains_secret, safe_text

LIMIT = 2 * 1024 * 1024
TEXT_LIMIT = 240_000


def scan(data: bytes) -> None:
    """Optional local ClamAV daemon. A configured scanner must explicitly accept the stream."""
    port = os.getenv("ATLAS_CLOUD_CLAMD_PORT")
    if not port:
        if os.getenv("ATLAS_CLOUD_REQUIRE_SCAN") == "1":
            raise HTTPException(503, "Uploads require the local scanner.")
        return
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=5) as s:
            s.sendall(b"zINSTREAM\0")
            for pos in range(0, len(data), 65536):
                part = data[pos : pos + 65536]
                s.sendall(struct.pack("!I", len(part)) + part)
            s.sendall(b"\0\0\0\0")
            if s.recv(512).rstrip(b"\0\n") != b"stream: OK":
                raise HTTPException(422, "Document did not pass scanning.")
    except (OSError, ValueError, OverflowError):
        raise HTTPException(503, "Local scanner is unavailable.") from None


def read_upload(upload: UploadFile):
    name = unicodedata.normalize("NFC", upload.filename or "").strip()
    ext = Path(name).suffix.lower()
    if (
        not name
        or len(name) > 120
        or name.startswith(".")
        or any(c in '\\/:<>"|?*' or unicodedata.category(c).startswith("C") for c in name)
        or not safe_text(name)
    ):
        raise HTTPException(400, "Invalid document name.")
    if ext not in {".pdf", ".md", ".txt"}:
        raise HTTPException(415, "Use UTF-8 text, Markdown or a text PDF.")
    raw = upload.file.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise HTTPException(413, "Document exceeds 2 MiB.")
    scan(raw)
    if ext == ".pdf":
        if not raw.startswith(b"%PDF-"):
            raise HTTPException(422, "Invalid PDF.")
        try:
            process = subprocess.run(
                [sys.executable, "-I", str(Path(__file__).with_name("pdf_reader.py"))],
                input=raw,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=12,
                check=True,
                env={
                    k: v
                    for k, v in os.environ.items()
                    if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LANG"}
                },
            )
            body = process.stdout.decode()
        except (OSError, subprocess.SubprocessError, UnicodeError):
            raise HTTPException(422, "Use an unencrypted text PDF of up to 40 pages.") from None
    else:
        try:
            body = raw.decode("utf-8-sig")
        except UnicodeError:
            raise HTTPException(422, "Use UTF-8 text.") from None
        if body.startswith("%PDF-") or any(ord(c) < 32 and c not in "\r\n\t" for c in body):
            raise HTTPException(422, "Only plain text is accepted.")
    if not body.strip() or len(body) > TEXT_LIMIT:
        raise HTTPException(422, "Use 1 to 240,000 characters of searchable text.")
    if contains_secret(body):
        raise HTTPException(422, "Remove credentials from the document before uploading.")
    return name, body.strip(), len(raw)
