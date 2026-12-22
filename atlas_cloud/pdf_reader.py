"""Text-only PDF decoding subprocess. Input and output use pipes only."""

import sys

if __name__ == "__main__":
    if sys.platform == "linux":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024**2, 512 * 1024**2))
        resource.setrlimit(resource.RLIMIT_CPU, (8, 9))
    from io import BytesIO

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(sys.stdin.buffer.read(2 * 1024**2 + 1)), strict=True)
    if reader.is_encrypted or len(reader.pages) > 40:
        raise SystemExit(1)
    used = 0
    for page in reader.pages:
        text = page.extract_text() or ""
        used += len(text) + 1
        if used > 240000:
            raise SystemExit(1)
        sys.stdout.buffer.write((text + "\n").encode())
