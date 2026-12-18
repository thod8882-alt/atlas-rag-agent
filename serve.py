"""Start the private Atlas chat interface on this machine."""

import argparse
import errno
import os
import socket
from http.client import HTTPConnection, HTTPException

import uvicorn
from dotenv import load_dotenv

from rag_agent.config import ROOT

HOST = "127.0.0.1"


def atlas_running(port: int) -> bool:
    """Return False for a free port. Never assume any other listener is Atlas."""
    with socket.socket() as probe:
        try:
            probe.bind((HOST, port))
        except OSError as exc:
            if exc.errno not in {errno.EADDRINUSE, errno.EACCES}:
                raise
        else:
            return False

    connection = HTTPConnection(HOST, port, timeout=2)
    try:
        connection.request("GET", "/")
        response = connection.getresponse()
        if response.status == 200 and b"<title>Atlas " in response.read(1024):
            return True
        if response.status == 401 and 'realm="Atlas"' in response.getheader("WWW-Authenticate", ""):
            return True
    except (OSError, HTTPException):
        pass
    finally:
        connection.close()
    raise RuntimeError(
        f"Port {port} is unavailable and Atlas could not be identified. "
        "Use --port with a different port number."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--status", action="store_true", help="Check for Atlas without starting it.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    try:
        running = atlas_running(args.port)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    if running:
        print(f"Atlas is already running. Open http://{HOST}:{args.port}/")
        return
    if args.status:
        raise SystemExit(f"Atlas is not running on port {args.port}.")
    load_dotenv(ROOT / ".env")
    # This interface lets users upload documents. Keep remote tracing disabled.
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    from rag_agent.web.server import create_app

    uvicorn.run(create_app(), host=HOST, port=args.port, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
