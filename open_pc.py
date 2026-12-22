"""Open a private local browser tab with a short-lived, single-use ticket."""
import secrets
import webbrowser

from rag_agent.retrieval.pc import DB_PATH


def main() -> None:
    ticket = secrets.token_urlsafe(32)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    DB_PATH.with_suffix(".ticket").write_bytes(ticket.encode())
    if not webbrowser.open_new_tab("http://127.0.0.1:8765/#pc=" + ticket):
        raise SystemExit("Could not open the default browser.")


if __name__ == "__main__":
    main()
