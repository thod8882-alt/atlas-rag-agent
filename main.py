"""Command-line checkpoints. Run python main.py --help."""
import argparse
import importlib.util
import os
import sys

from rag_agent.config import DATA_DIR, LOCAL_EMBEDDING_MODEL, ROOT, TOP_K

DEFAULT_QUESTION = "What is the code of the fictional Atlas lab's archive room?"


def doctor() -> int:
    print("Python:", sys.version.split()[0])
    print("Sample files:", len(list(DATA_DIR.glob("*.md"))))
    modules = ["dotenv", "langchain_core", "langchain_text_splitters", "requests",
               "numpy", "pypdf", "fastapi", "uvicorn", "python_multipart"]
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        print("Missing packages:", ", ".join(missing))
        return 1
    from dotenv import load_dotenv
    from rag_agent.assistant import gemini

    load_dotenv(ROOT / ".env")
    print("Packages: OK")
    try:
        print("Gemini:", gemini.model_name() if gemini.configured() else "offline")
    except ValueError as exc:
        print(exc)
        return 1
    print("Search:", os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["check", "load", "split", "index", "search", "baseline", "agent", "chat", "offline", "research"],
                        default="check")
    parser.add_argument("--source", choices=["local", "web"], default="local")
    parser.add_argument("--question", default=None)
    parser.add_argument("--no-rerank", action="store_true", help="Use the original retrieval order for this run.")
    parser.add_argument("--embedding", choices=[
        "local-tfidf", "local-semantic", "local-hybrid", "local-bm25", "local-trained",
        "local-advanced", "local-neural",
    ])
    args = parser.parse_args()
    if args.stage == "check":
        return doctor()
    if args.stage in ("search", "baseline", "agent", "offline", "research") and args.question is not None and not args.question.strip():
        parser.error("--question must not be blank.")

    question = args.question or (DEFAULT_QUESTION if args.source == "local"
                                 else "How do I stream intermediate tool results from a subagent?")
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        if args.embedding:
            os.environ["EMBEDDING_MODEL"] = args.embedding
        if args.no_rerank:
            os.environ["ATLAS_RERANK"] = "false"
        from rag_agent.assistant import gemini
        from rag_agent.knowledge.indexing import (
            build_vector_store,
            load_local_docs,
            load_web_docs,
            split_docs,
        )
        from rag_agent.knowledge.retrieval import retrieve

        if args.stage == "research" or (args.stage in {"offline", "agent"} and question.strip().startswith("/")):
            from rag_agent.assistant.commands import command_reply
            from rag_agent.knowledge.library import Library
            prompt = question.strip()
            if args.stage == "research" and not prompt.startswith("/"):
                prompt = "/research " + prompt
            if len(prompt) > 2000:
                parser.error("Keep the full command under 2,001 characters.")
            command = command_reply(prompt, args.source, Library() if args.source == "local" else None)
            if command:
                print(command["answer"])
                return 0
            if args.stage == "research":
                parser.error("Use a research topic or /help.")
        if args.stage == "baseline":
            print(gemini.generate(question))
            return 0
        if args.stage == "chat":
            from rag_agent.assistant.chat import answer_question
            from rag_agent.knowledge.library import Library

            library = Library()
            chat_id = None
            mode = "Questions and relevant passages go to Gemini." if gemini.configured() else "Local answers."
            print(f"{mode} Chats are saved in Atlas. Type /exit to quit.")
            while True:
                try:
                    prompt = input("You> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if prompt == "/exit":
                    break
                if not prompt:
                    continue
                try:
                    reply = answer_question(library, prompt, args.source, chat_id)
                except (ValueError, RuntimeError) as exc:
                    print(exc, file=sys.stderr)
                    continue
                chat_id = reply["chat_id"]
                print(f"Atlas ({reply['mode']}, {reply['elapsed']}s)> {reply['answer']}")
            return 0
        try:
            docs = load_local_docs(DATA_DIR) if args.source == "local" else load_web_docs()
        except (OSError, ValueError) as exc:
            print(f"Document loading failed: {exc}", file=sys.stderr)
            return 1
        print("Documents:", len(docs))
        if args.stage == "load":
            print("Sources:", [d.metadata.get("source") for d in docs])
            return 0
        model = os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
        from rag_agent.knowledge.advanced_search import semantic_chunk
        from rag_agent.ml.neural import MODES
        chunks = semantic_chunk(docs) if model in MODES else split_docs(docs)
        if not chunks:
            raise ValueError("No chunks created.")
        print("Chunks:", len(chunks))
        if args.stage == "split":
            print("First chunk size:", len(chunks[0].page_content))
            return 0
        cache = ROOT / "output" / f"cli-{args.source}.npz"
        store = build_vector_store(chunks, cache_file=cache, model=model)
        if args.stage == "index":
            print("Vector store reused." if getattr(store, "cache_hit", False) else "Vector store initialized.")
            return 0
        if args.stage == "search":
            matches = retrieve(store, question, TOP_K)
            if not matches:
                print("No matching documents found.")
            for doc in matches:
                print(doc.metadata.get("source"), "\n", doc.page_content, "\n")
            return 0
        from rag_agent.assistant.coordinator import respond
        offline = args.stage == "offline" or not gemini.configured()
        reply = respond(store, question, offline=offline)
        if reply["mode"] == "fallback":
            print("Gemini unavailable. Using local evidence.", file=sys.stderr)
        print(reply["answer"])
        return 0
    except ImportError as exc:
        print(f"Dependency missing: {exc}. Install requirements.txt first.")
        return 1
    except (ValueError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
