"""Command-line checkpoints. Run python main.py --help."""
import argparse
import json
import importlib.util
import os
import sys

from rag_agent.config import BGE_MODEL, DATA_DIR, LOCAL_EMBEDDING_MODEL, MY_MODEL, ROOT, TOP_K, bge_ready, my_model_ready

DEFAULT_QUESTION = "Which file formats does Atlas support?"


def doctor() -> int:
    print("Python:", sys.version.split()[0])
    modules = ["dotenv", "langgraph", "langchain_core", "langchain_text_splitters", "requests",
               "numpy", "pypdf", "fastapi", "uvicorn", "python_multipart"]
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing:
        print("Missing packages:", ", ".join(missing))
        return 1
    from dotenv import load_dotenv
    from rag_agent.assistant import gemini
    from rag_agent.retrieval import cross_encoder
    from rag_agent.retrieval.library import Library

    load_dotenv(ROOT / ".env")
    print("Local documents:", len(Library.read_folder(DATA_DIR)))
    print("Packages: OK")
    try:
        print("Answer model:", gemini.model_name())
        print("General chat:", "Gemini" if gemini.general_configured() else "offline")
        documents = gemini.document_model()
        print("Document answers:", documents)
        if documents == "local-missing":
            print("Install requirements-local-llm.txt and export Qwen with finetune_llm.py, or set ANSWER_LLM=off.")
            return 1
    except ValueError as exc:
        print(exc)
        return 1
    model = os.getenv("EMBEDDING_MODEL", LOCAL_EMBEDDING_MODEL)
    print("Search:", model)
    if model == BGE_MODEL and not bge_ready():
        print("Install requirements-bge.txt and run download_model.py --model bge-m3.")
        return 1
    if model == MY_MODEL and not my_model_ready():
        print("Run finetune.py to create your model. It needs BGE-M3 installed first.")
        return 1
    if cross_encoder.enabled():
        try:
            print("Cross-encoder:", cross_encoder.model_dir().name, "cutoff", round(cross_encoder.threshold(), 5))
        except ValueError as exc:
            print(exc)
            return 1
    elif cross_encoder.requested() and os.getenv("ATLAS_CROSS_ENCODER_DIR", "").strip():
        print("Check ATLAS_CROSS_ENCODER_DIR, the exported files and requirements-bge.txt.")
        return 1
    else:
        print("Cross-encoder: off")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["check", "load", "split", "index", "search", "agent", "chat", "offline", "research"],
                        default="check")
    parser.add_argument("--source", choices=["general", "local", "web"])
    parser.add_argument("--question", default=None)
    parser.add_argument("--trace", action="store_true", help="Print document agent actions and counts.")
    parser.add_argument("--no-rerank", action="store_true", help="Use the original retrieval order for this run.")
    parser.add_argument("--embedding", choices=[
        "local-tfidf", "local-semantic", "local-hybrid", "local-bm25", "local-trained",
        "local-advanced", "local-neural", BGE_MODEL, MY_MODEL,
    ])
    args = parser.parse_args()
    if args.stage == "check":
        return doctor()
    if args.stage in ("search", "agent", "offline", "research") and args.question is not None and not args.question.strip():
        parser.error("--question must not be blank.")

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
        if args.embedding:
            os.environ["EMBEDDING_MODEL"] = args.embedding
        if args.no_rerank:
            os.environ["ATLAS_RERANK"] = "false"
        from rag_agent.assistant import gemini
        if args.source is None:
            args.source = "general" if args.stage in {"chat", "agent"} and gemini.general_configured() else "local"
        if args.source == "general" and args.stage not in {"chat", "agent"}:
            parser.error("General chat is available with --stage chat or --stage agent.")
        question = args.question or ("How do Deep Agents use subagents?" if args.source == "web"
                                     else "What can you help with?" if args.source == "general"
                                     else DEFAULT_QUESTION)
        if args.stage in {"agent", "offline"}:
            from rag_agent.retrieval.evidence import contains_secret
            question = question.strip()
            if len(question) > 2000 or contains_secret(question):
                parser.error("Use at most 2,000 characters and remove credentials.")

        from rag_agent.retrieval.indexing import (
            build_vector_store,
            load_local_docs,
            load_web_docs,
            split_docs,
        )
        from rag_agent.retrieval.cli_search import retrieve

        if args.stage == "research" or (args.stage in {"offline", "agent"} and question.startswith("/")):
            from rag_agent.assistant.commands import command_reply
            from rag_agent.retrieval.library import Library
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
        if args.stage == "agent" and args.source == "general":
            from rag_agent.assistant.chat import general_reply
            print(general_reply(question, [])["answer"])
            return 0
        if args.stage == "chat":
            from rag_agent.assistant.chat import answer_question
            from rag_agent.retrieval.library import Library

            library = Library()
            chat_id = None
            if args.source == "general":
                mode = ("General chat sends your question and up to three recent turns to Gemini."
                        if gemini.general_configured() else "General chat needs Gemini. Calculations work offline.")
                from rag_agent.harness import loop, tools
                if loop.enabled():
                    mode += (" Tool results and passages from your files are sent too." if tools.files_allowed()
                             else " Tool results are sent too. Your files are not.")
            else:
                mode = {
                    "gemini": "Questions and relevant passages go to Gemini.",
                    "qwen": "Qwen selects quotes locally.",
                    "local-missing": "Qwen is unavailable. Atlas selects quotes locally.",
                    "extractive": "Atlas selects quotes locally.",
                }[gemini.document_model()]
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
                if args.trace and "agent" in reply:
                    print(json.dumps(reply["agent"]))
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
        from rag_agent.retrieval.advanced_search import semantic_chunk
        from rag_agent.ranking.neural import MODES
        if args.stage in {"agent", "offline"}:
            from rag_agent.retrieval.indexing import agent_chunks
            chunks = agent_chunks(docs, model)
        else:
            chunks = semantic_chunk(docs) if model in MODES else split_docs(docs)
        if not chunks:
            raise ValueError("No chunks created.")
        print("Chunks:", len(chunks))
        if args.stage == "split":
            print("First chunk size:", len(chunks[0].page_content))
            return 0
        cache = ROOT / "output" / f"cli-{args.source}.npz"
        store = build_vector_store(chunks, cache_file=cache, model=model,
                                   agentic=args.stage in {"agent", "offline"})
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
        if args.trace and "agent" in reply:
            print(json.dumps(reply["agent"]))
        if reply["mode"] == "fallback":
            print("Quote selection failed. Using local evidence.", file=sys.stderr)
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
