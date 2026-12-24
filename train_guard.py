"""Compatibility entry point for rag_agent.security.train_guard."""
from rag_agent.security.train_guard import balanced, chunks, hard_negatives, load_data, main, obfuscate

__all__ = ['balanced', 'chunks', 'hard_negatives', 'load_data', 'main', 'obfuscate']


if __name__ == "__main__":
    raise SystemExit(main())
