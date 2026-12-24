"""Repeatable, offline checks on the public guides. No user library or hosted judge."""
from __future__ import annotations

import argparse
import os
from unittest.mock import patch

from langchain_core.documents import Document

from deploy.online import GUIDES, guided
from rag_agent.retrieval.hierarchy import AgentIndex, hierarchy
from rag_agent.retrieval.indexing import agent_chunks
from rag_agent.retrieval.search import LocalIndex

# The expected answer must be one complete original line from this exact guide.
FACTS = [
    ("How do I craft a bed in Minecraft?", "Minecraft", "three wool"),
    ("Where do I get wool?", "Minecraft", "use shears"),
    ("How do I craft a furnace?", "Minecraft", "eight cobblestone"),
    ("How do I craft a torch in Minecraft?", "Minecraft", "coal above a stick"),
    ("How long do parsnips take to grow?", "Stardew Valley", "four days"),
    ("Where can I refill my watering can?", "Stardew Valley", "pond or river"),
    ("What happens if I forget to water a crop?", "Stardew Valley", "stays alive"),
    ("How many tiles does a basic sprinkler water?", "Stardew Valley", "four adjacent tiles"),
    ("How do I craft torches in Terraria?", "Terraria", "one Gel"),
    ("How do I craft a Work Bench in Terraria?", "Terraria", "10 Wood"),
    ("How do I craft arrows?", "Terraria", "Stone Blocks"),
    ("What is the Moonkeep access code in Emberfall?", "Emberfall", "MOSS-19"),
    ("When does Tidegate open?", "Emberfall", "10:00"),
    ("What does the Storm Lantern require?", "Emberfall", "three moonstones"),
    ("Where does the Storm Lantern blueprint drop?", "Emberfall", "lighthouse keeper"),
]
UNSUPPORTED = [
    "How do I craft a bed in Terraria?",
    "How do I craft a diamond sword in Minecraft?",
    "When does Atlantis open?",
    "What is the capital of France?",
    "What is the access code for Skygate?",
]


def sweep() -> None:
    """Compare unscoped first-pass retrieval with and without synthetic query children."""
    docs = [Document(page_content=body, metadata={"source": title}) for title, body in GUIDES.items()]
    chunks = agent_chunks(docs, "local-tfidf")
    for size in (180, 360, 720):
        for augment in (False, True):
            with patch.dict(os.environ, {"ATLAS_CHILD_CHARS": str(size)}):
                parents, children = hierarchy(chunks, propositions=False, augment=augment)
            index = AgentIndex(parents, LocalIndex(children, "local-tfidf"))
            hits = 0
            for question, game, expected in FACTS:
                matches, _ = index.search(question, 3)
                hits += any(p.metadata["source"] == game and expected in p.page_content
                            for p in index.open_parents(matches, set()))
            print(f"Child size {size}, question index {augment}, {len(children)} units. "
                  f"Expected parent in first 3 results {hits}/{len(FACTS)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="Also compare child sizes before reranking")
    os.environ["ATLAS_CROSS_ENCODER"] = "false"  # Match the public deployment.
    if parser.parse_args().compare:
        sweep()
    passed = 0
    for question, game, expected in FACTS:
        result = guided(question, "", [])
        quote = result["answer"].removesuffix(f" ({game})")
        if result["sources"] == [game] and expected in quote and quote in GUIDES[game].splitlines():
            passed += 1
        else:
            print("Missed", question, result["answer"])
    declined = 0
    for question in UNSUPPORTED:
        result = guided(question, "", [])
        if not result["sources"] and "abstain" in result["agent"]["parts"][0]["steps"]:
            declined += 1
        else:
            print("Unexpected answer", question, result["answer"])
    print(f"Exact answer with correct citation {passed}/{len(FACTS)}")
    print(f"Correct abstention {declined}/{len(UNSUPPORTED)}")
    return int(passed != len(FACTS) or declined != len(UNSUPPORTED))


if __name__ == "__main__":
    raise SystemExit(main())
