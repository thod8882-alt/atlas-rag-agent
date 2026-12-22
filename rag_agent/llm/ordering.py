"""Reorder passages within each question, keeping every quote tied to its source."""
import json
from collections.abc import Iterator
from random import Random

from rag_agent.llm.evaluate import rotate as rotated
from rag_agent.llm.local import Example

__all__ = ["ordered_training", "rotated"]


def _positions(size: int, rng: Random) -> Iterator[int]:
    """Visit each end and one interior slot per cycle, spreading interior choices evenly."""
    middle = []
    while True:
        cycle = [0, size - 1]
        if size > 2:
            if not middle:
                middle = list(range(1, size - 1))
                rng.shuffle(middle)
            cycle.append(middle.pop())
        rng.shuffle(cycle)
        yield from cycle


def ordered_training(examples: list[Example], seed: int) -> list[Example]:
    """Balance the first target per part by candidate count. Shuffle negatives independently."""
    rng = Random(seed)
    slots: dict[int, Iterator[int]] = {}
    result = []
    for example in examples:
        parts, targets = json.loads(example.user), json.loads(example.target)
        for part in parts:
            passages = part["passages"]
            size = len(passages)
            if size < 2:
                continue
            labels = [t for t in targets if t["part"] == part["part"]]
            order = list(range(size))
            rng.shuffle(order)
            if labels:
                if size not in slots:
                    slots[size] = _positions(size, rng)
                position = next(slots[size])
                current = order.index(labels[0]["passage"])
                order[current], order[position] = order[position], order[current]
            part["passages"] = [passages[i] for i in order]
            # Indices distinguish two sources even when their passage text is identical.
            inverse = {old: new for new, old in enumerate(order)}
            for label in labels:
                label["passage"] = inverse[label["passage"]]
        result.append(Example(example.system, json.dumps(parts, ensure_ascii=False),
                              json.dumps(targets, ensure_ascii=False)))
    return result
