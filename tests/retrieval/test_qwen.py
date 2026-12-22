"""Qwen3 pooling and query instructions, without loading the real model."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from rag_agent.retrieval import qwen


class FakeTokenizer:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def encode_batch(self, texts: list[str]) -> list[SimpleNamespace]:
        self.seen += texts
        width = max(len(t.split()) for t in texts) + 1
        rows = []
        for text in texts:
            real = len(text.split()) + 1  # words plus the appended <|endoftext|>
            rows.append(SimpleNamespace(ids=[1] * real + [0] * (width - real),
                                        attention_mask=[1] * real + [0] * (width - real)))
        return rows


class FakeSession:
    def run(self, _names: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch, width = inputs["input_ids"].shape
        hidden = np.zeros((batch, width, qwen.DIMENSIONS), dtype=np.float32)
        hidden[:, :, 0] = 1.0
        for position in range(width):
            hidden[:, position, 1] = position  # marks which position was pooled
        return [hidden]


class QwenTests(unittest.TestCase):
    def test_last_real_token_is_pooled_despite_padding(self) -> None:
        tokenizer = FakeTokenizer()
        with mock.patch.object(qwen, "_load", return_value=(tokenizer, FakeSession())):
            vectors = qwen.encode_passages(["one", "one two three"])
        # Positions 1 and 3 hold <|endoftext|>; padding after the first text is ignored.
        pooled = [float(v[1] / v[0]) for v in vectors]
        self.assertEqual(pooled, [1.0, 3.0])
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
        self.assertEqual(tokenizer.seen, ["one", "one two three"])

    def test_only_queries_carry_the_instruction(self) -> None:
        tokenizer = FakeTokenizer()
        with mock.patch.object(qwen, "_load", return_value=(tokenizer, FakeSession())):
            qwen.encode_queries(["What is BM25?"])
            qwen.encode_passages(["BM25 ranks passages."])
        self.assertEqual(tokenizer.seen, [qwen.INSTRUCTION + "What is BM25?", "BM25 ranks passages."])


if __name__ == "__main__":
    unittest.main()
