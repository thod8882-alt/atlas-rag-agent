"""Exercise model selection, cache isolation and optional CPU inference."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from rag_agent.config import BGE_MODEL, bge_ready
from rag_agent.retrieval import bge
from rag_agent.retrieval.indexing import build_vector_store
from rag_agent.retrieval.library import Library
from rag_agent.retrieval.search import LocalIndex
from rag_agent.web.server import create_app


class BgeTests(TestCase):
    def test_documents_and_query_use_same_encoder_and_cache_by_revision(self) -> None:
        docs = [Document(page_content="one"), Document(page_content="two")]
        with TemporaryDirectory() as folder, patch.object(bge, "encode") as encode:
            path = Path(folder) / "index.npz"
            LocalIndex(docs, "local-tfidf", path)
            encode.side_effect = [np.eye(2), np.array([[0, 1]]), np.eye(2)]
            first = LocalIndex(docs, BGE_MODEL, path)
            self.assertFalse(first.cache_hit)
            cached = LocalIndex(docs, BGE_MODEL, path)
            self.assertTrue(cached.cache_hit)
            self.assertEqual(cached.similarity_search("query"), docs[1:])
            self.assertEqual([c.args[0] for c in encode.call_args_list], [["one", "two"], ["query"]])
            with patch("rag_agent.retrieval.search.BGE_REVISION", "new"):
                self.assertFalse(LocalIndex(docs, BGE_MODEL, path).cache_hit)

    def test_missing_model_never_downloads_or_silently_switches(self) -> None:
        with TemporaryDirectory() as folder, patch.object(bge, "BGE_DIR", Path(folder)), \
                patch("requests.sessions.Session.request", side_effect=AssertionError("No network")):
            bge._load.cache_clear()
            with self.assertRaisesRegex(ValueError, "bge-m3"):
                build_vector_store([Document(page_content="demo")], model=BGE_MODEL)

    @skipUnless(bge_ready(), "Install requirements-bge.txt and download BGE-M3 for CPU integration")
    def test_vietnamese_retrieval_and_chat_offline(self) -> None:
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {
            "EMBEDDING_MODEL": BGE_MODEL, "GEMINI_API_KEY": "", "ATLAS_PASSWORD": "",
        }))
        self.enterContext(patch("requests.sessions.Session.request", side_effect=AssertionError("No network")))
        library = Library(root / "chat.db", root)
        library.upload("internet.md", "Cách khắc phục tốc độ Internet thấp.".encode())
        library.upload("billing.md", "Cách thanh toán hóa đơn điện thoại.".encode())
        store = build_vector_store(library.documents())
        self.assertIsInstance(store, LocalIndex)
        self.assertEqual(store.dense.shape, (2, 1024))
        np.testing.assert_allclose(np.linalg.norm(store.dense, axis=1), 1.0, atol=1e-5)
        client = self.enterContext(TestClient(create_app(library), base_url="http://localhost"))
        info = client.get("/api/state").json()
        self.assertEqual(info["default_search"], BGE_MODEL)
        client.headers["X-CSRF-Token"] = info["csrf"]
        for query, source in [("Mạng nhà tôi rất chậm.", "internet.md"),
                              ("Tôi muốn trả tiền điện thoại.", "billing.md")]:
            self.assertEqual(store.similarity_search(query, k=1)[0].metadata["source"], source)
            response = client.post("/api/ask", json={"source": "local", "trained": False, "question": query})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["search"], BGE_MODEL)
            self.assertEqual(response.json()["sources"], [source])
