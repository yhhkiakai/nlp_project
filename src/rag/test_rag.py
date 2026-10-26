"""Offline unit tests for vector ranking and cache invalidation."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from retrieval import VectorRetriever


class DummyEmbedder:
    model_name = "dummy"
    revision = None

    def embed_documents(self, texts):
        return np.asarray([[1, 0] if "alpha" in text else [0, 1] for text in texts], dtype=np.float32)

    def embed_queries(self, texts):
        return np.asarray([[0, 1] if "beta" in text else [1, 0] for text in texts], dtype=np.float32)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"chunk_id": "section-0001-000", "text": "alpha source quote", "drug": "alpha"},
            {"chunk_id": "section-0002-000", "text": "beta evidence line", "drug": "beta"},
        ]

    def test_vector_ranking_and_cache(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache = Path(temp_dir) / "section.npz"
            retriever = VectorRetriever(self.chunks, DummyEmbedder(), cache)
            results = retriever.search_many(["beta question", "alpha question"], 2)
            self.assertEqual(results[0][0][0]["chunk_id"], "section-0002-000")
            self.assertEqual(results[1][0][0]["chunk_id"], "section-0001-000")
            self.assertTrue(cache.exists())
            again = VectorRetriever(self.chunks, DummyEmbedder(), cache)
            self.assertEqual(again.search_many(["beta question"], 1)[0][0][0]["chunk_id"],
                             "section-0002-000")


if __name__ == "__main__":
    unittest.main()
