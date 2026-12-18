"""Офлайн-тесты учебного RAG-конвейера: без Voyage API и без сети.

Используется детерминированная fake-функция эмбеддингов, чтобы проверить
BM25Index, VectorIndex и слияние RRF.
"""
from __future__ import annotations

import unittest

from rag_pipeline import (
    BM25Index,
    Retriever,
    VectorIndex,
    chunk_by_section,
)

TEXT = (
    "## Alpha\napple banana\n\n"
    "## Beta\ncarrot potato\n\n"
    "## Gamma\napple carrot\n"
)


def fake_embed(chunks, model=None, input_type="query"):
    """Детерминированная заглушка эмбеддинга (8 измерений)."""
    is_list = isinstance(chunks, list)
    texts = chunks if is_list else [chunks]
    vectors = []
    for text in texts:
        vec = [0.0] * 8
        for word in text.lower().split():
            vec[sum(map(ord, word)) % 8] += 1.0
        vectors.append(vec)
    return vectors if is_list else vectors[0]


def build_retriever():
    chunks = [c.strip() for c in chunk_by_section("\n" + TEXT) if c.strip()]
    vector_index = VectorIndex(embedding_fn=fake_embed)
    bm25_index = BM25Index()
    retriever = Retriever(bm25_index, vector_index)
    retriever.add_documents([{"content": c} for c in chunks])
    return retriever, chunks


class OfflineRetrieverTest(unittest.TestCase):
    def test_chunk_by_section(self):
        chunks = [c.strip() for c in chunk_by_section("\n" + TEXT) if c.strip()]
        self.assertEqual(len(chunks), 3)
        self.assertTrue(chunks[0].startswith("Alpha"))
        self.assertIn("Gamma", chunks[2])

    def test_bm25_finds_term(self):
        bm25 = BM25Index()
        chunks = [c.strip() for c in chunk_by_section("\n" + TEXT) if c.strip()]
        bm25.add_documents([{"content": c} for c in chunks])
        results = bm25.search("apple", k=2)
        self.assertTrue(results)
        self.assertIn("apple", results[0][0]["content"])
        self.assertGreaterEqual(results[0][1], 0.0)

    def test_vector_index_returns_distance(self):
        vi = VectorIndex(embedding_fn=fake_embed)
        chunks = [c.strip() for c in chunk_by_section("\n" + TEXT) if c.strip()]
        vi.add_documents([{"content": c} for c in chunks])
        results = vi.search("apple", k=2)
        self.assertEqual(len(results), 2)
        doc, distance = results[0]
        self.assertIn("apple", doc["content"])
        self.assertGreaterEqual(distance, 0.0)
        self.assertLessEqual(distance, 2.0)

    def test_hybrid_rrf_returns_best(self):
        retriever, _ = build_retriever()
        results = retriever.search("apple", k=2)
        self.assertTrue(results)
        self.assertLessEqual(len(results), 2)
        self.assertIn("apple", results[0][0]["content"])

    def test_hybrid_no_match(self):
        # BM25 не находит — [], а векторный поиск всегда вернёт k ближайших
        # (порога отсечения в учебной версии нет).
        bm25 = BM25Index()
        chunks = [c.strip() for c in chunk_by_section("\n" + TEXT) if c.strip()]
        bm25.add_documents([{"content": c} for c in chunks])
        self.assertEqual(bm25.search("zzzzunknown", k=2), [])

        retriever, _ = build_retriever()
        self.assertLessEqual(len(retriever.search("zzzzunknown", k=2)), 2)


if __name__ == "__main__":
    unittest.main()
