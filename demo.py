"""Демо учебного RAG-конвейера: report.md → чанки → BM25 + Voyage → RRF.

Запуск (нужен VOYAGE_API_KEY в .env или окружении):
    python demo.py
    python demo.py report.md "гибридный поиск"
"""
from __future__ import annotations

import sys
from pathlib import Path

from rag_pipeline import (
    BM25Index,
    Retriever,
    VectorIndex,
    chunk_by_section,
    generate_embedding,
)


def main() -> int:
    report_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("report.md")
    query = sys.argv[2] if len(sys.argv) > 2 else "гибридный поиск"

    if not report_path.is_file():
        print(f"Файл не найден: {report_path}")
        return 1

    text = report_path.read_text(encoding="utf-8")
    # Префикс \n — чтобы заголовок в самом начале файла тоже отделился.
    chunks = [c.strip() for c in chunk_by_section("\n" + text) if c.strip()]

    vector_index = VectorIndex(embedding_fn=generate_embedding)
    bm25_index = BM25Index()
    retriever = Retriever(bm25_index, vector_index)

    try:
        retriever.add_documents([{"content": chunk} for chunk in chunks])
    except Exception as exc:  # чаще всего — нет VOYAGE_API_KEY / сети
        print(f"Не удалось построить индекс: {exc}")
        print("Проверь VOYAGE_API_KEY в .env или окружении (см. README).")
        return 1

    print(f"Фрагментов: {len(chunks)}; запрос: {query!r}")
    results = retriever.search(query, k=3)
    if not results:
        print("Ничего не найдено.")
        return 0

    for i, (doc, score) in enumerate(results, start=1):
        snippet = " ".join(doc["content"].split())[:160]
        print(f"{i}. RRF score={score:.4f} | {snippet}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
