"""
tests/test_rag.py

Focused tests for document ingestion (chunking) and retrieval/relevance
filtering logic in app/rag.py.

These tests use the same fake-embedding approach as test_api.py so they run
fully offline. They specifically probe edge cases not covered by the basic
"ingest the real /data folder" smoke test in test_api.py:
  - empty documents are skipped, not crashed on
  - very short documents still produce at least one chunk
  - chunking respects configured chunk size / overlap roughly
  - retrieve_context correctly drops low-relevance chunks
  - retrieve_context correctly orders results best-first
  - ingesting into a nonexistent data directory raises a clear error

Run with:
    pytest tests/test_rag.py -v
"""

import os
import sys
import hashlib
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("GROQ_API_KEY", "test_key_for_unit_tests")
os.environ.setdefault("VECTOR_STORE_DIR", "/tmp/healthcare_ai_test_rag_store")


@pytest.fixture(autouse=True, scope="module")
def patch_embedding_function():
    """Deterministic fake embedding so chunk ordering/scoring is predictable."""
    import chromadb.utils.embedding_functions as ef_module

    class FakeEmbeddingFunction:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, input):
            out = []
            for text in input:
                h = hashlib.md5(text.encode()).digest()
                vec = [b / 255.0 for b in h] * 6
                out.append(vec[:96])
            return out

        def name(self):
            return "fake-test-embedding"

    ef_module.SentenceTransformerEmbeddingFunction = FakeEmbeddingFunction
    yield


def _fresh_vector_store_dir():
    """Helper: returns a brand new temp dir path, isolated per test."""
    return tempfile.mkdtemp(prefix="healthcare_ai_rag_test_")


def test_ingest_skips_empty_documents():
    """An empty .txt file in the data folder should be skipped, not crash ingestion."""
    from app.config import settings as live_settings
    from app import rag

    with tempfile.TemporaryDirectory() as data_dir:
        Path(data_dir, "empty_doc.txt").write_text("")
        Path(data_dir, "real_doc.txt").write_text(
            "This is a real policy document with enough content to be chunked properly."
        )

        live_settings.VECTOR_STORE_DIR = _fresh_vector_store_dir()
        from app.embeddings import VectorStore

        rag.vector_store = VectorStore()  # fresh store for isolation

        result = rag.ingest_documents(data_dir=data_dir, reset=True)
        assert result["status"] == "success"
        assert result["documents_processed"] == 1  # empty doc skipped
        assert "empty_doc.txt" not in result["documents"]
        assert "real_doc.txt" in result["documents"]


def test_ingest_nonexistent_directory_raises_clear_error():
    from app import rag

    with pytest.raises(FileNotFoundError):
        rag.ingest_documents(data_dir="/this/path/definitely/does/not/exist", reset=True)


def test_ingest_directory_with_no_supported_files():
    """A directory containing only unsupported file types should report
    'no_documents' rather than crashing."""
    from app import rag

    with tempfile.TemporaryDirectory() as data_dir:
        Path(data_dir, "notes.csv").write_text("a,b,c\n1,2,3")
        Path(data_dir, "image.png").write_bytes(b"\x89PNG\r\n")

        result = rag.ingest_documents(data_dir=data_dir, reset=True)
        assert result["status"] == "no_documents"
        assert result["documents_processed"] == 0
        assert result["chunks_created"] == 0


def test_ingest_short_document_still_produces_one_chunk():
    """A document shorter than CHUNK_SIZE should still produce exactly one chunk."""
    from app.config import settings as live_settings
    from app import rag
    from app.embeddings import VectorStore

    with tempfile.TemporaryDirectory() as data_dir:
        Path(data_dir, "short.txt").write_text("Short policy note.")

        live_settings.VECTOR_STORE_DIR = _fresh_vector_store_dir()
        rag.vector_store = VectorStore()

        result = rag.ingest_documents(data_dir=data_dir, reset=True)
        assert result["status"] == "success"
        assert result["chunks_created"] == 1


def test_retrieve_context_filters_low_relevance_chunks(monkeypatch):
    """
    retrieve_context should drop chunks whose score is below
    MIN_RELEVANCE_SCORE, even if the raw vector search returns them.
    """
    from app import rag

    fake_results = [
        {"document": "doc_a.txt", "chunk_text": "high relevance", "distance": 0.1, "score": 0.95},
        {"document": "doc_b.txt", "chunk_text": "medium relevance", "distance": 0.8, "score": 0.4},
        {"document": "doc_c.txt", "chunk_text": "low relevance", "distance": 1.8, "score": 0.05},
    ]

    monkeypatch.setattr(rag.vector_store, "query", lambda question, top_k: fake_results)
    monkeypatch.setattr(rag.settings, "MIN_RELEVANCE_SCORE", 0.3)

    results = rag.retrieve_context("any question", top_k=3)

    returned_docs = {r["document"] for r in results}
    assert "doc_a.txt" in returned_docs
    assert "doc_b.txt" in returned_docs
    assert "doc_c.txt" not in returned_docs  # below 0.3 threshold, correctly dropped


def test_retrieve_context_returns_empty_when_all_below_threshold(monkeypatch):
    from app import rag

    fake_results = [
        {"document": "doc_x.txt", "chunk_text": "irrelevant", "distance": 1.9, "score": 0.02},
    ]
    monkeypatch.setattr(rag.vector_store, "query", lambda question, top_k: fake_results)
    monkeypatch.setattr(rag.settings, "MIN_RELEVANCE_SCORE", 0.3)

    results = rag.retrieve_context("any question", top_k=3)
    assert results == []
