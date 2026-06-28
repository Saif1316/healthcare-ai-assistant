"""
embeddings.py

Handles:
- Loading a local sentence-transformers embedding model.
- Wrapping ChromaDB as the vector database for storing and querying chunk
  embeddings.
"""

import logging
import os
from typing import List, Dict, Any

import chromadb
from chromadb.utils import embedding_functions

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Thin wrapper around a persistent ChromaDB collection.

    ChromaDB was chosen over FAISS because it provides built-in, easy
    on-disk persistence (no need to hand-manage index serialization) and
    stores document metadata (source filename, chunk text) alongside the
    vectors, which simplifies returning source citations from /ask.
    """

    def __init__(self) -> None:
        logger.info(
            "Initializing ChromaDB client at '%s' with embedding model '%s'",
            settings.VECTOR_STORE_DIR,
            settings.EMBEDDING_MODEL,
        )

        os.makedirs(settings.VECTOR_STORE_DIR, exist_ok=True)

        # Local embedding function - runs entirely on-device via
        # sentence-transformers, so no document content is sent to any
        # external API during ingestion or retrieval embedding.
        self._embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.EMBEDDING_MODEL
        )

        self._client = chromadb.PersistentClient(
            path=settings.VECTOR_STORE_DIR,
            settings=chromadb.Settings(anonymized_telemetry=False),
        )

        self._collection = self._client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            "ChromaDB collection '%s' ready (currently %d chunks)",
            settings.COLLECTION_NAME,
            self._collection.count(),
        )

    def reset(self) -> None:
        """Delete all existing chunks in the collection. Used before a fresh ingest."""
        logger.info("Resetting vector store collection '%s'", settings.COLLECTION_NAME)
        existing_ids = self._collection.get()["ids"]
        if existing_ids:
            self._collection.delete(ids=existing_ids)
            logger.info("Deleted %d existing chunks", len(existing_ids))

    def add_chunks(
        self,
        ids: List[str],
        documents: List[str],
        metadatas: List[Dict[str, Any]],
    ) -> None:
        """Embed and store a batch of text chunks with their metadata."""
        if not documents:
            logger.warning("add_chunks called with no documents - nothing to add")
            return

        logger.info("Embedding and storing %d chunks", len(documents))
        self._collection.add(ids=ids, documents=documents, metadatas=metadatas)
        logger.info("Vector store now contains %d total chunks", self._collection.count())

    def query(self, question: str, top_k: int) -> List[Dict[str, Any]]:
        """
        Retrieve the top_k most relevant chunks for a question.

        Returns a list of dicts: {document, chunk_text, distance, score}
        sorted by relevance (best first). 'score' is a 0-1 similarity score
        derived from cosine distance (higher = more relevant).
        """
        count = self._collection.count()
        if count == 0:
            logger.warning("Query attempted but vector store is empty")
            return []

        effective_k = min(top_k, count)
        results = self._collection.query(
            query_texts=[question],
            n_results=effective_k,
        )

        retrieved = []
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        for doc_text, meta, distance in zip(documents, metadatas, distances):
            # Cosine distance ranges 0 (identical) to 2 (opposite).
            # Convert to an intuitive 0-1 similarity score.
            score = max(0.0, 1.0 - (distance / 2.0))
            retrieved.append(
                {
                    "document": meta.get("source", "unknown"),
                    "chunk_text": doc_text,
                    "distance": distance,
                    "score": round(score, 4),
                }
            )

        logger.info(
            "Retrieved %d chunks for query (top score: %.4f)",
            len(retrieved),
            retrieved[0]["score"] if retrieved else 0.0,
        )
        return retrieved

    def count(self) -> int:
        return self._collection.count()


# Singleton instance used across the app
vector_store = VectorStore()
