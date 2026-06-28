"""
rag.py

Core Retrieval-Augmented Generation logic:
- Document ingestion: read files from /data, split into chunks, store in
  the vector database.
- Retrieval: given a question, fetch the most relevant chunks.

Chunking strategy: RecursiveCharacterTextSplitter (LangChain).
This splits on paragraph breaks first, then sentences, then words - only
falling back to a hard character cut if a single paragraph is still too
long. This keeps each chunk as one coherent idea (e.g. one FAQ answer, one
numbered policy section) rather than cutting mid-sentence, which improves
retrieval relevance and makes citations more readable.
"""

import logging
import os
import uuid
from pathlib import Path
from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings
from app.embeddings import vector_store

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md"}


def _load_documents(data_dir: str) -> List[Dict[str, str]]:
    """Read all supported text documents from the data directory."""
    data_path = Path(data_dir)
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    documents = []
    for file_path in sorted(data_path.iterdir()):
        if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            text = file_path.read_text(encoding="utf-8").strip()
            if text:
                documents.append({"source": file_path.name, "text": text})
                logger.info("Loaded document '%s' (%d characters)", file_path.name, len(text))
            else:
                logger.warning("Skipped empty document '%s'", file_path.name)

    if not documents:
        logger.warning("No supported documents (.txt/.md) found in '%s'", data_dir)

    return documents


def ingest_documents(data_dir: str = None, reset: bool = True) -> Dict[str, Any]:
    """
    Full ingestion pipeline: load -> chunk -> embed -> store.

    Args:
        data_dir: folder to read documents from. Defaults to settings.DATA_DIR.
        reset: if True, clears existing vector store contents before
               ingesting (avoids duplicate chunks on repeated ingestion).

    Returns a summary dict suitable for returning from the /ingest API endpoint.
    """
    data_dir = data_dir or settings.DATA_DIR
    logger.info("Starting document ingestion from '%s'", data_dir)

    documents = _load_documents(data_dir)
    if not documents:
        return {
            "status": "no_documents",
            "documents_processed": 0,
            "chunks_created": 0,
        }

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    if reset:
        vector_store.reset()

    all_ids: List[str] = []
    all_texts: List[str] = []
    all_metadatas: List[Dict[str, Any]] = []

    for doc in documents:
        chunks = splitter.split_text(doc["text"])
        logger.info("Document '%s' split into %d chunks", doc["source"], len(chunks))

        for idx, chunk_text in enumerate(chunks):
            chunk_id = f"{doc['source']}::chunk_{idx}::{uuid.uuid4().hex[:8]}"
            all_ids.append(chunk_id)
            all_texts.append(chunk_text)
            all_metadatas.append(
                {
                    "source": doc["source"],
                    "chunk_index": idx,
                }
            )

    vector_store.add_chunks(ids=all_ids, documents=all_texts, metadatas=all_metadatas)

    summary = {
        "status": "success",
        "documents_processed": len(documents),
        "chunks_created": len(all_texts),
        "documents": [d["source"] for d in documents],
    }
    logger.info("Ingestion complete: %s", summary)
    return summary


def retrieve_context(question: str, top_k: int = None) -> List[Dict[str, Any]]:
    """
    Retrieve relevant chunks for a question, filtered by minimum relevance
    score. Returning an empty list signals "nothing relevant found", which
    rag.py callers use to trigger the documented fallback response instead
    of guessing.
    """
    top_k = top_k or settings.RETRIEVAL_TOP_K
    raw_results = vector_store.query(question, top_k=top_k)

    relevant = [r for r in raw_results if r["score"] >= settings.MIN_RELEVANCE_SCORE]

    if not relevant:
        logger.info(
            "No chunks met minimum relevance score (%.2f) for question: '%s'",
            settings.MIN_RELEVANCE_SCORE,
            question,
        )
    else:
        logger.info(
            "%d/%d retrieved chunks passed relevance threshold for: '%s'",
            len(relevant),
            len(raw_results),
            question,
        )

    return relevant
