"""
main.py

FastAPI application entry point.

Exposes the three endpoints required by the assignment:
- POST /ingest  : (re)build the vector store from documents in /data
- POST /ask     : ask a question, answered via the agent/RAG pipeline
- GET  /health  : basic health check

Run with:
    uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional

from app.config import settings, configure_logging
from app import rag
from app import agent
from app.embeddings import vector_store

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.APP_NAME,
    description=(
        "A Retrieval-Augmented Generation (RAG) based healthcare AI assistant. "
        "Answers questions strictly from an ingested set of synthetic healthcare "
        "policy documents, with source citations and a basic agentic workflow "
        "for appointment-related queries."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class IngestRequest(BaseModel):
    data_dir: Optional[str] = Field(
        default=None,
        description="Optional override for the documents folder. Defaults to DATA_DIR in .env.",
    )
    reset: bool = Field(
        default=True,
        description="If true, clears the existing vector store before ingesting.",
    )


class IngestResponse(BaseModel):
    status: str
    documents_processed: int
    chunks_created: int
    documents: Optional[List[str]] = None
    duration_seconds: float


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's healthcare-related question.")


class SourceItem(BaseModel):
    document: str
    chunk: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    confidence: str
    route: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    llm_provider: str
    vector_store_chunks: int


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    """Basic health check, also reports current vector store size and active LLM provider."""
    logger.info("Health check requested")
    try:
        chunk_count = vector_store.count()
    except Exception:
        logger.exception("Failed to read vector store count during health check")
        chunk_count = -1

    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        llm_provider=settings.LLM_PROVIDER,
        vector_store_chunks=chunk_count,
    )


@app.post("/ingest", response_model=IngestResponse, tags=["Knowledge Base"])
def ingest(request: IngestRequest = IngestRequest()):
    """
    Ingest documents from the data folder: load -> chunk -> embed -> store
    in the vector database. Safe to call multiple times; by default it
    resets the existing collection first to avoid duplicate chunks.
    """
    start = time.time()
    logger.info("Ingest endpoint called (data_dir=%s, reset=%s)", request.data_dir, request.reset)

    try:
        result = rag.ingest_documents(data_dir=request.data_dir, reset=request.reset)
    except FileNotFoundError as e:
        logger.error("Ingestion failed: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected error during ingestion")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    duration = round(time.time() - start, 2)
    logger.info("Ingestion finished in %.2fs: %s", duration, result)

    return IngestResponse(
        status=result["status"],
        documents_processed=result["documents_processed"],
        chunks_created=result["chunks_created"],
        documents=result.get("documents"),
        duration_seconds=duration,
    )


@app.post("/ask", response_model=AskResponse, tags=["Question Answering"])
def ask(request: AskRequest):
    """
    Ask a healthcare question. Routed via the agent: appointment-related
    questions go to a mock scheduling tool; everything else goes through
    the RAG pipeline and is answered strictly from ingested documents.
    """
    question = request.question.strip()
    logger.info("Received question: '%s'", question)

    if vector_store.count() == 0:
        logger.warning("Vector store is empty - documents may not have been ingested yet")

    try:
        result = agent.route_question(question)
    except Exception as e:
        logger.exception("Unexpected error while answering question")
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {e}")

    logger.info(
        "Answered question via route='%s' confidence='%s' (%d sources)",
        result["route"],
        result["confidence"],
        len(result["sources"]),
    )

    return AskResponse(
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
        confidence=result["confidence"],
        route=result["route"],
    )


@app.get("/", tags=["System"])
def root():
    """Friendly root endpoint pointing to interactive API docs."""
    return {
        "message": f"{settings.APP_NAME} API is running. Visit /docs for interactive API documentation.",
    }
