"""
config.py

Centralized configuration for the Healthcare AI Assistant.

All configurable values are read from environment variables (via a .env file),
so there are no hardcoded secrets or environment-specific values in the code
itself, per the assignment's non-functional requirements.
"""

import os
import logging
from dotenv import load_dotenv

# Load variables from a .env file into the process environment, if present.
load_dotenv()


class Settings:
    """
    Centralized application settings.

    Grouped by concern: LLM provider, embeddings, vector store, RAG behavior,
    and general app/logging settings.
    """

    # ---------------------------------------------------------------------
    # LLM Provider settings
    # ---------------------------------------------------------------------
    # Which LLM backend to use. Supported values: "groq", "ollama".
    # This abstraction lets the same codebase run against a fast cloud-hosted
    # open-source model (Groq) or a fully local/on-prem model (Ollama) by
    # changing a single environment variable - no code changes required.
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "groq").lower()

    # Groq settings (used when LLM_PROVIDER=groq)
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Ollama settings (used when LLM_PROVIDER=ollama)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "mistral")

    # Shared LLM generation settings
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "500"))

    # ---------------------------------------------------------------------
    # Embedding settings
    # ---------------------------------------------------------------------
    # Embeddings are generated locally via sentence-transformers so that
    # ingestion does not depend on any external API (works fully offline,
    # and keeps document content from being sent to a third party).
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    # ---------------------------------------------------------------------
    # Vector store settings (ChromaDB)
    # ---------------------------------------------------------------------
    VECTOR_STORE_DIR: str = os.getenv("VECTOR_STORE_DIR", "./vector_store")
    COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "healthcare_docs")

    # ---------------------------------------------------------------------
    # RAG / chunking settings
    # ---------------------------------------------------------------------
    DATA_DIR: str = os.getenv("DATA_DIR", "./data")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "75"))
    RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "3"))

    # Minimum similarity score for a retrieved chunk to be considered
    # relevant enough to use. Chunks below this are discarded, which is part
    # of how the assistant avoids hallucinating from weak/irrelevant context.
    MIN_RELEVANCE_SCORE: float = float(os.getenv("MIN_RELEVANCE_SCORE", "0.3"))

    # ---------------------------------------------------------------------
    # App / logging settings
    # ---------------------------------------------------------------------
    APP_NAME: str = os.getenv("APP_NAME", "Healthcare AI Assistant")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
    CORS_ORIGINS: list = os.getenv("CORS_ORIGINS", "*").split(",")


settings = Settings()


def configure_logging() -> None:
    """
    Configure root logging for the application.

    Called once at app startup (see main.py). Using a shared, consistent log
    format makes it easy to demonstrate "logging for important steps" during
    the offline presentation.
    """
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
