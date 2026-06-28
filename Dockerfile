
# Dockerfile - Healthcare AI Assistant Backend
#
# Builds a container image for the FastAPI RAG backend. Uses a slim Python
# base image and installs only what's needed to run the API (CPU-only
# Torch/sentence-transformers, no GPU dependencies, to keep the image
# reasonably sized for a hackathon-scale prototype).
 
FROM python:3.11-slim
 
# Prevent Python from writing .pyc files and buffering stdout/stderr,
# which makes container logs show up immediately (important for the
# logging requirement and for live debugging during the demo).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
 
WORKDIR /app
 
# Install system dependencies required by some packages (e.g. chromadb's
# sqlite usage benefits from build-essential being present on slim images).
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*
 
# Install Python dependencies first (separate layer) so that code changes
# don't force a full reinstall of dependencies on every rebuild.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
 
# Copy application code and data
COPY app/ ./app/
COPY data/ ./data/
 
# Vector store is mounted as a volume in docker-compose for persistence,
# but create the directory here too so standalone `docker run` still works.
RUN mkdir -p /app/vector_store
 
EXPOSE 8000
 
# Basic container-level health check, hitting our own /health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1
 
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]