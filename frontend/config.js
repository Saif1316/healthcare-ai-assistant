// config.js
//
// Sets the backend API base URL used by the frontend.
// For local development (running index.html via `python -m http.server`),
// this defaults to the local FastAPI server.
//
// When running via Docker Compose, this file is auto-generated at container
// startup (see docker-entrypoint.sh) to point to the backend service name
// instead, so no manual edits are needed in that case.
window.HEALTHCARE_AI_API_BASE = "http://localhost:8000";
