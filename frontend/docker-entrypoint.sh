#!/bin/sh
# docker-entrypoint.sh
#
# Generates config.js at container startup using the API_BASE_URL
# environment variable, so the frontend knows where to reach the backend
# when running inside Docker (where "localhost" would otherwise incorrectly
# refer to the frontend container itself, not the backend container).

set -e

API_BASE_URL="${API_BASE_URL:-http://localhost:8000}"

echo "window.HEALTHCARE_AI_API_BASE = \"${API_BASE_URL}\";" > /usr/share/nginx/html/config.js

echo "Frontend configured to reach backend at: ${API_BASE_URL}"

# Hand off to the default nginx entrypoint/command
exec nginx -g 'daemon off;'
