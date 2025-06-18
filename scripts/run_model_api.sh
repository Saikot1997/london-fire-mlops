#!/bin/bash

# Ensure we're in the project root
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# Launch FastAPI app via uvicorn
# uvicorn src.models.model_api:app --host 0.0.0.0 --port 8000 --reload
uvicorn src.models.backend_api:app --host 0.0.0.0 --port 8000 --reload
