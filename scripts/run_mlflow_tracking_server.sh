#!/usr/bin/env bash

# Exit immediately on error
set -euo pipefail

# Resolve script and mlruns directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
MLRUN_DIR="$(realpath "$PROJECT_ROOT/mlruns")"

# Optional: clear LD_LIBRARY_PATH to avoid conda libtinfo issues
# unset LD_LIBRARY_PATH

# Create directory if needed
mkdir -p "$MLRUN_DIR"

# Log start info
echo "Starting MLflow tracking server..."
echo "MLruns directory: $MLRUN_DIR"

# Start MLflow server
mlflow server \
  --host 0.0.0.0 \
  --port 8085 \
  --backend-store-uri file://$MLRUN_DIR \
  --default-artifact-root file://$MLRUN_DIR \
  --serve-artifacts