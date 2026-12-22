#!/usr/bin/env bash
# Build the agent's knowledge artifacts. Author: A Taylor
#
# Builds the two artifacts that back the agent's tools:
#   1. The thermal scenario data store (TF-IDF vector index)
#   2. The XGBoost strategy classifier
#
# These power the agent's search_thermal_knowledge and classify_strategy tools.
# The physics simulator tool needs no artifact.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# Load environment variables if present (e.g. HF_DATASET, HF_DATASET_REVISION).
if [ -f .env ]; then
    set -a
    source .env
    set +a
    echo "Loaded .env"
fi

echo "=== Step 1: Build scenario data store ==="
python -m src.datastore --save_path results/thermal_datastore.pkl

echo "=== Step 2: Train strategy classifier ==="
python -m src.strategy_classifier --save_path results/strategy_classifier.pkl

echo "=== Done ==="
echo "Run the app:"
echo "  API:      uvicorn src.api:app --port 8500"
echo "  Web app:  cd app && npm install && npm run dev"
