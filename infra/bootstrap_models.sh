#!/usr/bin/env bash
# Load the two custom Ollama models needed by symex.
# Run after: docker compose -f infra/docker-compose.yml up -d
#
# Usage:  cd symex && bash infra/bootstrap_models.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

_wait_ready() {
  local container="$1"
  echo "  Waiting for $container ..."
  for i in $(seq 1 40); do
    if docker exec "$container" ollama list >/dev/null 2>&1; then
      echo "  $container is ready."
      return 0
    fi
    sleep 3
  done
  echo "ERROR: $container did not become ready. Check: docker compose ps" >&2
  exit 1
}

_load_model() {
  local container="$1"
  local model_name="$2"
  local modelfile="$3"
  local base_model="$4"

  echo ""
  echo "==> [$container] Pulling base model '$base_model' (skipped if already cached)..."
  docker exec "$container" ollama pull "$base_model"

  echo "==> [$container] Copying Modelfile..."
  docker cp "$modelfile" "$container:/tmp/Modelfile"

  echo "==> [$container] Creating $model_name ..."
  docker exec "$container" sh -c "cd /tmp && ollama create '$model_name' -f Modelfile"

  echo "==> [$container] Done. Installed models:"
  docker exec "$container" ollama list
}

_wait_ready "symex-explainer"
_wait_ready "symex-validator"

_load_model "symex-explainer" "llama3-explainer" \
  "$SCRIPT_DIR/llm/explainer/Modelfile" "llama3"

_load_model "symex-validator" "llama3-validator" \
  "$SCRIPT_DIR/llm/validator/Modelfile" "llama3"

echo ""
echo "All symex models ready."