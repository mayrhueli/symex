#!/usr/bin/env bash
# Create the two Ollama models from the Modelfiles. Run after the containers are up.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

create() {
  local container="$1" role="$2" model="$3"
  docker exec "$container" ollama pull llama3
  docker cp "$DIR/llm/$role/Modelfile" "$container:/tmp/Modelfile"
  docker exec "$container" ollama create "$model" -f /tmp/Modelfile
}

create symex-explainer explainer llama3-explainer
create symex-validator validator llama3-validator