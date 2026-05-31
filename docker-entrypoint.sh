#!/usr/bin/env bash
set -euo pipefail

echo "==> Starting Ollama server..."
ollama serve &
OLLAMA_PID=$!

# Wait for Ollama to be ready
echo "==> Waiting for Ollama to be ready..."
for i in $(seq 1 30); do
    if curl -sf http://localhost:11434/api/tags > /dev/null 2>&1; then
        echo "    Ollama is up after ${i}s"
        break
    fi
    sleep 1
done

echo "==> Pulling model: ${OLLAMA_MODEL:-llama3}"
ollama pull "${OLLAMA_MODEL:-llama3}"

echo "==> Running: $*"
exec "$@"
