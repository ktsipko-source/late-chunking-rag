#!/usr/bin/env bash
# run_model.sh — start llama-server with RAG-friendly defaults (Linux)
#   ./run_model.sh /path/to/model.gguf [context-size] [extra llama-server args...]
# Defaults: 32768 context, q4_0 KV cache, flash attention, --jinja, port 8080.
# Raise the context if your VRAM allows (the pipeline reads it live either way).
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${1:?usage: ./run_model.sh /path/to/model.gguf [context-size] [extra args...]}"
CTX="${2:-32768}"
shift $(( $# >= 2 ? 2 : 1 ))

SERVER="./llama-cpp/llama-server"
command -v llama-server >/dev/null 2>&1 && [ ! -x "$SERVER" ] && SERVER="llama-server"
[ -x "$SERVER" ] || [ "$SERVER" = "llama-server" ] || {
    echo "llama-server not found — run ./install_llama_server.sh first." >&2; exit 1; }

exec "$SERVER" \
    -m "$MODEL" \
    --n-gpu-layers 99 \
    --ctx-size "$CTX" \
    --parallel 1 \
    --flash-attn on \
    --cache-type-k q4_0 \
    --cache-type-v q4_0 \
    --n-predict -1 \
    --cache-reuse 256 \
    --defrag-thold 0.05 \
    --temp 0.2 \
    --top-k 20 \
    --top-p 0.90 \
    --host 0.0.0.0 \
    --port 8080 \
    --jinja \
    "$@"
