#!/usr/bin/env bash
# run_split_docs.sh — Linux wrapper for split_docs.py (uses .venv when present)
set -euo pipefail
cd "$(dirname "$0")"
PY=./.venv/bin/python
if [ ! -x "$PY" ]; then
    PY="$(command -v python3 || command -v python)" || {
        echo "Python not found — run ./install_rag_deps.sh first." >&2; exit 1; }
fi
exec "$PY" -X utf8 split_docs.py "$@"
