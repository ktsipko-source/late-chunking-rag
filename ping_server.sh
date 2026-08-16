#!/usr/bin/env bash
# ping_server.sh — Linux wrapper for ping_server.py (uses .venv when present)
set -euo pipefail
cd "$(dirname "$0")"
PY=./.venv/bin/python
if [ ! -x "$PY" ]; then
    PY="$(command -v python3 || command -v python)" || {
        echo "Python not found — run ./install_rag_deps.sh first." >&2; exit 1; }
fi
exec "$PY" -X utf8 ping_server.py "$@"
