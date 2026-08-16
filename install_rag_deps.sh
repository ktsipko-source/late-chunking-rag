#!/usr/bin/env bash
# install_rag_deps.sh — one-time setup on Ubuntu (22.04+)
# Installs system packages, creates a .venv, and installs the Python deps.
# GPU: installs the CUDA 12.4 torch wheel when an NVIDIA GPU is visible,
# otherwise the CPU wheel (the pipeline works on CPU too, just slower).
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1/4  System packages (sudo) =="
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip curl unzip
# Optional OCR for images in docs/ (uncomment if you need it):
# sudo apt-get install -y tesseract-ocr

echo "== 2/4  Python virtual environment (.venv) =="
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

echo "== 3/4  PyTorch =="
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    echo "   NVIDIA GPU found — installing the CUDA 12.4 wheel."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
else
    echo "   No NVIDIA GPU — installing the CPU wheel."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

echo "== 4/4  Project dependencies =="
pip install -r requirements.txt

echo
echo "Done. Next steps:"
echo "  ./install_llama_server.sh          # get the llama.cpp server binary"
echo "  ./run_model.sh /path/to/model.gguf # start the chat model"
echo "  ./run_split_docs.sh                # split documents in source_docs/"
echo "  ./run_rag_learn.sh                 # embed them"
echo "  ./run_rag_proxy.sh                 # answer in Copilot chat"
