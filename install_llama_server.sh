#!/usr/bin/env bash
# install_llama_server.sh — get a llama.cpp server for Ubuntu into ./llama-cpp/.
#   ./install_llama_server.sh                # download the latest prebuilt
#   ./install_llama_server.sh --build-cuda   # build from source with CUDA
# The prebuilt picker takes a CUDA build when an NVIDIA GPU is visible and one
# is published; otherwise the CPU or Vulkan build. Note: recent llama.cpp
# releases ship Ubuntu binaries as .tar.gz and include NO CUDA Ubuntu build —
# GPU users should run --build-cuda for full speed.
set -euo pipefail
cd "$(dirname "$0")"

# Optional: --build-cuda = build llama-server from source with CUDA support
# instead of downloading a prebuilt (llama.cpp publishes no CUDA Ubuntu
# binary). Needs an NVIDIA GPU and ~10 minutes.
if [ "${1:-}" = "--build-cuda" ]; then
    echo "Building llama-server from source with CUDA (5-10 minutes) ..."
    sudo apt-get update
    sudo apt-get install -y cmake build-essential git nvidia-cuda-toolkit
    [ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp
    cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
    # Each parallel nvcc job needs 2+ GB RAM — unlimited -j gets the compiler
    # OOM-killed on small machines (seen on a 15 GB WSL VM). Cap jobs there.
    MEM_GB=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo)
    JOBS=$(nproc)
    if [ "$MEM_GB" -lt 16 ] && [ "$JOBS" -gt 4 ]; then JOBS=4; fi
    echo "Building with $JOBS parallel jobs (${MEM_GB} GB RAM) ..."
    cmake --build llama.cpp/build --config Release -j "$JOBS" --target llama-server
    # The binary must sit next to ITS OWN shared libraries — replace the
    # whole folder (a lone cp keeps the old CPU libggml*.so in use).
    rm -rf llama-cpp
    mkdir llama-cpp
    cp llama.cpp/build/bin/* llama-cpp/
    echo "Installed: ./llama-cpp/llama-server  ($(./llama-cpp/llama-server --version 2>&1 | head -1))"
    echo "Next: ./run_model.sh /path/to/model.gguf"
    exit 0
fi

API="https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
echo "Querying the latest llama.cpp release ..."
JSON="$(curl -s "$API")"
TAG="$(printf '%s' "$JSON" | grep -oP '"tag_name":\s*"\K[^"]+' | head -1)"
echo "Latest release: $TAG"

pick_asset() {
    printf '%s' "$JSON" | grep -oP '"browser_download_url":\s*"\K[^"]+' | grep -m1 -E "$1" || true
}

GPU_PRESENT=false
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1 && GPU_PRESENT=true

URL=""
if $GPU_PRESENT; then
    URL="$(pick_asset 'bin-ubuntu.*cuda.*x64\.(zip|tar\.gz)')"
    [ -n "$URL" ] || echo "No prebuilt CUDA Ubuntu binary in this release — installing the CPU build."
fi
[ -n "$URL" ] || URL="$(pick_asset 'bin-ubuntu-x64\.(zip|tar\.gz)')"
[ -n "$URL" ] || URL="$(pick_asset 'bin-ubuntu.*vulkan.*x64\.(zip|tar\.gz)')"

if [ -z "$URL" ]; then
    cat <<'EOF'
No prebuilt Ubuntu binary found. Build from source instead (5-10 minutes):
    sudo apt-get install -y cmake build-essential
    git clone https://github.com/ggml-org/llama.cpp
    cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON   # drop -DGGML_CUDA=ON for CPU
    cmake --build llama.cpp/build --config Release -j
    # binary: llama.cpp/build/bin/llama-server
EOF
    exit 1
fi

echo "Downloading: $URL"
TMP="$(mktemp -d)"
curl -sL -o "$TMP/llama-asset" "$URL"
rm -rf llama-cpp
mkdir -p llama-cpp
case "$URL" in
    *.zip)    unzip -q "$TMP/llama-asset" -d llama-cpp ;;
    *.tar.gz) tar -xzf "$TMP/llama-asset" -C llama-cpp ;;
    *)        echo "ERROR: unknown archive type: $URL" >&2; rm -rf "$TMP"; exit 1 ;;
esac
rm -rf "$TMP"

BIN="$(find llama-cpp -name llama-server -type f | head -1)"
if [ -z "$BIN" ]; then
    echo "ERROR: llama-server not found inside the archive." >&2
    exit 1
fi
chmod +x "$BIN"
ln -sf "$(realpath --relative-to=llama-cpp "$BIN")" llama-cpp/llama-server
echo "Installed: ./llama-cpp/llama-server  ($("$BIN" --version 2>&1 | head -1))"
if $GPU_PRESENT && ! printf '%s' "$URL" | grep -q cuda; then
    cat <<'EOF'
NOTE: this is a CPU (or Vulkan) build. For full CUDA speed on your GPU,
build from source instead (one command, 5-10 minutes):
    ./install_llama_server.sh --build-cuda
EOF
fi
echo "Next: ./run_model.sh /path/to/model.gguf"
