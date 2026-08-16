"""
rag_learn.py  -  "Learn" your documents (embed them) on the GPU
================================================================
This is the LEARNING step of the pipeline. It reads everything in docs/
(plus anything declared in rag.json), turns it into context-aware vectors with
BAAI/bge-m3, and saves them to the shared vector cache. That cache is then used
by BOTH the Copilot-chat proxy (rag_proxy.py) and the terminal REPL (rag_run.py).

WHY A SEPARATE SCRIPT?
  - It needs **no llama-server** — you can (and should) run it with the chat
    model stopped, so bge-m3 has the whole GPU to itself = fastest embedding,
    zero risk of running out of VRAM.
  - Unlike rag_proxy.py (which forces the embedder onto the CPU so it never
    competes with the running model), rag_learn.py uses **CUDA by default**.

WHEN TO USE IT
  - Optional for a few small files — the proxy embeds those automatically on CPU.
  - Worth it for a BIG document or MANY files at once: embedding on the GPU here
    is much faster, and it means your first Copilot question won't stall while
    the proxy embeds on CPU.

TYPICAL WORKFLOW
  1. (optional) stop the chat model so the GPU is free
  2. python rag_learn.py            # embeds docs/ on the GPU, saves cache, exits
  3. start a model (run-*.bat, Linux: ./run_model.sh)
  4. start run_rag_proxy.bat (Linux: ./run_rag_proxy.sh)   # loads the cache, answers in Copilot chat

Usage:
    python rag_learn.py
    python rag_learn.py --docs-dir "C:/path/to/folder"
    python rag_learn.py --ingest "C:/path/file.pdf" --ingest "C:/path/file2.md"
    python rag_learn.py --cpu        # force CPU (e.g. no GPU / GPU busy)
"""

import argparse
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# CLI (parsed before heavy imports so --help is instant)
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Learn (embed) documents into the shared vector cache — no server needed.")
parser.add_argument("--config",   metavar="PATH", default=None,
                    help="Path to rag.json (default: ./rag.json)")
parser.add_argument("--docs-dir", metavar="DIR", default=None,
                    help="Also embed all supported files from this folder")
parser.add_argument("--ingest",   metavar="PATH", action="append", default=[],
                    help="Embed extra file(s) outside docs/ (can be repeated)")
parser.add_argument("--cpu", action="store_true",
                    help="Force the embedder onto the CPU (default: GPU/CUDA if available)")
args = parser.parse_args()

# Force CPU BEFORE torch is imported, if requested.
if args.cpu:
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # "-1" hides all GPUs

print("Loading the embedding model …", flush=True)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from late_chunking_rag import (
    LateChunkingRAGPipeline, RagConfig, CONFIG_PATH, DocumentLoader,
    cache_path_for,
)

# ---------------------------------------------------------------------------
# Config + pipeline (loads the embedder — on GPU by default, CPU if --cpu)
# ---------------------------------------------------------------------------
config_path = Path(args.config) if args.config else CONFIG_PATH
config = RagConfig.load(config_path)

print("=" * 64)
print("  LEARNING — embedding your documents into the vector cache")
print("  (no chat model needed; fastest with the model stopped)")
print("=" * 64)

rag = LateChunkingRAGPipeline(config)

# ---------------------------------------------------------------------------
# Shared vector cache — cache_path_for() is the single path implementation
# used by rag_run.py and rag_proxy.py too, so all three share one cache file.
# ---------------------------------------------------------------------------
CACHE_FILE = cache_path_for(config)

# 1. Restore whatever is already learned, so we only embed new/changed files.
if rag.store.load_cache(CACHE_FILE, quiet=True):
    for c in rag.store._chunks:
        if c.source_path and c.source_mtime:
            rag._ingested_docs[c.source_path] = c.source_mtime
    print(f"[Cache] Loaded {len(rag.store._chunks)} existing chunk(s) from {CACHE_FILE.name}")

t0 = time.monotonic()

# 2. Embed new/changed files declared in rag.json (docs_dir + doc_paths + glob).
new_files = rag.ingest_configured_docs()

# 3. Extra files passed on the CLI.
for path_str in args.ingest:
    p = Path(path_str)
    if not p.exists():
        print(f"[Warning] Not found, skipping: {p}")
        continue
    if not DocumentLoader.is_supported(p):
        print(f"[Warning] Unsupported type, skipping: {p.suffix}")
        continue
    if str(p) not in rag._ingested_docs:
        print(f"[Learn] {p.name} …")
        rag.ingest_file(p)
        new_files += 1

# 4. Extra directory passed on the CLI.
if args.docs_dir:
    new_files += rag.ingest_dir(Path(args.docs_dir))

# 5. Drop chunks for files removed from disk.
pruned = rag.prune_missing()
for name in pruned:
    print(f"[Docs] Removed (file no longer on disk): {name}")

# ---------------------------------------------------------------------------
# Persist
# ---------------------------------------------------------------------------
if new_files or pruned:
    if rag.store._chunks:
        rag.store.save_cache(CACHE_FILE, quiet=True)
        print(f"[Cache] Saved {len(rag.store._chunks)} chunk(s) → {CACHE_FILE.name}")
    elif CACHE_FILE.exists():
        CACHE_FILE.unlink()
        print(f"[Cache] Store empty — removed {CACHE_FILE.name}")
else:
    print("[Cache] Nothing new to learn — everything already up to date.")

dt = time.monotonic() - t0
device = "CPU" if args.cpu else f"{rag.embedder.device.upper()}"
print("=" * 64)
print(f"  DONE — {len(rag.store._chunks)} chunk(s) from "
      f"{len(rag._ingested_docs)} document(s)  |  {new_files} embedded this run  "
      f"|  {dt:.1f}s on {device}")
print(f"  Cache: {CACHE_FILE.name}")
print("  Next: start a model (run-*.bat / ./run_model.sh), "
      "then the proxy (run_rag_proxy.bat / ./run_rag_proxy.sh), then ask in Copilot.")
print("=" * 64)
