"""
rag_run.py  -  Interactive RAG query loop
==========================================
Connects to whatever llama-server is running (per rag.json), ingests the
documents declared in rag.json, then enters a REPL-style query loop.

The pipeline is model-agnostic: start ANY run-*.bat / ./run_model.sh (or any llama-server),
then run this. The model is discovered live from the server itself — no model
list is parsed or hard-coded.

Usage:  python rag_run.py
        python rag_run.py --config "C:/path/to/rag.json"
        python rag_run.py --ingest "C:/path/to/file.md"
        python rag_run.py --docs-dir "C:/path/to/folder"
        python rag_run.py --port 8081 --top-k 5
"""

import argparse
import sys
import textwrap
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Parse CLI args BEFORE the heavy imports so --help is instant
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Late Chunking RAG - interactive query loop")
parser.add_argument("--config",    metavar="PATH", default=None,
                    help="Path to rag.json (default: ./rag.json)")
parser.add_argument("--ingest",    metavar="PATH", action="append", default=[],
                    help="Extra file(s) to ingest (can be repeated)")
parser.add_argument("--host",      default=None,
                    help="Override server host (default: from rag.json)")
parser.add_argument("--port",      type=int, default=None,
                    help="Override server port (default: from rag.json)")
parser.add_argument("--top-k",     type=int, default=None,
                    help="Number of chunks to retrieve (default: from rag.json)")
parser.add_argument("--gran",      choices=["sentence", "paragraph"], default=None,
                    help="Chunking granularity (default: from rag.json)")
parser.add_argument("--docs-dir",  metavar="DIR", default=None,
                    help="Ingest all supported files from DIR at startup")
parser.add_argument("--embed-model", metavar="ID_OR_PATH", default=None,
                    help="Override embedding model: a HF id OR a local folder path")
parser.add_argument("--embed-path", metavar="DIR", default=None,
                    help="Local folder of the embedding model (implies offline)")
parser.add_argument("--offline", action="store_true",
                    help="Load the embedding model from local/cache only (no network)")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Now do the heavy imports
# ---------------------------------------------------------------------------
print("Loading RAG pipeline...", flush=True)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from late_chunking_rag import (
    LateChunkingRAGPipeline, RagConfig, CONFIG_PATH, DocumentLoader,
    cache_path_for,
)

# ---------------------------------------------------------------------------
# Load config (rag.json) and apply CLI overrides
# ---------------------------------------------------------------------------
config_path = Path(args.config) if args.config else CONFIG_PATH
config = RagConfig.load(config_path)

if args.host:
    config.host = args.host
if args.port:
    config.port = args.port
if args.top_k is not None:
    config.top_k = args.top_k
if args.gran:
    config.chunk_granularity = args.gran
if args.embed_model:
    config.embed_model = args.embed_model
if args.embed_path:
    config.embed_model_path = args.embed_path
if args.offline:
    config.embed_local_only = True

_offline = "  (offline)" if config.embed_offline() else ""
print(f"[Config] {config_path.name}  |  embed={config.embed_source()}{_offline}  "
      f"|  server={config.host}:{config.port}  |  top-k={config.top_k}")

# ---------------------------------------------------------------------------
# Build pipeline (loads the embedding model)
# ---------------------------------------------------------------------------
rag = LateChunkingRAGPipeline(config)

# ---------------------------------------------------------------------------
# Connect to the running model (discovered live - any model works)
# ---------------------------------------------------------------------------
print()
if not rag.connect():
    print(f"[Error] No llama-server responding on {config.host}:{config.port}"
          + (f" or fallbacks {config.fallback_ports}" if config.fallback_ports else ""))
    print("        Start a model (any run-*.bat / ./run_model.sh), then re-run.")
    sys.exit(1)

cfg = rag.llm_client.cfg
print(f"\n[Connected]  {cfg.display_name}")
print(f"             {cfg.base_url}  |  ctx={cfg.ctx_size:,}"
      + (f"  |  {cfg.quantization}" if cfg.quantization else ""))
if cfg.multimodal:
    print(f"             Multimodal: vision enabled")

# ---------------------------------------------------------------------------
# Vector cache  -  persists embeddings between sessions
# File: RAG_project/vector_cache_<embed-model>.npz
# Keyed by the EMBEDDING model (not the chat LLM): the same cache is reusable
# across every chat model, since retrieval only depends on the embedder.
# ---------------------------------------------------------------------------
# Shared cache path — same implementation as rag_learn.py / rag_proxy.py.
CACHE_FILE = cache_path_for(config)

def _save_cache() -> None:
    """
    Persist the store as one clean line — or, if the store is now empty
    (e.g. every doc was deleted), remove the stale cache file so it doesn't
    reload on next start.
    """
    if rag.store._chunks:
        rag.store.save_cache(CACHE_FILE, quiet=True)
        print(f"[Cache] Saved {len(rag.store._chunks)} chunks → {CACHE_FILE.name}")
    elif CACHE_FILE.exists():
        CACHE_FILE.unlink()
        print(f"[Cache] Store empty — removed {CACHE_FILE.name}")

# ---------------------------------------------------------------------------
# Ingest documents — fully automatic
#   1. Load the cache first (instant; no GPU work).
#   2. Then scan everything declared in rag.json. Thanks to mtime tracking,
#      only NEW or CHANGED files are embedded; cached ones are skipped.
# This is the whole "drop files in docs/ and they just appear" flow — you
# never type an ingest command.
# ---------------------------------------------------------------------------

# 1. Restore the cache
if rag.store.load_cache(CACHE_FILE, quiet=True):
    for c in rag.store._chunks:
        if c.source_path and c.source_mtime:
            rag._ingested_docs[c.source_path] = c.source_mtime
    if rag.store._chunks:
        print(f"[Cache] Restored {len(rag.store._chunks)} chunks from {CACHE_FILE.name}")

# 2. Pick up new/changed files from rag.json (docs_dir + doc_paths + doc_glob)
new_files = rag.ingest_configured_docs()

# 3. Extra files passed on CLI (optional convenience, not required)
for path_str in args.ingest:
    p = Path(path_str)
    if not p.exists():
        print(f"[Warning] File not found, skipping: {p}")
        continue
    if str(p) not in rag._ingested_docs:
        print(f"[Ingest] {p.name} ...")
        rag.ingest_file(p)
        new_files += 1

# 4. --docs-dir flag: ingest an additional directory (optional)
if args.docs_dir:
    new_files += rag.ingest_dir(Path(args.docs_dir))

# 5. Drop chunks for files that were deleted/moved off disk
pruned = rag.prune_missing()
for name in pruned:
    print(f"[Docs] Removed (file no longer on disk): {name}")

# Persist if anything changed since the cache was written
if new_files or pruned:
    _save_cache()

# ---------------------------------------------------------------------------
# Query REPL
# ---------------------------------------------------------------------------
total_chunks = len(rag.store._chunks)
n_docs = len(rag._ingested_docs)
print()
print("=" * 64)
if total_chunks:
    print(f"   ✓  YOUR docs/ FOLDER IS LOADED AND READY — just ask.")
    print(f"      {n_docs} document(s) · {total_chunks} chunks ready to search.")
else:
    print(f"   ✓  IT'S RUNNING — drop files into docs/ and ask away.")
    print(f"      (docs/ is empty right now — add files anytime, no restart.)")
print("=" * 64)
print("  New/changed files in docs/ load automatically — no commands needed.")
print("  Optional:  top-k <n>  |  model  |  store  |  clear  |  exit  |  help")
print("=" * 64)

def _wrap(text: str, width: int = 76, indent: str = "  ") -> str:
    lines = []
    for para in text.split("\n"):
        if para.strip() == "":
            lines.append("")
        else:
            lines.extend(textwrap.wrap(para, width=width, initial_indent=indent,
                                       subsequent_indent=indent))
    return "\n".join(lines)

while True:
    try:
        raw = input("\n> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n[Bye]")
        _save_cache()
        break

    if not raw:
        continue

    # Snapshot store size so we can autosave after any ingestion command
    _store_size_before = len(rag.store._chunks)

    # ---- built-in commands ------------------------------------------------
    lower = raw.lower()

    if lower in ("exit", "quit", "q"):
        _save_cache()
        print("[Bye]")
        break

    if lower == "clear":
        rag.store._chunks.clear()
        rag._ingested_docs.clear()
        if CACHE_FILE.exists():
            CACHE_FILE.unlink()
            print("[Store + cache cleared]")
        else:
            print("[Store cleared]")
        continue

    if lower.startswith("top-k "):
        try:
            rag.top_k = int(lower.split()[1])
            print(f"[top-k set to {rag.top_k}]")
        except (IndexError, ValueError):
            print("[Usage] top-k <integer>")
        continue

    if lower.startswith("ingest "):
        path_arg = raw[7:].strip().strip('"').strip("'")
        p = Path(path_arg)
        if not p.exists():
            print(f"[Error] Path not found: {p}")
        elif p.is_dir():
            t0 = time.monotonic()
            n = rag.ingest_dir(p)
            print(f"[Done] {n} file(s) ingested  ({time.monotonic()-t0:.1f}s)")
        elif not DocumentLoader.is_supported(p):
            print(f"[Error] Unsupported file type: {p.suffix}")
            print(f"        Supported: {', '.join(sorted(DocumentLoader.SUPPORTED))}")
        elif str(p) in rag._ingested_docs:
            print(f"[Skip] Already ingested: {p.name}")
        else:
            print(f"[Ingesting] {p.name} ...")
            t0 = time.monotonic()
            rag.ingest_file(p)
            dt = time.monotonic() - t0
            print(f"[Done] {len(rag.store._chunks)} total chunks  ({dt:.1f}s)")
        if len(rag.store._chunks) > _store_size_before:
            _save_cache()
        continue

    if lower.startswith("docs"):
        # docs           -> ingest everything declared in rag.json
        # docs <path>    -> ingest from the specified directory
        parts = raw.split(None, 1)
        t0 = time.monotonic()
        if len(parts) > 1:
            target = Path(parts[1].strip('"').strip("'"))
            n = rag.ingest_dir(target)
        else:
            rag.ingest_configured_docs()
            n = "configured"
        print(f"[Done] {n} ingested  |  {len(rag.store._chunks)} total chunks  "
              f"({time.monotonic()-t0:.1f}s)")
        if len(rag.store._chunks) > _store_size_before:
            _save_cache()
        continue

    if lower in ("chunks", "store"):
        print(f"[Store] {len(rag.store._chunks)} chunks from:")
        for d in sorted(rag._ingested_docs):
            print(f"  {d}")
        print(f"  Cache file: {CACHE_FILE}  exists={CACHE_FILE.exists()}")
        continue

    if lower.startswith("image ") or lower == "image":
        # Send an image directly to the multimodal LLM (bypasses RAG / embedding).
        # Requires a multimodal model loaded in llama-server.
        # Usage:
        #   > image C:\path\to\photo.jpg
        #   > image C:\path\to\photo.jpg  What does this diagram show?
        import base64, mimetypes
        parts      = raw.split(None, 2)
        img_path   = Path(parts[1].strip('"').strip("'")) if len(parts) > 1 else None
        question   = parts[2] if len(parts) > 2 else "Describe this image in detail."

        if img_path is None or not img_path.exists():
            print("[image] Usage:  image <path>  [optional question]")
            continue
        if img_path.suffix.lower() not in DocumentLoader.IMAGE_EXTENSIONS:
            print(f"[image] Not a supported image type: {img_path.suffix}")
            continue
        if not rag.llm_client.cfg.multimodal:
            print("[image] The running model has no vision support.")
            print("        Start a multimodal model (one with --mmproj) instead.")
            continue

        mime  = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"
        b64   = base64.b64encode(img_path.read_bytes()).decode()
        data_url = f"data:{mime};base64,{b64}"

        payload = {
            "model": rag.llm_client.cfg.model_id,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text",      "text": question},
                ],
            }],
            "max_tokens": 512,
            "temperature": rag.llm_client.cfg.temp,
        }
        print(f"[image] Sending {img_path.name} to multimodal model …")
        t0 = time.monotonic()
        try:
            import requests as _req
            r = _req.post(
                rag.llm_client.cfg.chat_url,
                json=payload,
                timeout=config.llm_timeout_s,
                headers={"Content-Type": "application/json"},
            )
            r.raise_for_status()
            answer = r.json()["choices"][0]["message"]["content"].strip()
            print(f"\n{_wrap(answer)}")
            print(f"\n  ({time.monotonic()-t0:.1f}s | direct multimodal, no RAG retrieval)")
        except Exception as exc:
            print(f"[image] Error: {exc}")
        continue

    if lower in ("model", "info"):
        rag.refresh_connection()   # show the model that is live right now
        c = rag.llm_client.cfg
        # Effective sampling = rag.json override if set, else the server default
        eff = lambda override, default: default if override is None else override
        e_temp = eff(config.gen_temperature, c.temp)
        e_topk = eff(config.gen_top_k,       c.top_k)
        e_topp = eff(config.gen_top_p,       c.top_p)
        src = lambda override: "rag.json" if override is not None else "server"
        print(f"  Model    : {c.display_name}")
        print(f"  URL      : {c.base_url}")
        print(f"  Ctx      : {c.ctx_size:,} tokens")
        if c.quantization:
            print(f"  Quant    : {c.quantization}")
        print(f"  Sampling : temp={e_temp} ({src(config.gen_temperature)})  "
              f"top-k={e_topk} ({src(config.gen_top_k)})  "
              f"top-p={e_topp} ({src(config.gen_top_p)})")
        print(f"  Answer   : up to {config.gen_max_tokens} tokens (capped to fit ctx)")
        print(f"  Vision   : {'yes' if c.multimodal else 'no'}")
        # Thinking: the one param the server can't report. The pipeline only
        # sends enable_thinking=false for gated model families; this server
        # defaults thinking ON, so anything not gated risks empty answers.
        gated = rag._model_understands_no_think()
        if config.no_think and gated:
            think = "disabled for this model (enable_thinking=false sent; needs server --jinja)"
        elif config.no_think and not gated:
            think = ("NOT toggled — model id not gated (qwen3/qwopus only); "
                     "this server thinks by default → answers may come back empty")
        else:
            think = "enabled (no_think=false) — answers may be empty at small budgets"
        print(f"  Thinking : {think}")
        print(f"  RAG top-k: {rag.top_k}")
        print(f"  Chunks   : {len(rag.store._chunks)}")
        continue

    if lower in ("help", "?"):
        docs_dir = config.resolved_docs_dir()
        print("  ingest <path>    add a file OR directory to the vector store")
        print("  docs [path]      re-ingest rag.json docs (or a given directory)")
        print(f"  docs_dir:        {docs_dir}")
        print(f"  supported types: {', '.join(sorted(DocumentLoader.SUPPORTED))}")
        print("  image <path> [q] send image directly to a multimodal model")
        print("  top-k <n>        change retrieval count")
        print("  clear            wipe store AND delete cache file")
        print("  store / chunks   list ingested documents + cache path")
        print(f"  cache file:      {CACHE_FILE.name}")
        print("  model / info     show active model details")
        print("  exit / quit / q  auto-save cache then exit")
        print("  --- automatic (no command needed) ---")
        print("  • new/edited files in docs/ are embedded before your next query")
        print("  • deleted files in docs/ have their chunks removed automatically")
        print("  • a model swap on the same port is auto-detected & reconnected")
        print("  • answers are auto-fitted to the live model's context window")
        continue

    # ---- auto-detect a model swap on the same port (cheap: one /v1/models) --
    switched = rag.refresh_connection()
    if switched:
        print(f"[Model] Server now running a different model → {switched}")

    # ---- auto-sync docs/ before answering --------------------------------
    # Add new/changed files (mtime-aware, silent when nothing changed) AND
    # drop chunks for any file that was deleted/moved — so the store always
    # matches what's actually on disk. No `docs`/`clear` typing needed.
    changed = rag.ingest_configured_docs(quiet=True)
    gone = rag.prune_missing()
    for name in gone:
        print(f"[Docs] Removed (file no longer on disk): {name}")
    if changed or gone:
        _save_cache()

    # ---- RAG query --------------------------------------------------------
    if len(rag.store._chunks) == 0:
        print("  No documents yet — drop files into docs/ and ask again.")
        continue

    t0 = time.monotonic()
    print("[Retrieving...]", end="\r", flush=True)

    try:
        # Use the SAME full retrieval path the proxy uses (multi-query
        # expansion -> hybrid dense+BM25 -> cross-encoder rerank -> agentic
        # retry -> neighbor expansion), not a bare dense search. This keeps the
        # terminal REPL and the Copilot proxy behaving identically, and feeds
        # retrieval_log.jsonl so rag_eval.py --log-report sees REPL questions.
        hits = rag.retrieve_for_context(raw)

        print(f"[Retrieved {len(hits)} chunk(s)]")
        for i, h in enumerate(hits):
            preview = h.text[:90].replace("\n", " ")
            print(f"  [{i+1}] {h.source_doc}  tokens {h.token_start}-{h.token_end}")
            print(f"       {preview}...")

        # Pass the hits in so query() does NOT retrieve a second time:
        # one retrieval per question, one retrieval_log.jsonl line, and the
        # chunks displayed above are exactly the chunks the answer uses.
        answer = rag.query(raw, verbose=False, hits=hits)
        dt = time.monotonic() - t0

        print()
        print(_wrap(answer))
        print(f"\n  ({dt:.1f}s | {len(hits)} chunk(s) retrieved)")

    except Exception as exc:
        print(f"[Error] {exc}")

