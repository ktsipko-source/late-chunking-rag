# -*- coding: utf-8 -*-
"""
smoke_test.py  —  End-to-end RAG pipeline smoke test
=====================================================
Checks every stage in order and prints PASS / FAIL for each.

Usage:
    python smoke_test.py
    python smoke_test.py --query "your custom question"
"""

import sys, time, argparse
from pathlib import Path

# ---------------------------------------------------------------------------
# UTF-8 output (Windows cmd.exe safety)
# ---------------------------------------------------------------------------
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--query", default=None,
                    help="Custom test query (default: auto-generated from doc names)")
args = parser.parse_args()

PROJ = Path(__file__).parent
DOCS = PROJ / "docs"

ok  = lambda msg: print(f"  [PASS]  {msg}")
err = lambda msg: print(f"  [FAIL]  {msg}")
inf = lambda msg: print(f"  [INFO]  {msg}")

failures = 0
def check(condition, pass_msg, fail_msg):
    global failures
    if condition:
        ok(pass_msg)
    else:
        err(fail_msg)
        failures += 1
    return condition

# ===========================================================================
print()
print("=" * 60)
print("  Late Chunking RAG  —  Smoke Test")
print("=" * 60)

# ---------------------------------------------------------------------------
# STAGE 1: Dependencies
# ---------------------------------------------------------------------------
print("\n[Stage 1]  Python dependencies")
try:
    import torch
    check(True, f"torch {torch.__version__}", "torch not installed")
    check(torch.cuda.is_available(),
          f"CUDA available  ({torch.cuda.get_device_name(0)})",
          "CUDA NOT available — embedding will be slow (CPU)")
except ImportError:
    check(False, "", "torch not installed  →  run install_rag_deps.bat")

try:
    import transformers
    check(True, f"transformers {transformers.__version__}", "")
except ImportError:
    check(False, "", "transformers not installed")

try:
    import numpy, requests
    check(True, f"numpy {numpy.__version__}  |  requests {requests.__version__}", "")
except ImportError as e:
    check(False, "", f"missing: {e}")

# ---------------------------------------------------------------------------
# STAGE 2: docs/ folder
# ---------------------------------------------------------------------------
print("\n[Stage 2]  docs/ folder")
check(DOCS.exists(), f"docs/ folder exists at {DOCS}", "docs/ folder missing")

supported_ext = {".pdf",".html",".htm",".md",".txt",".rst",".docx",
                 ".py",".json",".csv",".jpg",".jpeg",".png",".webp"}
doc_files = [p for p in DOCS.rglob("*") if p.is_file()
             and p.suffix.lower() in supported_ext]

check(len(doc_files) > 0,
      f"{len(doc_files)} supported file(s) found in docs/",
      "docs/ is empty — drop a PDF, MD, or TXT file in and re-run")

for f in doc_files:
    inf(f"  {f.name}  ({f.stat().st_size // 1024} KB)")

# ---------------------------------------------------------------------------
# STAGE 3: llama-server health
# ---------------------------------------------------------------------------
print("\n[Stage 3]  llama-server")
server_ok = False
server_url = None
try:
    import requests as _req
    for port in [8080, 8081, 8082]:
        try:
            r = _req.get(f"http://localhost:{port}/health", timeout=3)
            if r.status_code == 200:
                server_ok = True
                server_url = f"http://localhost:{port}"
                break
        except Exception:
            pass
    check(server_ok,
          f"server alive at {server_url}",
          "no llama-server found on ports 8080-8082  →  start a run-*.bat first")
    if server_ok:
        try:
            m = _req.get(f"{server_url}/v1/models", timeout=3)
            if m.status_code == 200:
                data = m.json()
                if data.get("data"):
                    inf(f"model: {data['data'][0]['id']}")
        except Exception:
            pass
except ImportError:
    check(False, "", "requests not installed")

# ---------------------------------------------------------------------------
# STAGE 4: RAG pipeline import
# ---------------------------------------------------------------------------
print("\n[Stage 4]  RAG pipeline import")
try:
    sys.path.insert(0, str(PROJ))
    from late_chunking_rag import (
        LateChunkingRAGPipeline, RagConfig, DocumentLoader, cache_path_for
    )
    config = RagConfig.load()
    check(True, "late_chunking_rag imported OK", "")
    inf(f"embedding model : {config.embed_model}")
    inf(f"docs dir        : {config.resolved_docs_dir()}")
    inf(f"server          : {config.host}:{config.port}")
except Exception as e:
    check(False, "", f"import failed: {e}")
    print("\n[Aborted] Cannot continue without pipeline import.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# STAGE 5: Build pipeline + load embedding model
# ---------------------------------------------------------------------------
print("\n[Stage 5]  Load embedding model  (first time: downloads ~2.3 GB)")
t0 = time.monotonic()
try:
    rag = LateChunkingRAGPipeline(config)
    dt = time.monotonic() - t0
    check(True, f"pipeline ready  ({dt:.1f}s)  hidden_dim={rag.embedder.hidden_dim}", "")
except Exception as e:
    check(False, "", f"pipeline init failed: {e}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# STAGE 6: Connect to model
# ---------------------------------------------------------------------------
print("\n[Stage 6]  Connect to running model")
connected = rag.connect()
check(connected,
      f"connected to {rag.llm_client.cfg.display_name if connected else '?'}",
      "no running server found  →  start a run-*.bat first")

# ---------------------------------------------------------------------------
# STAGE 7: Ingest docs/
# ---------------------------------------------------------------------------
print("\n[Stage 7]  Ingest documents from docs/")
if len(doc_files) > 0:
    # Use the SAME shared vector cache the proxy/REPL use (keyed by the
    # embedding model), so a prior rag_learn.py run is reused and only
    # new/changed files are embedded — not the whole corpus from scratch.
    CACHE_FILE = cache_path_for(config)
    t0 = time.monotonic()
    try:
        # Restore the shared cache first (instant; no GPU work).
        if rag.store.load_cache(CACHE_FILE, quiet=True):
            for c in rag.store._chunks:
                if c.source_path and c.source_mtime:
                    rag._ingested_docs[c.source_path] = c.source_mtime
            inf(f"restored {len(rag.store._chunks)} chunk(s) from {CACHE_FILE.name}")
        # Then pick up new/changed files (mtime-aware: unchanged ones skip).
        n_ingested = rag.ingest_dir(DOCS)
        dt = time.monotonic() - t0
        total = len(rag.store._chunks)
        check(total > 0,
              f"{total} chunk(s) in vector store  ({n_ingested} new, {dt:.1f}s)",
              "no chunks created — check DocumentLoader output above")
        for doc in sorted(rag._ingested_docs):
            inf(f"  ingested: {Path(doc).name}")

        # Coverage probe: when the shared cache satisfies every file above,
        # nothing gets embedded and the document-embedding path goes untested.
        # Embed one small in-memory text so EVERY smoke run exercises late
        # chunking end to end (tokenize -> full-document forward pass -> span
        # pooling), then remove the probe so later stages see only real docs.
        PROBE_ID = "__smoke_probe__"
        t0 = time.monotonic()
        n_before = len(rag.store._chunks)
        rag.ingest_text(
            "Late chunking embeds the whole document in one forward pass, "
            "then pools each chunk's token span from the shared hidden "
            "states, so every chunk vector carries full-document context.",
            doc_id=PROBE_ID, source_path=PROBE_ID,
        )
        n_probe = len(rag.store._chunks) - n_before
        rag.store.remove_by_source(PROBE_ID)
        check(n_probe > 0,
              f"embedding path OK — probe text embedded fresh "
              f"({n_probe} chunk(s), {time.monotonic() - t0:.1f}s)",
              "embed_document produced no chunks for the probe text")
    except Exception as e:
        check(False, "", f"ingestion failed: {e}")
else:
    inf("skipped  (no supported files in docs/)")

# ---------------------------------------------------------------------------
# STAGE 8: Embed a query
# ---------------------------------------------------------------------------
print("\n[Stage 8]  Embed a test query")
if len(rag.store._chunks) > 0:
    test_query = args.query or (
        f"What is the main topic or purpose of {doc_files[0].name}?"
        if doc_files else "What information is available?"
    )
    # NOTE: no "/no_think" prefix here — that legacy token is a no-op on this
    # llama-server (see NOTES.md §8). Thinking is disabled via
    # chat_template_kwargs (enable_thinking=false) in generate() instead, and
    # the query embedding must never carry control tokens anyway.
    inf(f"query: {test_query}")
    t0 = time.monotonic()
    try:
        q_vec = rag.embedder.embed_query(test_query)
        hits  = rag.store.search(q_vec, top_k=3)
        dt = time.monotonic() - t0
        check(len(hits) > 0,
              f"{len(hits)} chunk(s) retrieved  ({dt:.2f}s)",
              "no chunks retrieved")
        for i, h in enumerate(hits):
            preview = h.text[:80].replace("\n", " ")
            inf(f"  [{i+1}] {h.source_doc}  tokens {h.token_start}-{h.token_end}")
            inf(f"       {preview}...")
    except Exception as e:
        check(False, "", f"query embedding failed: {e}")
else:
    inf("skipped  (vector store is empty)")

# ---------------------------------------------------------------------------
# STAGE 9: LLM generation
# ---------------------------------------------------------------------------
print("\n[Stage 9]  LLM generation  (calls llama-server)")
if len(rag.store._chunks) > 0 and rag.llm_client and server_ok:
    inf(f"sending to: {rag.llm_client.cfg.chat_url}")
    t0 = time.monotonic()
    try:
        # Build prompt from retrieved hits (hits may not exist if stage 8 failed)
        try:
            context = "\n\n---\n\n".join(
                f"[Chunk {h.index} | {h.source_doc}]\n{h.text}" for h in hits
            )
            prompt = f"### Retrieved Context\n{context}\n\n### Question\n{test_query}"
        except NameError:
            # hits not available — do a fresh search
            q_vec2 = rag.embedder.embed_query(test_query)
            hits2  = rag.store.search(q_vec2, top_k=3)
            context = "\n\n---\n\n".join(
                f"[Chunk {h.index} | {h.source_doc}]\n{h.text}" for h in hits2
            )
            prompt = f"### Retrieved Context\n{context}\n\n### Question\n{test_query}"

        # enable_thinking=False is the real thinking switch (the "/no_think"
        # token does nothing — NOTES.md §8). Only send it for model families
        # whose chat template honours it — the pipeline's gate decides that.
        enable_thinking = (
            False if (config.no_think and rag._model_understands_no_think())
            else None
        )
        answer = rag.llm_client.generate(
            prompt,
            max_tokens=2048,
            system_prompt=(
                "You are a precise assistant. Answer in 2-3 sentences "
                "using ONLY the provided context. Cite the source."
            ),
            enable_thinking=enable_thinking,
        )
        dt = time.monotonic() - t0
        check(len(answer) > 10 and "[LLM Error]" not in answer,
              f"answer received  ({dt:.1f}s)",
              f"LLM returned error or empty response")
        print()
        for line in answer[:400].split("\n"):
            print(f"    {line}")
        if len(answer) > 400:
            print("    ...")
    except Exception as e:
        check(False, "", f"generation failed: {e}")
elif not server_ok:
    inf("skipped  (no server running)")
else:
    inf("skipped  (vector store empty or no LLM connected)")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print()
print("=" * 60)
if failures == 0:
    print("  ALL STAGES PASSED  —  pipeline is working correctly")
else:
    print(f"  {failures} STAGE(S) FAILED  —  check output above")
print("=" * 60)
print()
sys.exit(0 if failures == 0 else 1)
