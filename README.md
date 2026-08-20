# Late Chunking RAG Pipeline

Ask questions about your own documents — locally, offline, with citations.

This project is a Retrieval-Augmented Generation (RAG) pipeline for Windows
and Linux (Ubuntu).
It runs fully on your PC. No cloud API. No data leaves your machine.
It uses **Late Chunking**: the embedder reads the whole document in one pass,
then cuts it into chunks. Each chunk vector keeps full document context.

Answers appear in one of two places:

- The **VSCode Copilot chat box** (through a small local proxy), or
- A **terminal REPL** (`rag_run.py`).

## Features

- **Late Chunking** embeddings with `BAAI/bge-m3` (8192-token context).
- **Hybrid retrieval**: dense cosine + BM25, fused with Reciprocal Rank Fusion.
- **Multi-query retrieval**: one short LLM call rewrites each question into a
  standalone query plus alternative phrasings; all variants search the store
  and the rankings are fused.
- **Conversation-aware**: follow-ups like "and how do I delete it?" are
  resolved against the chat history before the search.
- **Cross-encoder reranking** with `BAAI/bge-reranker-v2-m3` for precision.
- **Agentic retry**: when even the best chunk scores weak, one extra LLM call
  writes better search terms and retrieval runs again — self-correcting.
- **Measured quality**: a golden-set evaluation harness (`rag_eval.py`) and a
  local retrieval log turn tuning into measurement, not guesswork.
- **Progress watchdog**: answers stream; a slow server is never cut off, a
  hung one fails fast with a clear error.
- **Model-agnostic**: connects to any running `llama-server` and reads the
  model name and context size live. No model is hard-coded.
- **Copilot proxy** (`rag_proxy.py`): injects your document context into
  Copilot chat messages, with page-level citations. It strips Copilot's
  agent-mode harness wrappers before retrieval, and a relevance gate skips
  injection when the reranker finds nothing on-topic — coding chatter is
  never slowed by off-topic excerpts.
- **Fast vector cache**: packed `.npz` file; mtime-aware, so only new or
  changed files are re-embedded.
- **Exact token budgets**: `split_docs.py` counts tokens with the real
  tokenizer, so no text is silently truncated.

## Requirements

- Windows 10/11 **or** Ubuntu Linux 22.04+, Python 3.12+
- A CUDA GPU is recommended (embedding also works on CPU)
- [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` with any
  GGUF chat model, started with `--jinja` on port 8080
- Windows: `install_rag_deps.bat` · Linux: `./install_rag_deps.sh`

Every launcher exists twice: a `.bat` for Windows and a `.sh` twin for Linux.

## Quick start — four steps

| Step | Windows | Linux (Ubuntu) |
|------|---------|----------------|
| 0. Install deps (once) | `install_rag_deps.bat` | `./install_rag_deps.sh` |
| 0b. Get llama-server (once) | download release zip | `./install_llama_server.sh` |
| 1. **Split** — put documents (PDF, DOCX, HTML, MD, TXT …) in `source_docs/` | `run_split_docs.bat` | `./run_split_docs.sh` |
| 2. **Learn** — embed the parts, save the cache | `run_rag_learn.bat` | `./run_rag_learn.sh` |
| 3. **Serve** — start the chat model on `:8080` | your `run-*.bat` | `./run_model.sh model.gguf` |
| 4. **Ask** — Copilot chat box, or the terminal REPL | `run_rag_proxy.bat` / `run_rag.bat` | `./run_rag_proxy.sh` / `./run_rag.sh` |

Steps 1–2 repeat when you add, edit, or delete a document. Only changed files
are processed. On Linux the install script creates a `.venv` that every
wrapper picks up automatically.

Linux GPU note: llama.cpp publishes no CUDA binary for Ubuntu, and a large
model is slow on CPU. Build a GPU server with one command (~10 minutes):
`./install_llama_server.sh --build-cuda`.

### Copilot chat setup (one time)

Point the Copilot llm-gateway at the proxy in VSCode `settings.json`:

```json
"github.copilot.llm-gateway.serverUrl": "http://localhost:8090/v1"
```

The proxy listens on `:8090` and forwards to the real server on `:8080`.

Other machines on your network can use the proxy too — a remote VSCode,
or a chat web UI such as dsh. See [REMOTE_CLIENT.md](REMOTE_CLIENT.md).

## How it works

```mermaid
flowchart TB
    A["source_docs/<br>PDF, DOCX, HTML, MD, TXT,<br>RST, PY, JSON, CSV"] --> B["split_docs.py<br>split by real tokenizer"]
    B --> C["docs/<br>embeddable parts"]
    C --> D["rag_learn.py<br>bge-m3 late-chunk embedder"]
    D --> E[("vector_cache_*.npz<br>packed vector store")]

    F["VSCode Copilot chat"] --> G["rag_proxy.py :8090<br>OpenAI-compatible proxy"]
    F2["any OpenAI client<br>(e.g. a chat web UI)"] --> G
    H["Terminal REPL<br>rag_run.py"] --> G

    G --> I["multi-query rewrite<br>(conversation-aware)"]
    I --> J["hybrid retrieval<br>dense cosine + BM25 &rarr; RRF"]
    E --> J
    J --> K["bge-reranker-v2-m3<br>cross-encoder rerank ~90"]
    K --> L["top_k chunks + neighbors"]
    L --> M["llama-server :8080<br>any GGUF chat model"]
    M --> N["answer with citations<br>(DocName, p. N)"]

    G -.-> O["retrieval_log.jsonl<br>&rarr; rag_eval.py"]
    P["rag.json<br>single source of truth"] -.-> G
    P -.-> D
    P -.-> M
    Q["smoke_test.py<br>health check"] -.-> G
```

Retrieval per question: embed the question (CPU) → hybrid search over all
chunks → cross-encoder reranks the top ~90 candidates → the best `top_k`
chunks go to the LLM with the question.

## Configuration

`rag.json` is the single source of truth: server host/port, embedding model,
hybrid/rerank switches, `top_k`, document folders, generation limits, and the
RAG system prompt. Every key has a `_help` comment next to it.

## Project layout

| File | Role |
|------|------|
| `late_chunking_rag.py` | Core library: embedder, store, reranker, pipeline |
| `split_docs.py` | Split big documents into embeddable parts |
| `rag_learn.py` | Embed parts into the vector cache (GPU) |
| `rag_proxy.py` | OpenAI-compatible proxy for Copilot chat |
| `rag_run.py` | Terminal REPL |
| `smoke_test.py` | Full pipeline health check |
| `rag_eval.py` | Golden-set evaluation: retrieval hit rate, MRR, answer checks — plus `--log-report` for the weekly improvement loop (NOTES §19) |
| `*.bat` / `*.sh` | The same launchers for Windows / Linux |
| `install_llama_server.sh` | Linux: fetch the latest llama.cpp server binary; `--build-cuda` builds a GPU server from source |
| `run_model.sh` | Linux: start any GGUF with RAG-friendly defaults |
| `NOTES.md` | Deep documentation of every subsystem |
| `REMOTE_CLIENT.md` | Use the proxy from other machines on your network |

The contents of `docs/`, `source_docs/`, and `vector_cache_*` stay out of git —
they hold your private content. Both folders ship empty with the repo; each
contains a `.gitkeep` file that explains its role.

## Security note

The proxy binds to `0.0.0.0` by default so other devices on your LAN can use
it. There is **no authentication**. Use it on a trusted network only, or set
`PROXY_HOST = "127.0.0.1"` in `rag_proxy.py`. Remote-client setup and the
full security rules are in [REMOTE_CLIENT.md](REMOTE_CLIENT.md).

## License

MIT — see [LICENSE](LICENSE).
