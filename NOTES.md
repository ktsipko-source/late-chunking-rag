# Late Chunking RAG Pipeline — Project Notes

**Machine:** Windows 11 · RTX 4070 Ti SUPER (16 GB VRAM) · Python 3.12.10  
**LLM backend:** llama-server (llama.cpp) · OpenAI-compatible REST API  
**Embedding model:** `BAAI/bge-m3` · 8 192-token context · hidden_dim = 1 024 · cached in `~/.cache/huggingface/`

---

## 0. Start here (the simple version)

**What it is:** ask questions in plain English right in the **VSCode GitHub
Copilot chat box**; get answers built from *our* documents, with citations
back to the source file.

**How to use it — 4 steps:**

1. **Add documents:** put your files (PDF, Word, Markdown, HTML, text…) in the
   **`source_docs/`** folder, then double-click **`run_split_docs.bat`**. It
   splits every document into searchable parts under `docs/` (so nothing is too
   big to embed). *Every* document goes through this — there is no separate
   "drop it in `docs/`" path.
2. **Embed them:** double-click **`run_rag_learn.bat`** — it turns the parts into
   vectors on the GPU and saves the cache.
3. Start a model — double-click **any** `run-*.bat` and wait for *"server listening"* (on `:8080`).
4. Start the RAG proxy — double-click **`run_rag_proxy.bat`** and wait for
   *"[Ready] … chunks searchable"*; leave that window open. Now just type your
   question in the **VSCode Copilot chat box** — answers come back grounded in
   your documents with `[Chunk N | filename]` citations. (See **§0b** for the details.)

When the proxy window shows this, you're done — there is nothing else to set up:

```
   [Ready] YOUR docs/ FOLDER IS LOADED — 56 document(s), 9,906 chunks searchable.
```

That's the whole thing. Everything else in this file is optional detail.

> **Prefer a terminal, or not in VSCode?** There's also a terminal version:
> run **`python rag_run.py`** inside `RAG_project` and type questions there
> instead. Same documents, same cache — just a different place to ask.
> See the **"Alternative: terminal REPL"** parts of §9.

**To change what's searchable, you only ever touch `source_docs/`:**

| You do | What to run | Result |
|--------|-------------|--------|
| **Add** a document | `run_split_docs.bat` → `run_rag_learn.bat` | split into parts, then embedded |
| **Edit** a document | `run_split_docs.bat` → `run_rag_learn.bat` | re-split (mtime), stale chunks replaced |
| **Delete** a document | `run_split_docs.bat` → `run_rag_learn.bat` | its parts deleted, chunks pruned |

The system also **follows the model** (start a different `run-*.bat` → it
reconnects) and **fits every answer** to the model's context window — no tuning.

> **Mental model:** `source_docs/` is the in-tray you manage; `split_docs.py`
> photocopies each document into bite-size pages under `docs/`; `rag_learn.py`
> reads those pages into memory. You add/remove things in `source_docs/`, run
> the two split/learn steps, then just ask.

**Optional commands (terminal REPL only)** — these work in the terminal
`rag_run.py` session, **not** in the Copilot chat box. In the Copilot chat box
you only ever type questions. If you do use the terminal, type one only if you
actually want it:

| Type | To… |
|------|-----|
| `clear` | forget everything and start fresh |
| `top-k 6` | pull in more context per answer |
| `model` | see which model is answering right now |
| `store` | see which documents are loaded |
| `image <path>` | ask about a picture (vision models only) |
| `exit` | quit (your work is saved automatically) |

You can ignore `ingest` and `docs` — those are only for files kept *outside*
the `docs/` folder. For the `docs/` folder itself, nothing to type.

---

## 0b. Using your docs inside the VSCode Copilot chat box

By default the Copilot chat box talks straight to the model and **ignores**
your documents — only `rag_run.py` (terminal) does retrieval. To make the
**Copilot chat box itself** answer from `docs/`, run the RAG proxy:

```
Copilot chat box  →  rag_proxy.py (:8090)  →  llama-server (:8080)
                      embeds your question, pulls chunks from the vector cache,
                      attaches them to your message, then forwards
```

**One-time setting** (already applied) — in `%APPDATA%\Code\User\settings.json`:
```json
"github.copilot.llm-gateway.serverUrl": "http://localhost:8090/v1"
```
(was `:8080`; the proxy listens on `:8090` and forwards to the real server on `:8080`.)

**Each session:**
1. Start the model (`run-*.bat`).
2. Double-click **`run_rag_proxy.bat`** (or `python rag_proxy.py`) and leave it open.
3. Ask in the Copilot chat box — answers come back with `[Chunk N | file]` citations.

- **New knowledge syncs in:** add/edit/delete a document in `source_docs/` and run
  `run_split_docs.bat`; the proxy re-embeds the changed parts under `docs/` before
  your next question — no restart (mtime-aware).
- **Revert Copilot to normal:** set `serverUrl` back to `:8080` (or remove it) and
  stop the proxy.
- The proxy and `rag_run.py` share the one GPU server — use one at a time.

### Using it from another device on your home network (remote access)

The proxy can serve other computers on the same home Wi‑Fi/LAN:

1. In `rag_proxy.py` (~line 59) the bind is **`PROXY_HOST = "0.0.0.0"`**
   (LAN‑reachable). Set it back to `"127.0.0.1"` to make it this‑PC‑only again.
2. Windows Firewall has an inbound rule allowing **TCP 8090** on the *Private*
   profile (created once with `New-NetFirewallRule … -LocalPort 8090 -Profile
   Private -RemoteAddress LocalSubnet`).
3. On the **other device**, install the same Copilot llm‑gateway extension and
   point it at *this PC's* LAN IP:
   ```json
   "github.copilot.llm-gateway.serverUrl": "http://<this-PC-LAN-IP>:8090/v1",
   "github.copilot.llm-gateway.extraModelOptions": { "model": "Qwen3.8-27B-Q3_K_S.gguf" }
   ```
   Test it in a browser there: `http://<this-PC-LAN-IP>:8090/v1/models` should
   list the model. (This PC's own VSCode keeps using `localhost:8090`.)

**Context-window emulation.** The proxy tells Copilot the model has a 256K
window (`meta.n_ctx = 262144` in the `/v1/models` reply), even when
llama-server really runs less (e.g. `--ctx-size 81920`). This stops Copilot
from aborting the chat when its context estimate fills up. The proxy makes
each request truly fit the real window: it drops the oldest turns (rolling
window) and caps `max_tokens`. Set `ADVERTISED_CTX` in `rag_proxy.py` to
change the advertised size. Keep
`"github.copilot.llm-gateway.defaultMaxTokens": 262144` in settings.json in
sync with it.

The fit uses a pessimistic character-based token estimate (2.5 chars/token;
it also counts tool-call arguments and the request's `tools` array — agent
clients resend every tool schema on every call). If a request still
overflows, the server rejects it with a structured 400 *before* generating
anything; the proxy catches that, re-trims to the server's exact token
count, and resends. The client never sees the error. (Added 2026-08-20
after a long agent session hit `exceed_context_size` through the proxy.)

> **No password.** On `0.0.0.0` anyone on the home LAN who reaches port 8090 can
> query your `docs/` and model — fine on a trusted home network, not on shared/
> public Wi‑Fi. The startup banner prints the exact `http://<LAN-IP>:8090/v1` to use.

### When the proxy injects documents (and when it does not)

The proxy prints one `[RAG] ON/OFF` line per request. It injects excerpts
only for a message that looks like a real question about the documents:

- **Harness wrappers are stripped first.** Copilot agent/edit mode wraps
  each turn in `<context>` / `<reminderInstructions>` blocks with the real
  question inside `<userRequest>`. Only the `<userRequest>` content is
  embedded and rewritten; the wrapper never reaches retrieval (it used to
  poison the query rewrite and could push the question past the embed cap).
- **Internal client calls pass through.** Chat-title generation, history
  compaction and similar housekeeping calls are recognized by marker
  phrases and never get documents.
- **Irrelevant messages pass through (relevance gate).** After reranking,
  if even the best chunk scores below `RAG_MIN_SCORE` (-4.0 — measured with
  query expansion on the golden set: every legitimate question scores -3.73
  or higher, agent-loop chatter like "Continue" scores -4.1 to -8.9),
  nothing is injected. This keeps agent sessions fast: no 2000-token noise,
  no llama-server prefix-cache busting. The gate judges the ranked hits
  *before* neighbor expansion (expanded lists interleave chunks with stale
  scores) and is active only when reranking is on. The line is deliberately
  low: a false inject only costs tokens, a false block silently produces an
  uncited answer.
- **The gate is deterministic.** The query-rewrite and retry-rewrite LLM
  calls decode greedily (temperature 0). With sampled rewrites the same
  request produced different search queries, different rerank scores, and a
  gate that flipped between identical inputs (observed 2026-08-20: three
  identical "Continue" requests scored -8.9, -6.2, and above -4). Same
  question + same history now always makes the same inject/passthrough
  decision.

`test_proxy_filter.py` (35 checks) covers the first three decisions,
including a live stage against the running proxy. Determinism is verified
live: repeat one chatter message and watch the `[RAG] OFF` score stay
identical.

---

## 0c. The four steps — Split · Learn · Serve · Ask

Everything in this project is one of four jobs. You rarely think about them
separately, but it helps to know which is which:

| Step | What it does | How | GPU? |
|------|--------------|-----|------|
| **1. Split** | turn the documents in `source_docs/` into searchable parts under `docs/` | `run_split_docs.bat` (`split_docs.py`) | No — just splits text on disk |
| **2. Learn** | turn the parts into vectors (embeddings) | `run_rag_learn.bat` (`rag_learn.py`) | **Yes** — the only step that really uses the GPU |
| **3. Serve** | run the chat model | any `run-*.bat` (llama-server :8080) | Yes — the model lives here |
| **4. Ask** | retrieve + answer with citations | `run_rag_proxy.bat` + the VSCode Copilot chat box | No — the proxy embeds your *question* on the **CPU** |

**Split then Learn whenever you change `source_docs/`.** Split must run first
(Learn embeds whatever Split wrote into `docs/`). Both are quick to repeat; each
only processes what actually changed.

> **Run Learn with the chat model stopped for the fastest embedding.** `bge-m3`
> then gets the whole 16 GB GPU:
>
> 1. **(best) stop the chat model** so `bge-m3` has all the VRAM.
> 2. Double-click **`run_split_docs.bat`**, then **`run_rag_learn.bat`** (it needs
>    **no model running** — it embeds the parts, saves the cache, and exits).
> 3. Start a model (`run-*.bat`), then `run_rag_proxy.bat`, then ask in Copilot.
>
> All tools share the **same** `vector_cache_bge-m3.npz`, so whatever
> `rag_learn.py` learns, the proxy (and `rag_run.py`) reuse instantly — no
> re-embedding. Add `--cpu` to `rag_learn.py` to force CPU.
>
> **Why a separate Learn script?** `rag_run.py` (the terminal REPL) *refuses to
> start without a running model server*. `rag_learn.py` does the opposite on
> purpose — it never needs the model, so you can free all VRAM for the fastest
> embedding.

---

## 1. What problem this solves

### Traditional ("naive") chunking — the lost-context problem

```
Document → split into chunks → embed each chunk independently → store vectors
```

A chunk like *"It achieved state-of-the-art results in 2024"* is embedded in
complete isolation. The vector has **no signal** about what *"It"* refers to —
that subject may have appeared two paragraphs earlier, now in a different chunk.
Co-references, pronoun resolution, and cross-sentence context are all lost.

### Late Chunking — how it fixes this

```
Document → ONE transformer forward pass over the full text
         → token-level hidden states (each token "knows" the whole document)
         → apply chunk boundaries AFTER encoding
         → mean-pool each span of hidden states
         → context-aware chunk vectors
```

Because the transformer's self-attention runs over the **entire document**
before any splitting, every token hidden state already encodes global context.
When we slice and pool those states per chunk, each resulting vector carries
information from the whole document — pronouns resolve correctly, section
headings inform their paragraphs, acronym definitions transfer to later uses.

**Key insight:** the chunking is moved from *before* embedding to *after*
the forward pass. The cost is one bigger forward pass instead of N small ones.
For a document fitting within the model's context window, this is always better.

---

## 2. Architecture overview

```
mmproj GGUF ──┐                     ← never modified, read-only vision encoder
main  GGUF ───┤  llama-server       ← never modified, read-only weights
              └─ port 8080
                    ▲
                    │  /v1/chat/completions
                    │
docs/ folder        │
    └─ PDF/MD/HTML  │
         │          │
         ▼          │
   BAAI/bge-m3  (embedding model, also never modified)
         │
         ▼
   vector_cache_*.npz   ←  THIS is what "learns" — chunk vectors saved to disk
         │
         ├──────────────► rag_proxy.py (:8090)  ← PRIMARY client: VSCode Copilot chat box
         │
         └──────────────► rag_run.py query loop  ← alternative client: terminal REPL
```

### Detailed data flow

```
Documents (PDF / HTML / MD / TXT)
        │
        ▼  DocumentLoader.load()
   raw text strings
        │
        ▼  LateChunkingEmbedder.embed_document()
   ┌─────────────────────────────────────────────┐
   │  1. annotate_spans()                        │
   │     tokenise full doc → sentence/para spans │
   │                                             │
   │  2. _forward_pass()                         │
   │     BAAI/bge-m3 on CUDA                     │
   │     output shape: [1, seq_len, 1024]        │
   │                                             │
   │  3. _mean_pool_span()  per span             │
   │     slice hidden states → mean → L2-norm    │
   │     output shape: [1024]  per chunk         │
   └─────────────────────────────────────────────┘
        │
        ▼  InMemoryVectorStore.upsert()
   vector store  (list of TextChunk objects)
   TextChunk fields: text, token_start/end, vector[1024],
                     source_doc, source_path, source_mtime
        │
   ┌────┴────────────────────────────────────────┐
   │  User query (from one of two clients)       │
   │    PRIMARY:     VSCode Copilot chat box      │
   │                  → rag_proxy.py (:8090)     │
   │    alternative: terminal rag_run.py REPL    │
   │                                             │
   │    embed_query() → [1024] query vector      │
   │    cosine similarity = dot product          │
   │    (vectors are L2-normalised)              │
   │    → top-k TextChunk results                │
   └────┬────────────────────────────────────────┘
        │
        ▼  attach chunks  (proxy injects them into the message,
   system: RAG_SYSTEM_PROMPT      or rag_run.py via LlamaServerClient.generate())
   user:   [retrieved chunks] + question
        │
        ▼  llama-server  (http://localhost:8080)
   LLM answer with [Chunk N | filename] citations
```

The two clients share the same vector cache and `docs/`; only one runs at a
time (they share the single GPU server). The **primary** path is the Copilot
chat box via the proxy — see **§0b**; the terminal REPL is the alternative.

---

## 3. File layout

```
C:\<your-folder>\
│
├── run-*.bat                         ← model launchers (yours, untouched)
│                                       any of them works — none are parsed
│
└── RAG_project\
    │
    ├── rag.json                      ← ★ the only config (optional — sensible defaults)
    │
    ├── late_chunking_rag.py          ← core library
    │     RagConfig                   loads rag.json (server + RAG settings)
    │     LlamaServerConfig           LIVE snapshot of the running server
    │     discover_server()           probe /health, /v1/models, /props
    │     LateChunkingEmbedder        BAAI/bge-m3 forward pass + late pooling
    │     DocumentLoader              PDF / HTML / MD / TXT extraction
    │     InMemoryVectorStore         cosine similarity search + remove_by_source
    │     LlamaServerClient           llama-server REST calls
    │     LateChunkingRAGPipeline     orchestrates everything
    │
    ├── rag_learn.py                  ← LEARN: embed docs/ on the GPU, no server needed (§0c)
    ├── rag_proxy.py                  ← ASK: RAG proxy for the VSCode Copilot chat box (§0b)
    ├── rag_run.py                    ← ASK (alternative): interactive query REPL (terminal)
    ├── split_docs.py                 ← sync source_docs/ → docs/: split big docs into parts (§5c)
    ├── smoke_test.py                 ← end-to-end pipeline check
    ├── rag_eval.py                   ← golden-set evaluation: hit@k, MRR, answer checks (§18)
    ├── eval_set.example.json         ← template — copy to eval_set.json (git-ignored)
    ├── setup_rag.py                  ← one-time dependency installer
    ├── ping_server.py                ← health-check any port
    │
    ├── run_split_docs.bat            ← double-click to sync source_docs/ → docs/ (split big docs, §5c)
    ├── run_rag_learn.bat             ← double-click to LEARN (embed) documents on the GPU
    ├── run_rag_proxy.bat             ← double-click to start the Copilot-chat proxy
    ├── run_rag.bat                   ← double-click to start the terminal REPL (alternative)
    ├── install_rag_deps.bat          ← double-click to install deps
    ├── ping_server.bat               ← double-click to check server
    ├── run_smoke_test.bat            ← double-click to verify the pipeline
    ├── run_rag_eval.bat              ← double-click to run the golden-set evaluation (§18)
    │
    ├── *.sh                          ← Linux twin of every .bat above (§17)
    ├── install_llama_server.sh       ← Linux only: download the llama.cpp server (§17)
    ├── run_model.sh                  ← Linux only: start any GGUF with RAG defaults (§17)
    ├── llama-cpp/                    ← Linux only: the server binary (created, git-ignored)
    │
    ├── requirements.txt              ← pip dependencies
    ├── source_docs/                  ← PUT ALL DOCUMENTS HERE (split_docs.py input, §5c) — ships empty, git-ignored
    ├── docs/                         ← generated parts only (what gets embedded) — don't edit by hand
    ├── split_state.json              ← split_docs.py manifest (source mtime → parts; auto)
    ├── vector_cache_<embed-model>.npz ← persisted chunk vectors (auto-created)
    └── NOTES.md                      ← this file
```

---

## 4. rag.json — the single source of truth

There is **no bat-file parsing and no model list**. The pipeline connects to
whatever llama-server is already running on the configured host/port and asks
the server itself which model is loaded (`/v1/models`) and how big its context
is (`/props`). Start ANY `run-*.bat`, then run the pipeline — it adapts.

Everything is configured in one file, `RAG_project\rag.json`:

```json
{
  "server": {
    "host": "127.0.0.1",
    "port": 8080,
    "fallback_ports": [8081, 8082]
  },
  "embed_model":       "BAAI/bge-m3",
  "max_embed_tokens":  8192,
  "chunk_granularity": "sentence",
  "min_chunk_tokens":  16,
  "top_k":             4,
  "hybrid":            true,
  "retrieval_log":     true,
  "agentic_retry":     true,
  "docs_dir":          "docs",
  "doc_paths":         [],
  "doc_glob":          null,
  "generation": {
    "max_tokens":  512,
    "temperature": null,
    "top_p":       null,
    "top_k":       null
  },
  "llm_timeout_s": 120,
  "system_prompt": null
}
```

| Field | Meaning |
|-------|---------|
| `server.host` / `port` | where llama-server is listening |
| `server.fallback_ports` | also tried if the primary port is down |
| `embed_model` | HF id **or** a local folder path (changing the model invalidates the cache) |
| `embed_model_path` | `null` → use `embed_model`; or an absolute local folder → load from disk, never contact HF |
| `embed_local_only` | `true` → load from local/cache only, no network (use after it's downloaded once, or offline) |
| `docs_dir` | folder ingested at startup (relative to RAG_project or absolute) |
| `doc_paths` | extra individual files to ingest |
| `doc_glob` | extra glob pattern, e.g. `C:/notes/**/*.md` |
| `top_k` | chunks retrieved per query |
| `min_chunk_tokens` | chunks shorter than this merge into the next chunk — stops title-only chunks from outranking real content; `0` = off; changing it re-embeds once |
| `retrieval_log` | write one JSON line per question to `retrieval_log.jsonl` (local, git-ignored) — see §19 |
| `agentic_retry` / `retry_min_score` | one extra retrieval pass with LLM-written search terms when the reranker's best score is below the threshold — see §19 |
| `neighbor_chunks` | each retrieved chunk brings N same-document neighbors into the LLM context (ranking untouched) — see §20; `0` = off |
| `hybrid` | `true` → fuse dense cosine with a BM25 lexical ranking (see §5d); `false` → dense-only |
| `generation.*` | `null` → use the server's own defaults from `/props` |
| `llm_timeout_s` | progress watchdog: max silence between streamed tokens before the server counts as hung — total answer time is unlimited; `null` = wait forever |
| `system_prompt` | `null` → use the built-in `RAG_SYSTEM_PROMPT` |

CLI flags override the file for a single run: `--config`, `--host`, `--port`,
`--top-k`, `--gran`, `--docs-dir`, `--ingest`, `--embed-model`, `--embed-path`,
`--offline`.

### Using a local embedding model (offline / no HF fetch)

The embedding model downloads from Hugging Face on first use and is cached in
`~/.cache/huggingface/`. After that it's handled automatically:

- **Already downloaded? (the normal case)** Nothing to do — the embedder loads
  straight from the local cache, makes **no network call**, and the
  "unauthenticated requests to the HF Hub" warning is gone. It only downloads
  if the model isn't cached yet.
- **Have the model in a folder?** Set
  `"embed_model_path": "C:\\models\\bge-m3"` — it loads from there.
- **Force strict offline** (error instead of downloading, e.g. air-gapped):
  `"embed_local_only": true`, or `python rag_run.py --offline`.
- **One-off folder:** `python rag_run.py --embed-path "C:\models\bge-m3"`.

The cache file is keyed by the model's *folder name*, so the HF id
`BAAI/bge-m3` and a local `…\bge-m3` folder share the same
`vector_cache_bge-m3.npz` — no re-embedding when you switch how you reference it.

---

## 5. Document ingestion

### Source folder

Put any supported file in `RAG_project\source_docs\` and run `split_docs.py`
(§5c) — it writes the searchable parts into `RAG_project\docs\`, which is then
ingested automatically on next startup (or when you type `docs` in the REPL).
`docs/` is generated output; you don't place files there by hand. If both
folders are empty, the pipeline starts silently with no messages.

**Supported extensions and required libraries:**

| Extension | Library | Install |
|-----------|---------|---------|
| `.pdf` | pypdf | `pip install pypdf` |
| `.html` `.htm` | beautifulsoup4 + lxml | `pip install beautifulsoup4 lxml` |
| `.docx` | python-docx | `pip install python-docx` |
| `.md` `.txt` `.rst` `.py` `.json` `.csv` | built-in | — |

### REPL commands — the complete set

These commands belong to the **terminal `rag_run.py` REPL** (the alternative
client). In the primary Copilot chat box you just type questions — there are
no commands. Anything that is **not** one of these is treated as a question
and runs a RAG query.

| Command | Aliases | What it does |
|---------|---------|--------------|
| *(any other text)* | — | Ask a question → retrieve top-k → fit to ctx → LLM answers with `[Chunk N \| file]` citations |
| `clear` | — | Wipe the vector store **and delete the cache file** — full reset |
| `top-k <n>` | — | Change how many chunks are retrieved per query |
| `ingest <path>` | — | Manually add one **file or folder** (e.g. a source outside `docs/`) |
| `docs [path]` | — | Re-ingest the `rag.json` docs, or a specific folder if given |
| `store` | `chunks` | List ingested documents + the cache file path |
| `model` | `info` | Re-probe and show the live model: ctx, vision, effective sampling, top-k |
| `image <path> [question]` | `image` | Send an image straight to a multimodal model (bypasses retrieval) |
| `help` | `?` | Print the command list + the automatic behaviors |
| `exit` | `quit`, `q` | Save the cache and leave (the server keeps running) |

**Automatic — no command needed:**
- New / edited files in `docs/` are embedded before your next question (mtime-aware);
  deleted files have their chunks dropped automatically (no `clear` needed).
- A model swap on the same port is auto-detected and reconnected.
- Answers are auto-fitted to the live model's context window (trim/cap + warn).

`ingest` and `docs` are only for **manual / one-off** ingestion of paths
outside the configured `docs/` folder — the `docs/` folder itself is picked
up automatically.

### CLI flags

```bash
python rag_run.py --docs-dir "C:\path\to\folder"
python rag_run.py --ingest "C:\path\file.pdf" --ingest "C:\path\file2.md"
python rag_run.py --config "C:\path\to\other-rag.json" --port 8081 --top-k 6
```

---

## 5b. Vector cache & mtime-based auto-update

### What is the vector cache?

After ingestion the pipeline saves all chunk vectors to:
```
RAG_project\vector_cache_<embed-model>.npz
```
The cache is keyed by the **embedding** model's folder name (e.g. `vector_cache_bge-m3.npz`),
not the chat LLM — so the same cache is reused no matter which model you run.
Each entry stores: chunk text, token span, the 1 024-dim vector,
`source_doc` (filename, for display), `source_path` (full path — the key
used to replace a file's stale chunks on re-embed), and `source_mtime`
(file modification timestamp at embed time).

**Format (v2):** a compressed NumPy `.npz` — one packed `float32 [N, 1024]`
matrix + one JSON metadata blob. ~7× smaller and ~20× faster to load than the
old vectors-as-JSON format (this corpus: 301 MB / 4.3 s → 38 MB / 0.2 s). The
metadata carries a `pooling_version`; a cache built by an older pooling scheme
is refused with a clear message and the docs are simply re-embedded (v2 fixed a
one-token misalignment between chunk spans and the model's token sequence, so
v1 vectors must not be reused). Old `vector_cache_*.json` files are deleted
automatically the first time the new cache is saved.

### First start — with documents in docs/
```
→ docs/ scanned, each file embedded (seconds per doc)
→ [Cache] Saved N chunks → vector_cache_bge-m3.npz
> _
```

### Second start — cache exists
```
→ [Cache] Restored N chunks from vector_cache_bge-m3.npz   ← instant, no re-embedding
> _
```

### You edit a document — auto-detected
```
Edit docs/spec.pdf  → its mtime advances, picked up before your next question

  [Docs] Updated: spec.pdf  (28 stale chunk(s) replaced)
  [Embedder] Running single forward pass ...
  [Cache] Saved 31 chunks → vector_cache_bge-m3.npz
```
Only the changed file is re-embedded. All others are skipped silently.

### What is and is NOT changed

| Component | Changed? | Location |
|-----------|----------|----------|
| `Qwen3.8-27B-Q3_K_S.gguf` | **Never** | `.lmstudio/models/` |
| `mmproj-F32.gguf` | **Never** | same folder |
| `BAAI/bge-m3` weights | **Never** | `~/.cache/huggingface/` |
| **`vector_cache_*.npz`** | **Yes** — grows/updates with docs | `RAG_project/` |

The model does not learn. It receives relevant document excerpts injected
into the prompt at query time. `mmproj` is only used if you send images.

---

## 5c. Splitting big documents — `source_docs/` + `split_docs.py`

`bge-m3` embeds at most **8 192 tokens per document** in one forward pass and
**silently truncates** the rest (see §13). A long document dropped into `docs/`
as a single file would therefore only have its first ~35 pages searchable.
`split_docs.py` solves this with a dedicated input folder and a one-way sync.

### The two folders

| Folder | Role |
|--------|------|
| **`source_docs/`** | **YOUR managed input — put ALL your documents here** (any format the pipeline reads), big or small. Nothing here is embedded directly. |
| **`docs/`** | **Generated, embeddable parts.** `split_docs.py` writes `docs/<name>/part_*.md` here; this is what the pipeline ingests. Don't put files here by hand. |

**Every** document goes through `source_docs/` — regardless of size. A small
file simply becomes a single part. Treat `docs/` as generated output: don't put
files there by hand. (The splitter only ever touches the sub-folders it
generates from `source_docs/`, tracked in its manifest.)

### The sync — run `python split_docs.py`

It is a **one-way sync** `source_docs/ → docs/`:

| In `source_docs/` | Effect |
|-------------------|--------|
| **New file** | split into `docs/<name>/` |
| **Changed file** (newer mtime) | re-split — old parts replaced |
| **File removed** | its `docs/<name>/` parts are **deleted**, so the pipeline prunes those chunks too |
| **Unchanged file** | skipped (not re-done) |

**Why mtime?** A small manifest, **`split_state.json`**, records each source
file's modification time. Only documents whose mtime advanced are re-split —
the same change signal the rest of the pipeline uses. Editing a file in
`source_docs/` advances its mtime, which is what marks its parts for
"remastering" on the next sync.

### How it splits

- **Groups paragraphs into a part until a token budget is reached** (default
  **6 000 tokens** — headroom under the 8 192 limit, using the ~4 chars/token
  estimate), then starts a new part. Reuses the pipeline's own `DocumentLoader`,
  so it handles **every format the pipeline reads** (PDF, HTML, DOCX, MD, TXT,
  RST, PY, JSON, CSV) — not just PDFs.
- **PDF page markers (`[Page N]`) are preserved**, and parts carrying them are
  named `part_NN_pSTART-END.md`, so a citation like
  `[Chunk 12 | part_02_p0013-0030.md]` still maps back to real pages.
- Parts go to `docs/<name>/` (sub-folders are preserved for nested sources),
  which the pipeline ingests automatically via `rglob`.

### Usage

```bash
# 1. Put big documents in source_docs/  (then:)
python split_docs.py                 # sync source_docs/ -> docs/
python split_docs.py --budget 6000   # tune tokens per part
python split_docs.py --dry-run       # preview changes; write/delete nothing

# 2. Embed the parts (GPU, no model server needed):
python rag_learn.py                  # re-embeds changed parts, prunes removed ones
```

Example (the 1 077-page CLI reference in `source_docs/`): 62 parts,
~9 900 chunks, embedded in ~40 s on the GPU — versus only ~35 pages searchable
if left as one file.

> **Limitation:** splitting is by paragraph + token budget — robust and lossless
> but not *semantically* aligned, so a command entry can occasionally straddle a
> part boundary. Only worth a structure-aware split (one file per command/section)
> if you find retrieval clipping individual definitions.
>
> **Scanned/image-only files** have no extractable text; the splitter skips them
> with a clear message rather than writing empty parts. Use the OCR path for those.

---

## 5d. Hybrid retrieval — dense + BM25 (default on)

Retrieval fuses two complementary searches instead of relying on embeddings alone:

| Channel | Strength | Weakness |
|---------|----------|----------|
| **Dense** (cosine over bge-m3 vectors) | meaning, paraphrase, co-reference | rare exact tokens get blurred |
| **Lexical** (BM25 over chunk text) | exact terms: error codes, API names, identifiers, part numbers | no notion of meaning |

The two rankings are merged with **Reciprocal Rank Fusion (RRF)**:
`score = Σ 1/(K + rank)` over each ranking a chunk appears in (`K = 60`). RRF
needs no score normalisation and is robust to the two scorers' very different
scales. Dense ranks **every** chunk; lexical only boosts chunks that actually
contain a query term — so a pure-meaning match still wins on the dense side,
while an exact-term match gets a lexical lift.

### Why it matters here

Pure dense search routinely *under-ranks* the chunk that literally contains a
command name or code. On the CLI guide, the query `dot1x guest-vlan
timeout` returned dense-only results where the actual command syntax was **not
in the top 5**; with hybrid on, the top 5 were all the exact command chunks.
For a command/reference corpus this is a decisive upgrade.

### Cost & design fit

BM25 is **pure Python** — no extra model, no VRAM, no network. The lexical index
is built lazily from the chunk text and rebuilt only when the store changes
(tracked by a version counter in `InMemoryVectorStore`), so queries stay fast.
This matters because the Copilot-chat proxy already runs bge-m3 on the CPU to
keep the GPU free for the LLM.

### Control

- `"hybrid": true` in `rag.json` (default). Set `false` for dense-only (the
  original behaviour) — useful to A/B the difference.
- Backward-compatible: `InMemoryVectorStore.search()` does pure dense when no
  query text is passed, so `smoke_test.py` is unaffected.
- Implementation: `InMemoryVectorStore._bm25_scores()` + the RRF fusion in
  `.search()`; both `rag_proxy.py` and `LateChunkingRAGPipeline.query()` pass the
  query text so the Copilot chat box and the terminal REPL both get hybrid.

---

## 5e. Use case — generating device configs from a CLI reference

A command/reference guide (e.g. the CLI guide in `docs/CLI_guide_X.X/`)
makes this pipeline usable as a **config-generation assistant**: ask in plain
English and get a CLI command sequence grounded in the guide's real syntax,
with `[Chunk N | file]` citations you can verify.

### Why it works

- Retrieval pulls the relevant command chunks (syntax, parameters, defaults,
  the worked example), and the model assembles them into a sequence.
- **Hybrid retrieval (§5d) is critical here** — config quality depends on exact
  command and parameter names, which is exactly what the BM25 channel rescues.
- Example: *"enable dot1x guest-vlan with a 60s timeout on gi1/0/4"* retrieves
  the `dot1x guest-vlan`, `dot1x guest-vlan timeout`, interface-context and
  example chunks, then the model composes the commands and cites each.

### Caveats (important)

1. **The guide is syntax, not recipes.** It documents commands individually and
   rarely shows a full working config. The model must *compose* — ordering, mode
   transitions (`config` → `interface` → `exit`), and glue between commands are
   where it can hallucinate or mix in CLI dialects from pretraining.
2. **One retrieval pass can miss commands.** A real config touches many commands
   across the 62 parts. `top_k=30` helps; a broad "configure the whole switch"
   request will under-retrieve. **Scope each request to one feature.**
3. **Nothing validates the output.** It is a *draft* — verify exact values and
   test in a lab before applying to hardware.
4. **Model quality gates it.** Avoid IQ1/IQ2 quants (§6) — config generation
   needs tight instruction-following to stay faithful to retrieved syntax.

### How to make it reliable

- Ask **narrow, one-feature-at-a-time** prompts, not the whole config at once.
- **Force per-command citations** so every line traces to a chunk you can check.
- Optionally set a **config-oriented `system_prompt`** in `rag.json`, e.g.:
  > "Output only valid CLI commands in the order entered, one per line, each
  > followed by its `[Chunk N | file]` source. If a required command is not in
  > the retrieved context, say so rather than inventing it."
- For broad tasks, raise `top_k` (terminal: `top-k 8`) to pull more candidates.

---

## 5f. Multi-query + conversation-aware retrieval (default on)

One short LLM call per question (~1–3 s) makes retrieval much smarter:

1. **Standalone rewrite (conversation-aware).** The proxy passes the last few
   chat turns to the model, which rewrites the question so it stands alone.
   A follow-up like *"and how do I delete it?"* becomes *"How do I delete a
   VLAN on a network switch?"* before anything is embedded. Without this, the
   raw follow-up retrieves generic "delete" chunks from the wrong topics
   (measured: all top-4 hits wrong; with it, the `no vlan`-family chunks rank
   first).
2. **Alternative phrasings (multi-query).** The same call also produces
   `multi_query_variants` (default 2) rephrasings with different vocabulary.
   Every variant runs the full hybrid search; the ranked lists are fused with
   RRF; the cross-encoder then reranks the merged pool against the standalone
   rewrite. Questions worded differently from the document stop missing.

Control it in `rag.json`: `"multi_query": false` restores single-query
retrieval; `"multi_query_variants": 0` keeps only the standalone rewrite
(still conversation-aware). If no LLM is connected or the rewrite call fails,
retrieval silently falls back to the original single-query path — expansion
can never break a query.

---

## 6. Model selection guide for RAG

> **Key principle:** Retrieval quality = f(embedding model), NOT f(LLM size).
> The LLM's role in RAG is **synthesis**, not knowledge storage.
> A well-prompted 14 B model + good retrieval outperforms a raw 70 B.

### Embedding model (always `BAAI/bge-m3`)
- 570 M parameters, 8 192-token context, hidden_dim = 1 024
- Runs separately on your RTX 4070 Ti SUPER via CUDA
- Downloaded once to `~/.cache/huggingface/hub/models--BAAI--bge-m3`
- Do **not** change this unless you also re-embed all stored documents

### LLM recommendations from your bat files

| Use case | Best choice | Why |
|----------|------------|-----|
| Technical specs / precise Q&A | `run-DeepSeek-R1-14B.bat` | Reasoning traces ground answers; Q4_K_M quality |
| General documents / summaries (current default) | `run-Qwen3.8-27B-optimized.bat` | 80 K context, q4_0 KV, ~3× faster generation than Qwen3.6 (measured 2026-08-16) |
| Fast iteration / broad Q&A | `run-Qwen3.6-35B-A3B-MTP-IQ2_M-nommproj.bat` | MoE: 35 B params but only 3 B active → fast |
| Multimodal docs (PDFs with diagrams) | `run-Qwen3.8-27B-multimodal.bat` | 48 K context + mmproj: vision + text RAG |
| Russian-language documents | `run-Qwen3.6-35B-A3B-REAM-160-ru-agent-MXFP4-MTPLess.bat` | ru-agent fine-tune |
| Coding / technical specs | `run-Qwopus3.6-27B-Coder-MTP-Q3_K_S.bat` | Coder fine-tune + mmproj |

### Why NOT to use IQ1/IQ2 quantisations for RAG
At very low quantisation (IQ1, IQ2), the model loses instruction-following
precision. Since RAG requires the model to follow strict citation and
grounding rules from the system prompt, poor instruction-following means
poor RAG quality regardless of model size.

---

## 7. The RAG system prompt (RAG_SYSTEM_PROMPT)

Injected as the `system` message on every call. Designed to:

1. **Explain Late Chunking context** — tells the LLM that passages carry
   full-document semantic context (so it doesn't over-qualify retrieved text).
2. **Enforce 6-step reasoning protocol** — READ → IDENTIFY → SYNTHESISE →
   CITE → FLAG conflicts → DECLARE confidence.
3. **Require `[Chunk N | filename]` citations** — creates a verifiable
   audit trail back to source documents.
4. **Demand confidence declaration** — HIGH (direct evidence) / MEDIUM
   (partial) / LOW (inferred). Surfaces partial-coverage cases.
5. **Hard grounding rules** — no outside knowledge, exact values for specs.

You can override it by setting `"system_prompt"` in `rag.json`
(`null` = use this built-in default).

---

## 8. Known issues & fixes applied

### `ModuleNotFoundError: No module named 'transformers.onnx'`
- **Cause:** `jinaai/jina-embeddings-v2-base-en` uses a cached
  `configuration_bert.py` that imports `from transformers.onnx import OnnxConfig`,
  which was removed in transformers v5.
- **Fix:** Switched embedding model to `BAAI/bge-m3` (fully compatible
  with transformers 5.x, same 8 K context window).

### `UnicodeEncodeError: 'charmap' codec can't encode character '\u2713'`
- **Cause:** Windows cmd.exe defaults to cp1252 code page, which cannot
  encode box-drawing characters (✓ ◆ ║ ═ etc.) used in the menus.
- **Fix:** All bat launchers now set `PYTHONIOENCODING=utf-8`,
  `PYTHONUTF8=1`, `chcp 65001`, and pass `-X utf8` to Python.
  The pipeline also calls `sys.stdout.reconfigure(encoding='utf-8')` at startup.

### `Start-Process` not recognised in PowerShell
- **Cause:** The VS Code integrated terminal PowerShell session accumulated
  state corruption from long-running async commands, breaking built-in cmdlets.
- **Fix:** Use `& "path\to\script.bat"` directly, or open a fresh terminal.

### "14 running servers detected" (old behaviour — removed)
- **Was:** the pipeline parsed all `run-*.bat` files, built a 14-entry
  registry, and pinged each one — every config shares `port=8080`, so all 14
  reported "alive".
- **Now:** there is no registry. The pipeline connects to the single
  `host:port` in `rag.json` and reads the model from the server directly, so
  exactly one model is ever shown — whichever one is actually running.

### `no_think` — skip chain-of-thought for fast, direct RAG answers
- **Goal:** for thinking models (Qwen3/Qwopus) skip the chain-of-thought so RAG
  answers come back fast and direct. With thinking ON, the model can spend its
  whole token budget on the `<think>` trace and return an **empty answer**
  (`finish_reason=length`, 0 chars of content) — the classic "RAG stopped
  working" symptom.
- **Current implementation:** send `chat_template_kwargs: {"enable_thinking":
  false}` in the request. llama-server (with `--jinja`) feeds it to the Qwen3
  chat template. The system prompt is left completely untouched. See
  `LlamaServerClient.generate(enable_thinking=...)` and
  `LateChunkingRAGPipeline._model_understands_no_think()`.
- **The literal `/no_think` token does NOT work on this server.** Tested
  directly against Qwen3.6-27B: with `/no_think` prepended to the prompt the
  model *still* emits a 1500–3000 char `<think>` trace. At the pipeline's
  512-token budget that trace eats the whole budget → empty answer. It only
  *appeared* to work in `smoke_test.py` because that script uses 2048 tokens
  (enough to think AND answer). `enable_thinking=false` gives 0 thinking chars
  and a clean answer at 512 tokens. (Fixed 2026-08-18: `smoke_test.py` now uses
  the same `enable_thinking` gate as the pipeline; the dead `/no_think` token
  is gone, and it no longer pollutes the query embedding. See §21.)
- **Gating:** only sent for `qwen3`/`qwopus` model ids; reasoning models
  (DeepSeek-R1, QwQ) and everything else are left alone (flag not sent).
- **Config:** `"no_think": true` in `rag.json` (default true). Set false to let
  thinking models reason out loud.
- **Requires `--jinja`:** the server log line `init: chat template, thinking =
  1` confirms jinja + a thinking template are active, which is what makes the
  `enable_thinking` flag take effect.
- **Proxy fix (2026-08):** the proxy used to match the Qwen check against the
  request's own `model` field. Clients set that field to their own names
  (Copilot sends its gateway ids, never the GGUF's), so the flag never fired
  through the proxy. The check now uses the model REALLY loaded on the
  connected server. Verified: a raw request through :8090 with `"model":
  "any"` gets a direct answer with zero thinking tokens.

---

## 9. Step-by-step workflow

---

### STEP 1 — One-time setup  *(do this once, ever)*

```
Install dependencies:
  Double-click  RAG_project\install_rag_deps.bat
  — OR —
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install transformers accelerate numpy requests tqdm
  pip install pypdf beautifulsoup4 lxml Pillow
```

The `BAAI/bge-m3` embedding model (~2.3 GB) downloads automatically on
first run and is cached in `~/.cache/huggingface/` — never downloaded again.

---

### STEP 2 — Prepare your documents  *(once per project, then as needed)*

```
1. Copy any PDF / MD / HTML / DOCX / TXT files into:

     C:\<your-folder>\RAG_project\source_docs\

2. Double-click  run_split_docs.bat   (or: python split_docs.py)

   → it splits each document into searchable parts under  docs\
     and keeps them in sync (re-split on change, removed when deleted).

That's it. No conversion, no preprocessing. EVERY document goes through
source_docs/ — docs\ is generated output, never edited by hand.
Supported: .pdf  .html  .htm  .md  .txt  .rst  .docx
           .py  .json  .csv  .jpg  .png  .webp  (images via OCR)
```

(`docs\` is `docs_dir` in `rag.json` — that's what the pipeline embeds. The
split tool's input folder is `source_docs\`.)

---

### STEP 2b — Review rag.json  *(optional — defaults are sensible)*

```
Open RAG_project\rag.json and confirm:
  server.port        → matches the port your bat file uses (default 8080)
  top_k              → chunks retrieved per query (default 4)
  system_prompt      → null = built-in default, or your own text

Nothing model-specific goes here — the model is detected at runtime.
```

---

### STEP 2c — Learn (embed) the parts on the GPU  *(see §0c)*

```
After splitting (STEP 2), embed the parts. The proxy CAN do this itself on the
CPU before your first question, but the GPU is far faster and won't stall it:

  1. (best) stop the chat model, so bge-m3 gets the whole GPU
  2. Double-click  RAG_project\run_rag_learn.bat        (or: python rag_learn.py)
       → embeds docs/ on the GPU, saves the cache, exits.  NO server needed.

  Output:
    LEARNING — embedding your documents into the vector cache
    [Cache] Saved 31 chunk(s) → vector_cache_bge-m3.npz
    DONE — 31 chunk(s) from 2 document(s) | 1 embedded this run | 2.4s on CUDA

The cache is shared, so the proxy (and rag_run.py) reuse it with no re-embedding.
```

---

### STEP 3 — Start the model  *(Terminal 1, keep open)*

```
Double-click ANY model launcher, e.g.:
  C:\<your-folder>\run-Qwen3.8-27B-optimized.bat

Wait until you see in the console:
  llama server listening at http://127.0.0.1:8080

DO NOT close this window. The model server must stay running.
The pipeline auto-detects whichever model you launched.
```

To verify it's alive:  `Double-click RAG_project\ping_server.bat`

---

### STEP 4 — Start the RAG proxy  *(Window 2, keep open)*

This is what makes the **VSCode Copilot chat box** answer from `docs/`.
(One-time: Copilot's `serverUrl` is already pointed at the proxy — see §0b.)

**First run** — embeds all docs, saves cache (takes seconds per document):
```
Double-click  RAG_project\run_rag_proxy.bat
   — or —  cd C:\<your-folder>\RAG_project ; python rag_proxy.py

Output:
  [Embedder] Loaded from local cache (offline — no download).  ← bge-m3 on CPU (0 GB VRAM)
  [Embedder] Ready. hidden_dim=1024
  [Proxy] Listening on http://localhost:8090  → forwarding to :8080
  [Docs] New: spec.pdf …
  [Cache] Saved 28 chunks → vector_cache_bge-m3.npz

  ================================================================
     [Ready] YOUR docs/ FOLDER IS LOADED — 1 document(s), 28 chunks searchable.
  ================================================================
```
Leave this window open. The model name is whatever the running server reports —
connect to a different model and it updates automatically.

**Every run after that** — cache loads instantly, no re-embedding:
```
Output:
  [Cache] Restored 28 chunks from vector_cache_bge-m3.npz
  [Ready] YOUR docs/ FOLDER IS LOADED — 28 chunks searchable.
```

---

### STEP 5 — Ask questions in the VSCode Copilot chat box

Just type your question in the Copilot chat box — no commands, no prefixes:
```
What are the voltage limits in section 3?
Summarise the installation requirements
What does the spec say about operating temperature?
```

Each question:
1. The proxy embeds your question with `bge-m3` (on CPU) → cosine search → top-k chunks retrieved
2. The proxy attaches those chunks to your message → forwards to llama-server (:8080)
3. The model answers using ONLY the retrieved text
4. `[Chunk N | filename]` citations shown in the answer

---

### Alternative: terminal REPL (`rag_run.py`)

Prefer a terminal, or not working inside VSCode? `rag_run.py` does the exact
same retrieval (same cache, same `docs/`) from a terminal instead of the
Copilot chat box. Use **either** the proxy **or** the REPL at a time — they
share the one GPU server.

**Start it (Window 2 instead of the proxy):**
```
cd C:\<your-folder>\RAG_project
python rag_run.py

First run — embeds all docs, saves cache:
  [Embedder] Ready. hidden_dim=1024
  [Connected]  Qwen3.8-27B-Q3_K_S.gguf  |  ctx=65,536
  [Cache] Saved 28 chunks → vector_cache_bge-m3.npz
     ✓  YOUR docs/ FOLDER IS LOADED AND READY — just ask.
  >

Every run after — cache loads instantly:
  [Cache] Restored 28 chunks from vector_cache_bge-m3.npz
  >
```

**Ask questions, plus terminal-only commands** (these work only in the REPL,
not in the Copilot chat box — see the full set in §5):
```
> What are the voltage limits in section 3?
> top-k 5           ← retrieve more chunks for broader questions
> model             ← check which model and how many chunks are loaded
> store             ← list all ingested documents
```

---

### STEP 6 — Update documents  *(fully automatic)*

```
Just add, edit, replace, OR delete files in docs/.

Nothing to type. Before your next question — whether you ask in the Copilot
chat box (proxy) or the terminal REPL — the pipeline rescans docs/:
  • new / changed files are embedded (mtime-aware, only what changed)
  • deleted files have their chunks dropped automatically

  (proxy window / REPL shows:)
  [Docs] New: spec_v2.pdf …
  [Docs] Removed (file no longer on disk): old_spec.pdf
  [Cache] Saved 31 chunks → vector_cache_bge-m3.npz

Unchanged files are skipped silently. No restart of the model, the proxy, or
the script. (`clear` still does a full wipe; `docs`/`ingest <path>` are for
manual, one-off ingestion of paths outside the docs/ folder — both are
terminal-REPL commands.)
```

---

### STEP 7 — Send an image  *(multimodal only)*

```
> image C:\path\to\diagram.png
> image C:\path\to\photo.jpg  What components are shown in this schematic?

Requires a multimodal model (one launched with --mmproj). The pipeline
detects vision support from the server's /props — type `model` to check.
Bypasses RAG — image goes directly to the LLM vision encoder.
```

---

### STEP 8 — Switch models  *(without re-ingesting docs)*

```
1. Close the old bat console window (or Ctrl+C)
2. Double-click a different run-*.bat
3. Wait for "server listening"
4. Keep the proxy (or rag_run.py) running — it auto-detects the new model on
   the next question. Cache is shared, so no re-embedding is needed.
```

---

### STEP 9 — Exit

```
Copilot chat box (proxy): just close the run_rag_proxy.bat window.
Terminal REPL:            type  > exit

Output (REPL):
  [Cache] Saved 28 chunks → vector_cache_bge-m3.npz
  [Bye]

The model server keeps running in Terminal 1. The cache is already on disk, so
next time you start the proxy (or rag_run.py) it reconnects instantly.
To put Copilot back to normal: set serverUrl back to :8080 and stop the proxy (§0b).
```

---

### Summary table

("RAG" below = the proxy `run_rag_proxy.bat`, or `rag_run.py` if you use the
terminal alternative.)

| Action | What to do | Restart model? | Restart RAG? |
|--------|-----------|----------------|--------------|
| First run | Steps 1–5 (start model → start proxy → ask in Copilot) | — | — |
| Daily use | Steps 3–5 | Only if it was closed | Only if it was closed |
| Add new doc to docs/ | Just copy the file in — auto-detected | No | No |
| Edit existing doc | Just save it — auto re-embedded | No | No |
| Delete a doc from docs/ | Just delete it — its chunks auto-removed | No | No |
| Switch LLM | Close bat, open any other `run-*.bat` | Yes | No — auto-detected |
| Use images | Start a multimodal model (terminal REPL `image` cmd) | Only if needed | No |
| Change port / top-k / prompt | Edit `rag.json` (or pass a flag) | No | Yes |

---

## 11. Model independence — does it matter which model is running?

### For retrieval — NO

`bge-m3` always does the searching, regardless of which LLM is active.
The same chunks are returned for the same question no matter what is in
`llama-server`. The `vector_cache_*.npz` is fully reusable across models.

### For generation — YES

The retrieved chunks are identical; how they are synthesised into an answer
depends entirely on the running model:

| Model | Strength |
|-------|---------|
| DeepSeek-R1-14B | Structured reasoning, precise citations, technical specs |
| Qwen3.8-27B optimized (current default) | Fluent synthesis, strong instruction-following, ~3× faster than Qwen3.6 |
| Qwen3.6-35B-A3B MoE | Fastest responses, broad Q&A |
| Hermes-27B | Conversational tone, good summaries |
| Ru-agent MXFP4 | Answers in Russian |
| Qwopus Coder | Better code formatting, technical output |
| Qwen3.8-27B multimodal | Required for `> image` command (mmproj) |

### The server / client relationship

```
Window 1:  run-*.bat            ← server — keep running, never restart for RAG
Window 2:  run_rag_proxy.bat    ← PRIMARY client (Copilot chat box) — restart freely, cache survives
           (or python rag_run.py — the terminal-REPL alternative client)
```

Restarting the proxy (or `rag_run.py`) does not affect the model. Switching to a different
bat file (different GGUF) does not require re-ingesting documents — the
`vector_cache_*.npz` built by `bge-m3` works with any LLM.

### Decision guide

| Need | Action |
|------|--------|
| Better answer quality | Switch bat file, keep same cache |
| Answer in Russian | Start ru-agent bat, keep same cache |
| Send an image | Start a multimodal bat (mmproj), use `> image` |
| Documents changed | Nothing — auto-detected before your next query |
| Switched embedding model | Delete `vector_cache_*.npz`, re-ingest |

### Live adaptation — the pipeline tracks the running model

Two things happen automatically at query time, both driven by the live server
(no restart, no config):

**1. Model-swap detection.** Before each query the client does one cheap
`GET /v1/models`. If you closed the bat and started a *different* model on the
same port, it notices the new id, re-reads `/props`, and rebuilds the
connection (fresh context size, vision flag, sampling defaults):
```
[Model] Server now running a different model → Gemma-4-26B-QAT.gguf
```
Type `model` any time to force a refresh and see the current model.

**2. Context-window budgeting.** The model's `ctx_size` (from `/props`) is a
real budget, not just a display value. Before sending a query the pipeline
estimates the prompt size and:
- caps the answer length so prompt + answer fit the window,
- drops the lowest-ranked retrieved chunks if the context block is too big
  (hits are sorted best-first, so the most relevant survive),
- warns when it had to trim or cap:
```
[ctx] Trimmed 2 low-ranked chunk(s) to fit the 8,192-token context window (2 of 4 chunks sent).
```
A big-context model (e.g. 65 K) effectively never trims; a small one degrades
gracefully instead of erroring.

### Add a new document format
In `late_chunking_rag.py`, extend `DocumentLoader.SUPPORTED` and add a
`_load_xxx()` static method following the existing PDF/HTML pattern.

### Add a new model
Nothing to configure. Launch any llama-server (any `run-*.bat`, or your own
command) on the host/port in `rag.json`, then run the pipeline — it discovers
the model from the server. To point at a different port, edit
`server.port` in `rag.json` or pass `--port`.

### Switch to a persistent vector store
The current `vector_cache_*.npz` already persists between sessions.
For higher-throughput or multi-user scenarios, replace `InMemoryVectorStore` with:
- **Chroma** (`pip install chromadb`) — SQLite-backed, zero config
- **Qdrant** (`pip install qdrant-client`) — production-grade, filtered search
- **pgvector** — PostgreSQL extension for SQL-native vector search

The interface is: `upsert(chunks)`, `search(query_vec, top_k)`,
`remove_by_source(source_path)` — drop-in replacement. Removal keys on the
FULL file path, not the bare filename: same-named files in different folders
(e.g. `docs/<A>/part_01.md` and `docs/<B>/part_01.md`) must never collide.

### Switch embedding model
1. Change `embed_model` in `rag.json`
2. **Delete the old `vector_cache_*.npz`** — vectors from different models
   are not comparable; the old cache must be discarded
   (a different embed model writes a new cache file automatically)
4. Restart — all docs will be re-embedded with the new model

---

## 12. Is this "learning on the fly"?

**Colloquially — yes, the behaviour looks exactly like it.**  
**Technically — no. The model never changes.**

### What "learning on the fly" would actually mean
The model's weights update as new information arrives — called **continual
learning** or **fine-tuning**. It requires gradient descent, is expensive,
slow, and risks the model forgetting previously learned knowledge.

### What RAG actually does
The model weights are **frozen forever**. What changes is the text placed in
front of the model at the moment it answers. The correct technical term is:

> **Dynamic context injection** — or — **in-context knowledge augmentation**

### The behaviour comparison

| Capability | Fine-tuning | RAG (this pipeline) |
|-----------|------------|---------------------|
| New doc available in seconds | No — hours/days | Yes — `> docs` |
| Model "forgets" on demand | No | Yes — `> clear` |
| Works with any LLM without retraining | No | Yes |
| GPU required to "learn" new doc | Yes | No |
| Knowledge survives model swap | No | Yes — cache is reusable |
| Model weights change | Yes | **Never** |

### The right analogy

Not "learning on the fly" but **"reading on the fly"**.

You give the model a printed excerpt from the relevant document at the
moment it answers — rather than teaching it during training. The model was
always capable of reasoning over text; RAG controls *which* text it reads
before answering.

> A doctor who memorised a textbook = fine-tuned model  
> A doctor who looks up the latest guidelines before answering = RAG  
>
> The second doctor is not "learning" — they are retrieving.

---

## 13. How many documents can go into docs/ — risks and limits

### Limit 1 — Document length  *(most important)*

`bge-m3` processes **max 8 192 tokens per document** in one forward pass.
If a document is longer it is **silently truncated** — the tail is never embedded.

```
~8 192 tokens ≈ 30–40 pages of dense text
```

**Risk:** Long technical manuals, full standards, large codebases — the end is cut off.

**Fix:** Put big files in **`source_docs/`** and run **`split_docs.py`** (see §5c)
— it splits them into token-budgeted parts under `docs/` automatically, and
keeps them in sync (re-split on change, parts removed when the source is
deleted). For a quick manual split you can instead break a file into sections
by hand:
```
spec_part1_intro.pdf
spec_part2_electrical.pdf
spec_part3_mechanical.pdf
```

---

### Limit 2 — Retrieval quality dilution

The more chunks in the store, the harder cosine search finds the right ones.
With 50 documents retrieval is sharp. With 500 mixed unrelated documents,
relevant chunks compete with noise.

**Risk:** Wrong chunks retrieved → wrong or hallucinated answers.

**Fix:**
```
> top-k 5        ← retrieve more candidates
> top-k 8        ← for broad questions across many docs
```
Or keep `docs/` topic-focused — for unrelated domains, point `--config` at a
separate `rag.json` with its own `docs_dir` (and a different `embed_model`
gives a separate cache file automatically).

---

### Limit 3 — LLM context window

Retrieved chunks must fit in the 65 K context window alongside the system
prompt and your question.

```
System prompt:     ~500 tokens
top-k=4 chunks:    ~800 tokens   (200 tokens avg per chunk)
Your question:     ~50 tokens
                   ─────────────
Total:             ~1 350 tokens   ← well within 65 K
```

Even `top-k=30` stays under the limit. **This limit is almost never hit.**

---

### Limit 4 — Cache file size and load time

```
1 chunk  ≈  4 KB in JSON  (1 024 floats + text + metadata)
100 docs × 30 chunks avg =   3 000 chunks ≈  12 MB  → loads in < 1 sec
500 docs × 30 chunks avg =  15 000 chunks ≈  60 MB  → loads in 2–3 sec
5 000 docs               = 150 000 chunks ≈ 600 MB  → switch to Chroma
```

---

### Practical guide

| Corpus size | Behaviour | Recommendation |
|------------|-----------|----------------|
| < 50 docs | Perfect | No changes needed |
| 50–200 docs | Good, watch retrieval quality | Increase `top-k` to 5–6 |
| 200–500 docs | Slower load, some noise | Split by topic, separate cache per topic |
| 500+ docs | Cache heavy, retrieval degrades | Switch to Chroma or Qdrant |
| Any doc > 30 pages | Truncation risk | Split document into sections first |

---

## 14. VRAM budget — RTX 4070 Ti SUPER (16 GB)

### When llama-server is running alone

| Component | VRAM |
|-----------|------|
| Qwen3.6-27B Q3_K_S weights (99 layers on GPU) | ~10.5 GB |
| mmproj-F32 vision encoder | ~0.8 GB |
| KV cache q4_0 @ 65 K ctx (VRAM portion) | ~1.0 GB |
| CUDA runtime + buffers | ~0.3 GB |
| **Subtotal** | **~12.6 GB** |

The table above is the Qwen3.6 breakdown. The current default,
Qwen3.8-27B Q3_K_S, measures ~14.7 GB total at 80 K ctx text-only and
~14.9 GB at 48 K ctx with vision (2026-08-16) — ~1.7 GB headroom, so the
GPU reranker still fits alongside.

### When the terminal `rag_run.py` is also running

(This is the terminal alternative — it loads bge-m3 on the **GPU**. The primary
Copilot-chat proxy avoids this cost entirely; see the note below.)

| Additional component | VRAM |
|----------------------|------|
| BAAI/bge-m3 (Python/PyTorch process) | ~1.1 GB |
| **Total concurrent** | **~13.7 GB** |

Headroom: **~2.3 GB** — sufficient but not generous.

> **The primary Copilot-chat proxy (`rag_proxy.py`) runs bge-m3 on the CPU, not the GPU.**
> It sets `CUDA_VISIBLE_DEVICES=-1`, so it adds **0 GB** of VRAM — embedding one
> short query on CPU takes a fraction of a second. This matters because a large
> context window can leave very little VRAM free (a 132K window fills the card
> to ~15.9/16.4 GB on its own); loading bge-m3 on the GPU there would OOM and the
> model would hang/abort. With the embedder on CPU the GPU stays 100% for the LLM.
>
> **Tip:** if a big-context model feels tight, lower `--ctx-size`. Dropping the
> "optimized" launcher from 132K → 100K (`--ctx-size 102400`) frees ~1.2 GB
> (measured 15.96 → 14.8 GB used) and is plenty for normal documents.

### Risks

**OOM during embedding of a very long document**
`bge-m3` briefly spikes ~0.5 GB extra during the forward pass of an 8 192-token document.

**KV cache overflow**
`--cache-type-k/v q4_0` halves KV cache size. Without it, 65 K context
would need ~5 GB — impossible alongside the model weights.
The remainder spills to CPU RAM (costs speed, saves VRAM).

**Parallel processes competing**
Running LM Studio, another llama-server, or Stable Diffusion alongside
this setup will cause OOM.

### If you hit VRAM pressure

| Problem | Fix |
|---------|-----|
| OOM on startup | Reduce `--ctx-size` to `32768` in the bat (saves ~0.5 GB) |
| OOM when learning a big/long doc | **Stop the model and run `run_rag_learn.bat`** — embeds on the GPU with no model loaded, so `bge-m3` has the whole card (§0c) |
| OOM during embedding (model running) | Reduce `MAX_EMBED_TOKENS` to `4096` in `late_chunking_rag.py`, or pre-learn with the model stopped (above) |
| Want more headroom | Use a bat without `--mmproj` when not using images |
| Still tight | Switch to Q3_K_XS or IQ4_XS quantisation (saves ~1 GB) |

---

## 15. Which files you actually use day-to-day

You only ever interact with **three things**:

```
run-<your-model>.bat                  ← double-click to start the model
run_rag_proxy.bat                     ← double-click to start the RAG proxy, then leave open
VSCode Copilot chat box               ← where you actually ask your questions
```

(Prefer a terminal? Replace the proxy + chat box with `python rag_run.py` —
the alternative. Same docs, same cache. See §9. On Linux, use the `.sh`
twins: `./run_model.sh model.gguf` and `./run_rag_proxy.sh` — see §17.)

All other files are either automatic or one-time:

| File | Your interaction |
|------|-----------------|
| `rag.json` | Optional — edit only to change server/docs/prompt/top-k |
| `run_rag_learn.bat` | Optional — double-click to pre-learn big batches on the GPU (§0c) |
| `rag_learn.py` | Run by the learn bat — embeds `docs/`, needs no server |
| `split_docs.py` | Run after adding big files to `source_docs/` — splits them into searchable parts under `docs/` and keeps them synced (§5c) |
| `run_split_docs.bat` | Double-click to run `split_docs.py` (sync `source_docs/` → `docs/`) |
| `run_rag_proxy.bat` | **You double-click this** (starts the Copilot-chat proxy) |
| `rag_proxy.py` | Run by the bat — the proxy behind the Copilot chat box |
| `rag_run.py` | Alternative — run this only if you prefer the terminal REPL |
| `late_chunking_rag.py` | Imported automatically — never run directly |
| `install_rag_deps.bat` | One-time only — already done |
| `run_rag.bat` | Convenience wrapper for the terminal `rag_run.py` |
| `ping_server.bat` | Optional — troubleshooting only |
| `smoke_test.py` | Only if something breaks |
| `run_rag_eval.bat` / `rag_eval.py` | Weekly — `--log-report`, then tune by measurement (§19) |
| `vector_cache_*.npz` | Auto-created and updated — never edit |
| `NOTES.md` | Reference only |

---

## 16. Configuration: one rag.json for everything

There are no per-model config files anymore. The old per-bat
`run-*.rag.json` profiles and the bat-file registry are gone — a single
`RAG_project\rag.json` configures the whole pipeline regardless of which model
is running (see §4 for the full field reference).

Why this is better:
- **Model-agnostic** — connect to any model; the pipeline reads its name and
  context size from the live server (`/v1/models`, `/props`), so nothing is
  hard-coded or guessed from a filename.
- **One place to edit** — server, docs, top-k, system prompt, generation
  params all live in one file.
- **Reusable cache** — embeddings depend only on `embed_model`, so the cache
  survives every chat-model swap.

To customise behaviour (system prompt, `top_k`, doc sources, generation
defaults), edit `rag.json`. For a one-off variant, copy it and run with
`python rag_run.py --config my-other-rag.json`.

---

## 17. Linux support

Every `.bat` has a `.sh` twin. The pipeline code is the same on both systems.
The full flow was verified on Ubuntu 24.04 (WSL2, RTX 4070 Ti SUPER):
all launchers pass, smoke test 9/9.

One-time setup:

```
./install_rag_deps.sh          # apt packages + .venv + torch (CUDA wheel if a GPU is visible)
./install_llama_server.sh      # downloads the latest llama.cpp server into ./llama-cpp/
```

Every wrapper picks up the `.venv` automatically.

Start a model:

```
./run_model.sh /path/to/model.gguf [context-size] [extra llama-server args...]
```

Defaults: 32768 context, q4_0 KV cache, flash attention, `--jinja`, port 8080.
The extra args pass straight to llama-server (for example `--n-gpu-layers 40`).

**GPU note.** llama.cpp publishes no CUDA binary for Ubuntu — the prebuilt is
CPU-only. A 27B model generates ~3.5 tok/s on CPU. Slow generation still
completes — the client watches token progress, not total time (see
`llm_timeout_s` in §4). For GPU speed, build from source once:

```
./install_llama_server.sh --build-cuda      # one command, ~10 minutes
```

The flag installs the toolchain, builds `llama-server` with CUDA, and replaces
the whole `llama-cpp/` folder. The whole folder matters: the binary must sit
next to ITS OWN shared libraries — copying only the binary keeps the old CPU
`libggml*.so` next to it and the server silently stays on CPU.

**WSL2 notes.** CUDA passthrough works out of the box (`nvidia-smi` inside
WSL). Model files can load from `/mnt/c/...` (slower first load, then fine).
WSL uses NAT networking by default: a llama-server running on Windows is NOT
reachable as `localhost` from inside WSL — run the server inside WSL instead.

**Native Ubuntu.** Everything above applies unchanged, with one extra step:
install the NVIDIA driver first (`sudo ubuntu-drivers install`, then reboot;
`nvidia-smi` must work BEFORE `./install_rag_deps.sh` runs, because that
script picks the CUDA or CPU torch wheel by probing `nvidia-smi`). The WSL2
NAT note does not apply. A headless native server is actually the best case:
no desktop uses the GPU, so the full VRAM belongs to the models.

**Rented GPU VM (IaaS).** The deployment target is an Ubuntu VM with an
NVIDIA GPU. It is exactly the Native Ubuntu case above: install the driver,
run `./install_rag_deps.sh` (it picks the CUDA torch wheel), then
`./install_llama_server.sh --build-cuda`, then the normal split → learn →
serve → ask flow. A headless GPU VM gives the models the full VRAM.
Two rules for any rented VM:
- SECURITY: the proxy has no password and binds to `0.0.0.0`. On a rented VM,
  bind it to `127.0.0.1` and reach it through an SSH tunnel, or put a
  firewall in front that allows only your own IPs. Never expose :8090 or
  :8080 to the open internet as-is.
- Size the GPU to the model: the weights plus the KV cache must fit VRAM
  (see §14 for the budget arithmetic). A CPU-only VM also works as a
  fallback — the scripts auto-pick CPU builds; use a small 7–8B Q4 model
  there and the streamed watchdog (§4) keeps slow answers alive.

---

## 18. Evaluation — measure retrieval, don't guess (`rag_eval.py`)

Retrieval tuning without measurement is guesswork. The harness scores the
pipeline against a **golden set**: real questions with known-correct sources
and answer facts. Run it before and after any change to chunking, retrieval
parameters, or prompts — the numbers tell you whether the change helped.

Setup (one time): copy `eval_set.example.json` to `eval_set.json` and fill it
with questions about YOUR documents. The set and all results are git-ignored —
they describe your private content.

```
run_rag_eval.bat / ./run_rag_eval.sh              # full eval (needs a server)
run_rag_eval.bat --retrieval-only                 # no server needed
run_rag_eval.bat --log-report                     # the weekly report (§19)
run_rag_eval.bat --embed-device cpu               # optional: force CPU (auto already
                                                  #   picks CPU when free VRAM < ~5 GB)
run_rag_eval.bat --save eval_results\baseline.json
run_rag_eval.bat --compare eval_results\baseline.json     # deltas + regressions
run_rag_eval.bat --min-hit-rate 0.9 --min-answer-rate 0.8 # gate: exit 1
```

Both wrappers pass every flag straight to `rag_eval.py` — on Linux replace
`run_rag_eval.bat` with `./run_rag_eval.sh` (and `\` with `/` in paths), or
call `python rag_eval.py` directly.

What it measures:

| Metric | Meaning |
|--------|---------|
| hit@k | a correct source is among the top-k retrieved chunks |
| MRR | mean reciprocal rank of the first correct source (1.0 = always first) |
| answer pass rate | the answer contains the required facts, none of the forbidden strings, and is not an error |
| latency | per-question retrieval and answer times |

Tips for a good golden set:
- Use page markers (`"p0688"`) in `expected_sources` — a marker hits any part
  whose file-name page range contains that page, so the set survives
  re-splits with different budgets; part numbers do not.
- Include a **grounding control**: a question your documents cannot answer,
  with `expected_sources: []` and `answer_none_of` set to the hallucination
  you fear. A grounded pipeline must say "the context does not contain this".
- 20–50 questions is a good size. Every real question a user once asked and
  the pipeline got wrong belongs in the set.

The saved JSON records the full config (top_k, min_chunk_tokens, hybrid,
rerank, model) with every run, so a comparison is always honest about what
changed.

---

## 19. Observability + agentic retry

**Retrieval log (`"retrieval_log": true`).** Every question — proxy and REPL —
appends EXACTLY ONE JSON line to `retrieval_log.jsonl`: the question, the
expanded queries, the retrieved sources with reranker scores, timing, and
whether the agentic retry fired. (The REPL retrieves once and passes the hits
into `query(hits=...)`, so the log never double-counts and the chunks it shows
are the chunks the answer used — see §21.) The file is git-ignored (it records
your real questions). Logging failures are swallowed — observability never
breaks retrieval.

Read it with:

```
python rag_eval.py --log-report
```

The report shows: question volume, retry rate, the WEAKEST questions by
reranker score (these belong in `eval_set.json`), the most-retrieved sources,
and the slowest retrievals. This is the data that says what to tune next.

**Agentic retry (`"agentic_retry": true`).** The cross-encoder reranker
scores every candidate; its raw logit has a natural meaning: below ~0.0 the
model says "this chunk does not answer the question". When even the BEST
chunk scores below `retry_min_score`, the pipeline makes ONE extra pass:

1. An LLM call writes 3 alternative search queries — the prompt shows what
   the failed search returned, so the model picks different words (synonyms,
   the likely official term).
2. Retrieval runs again; old and new candidates merge; the reranker scores
   the merged pool.
3. The better-scoring result set wins — a retry can never make things worse.

Strong questions never enter the branch, so they pay zero cost. The retry
costs one short LLM call plus one retrieval pass, only on weak questions.
Both features measure cleanly: `rag_eval.py --compare` before/after, and the
`retried` flag in the log shows how often real questions need it.

---

## 20. Neighbor expansion — chunks travel with their neighbors

**The failure this fixes** (found by the golden set, root-caused by chunk
forensics): sentence-level chunking fragments a manual section. For the
question *"How do I reset the statistics collected for mirrored ports?"*,
retrieval correctly found the section 16.28 fragment that matches the
question semantically — "All monitored statistics are cleared. Command
Mode: Privileged EXEC" — but that fragment does not contain the command
NAME. The Syntax line (`clear switchport monitor [interface-id-list]`)
sits one chunk earlier and was never retrieved. The model, seeing the
description without the name, invented a plausible command with HIGH
confidence.

**The fix** (`"neighbor_chunks": 1`): every retrieved chunk brings its N
immediate neighbors from the same document into the LLM context — the
Syntax line now travels with its description. Three properties:

- Retrieval RANKING is untouched: neighbors only widen what the model
  reads, so eval metrics stay comparable across versions.
- The context-window auto-trim still drops the worst-ranked material
  first (neighbors are grouped with their hit, best ranks first).
- Both front ends get it: the terminal path and the Copilot proxy share
  `retrieve_for_context()`.

**Measured** (23-question golden set, vs the pre-feature reference):
the failing question went FAIL → PASS with the verbatim command; MRR
0.803 → 0.836; answers 95% → 96%; cost +2.8 s per answer (larger
context). Set `"neighbor_chunks": 0` to restore the old behaviour.

### The weekly improvement loop

The pipeline improves by measurement, not by feel. Make this a habit
(weekly, or after heavy use):

```
1. python rag_eval.py --log-report          # what did real usage look like?
2. Add the WEAKEST questions to eval_set.json (with the correct source
   and answer facts — see §18).
3. Tune ONE thing (top_k, min_chunk_tokens, rerank_candidates, a prompt).
4. python rag_eval.py --compare eval_results/<last-good>.json
5. Better? --save a new reference. Worse? revert the change.
```

Rules that keep the loop honest:
- Change one parameter per cycle — otherwise the numbers name no cause.
- Never delete a question from the set because it fails; that question IS
  the work list.
- The saved results record the config, so every comparison states exactly
  what changed.

---

## 21. Code-review fixes (2026-08-18)

A full code review found one real bug and several consistency gaps. All are
fixed. What changed and why:

**Stale-chunk removal keys on the full path.**
`InMemoryVectorStore.remove_by_source()` matched on `source_doc` (the bare
filename). Two folders can hold a file with the same name
(`docs/<A>/part_01.md` and `docs/<B>/part_01.md`). Re-embedding one file then
silently deleted the other folder's chunks. The method now matches on
`source_path` (the full path), which is unique per file. An empty path is a
guarded no-op, so in-memory chunks (their `source_path` is `""`) can never be
mass-deleted. Old caches already store `source_path` — no re-embed needed.

**One retrieval per question in the REPL.**
`rag_run.py` now uses the full `retrieve_for_context()` path (multi-query +
hybrid + rerank + retry + neighbors), the same as the proxy. It passes the
hits into `query(raw, hits=hits)`, so retrieval runs ONCE: one line in
`retrieval_log.jsonl`, and the chunks printed on screen are the chunks the
answer used. Before, the REPL showed a bare dense search and never fed the
log.

**One thinking gate, defined once.**
The Qwen3/Qwopus `enable_thinking` gate lived in two copies (pipeline and
proxy) and could drift. Both now call the shared module-level
`model_understands_no_think()` in `late_chunking_rag.py`.

**The eval harness reads the same cache as everyone else.**
`rag_eval.py` built its cache path by hand. It now calls `cache_path_for()`,
which also handles the `embed_model_path` override — so the eval can never
look at a differently-named cache than the proxy/REPL write.

**Smoke test: cache reuse + a fresh-embed probe.**
`smoke_test.py` Stage 7 loads the shared vector cache first, then ingests only
new or changed files (before, every run re-embedded the whole corpus). Because
a full cache hit would leave the document-embedding path untested, Stage 7
also embeds one small in-memory probe text on EVERY run (tokenize →
full-document forward pass → span pooling) and removes it again. The dead
`/no_think` token is gone from the test (see §8); Stage 9 uses the
`enable_thinking` gate, like the pipeline. Re-certify the baseline with a full
9/9 run next time the model server is up.

