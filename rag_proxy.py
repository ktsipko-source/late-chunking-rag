"""
rag_proxy.py  -  Make VSCode Copilot chat answer from YOUR documents
=====================================================================
A tiny OpenAI-compatible proxy that sits between GitHub Copilot's chat and
your local llama-server, and injects RAG document context on every message.

    Copilot chat  ->  rag_proxy.py (:8090)  ->  llama-server (:8080)
                       |
                       +-- embeds your question with bge-m3
                       +-- searches vector_cache_bge-m3.npz
                       +-- prepends the retrieved chunks to your message

So you keep using the Copilot chat box exactly as before, but now the model
sees the relevant pieces of your docs/ folder. No terminal, no commands.

SETUP (one time):
    1. Run this in a terminal and leave it open:   python rag_proxy.py
    2. In VSCode settings.json change:
         "github.copilot.llm-gateway.serverUrl": "http://localhost:8090/v1"
       (was :8080 -> now :8090, the proxy)
    3. Reload VSCode. Ask questions in the Copilot chat as usual.

The real llama-server still runs on :8080 — the proxy forwards to it.
Your docs/ folder and vector cache are loaded the same way rag_run.py does.
"""

import os
# The proxy runs ALONGSIDE llama-server on the same GPU. By DEFAULT we hide the
# GPU entirely so the bge-m3 embedder loads on CPU and leaves all VRAM for the
# server: a large-context model can leave <1 GB free, while bge-m3 wants ~1.1 GB,
# and loading it on CUDA would starve the server and make generations hang/abort
# (see NOTES.md §14). Embedding one short query on CPU is sub-second.
#
# EXCEPTION: when reranking is on AND rerank_device asks for the GPU, we keep the
# GPU VISIBLE so that ONLY the small (~1.2 GB fp16) cross-encoder reranker uses
# it — the much larger embedder is still pinned to CPU (config.embed_device set
# below). The reranker self-heals back to CPU if the GPU runs out of memory at
# runtime. This decision MUST be made before torch is imported (below).
import json as _json
from pathlib import Path as _Path


def _rerank_wants_gpu() -> bool:
    try:
        p = _Path(__file__).parent / "rag.json"
        d = _json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        return (bool(d.get("rerank", True))
                and (d.get("rerank_device") or "auto").lower() in ("auto", "cuda"))
    except Exception:
        return False


_GPU_FOR_RERANK = _rerank_wants_gpu()
if not _GPU_FOR_RERANK:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"   # CPU-only: hide all GPUs

import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    # line_buffering: the per-request [RAG] ON/OFF lines must appear the
    # moment they are printed, also when stdout is piped (not a console).
    sys.stdout.reconfigure(encoding="utf-8", errors="replace",
                           line_buffering=True)

import requests

from late_chunking_rag import (
    LateChunkingRAGPipeline, RagConfig, CONFIG_PATH, cache_path_for,
    model_understands_no_think,
)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
PROXY_PORT = 8090   # the port Copilot will point at (NOT 8080)
# Bind address:
#   "0.0.0.0"   = reachable from OTHER devices on your LAN (remote access).
#   "127.0.0.1" = THIS PC only (most private). Change back to this to lock it down.
# NOTE: 0.0.0.0 has NO password — anyone on your local network who reaches this
# port can query your docs and model. Keep it on a trusted network, and a
# Windows Firewall inbound rule for TCP 8090 (Private profile) must allow it.
PROXY_HOST = "0.0.0.0"

# Context-window emulation. Copilot reads the window size from /v1/models
# (meta.n_ctx) and STOPS the conversation with an error once it believes the
# window is full. We advertise the model's full TRAINED window (Qwen3.8:
# 262144) so Copilot never stops itself, while the real server keeps running
# a smaller window (e.g. 81920 for VRAM). _fit_to_ctx() bridges the gap: it
# drops the OLDEST turns and caps max_tokens so every request truly fits.
ADVERTISED_CTX = 262144   # what Copilot is told (the model's n_ctx_train)
CTX_MARGIN = 1536         # headroom for chat template / special tokens
MIN_OUTPUT_TOKENS = 1024  # always keep at least this much room for the answer

# Injection gate. With reranking on, hit.score is the cross-encoder logit.
# Measured on the golden set WITH query expansion (how the proxy really
# runs): every legitimate document question scores -3.73 or higher; live
# agent-loop chatter ("Continue", status talk) scores -4.1 to -8.9. The
# line sits between those ranges. When even the BEST hit is below it, the
# documents are irrelevant to the message: inject nothing instead of ~2000
# tokens of noise that also busts the llama-server prefix cache. Prefer
# false injects over false blocks — a missed injection silently produces an
# uncited answer, while a needless one only costs tokens. Only used when
# reranking is on; without it scores are RRF/cosine on a different scale.
RAG_MIN_SCORE = -4.0

config = RagConfig.load(CONFIG_PATH)
if _GPU_FOR_RERANK:
    # GPU stays visible for the reranker only: pin the big embedder to CPU and
    # let the reranker prefer CUDA (it auto-falls back to CPU on OOM).
    config.embed_device = "cpu"
    if not config.rerank_device:
        config.rerank_device = "auto"
UPSTREAM_HOST = "localhost" if config.host in ("0.0.0.0", "") else config.host

def _pick_upstream_port():
    """Probe the primary port, then each fallback_port — the same list
    rag_run.py uses — and return (port, is_live). This makes fallback_ports
    honest for the proxy too; previously the config promised a failover the
    proxy never delivered. If nothing answers yet (e.g. the proxy was started
    before the model), default to the primary port so requests 502 with a
    clear message until the server comes up."""
    for port in [config.port, *config.fallback_ports]:
        try:
            requests.get(f"http://{UPSTREAM_HOST}:{port}/v1/models", timeout=1.5)
            return port, True
        except requests.RequestException:
            continue
    return config.port, False

_UPSTREAM_PORT, _UPSTREAM_LIVE = _pick_upstream_port()
UPSTREAM = f"http://{UPSTREAM_HOST}:{_UPSTREAM_PORT}"   # the real llama-server

# Best-effort LAN IP, just for a friendly "point your other device here" line.
import socket as _socket
def _lan_ip() -> str:
    try:
        s = _socket.socket(_socket.AF_INET, _socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80)); ip = s.getsockname()[0]; s.close()
        return ip
    except Exception:
        return "<this-PC-IP>"

print("=" * 64)
print("  RAG proxy for Copilot chat")
print("=" * 64)
if PROXY_HOST == "0.0.0.0":
    print(f"  Listening on : 0.0.0.0:{PROXY_PORT}  (LAN-reachable)")
    print(f"  This PC      : http://localhost:{PROXY_PORT}/v1")
    print(f"  Other devices: http://{_lan_ip()}:{PROXY_PORT}/v1   <- point remote Copilot here")
    print(f"  WARNING      : no password — trusted network only.")
else:
    print(f"  Listening on : http://localhost:{PROXY_PORT}/v1   <- point Copilot here (local only)")
print(f"  Forwarding to: {UPSTREAM}/v1   (your real llama-server)")
if not _UPSTREAM_LIVE:
    print(f"  NOTE         : nothing answered on {config.port} or "
          f"{config.fallback_ports or '[]'} yet — using {config.port}; "
          f"start a run-*.bat / ./run_model.sh and it'll connect.")
elif _UPSTREAM_PORT != config.port:
    print(f"  NOTE         : primary {config.port} was down — fell back to "
          f"{_UPSTREAM_PORT}.")
print("=" * 64)

# ---------------------------------------------------------------------------
# Build the RAG pipeline (embedder + vector store), same startup as rag_run.py
# ---------------------------------------------------------------------------
print("Loading embedding model + vector cache ...", flush=True)
rag = LateChunkingRAGPipeline(config)

# Warm the reranker now (it loads lazily) so the first chat query isn't slowed
# by a cold model load. Prints its own [Reranker] status, incl. device + any
# CUDA->CPU fallback.
if config.rerank:
    print("Loading reranker ...", flush=True)
    _ = rag.reranker

# Shared vector cache (same path logic as rag_run.py / rag_learn.py)
CACHE_FILE = cache_path_for(config)

if rag.store.load_cache(CACHE_FILE, quiet=True):
    for c in rag.store._chunks:
        if c.source_path and c.source_mtime:
            rag._ingested_docs[c.source_path] = c.source_mtime
    print(f"[Cache] Restored {len(rag.store._chunks)} chunks from {CACHE_FILE.name}")

# Pick up any new/changed files in docs/ and persist
new_files = rag.ingest_configured_docs()
rag.prune_missing()
if new_files and rag.store._chunks:
    rag.store.save_cache(CACHE_FILE, quiet=True)

# Connect the pipeline's own LLM client to the upstream server. It powers the
# multi-query / conversation-aware rewrite step (one short LLM call per
# question). If the model isn't up yet, retrieval simply skips expansion and
# _inject_rag retries the connection on each question.
if config.multi_query:
    if rag.connect():
        print(f"[MultiQuery] ON — questions are rewritten by "
              f"{rag.llm_client.cfg.display_name} before retrieval.")
    else:
        print("[MultiQuery] Model not up yet — will connect on the first question.")

print(f"[Ready] {len(rag.store._chunks)} chunks searchable. "
      f"Type questions in the Copilot chat box.\n")

# Torch inference is not thread-safe; serialise the embed step.
_embed_lock = threading.Lock()


def _qwen_thinking_model(model_id: str) -> bool:
    """True only for Qwen3/Qwopus ids (whose chat template has an
    enable_thinking switch); reasoning models and everything else are skipped.
    Delegates to the shared model_understands_no_think() in late_chunking_rag
    so the gate is defined in exactly one place and can't drift between the
    proxy and the pipeline."""
    return model_understands_no_think(model_id)


def _refresh_docs() -> None:
    """Embed NEW or CHANGED files in docs/ and drop deleted ones, so knowledge
    added while the proxy is running becomes searchable on the next question —
    no restart needed. mtime-aware: unchanged files are skipped (cheap)."""
    with _embed_lock:
        changed = rag.ingest_configured_docs(quiet=True)
        gone = rag.prune_missing()
    if changed or gone:
        if rag.store._chunks:
            rag.store.save_cache(CACHE_FILE, quiet=True)
        elif CACHE_FILE.exists():
            CACHE_FILE.unlink()
        if changed:
            print(f"[RAG] Embedded {changed} new/changed file(s) "
                  f"-> {len(rag.store._chunks)} chunks now searchable")
        for name in gone:
            print(f"[RAG] Dropped (file removed from docs/): {name}")


# ---------------------------------------------------------------------------
# RAG injection
# ---------------------------------------------------------------------------
def _last_user_text(messages: list) -> tuple[int, str]:
    """Index of the last user message and its plain text (handles the
    OpenAI 'content can be a list of parts' multimodal shape)."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            content = messages[i].get("content")
            if isinstance(content, str):
                return i, content
            if isinstance(content, list):
                texts = [p.get("text", "") for p in content
                         if isinstance(p, dict) and p.get("type") == "text"]
                return i, "\n".join(t for t in texts if t)
            return i, ""
    return -1, ""


# Chat clients wrap the conversation with machinery we should NOT treat as a
# question: pasted file context, and internal "housekeeping" calls like
# generating a chat title or compacting the history. We skip RAG for those,
# and we embed the user's REAL question (not pasted file contents) so
# retrieval stays on-topic. Each marker maps to a label for the log line, so
# the console shows WHY the documents were not used.
_ATTACH_RE = re.compile(r"<attachments>.*?</attachments>", re.DOTALL | re.IGNORECASE)
_OPENFILE_RE = re.compile(r"This is the currently open file:.*", re.DOTALL | re.IGNORECASE)
# Copilot agent/edit mode wraps every user turn in harness blocks:
#   <context>date, open terminals, ...</context>
#   <reminderInstructions>edit-tool usage rules ...</reminderInstructions>
#   <userRequest>the user's actual words</userRequest>
# Only the <userRequest> content is the question. The wrapper comes FIRST in
# the message, so without extraction it poisons the query-rewrite step AND
# eats the 2000-char embed cap — a long wrapper pushes the real question out
# of the embedded text entirely.
# Each block also matches UNCLOSED (…|$): a message truncated mid-block must
# still come out clean instead of leaking the boilerplate into retrieval.
_USERREQ_RE = re.compile(r"<userRequest>(.*?)(?:</userRequest>|$)",
                         re.DOTALL | re.IGNORECASE)
_WRAPPER_RES = (
    re.compile(r"<context>.*?(?:</context>|$)", re.DOTALL | re.IGNORECASE),
    re.compile(r"<reminderInstructions>.*?(?:</reminderInstructions>|$)",
               re.DOTALL | re.IGNORECASE),
)
_UTILITY_MARKERS = (
    # GitHub Copilot chat internals
    ("reply with a title",            "Copilot chat-title"),
    ("a title for the chat",          "Copilot chat-title"),
    ("title for this conversation",   "Copilot chat-title"),
    ("summarize the conversation",    "Copilot summary"),
    ("concise, short title",          "Copilot chat-title"),
    ("short, descriptive title",      "Copilot chat-title"),
    # dsh (DeepSeek Harness) internals — exact phrases from its source:
    # session-title-llm frames its request with this line, and
    # compaction-basic appends this instruction as the final user message.
    ("generate the session title",    "dsh session-title"),
    ("acting as a compaction engine", "dsh compaction"),
    # dsh runtime-context snapshot: injected as a user message before the
    # real question on every agent turn. It is harness boilerplate, not a
    # question — without this marker it leaks through the filter and burns
    # ~5 s of retrieval on every single agent call.
    ("current runtime context",       "dsh runtime-context"),
    ("this snapshot supersedes earlier", "dsh runtime-context"),
)


def _utility_kind(text: str) -> str | None:
    """Label of the internal housekeeping call this text belongs to (chat
    title, history compaction, ...), or None for a real user question.
    Document context is irrelevant to these calls and is not injected."""
    low = text.lower()
    for marker, kind in _UTILITY_MARKERS:
        if marker in low:
            return kind
    return None


# --- Human-friendly page citations -----------------------------------------
# Chunks come from docs/<DocName>/part_NN_pSTART-END.md. We cite as
# "<DocName>, p. N" so answers point at a real page instead of an internal
# chunk id. The exact page is read from the [Page N] markers inside the chunk
# text when present (precise), else from the file's pSTART-END range.
_PAGE_MARK_RE  = re.compile(r"\[Page (\d+)\]")
_PART_PAGES_RE = re.compile(r"_p(\d+)-(\d+)", re.IGNORECASE)


def _doc_title(hit) -> str:
    """Original document name = the part file's parent folder (docs/<DocName>/),
    underscores turned back into spaces."""
    try:
        parent = Path(hit.source_path).parent.name
    except Exception:
        parent = ""
    name = parent or Path(hit.source_doc or "").stem
    return name.replace("_", " ").strip() or "document"


def _page_ref(hit) -> str:
    """'p. N' (single) or 'pp. A–B' (range), or '' when no page info exists."""
    pages = [int(n) for n in _PAGE_MARK_RE.findall(hit.text or "")]
    if pages:
        lo, hi = min(pages), max(pages)
    else:
        m = _PART_PAGES_RE.search(hit.source_doc or "")
        if not m:
            return ""
        lo, hi = int(m.group(1)), int(m.group(2))
    return f"p. {lo}" if lo == hi else f"pp. {lo}–{hi}"


def _cite(hit) -> str:
    """Citation label for a chunk, e.g. 'CLI guide X.X, p. 630'."""
    title, pg = _doc_title(hit), _page_ref(hit)
    return f"{title}, {pg}" if pg else title


def _worth_injecting(ranked_hits) -> bool:
    """False when even the best retrieved chunk is irrelevant to the message
    (reranker score below RAG_MIN_SCORE) — then the proxy passes the request
    through instead of injecting off-topic excerpts. Judge the RANKED hits
    from retrieve(), never a neighbor-expanded list: expansion interleaves
    neighbor chunks whose .score is stale from earlier queries, so its first
    element is not the best hit. Judged only when reranking is on; RRF/cosine
    scores use a different scale."""
    if not config.rerank:
        return True
    scores = [s for s in (getattr(h, "score", None) for h in ranked_hits)
              if s is not None]
    return not scores or max(scores) >= RAG_MIN_SCORE


def _clean_query(text: str) -> str:
    """Strip the client's wrapper so we embed the user's actual words, not
    harness boilerplate or pasted file contents. Copilot agent/edit mode puts
    the real question in a <userRequest> block — when present, that block IS
    the question. Falls back to the original if stripping leaves nothing."""
    requests_ = _USERREQ_RE.findall(text)
    t = "\n".join(p.strip() for p in requests_ if p.strip()) if requests_ else text
    for rx in _WRAPPER_RES:
        t = rx.sub(" ", t)
    t = _ATTACH_RE.sub(" ", t)
    t = _OPENFILE_RE.sub(" ", t)
    t = t.strip()
    return t or text.strip()


def _history_for(messages: list, last_idx: int) -> list[tuple[str, str]]:
    """Conversation turns BEFORE the last user message, as (role, text) pairs
    for the query-rewrite step. Copilot wrappers are stripped, each turn is
    capped at 300 chars, and only the last 6 turns are kept — enough to
    resolve 'it'/'that' without bloating the rewrite prompt. Our own injected
    '### Document excerpts' preambles from earlier turns are cut off too."""
    hist: list[tuple[str, str]] = []
    for m in messages[:last_idx]:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content
                               if isinstance(p, dict) and p.get("type") == "text")
        text = _clean_query(str(content or ""))
        # Drop a previous injection preamble — keep only the question after it.
        marker = "### Question\n"
        if marker in text:
            text = text.split(marker, 1)[1]
        text = text.strip()[:300]
        if text:
            hist.append((role, text))
    return hist[-6:]


def _inject_rag(body: dict) -> dict:
    """Embed the last user message, retrieve top-k chunks, and prepend them to
    that message so the model answers from the documents. Returns the modified
    request body. If the store is empty or no user text, the body is unchanged."""
    messages = body.get("messages")
    if not isinstance(messages, list):
        return body

    # Disable Qwen3/Qwopus chain-of-thought on EVERY request (including the
    # utility/passthrough ones below) so a short-budget call like chat-title
    # generation can't spend its whole budget thinking and return empty.
    # Never touches the prompt text.
    # The check uses the model REALLY loaded on the server: clients set their
    # own `model` field (Copilot sends its gateway names, never the GGUF's),
    # so matching on the request body would never fire.
    if config.no_think:
        if rag.llm_client is None:
            rag.connect()
        real_id = (rag.llm_client.cfg.model_id if rag.llm_client
                   else body.get("model", ""))
        if _qwen_thinking_model(real_id):
            body.setdefault("chat_template_kwargs", {})["enable_thinking"] = False

    idx, raw_query = _last_user_text(messages)
    if idx < 0 or not raw_query.strip():
        print("[RAG] OFF — no user question in this request; passthrough")
        return body

    # Skip RAG for the client's internal housekeeping (chat-title generation,
    # history compaction, ...) — the documents are irrelevant to those calls.
    kind = _utility_kind(raw_query)
    if kind:
        print(f"[RAG] OFF — internal {kind} call; passthrough")
        return body

    # Pick up any knowledge added to docs/ since the last question.
    _refresh_docs()
    if not rag.store._chunks:
        print("[RAG] OFF — document store is empty; passthrough")
        return body

    # Embed the user's ACTUAL words (strip pasted attachments / open-file dumps),
    # capped so a huge paste can't dominate or trip the 8192-token truncation.
    query = _clean_query(raw_query)[:2000]

    # Keep the pipeline's LLM client alive for the query-rewrite step: connect
    # if the model came up after proxy start, refresh if it was swapped.
    if config.multi_query:
        if rag.llm_client is None:
            rag.connect()
        else:
            rag.refresh_connection()

    # Conversation turns before this question let the rewrite step resolve
    # follow-ups like "and how do I delete it?" into standalone queries.
    history = _history_for(messages, idx)

    # Single retrieval path (expand -> embed -> hybrid search per variant ->
    # RRF fuse -> optional cross-encoder rerank -> top_k). Held under the lock
    # because the embedder and the reranker must not overlap across threads.
    # Ranked hits first (for the relevance gate), neighbor expansion after —
    # expanded lists interleave chunks with stale scores (see _worth_injecting).
    with _embed_lock:
        ranked = rag.retrieve(query, history=history)
        if ranked and _worth_injecting(ranked) and rag.config.neighbor_chunks > 0:
            hits = rag.store.expand_with_neighbors(
                ranked, rag.config.neighbor_chunks)
        else:
            hits = ranked
    if not hits:
        print(f"[RAG] OFF — nothing relevant found for: {query[:70]!r}; "
              f"passthrough")
        return body
    if not _worth_injecting(ranked):
        best = getattr(ranked[0], "score", None)
        best_s = f"{best:.2f}" if best is not None else "n/a"
        print(f"[RAG] OFF — best score {best_s} < {RAG_MIN_SCORE:g}, "
              f"documents irrelevant to: {query[:60]!r}; passthrough")
        return body

    context = "\n\n---\n\n".join(
        f"[Source: {_cite(h)}]\n{h.text}" for h in hits
    )
    # Permissive grounding: use the docs when relevant, but DON'T force it —
    # otherwise plain chat like "how are you?" gets refused as "not in the docs".
    preamble = (
        "You have access to excerpts from the user's own documents (below). "
        "If the question relates to them, answer using these excerpts. "
        "If the question is NOT about these documents, just answer normally and "
        "ignore them.\n"
        "Each excerpt starts with a [Source: <document>, p. <page>] line. When a "
        "statement comes from an excerpt, cite it inline in parentheses using "
        "that page reference, e.g. (CLI guide X.X, p. 630). Use ONLY this "
        "page-style form — never output chunk numbers, filenames, or bracketed "
        "[Source: ...] tags verbatim.\n"
        "The excerpts are the most relevant slices of a larger corpus, not the "
        "whole document. If asked to list or enumerate everything (e.g. \"all "
        "commands\"), do NOT refuse or ask for the full document — answer from "
        "what the excerpts contain, present it clearly, and note it is a partial "
        "list drawn from the retrieved excerpts.\n\n"
        "### Document excerpts\n"
        f"{context}\n\n"
        "### Question\n"
    )

    # Rebuild the user message with the context prepended to the text.
    orig = messages[idx].get("content")
    if isinstance(orig, list):
        new_parts, injected = [], False
        for p in orig:
            if (not injected and isinstance(p, dict)
                    and p.get("type") == "text"):
                p = {**p, "text": preamble + p.get("text", "")}
                injected = True
            new_parts.append(p)
        if not injected:
            new_parts.insert(0, {"type": "text", "text": preamble})
        messages[idx] = {**messages[idx], "content": new_parts}
    else:
        messages[idx] = {**messages[idx], "content": preamble + str(orig or "")}

    print(f"[RAG] ON — {len(hits)} chunk(s) from the documents injected "
          f"for: {query[:70]!r}")
    return body


# ---------------------------------------------------------------------------
# Context-window emulation (advertise 256K, really run the server's window)
# ---------------------------------------------------------------------------
_real_ctx_cache = {"value": None, "ts": 0.0}

def _real_ctx() -> int:
    """The window llama-server ACTUALLY runs (its --ctx-size), read from
    /v1/models and cached for 60 s so a server restart with a different
    --ctx-size is picked up without restarting the proxy."""
    now = time.monotonic()
    if _real_ctx_cache["value"] and now - _real_ctx_cache["ts"] < 60:
        return _real_ctx_cache["value"]
    try:
        doc = requests.get(f"{UPSTREAM}/v1/models", timeout=5).json()
        n_ctx = int(doc["data"][0]["meta"]["n_ctx"])
        _real_ctx_cache.update(value=n_ctx, ts=now)
        return n_ctx
    except Exception:
        return _real_ctx_cache["value"] or 81920  # last known, else safe default


def _spoof_models(raw: bytes) -> bytes:
    """Rewrite the /v1/models reply so every model advertises ADVERTISED_CTX.
    Copilot budgets the conversation from this number; _fit_to_ctx() below
    makes sure the real (smaller) server window is never actually exceeded."""
    try:
        doc = json.loads(raw)
        for entry in doc.get("data", []):
            meta = entry.get("meta")
            if isinstance(meta, dict) and "n_ctx" in meta:
                meta["n_ctx"] = ADVERTISED_CTX
        return json.dumps(doc).encode("utf-8")
    except Exception:
        return raw


def _msg_chars(m) -> int:
    c = m.get("content")
    if isinstance(c, str):
        n = len(c)
    elif isinstance(c, list):
        n = sum(len(p.get("text", "")) for p in c if isinstance(p, dict))
    else:
        n = len(str(c or ""))
    # Agent traffic carries payload outside content: the tool-call arguments
    # on assistant messages. Left uncounted, they made the estimate miss a
    # long dsh agent session by ~25% and let an over-window request through.
    tc = m.get("tool_calls")
    if isinstance(tc, list):
        n += sum(len(json.dumps(t)) for t in tc)
    return n


def _est_tokens(chars: int) -> int:
    # ~2.5 chars/token is deliberately pessimistic: JSON-heavy agent traffic
    # measures ~2.3 chars/token (2026-08-20 dsh session: 82.8K real vs 62.5K
    # estimated at the old 3 chars/token), plain prose sits near 4.
    # Overestimating only drops old turns a little early; underestimating
    # hard-fails the whole request at the server.
    return chars * 2 // 5 + 8


def _tools_tokens(body) -> int:
    """Tokens spent on the request's tools array (agent clients resend every
    tool schema on every call — easily thousands of tokens through the chat
    template)."""
    tools = body.get("tools")
    return _est_tokens(len(json.dumps(tools))) if tools else 0


def _fit_to_ctx(body, budget=None):
    """Make a chat request fit the REAL server window even though Copilot
    was told ADVERTISED_CTX. Two steps:
      1. If the prompt alone is too big, drop the OLDEST non-system messages
         (rolling window) — the system prompt, the RAG-injected final message
         and the most recent turns survive.
      2. Cap max_tokens to the space that is left, so llama-server never
         rejects with 'request exceeds the available context size'.
    `budget` overrides the estimated-token budget — the overflow retry in
    do_POST passes a smaller one computed from the server's exact count."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return body
    if budget is None:
        budget = _real_ctx() - CTX_MARGIN

    est = [_est_tokens(_msg_chars(m)) for m in messages]
    total = sum(est) + _tools_tokens(body)

    if total + MIN_OUTPUT_TOKENS > budget:
        # Drop oldest first; never drop system messages or the last 2 turns.
        keep = [True] * len(messages)
        dropped = 0
        for i, m in enumerate(messages):
            if total + MIN_OUTPUT_TOKENS <= budget:
                break
            if m.get("role") == "system" or i >= len(messages) - 2:
                continue
            keep[i] = False
            total -= est[i]
            dropped += 1
        if dropped:
            print(f"[CTX] conversation over the real {_real_ctx()}-token window "
                  f"— dropped the {dropped} oldest message(s), kept the rest")
        messages = [m for i, m in enumerate(messages) if keep[i]]
        body["messages"] = messages

        # Last resort: a single message still bigger than the window gets its
        # middle cut out (head + tail survive — the question sits at the end).
        if total + MIN_OUTPUT_TOKENS > budget and messages:
            i = max(range(len(messages)), key=lambda j: _msg_chars(messages[j]))
            m = messages[i]
            excess_chars = (total + MIN_OUTPUT_TOKENS - budget) * 3
            c = m.get("content")
            if isinstance(c, str) and len(c) > excess_chars + 2000:
                half = (len(c) - excess_chars) // 2
                messages[i] = {**m, "content":
                               c[:half] + "\n...[trimmed to fit context]...\n"
                               + c[-half:]}
                total = (sum(_est_tokens(_msg_chars(x)) for x in messages)
                         + _tools_tokens(body))
                print(f"[CTX] trimmed the middle of one oversized message")

    # Cap the answer budget to the space that is really left.
    remaining = max(budget - total, 256)
    requested = body.get("max_tokens") or body.get("max_completion_tokens")
    fitted = min(int(requested), remaining) if requested else remaining
    if requested and fitted < int(requested):
        print(f"[CTX] max_tokens {requested} -> {fitted} (fits real window)")
    body["max_tokens"] = fitted
    body.pop("max_completion_tokens", None)
    return body


def _overflow_counts(err_bytes):
    """Pull (n_prompt_tokens, n_ctx) out of llama-server's
    exceed_context_size_error 400 body; (0, 0) when it is a different 400."""
    try:
        doc = json.loads(err_bytes)
        d = doc.get("error", doc)
        n_prompt = int(d.get("n_prompt_tokens", 0))
        n_ctx = int(d.get("n_ctx", 0))
        if n_prompt and n_ctx:
            return n_prompt, n_ctx
        m = re.search(r"\((\d+) tokens\) exceeds the available context size "
                      r"\((\d+)", str(d.get("message", "")))
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return 0, 0


# ---------------------------------------------------------------------------
# HTTP proxy
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass  # quiet; we print our own RAG lines

    def _proxy_get(self):
        url = UPSTREAM + self.path
        try:
            r = requests.get(url, timeout=30)
        except requests.RequestException as e:
            self.send_error(502, f"upstream unreachable: {e}")
            return
        content = r.content
        if r.status_code == 200 and self.path.split("?")[0].rstrip("/").endswith("/models"):
            content = _spoof_models(content)
        self.send_response(r.status_code)
        self.send_header("Content-Type",
                         r.headers.get("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        self._proxy_get()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""

        # Only chat completions get RAG; anything else is forwarded as-is.
        if self.path.rstrip("/").endswith("/chat/completions"):
            try:
                body = json.loads(raw or b"{}")
                body = _inject_rag(body)
                body = _fit_to_ctx(body)
                raw = json.dumps(body).encode("utf-8")
            except Exception as e:
                print(f"[RAG] injection skipped ({e}); forwarding unchanged")

        stream = False
        try:
            stream = bool(json.loads(raw or b"{}").get("stream"))
        except Exception:
            pass

        url = UPSTREAM + self.path
        headers = {"Content-Type": "application/json"}
        try:
            # Progress watchdog, same idea as the pipeline client: on a
            # streamed request the read timeout is the maximum silence
            # BETWEEN chunks, so a slow-but-alive model is never cut off.
            up = requests.post(url, data=raw, headers=headers,
                               stream=stream,
                               timeout=(10, config.llm_timeout_s))
        except requests.RequestException as e:
            self.send_error(502, f"upstream unreachable: {e}")
            return

        # Overflow net: llama-server rejects an over-window prompt with a
        # structured 400 BEFORE generating anything (streamed or not), so a
        # retry here is always safe. The char-based estimate can undercount
        # an exotic payload; the server's own token count is exact — shrink
        # the conversation to it and resend.
        for _ in range(3):
            if up.status_code != 400 or \
                    not self.path.rstrip("/").endswith("/chat/completions"):
                break
            n_prompt, n_srv_ctx = _overflow_counts(up.content)
            if not n_prompt:
                break
            try:
                body = json.loads(raw)
                est_total = (sum(_est_tokens(_msg_chars(m))
                                 for m in body.get("messages", []))
                             + _tools_tokens(body))
                # Scale the estimated budget by the measured estimator error
                # so one retry is normally enough.
                scale = est_total / max(n_prompt, 1)
                budget = max(int((n_srv_ctx - CTX_MARGIN - MIN_OUTPUT_TOKENS)
                                 * scale), 2048)
                print(f"[CTX] server counted {n_prompt} > {n_srv_ctx} tokens "
                      f"— re-trimming to estimated budget {budget}, retrying")
                body = _fit_to_ctx(body, budget=budget)
                raw = json.dumps(body).encode("utf-8")
                up = requests.post(url, data=raw, headers=headers,
                                   stream=stream,
                                   timeout=(10, config.llm_timeout_s))
            except requests.RequestException as e:
                self.send_error(502, f"upstream unreachable: {e}")
                return
            except Exception as e:
                print(f"[CTX] overflow retry failed ({e}); forwarding the "
                      f"server error")
                break

        if stream:
            # No Content-Length on a stream, so the client must detect the end
            # by the socket closing. Force close (HTTP/1.1 defaults to
            # keep-alive, which would hang the client forever).
            self.close_connection = True
            self.send_response(up.status_code)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for chunk in up.iter_content(chunk_size=None):
                    if chunk:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except ConnectionError:
                # Remote client closed the stream early (cancelled request, or a
                # title/utility passthrough it didn't wait for). Benign on Windows
                # this surfaces as ConnectionAbortedError [WinError 10053].
                pass
        else:
            content = up.content
            self.send_response(up.status_code)
            self.send_header("Content-Type",
                             up.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            try:
                self.wfile.write(content)
            except ConnectionError:
                pass


class _QuietServer(ThreadingHTTPServer):
    """Clients drop connections abruptly all the time — Copilot cancels
    requests, PowerShell tears sockets down after an error status — and the
    stock server prints a full stack trace for each. Those disconnects are
    harmless (the request was already answered or never sent), so log them
    as one line. Real errors still get the full traceback."""
    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            print(f"[net] {client_address[0]}:{client_address[1]} dropped "
                  f"the connection ({type(exc).__name__} — harmless)")
            return
        super().handle_error(request, client_address)


def main():
    server = _QuietServer((PROXY_HOST, PROXY_PORT), Handler)
    print(f"[Proxy] Up on {PROXY_HOST}:{PROXY_PORT}. Ask in the Copilot chat box. "
          f"Ctrl+C to stop.\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Proxy] Stopped.")


if __name__ == "__main__":
    main()
