"""
Late Chunking RAG Pipeline
==========================
A model-agnostic Retrieval-Augmented Generation pipeline using "Late Chunking"
for context-aware embeddings.

The pipeline does NOT care which LLM you run. It connects to whatever
llama-server (OpenAI-compatible REST API) is listening on the host/port from
`rag.json` and discovers the model live by querying its own endpoints
(`/v1/models`, `/props`). Start any model launcher, then run the pipeline —
no model list is hard-coded anywhere.

WHY LATE CHUNKING?
  Traditional RAG splits text first, then embeds each chunk in isolation.
  Pronouns, co-references, and document-level context are lost at the vector
  layer - a chunk containing "It was introduced in 2023" has no vector signal
  about what "It" refers to.

  Late Chunking instead:
    1. Passes the ENTIRE document through the transformer in one forward pass.
    2. Receives token-level hidden states that already encode full-document
       attention context.
    3. THEN applies chunk boundary masks and mean-pools each slice.
  Result: each chunk vector "knows" about the whole document.

CONFIGURATION
  Everything is driven by `rag.json` next to this file. See RagConfig below.

DEPENDENCIES (install once):
    pip install transformers torch numpy requests
    # plus optional doc loaders: pypdf beautifulsoup4 lxml python-docx

USAGE:
    python rag_run.py          # interactive query loop
    python late_chunking_rag.py  # built-in demo
"""

# ===========================================================================
# 1. IMPORTS & CONFIGURATION
# ===========================================================================

from __future__ import annotations

import json
import logging
import re
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

# Silence Hugging Face's "unauthenticated requests to the HF Hub / set a HF_TOKEN"
# notice (logging/warnings layers). We load from the local cache, so no token
# is needed. Set BEFORE importing transformers so it takes effect.
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=r".*unauthenticated requests to the HF Hub.*")
warnings.filterwarnings("ignore", message=r".*set a HF_TOKEN.*")

import os


def _model_cached(ref: Optional[str], path_override: Optional[str],
                  local_only: bool) -> bool:
    """True if the model (a local folder, or an entry in the HF cache) is already
    on disk — or local_only forces the local/cache-only path regardless."""
    ref = path_override or ref
    if not ref:
        return True   # nothing to load -> nothing to download
    if local_only or Path(ref).is_dir():
        return True
    cache_root = (
        os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
        or os.path.join(
            os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface"),
            "hub",
        )
    )
    return (Path(cache_root) / ("models--" + ref.replace("/", "--"))).is_dir()


def _enable_hf_offline_if_cached() -> None:
    """
    The "unauthenticated requests to the HF Hub" notice is printed by Hugging
    Face's request layer (sometimes the Rust backend), which Python's logging /
    warnings filters can't reliably suppress. The only sure way to kill it is to
    make NO Hub request at all.

    So: if EVERY model the pipeline will load (the embedder, and the reranker
    when rerank is on) is already on disk, switch HF to fully offline BEFORE
    transformers imports — no request, no notice. If ANY required model is not
    cached yet, we stay online so its one-time download still works (otherwise a
    cached embedder would wrongly force the whole process offline and block the
    reranker's first download). Respects any HF_HUB_OFFLINE the user set.
    """
    try:
        cfg = Path(__file__).resolve().parent / "rag.json"
        d = json.loads(cfg.read_text(encoding="utf-8")) if cfg.exists() else {}

        embed_cached = _model_cached(
            d.get("embed_model") or "BAAI/bge-m3",
            d.get("embed_model_path"),
            bool(d.get("embed_local_only", False)),
        )
        rerank_cached = True
        if bool(d.get("rerank", True)):
            rerank_cached = _model_cached(
                d.get("rerank_model") or "BAAI/bge-reranker-v2-m3",
                d.get("rerank_model_path"),
                bool(d.get("rerank_local_only", False)),
            )

        if embed_cached and rerank_cached:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    except Exception:
        pass  # cache detection must never block startup


_enable_hf_offline_if_cached()

import numpy as np
import requests
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

# Ensure Unicode box-drawing chars survive Windows cmd.exe / cp1252 terminals
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Project paths & built-in defaults (overridden by rag.json)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "rag.json"            # single source of truth
DOCS_DIR    = PROJECT_DIR / "docs"                # default document folder


def short_path(path: Path) -> str:
    """Render *path* relative to the project dir for tidy logs (falls back to
    the bare filename for paths outside the project)."""
    try:
        return str(Path(path).resolve().relative_to(PROJECT_DIR))
    except ValueError:
        return Path(path).name

EMBED_MODEL_ID  = "BAAI/bge-m3"   # 8 192-token ctx, transformers 5.x compatible
MAX_EMBED_TOKENS = 8192           # hard limit for the chosen embedding model
TOP_K_RETRIEVAL  = 4              # chunks returned per query

# --- Reranking (cross-encoder) -------------------------------------------
# bge-reranker-v2-m3 is the cross-encoder companion to bge-m3: it scores each
# (query, chunk) PAIR jointly, so it judges true relevance far better than the
# bi-encoder cosine/BM25 used for first-stage retrieval. The pipeline retrieves
# a large candidate POOL with the fast retriever, then the reranker re-orders it
# and the best survive into the LLM context — this is what stops section-title
# fragments from outranking the chunks that actually answer the question.
RERANK_MODEL_ID   = "BAAI/bge-reranker-v2-m3"
RERANK_MAX_TOKENS = 512           # truncation length per (query, chunk) pair

# Context-budget guards for generation. We don't have the chat model's own
# tokenizer, so we estimate ~4 chars/token and keep a safety margin for the
# chat-template / role tokens we can't see. Tuned to stay safely under the
# model's reported ctx window (read live from /props).
CTX_SAFETY_MARGIN = 256   # tokens reserved for template/role overhead
MIN_ANSWER_TOKENS = 128   # never squeeze the answer below this when trimming


def estimate_tokens(text: str) -> int:
    """Provider-agnostic token estimate (~4 chars/token). Deliberately rough;
    paired with CTX_SAFETY_MARGIN so the real count stays under budget."""
    return max(1, len(text) // 4)


# ===========================================================================
# MODEL SELECTION GUIDE FOR RAG
# ===========================================================================
# For RAG the LLM's role is SYNTHESIS, not knowledge storage.
# Retrieval quality = f(embedding model), NOT f(LLM size). A well-prompted
# small model with good retrieval beats a raw large model.
#
#   EMBEDDING MODEL  (small, runs locally - NOT the chat LLM)
#       BAAI/bge-m3   570 M  8 K ctx  <- default, transformers 5.x compatible
#
#   CHAT LLM  (anything llama-server can serve)
#       Whatever you launch. The pipeline reads the model id and context size
#       straight from the running server, so any GGUF works with no code edits.
#       Avoid IQ1/IQ2 quants for RAG: they weaken instruction-following, which
#       hurts citation/grounding discipline regardless of model size.
# ===========================================================================


# ===========================================================================
# 2. RAG CONFIG  -  the single rag.json file drives everything
# ===========================================================================

@dataclass
class RagConfig:
    """
    Whole-project configuration, loaded from `rag.json`.

    This replaces the old per-bat `.rag.json` profiles and the bat-file
    registry. One file configures the server connection, embedding model,
    retrieval behaviour, document sources, and generation defaults — so the
    pipeline works with any model you happen to have running.
    """
    # --- llama-server connection ---
    host: str = "127.0.0.1"
    port: int = 8080
    fallback_ports: list[int] = field(default_factory=list)

    # --- embedding ---
    embed_model: str = EMBED_MODEL_ID        # HF id, OR a local folder path
    embed_model_path: Optional[str] = None   # explicit local folder (wins over embed_model)
    embed_local_only: bool = False           # never hit the network; use local/cache only
    embed_device: Optional[str] = None       # None/"auto" | "cuda" | "cpu"
    max_embed_tokens: int = MAX_EMBED_TOKENS

    # --- retrieval / chunking ---
    chunk_granularity: str = "sentence"   # "sentence" | "paragraph"
    # Merge chunks shorter than this many tokens into the FOLLOWING chunk
    # before pooling. This removes the "title-only chunk" failure mode: a bare
    # heading like "# CLI_guide — part 46/57" ranks high on cosine similarity
    # while carrying no answer. A heading merged with its first paragraph is
    # a better retrieval unit. 0 = off. The cache records the chunking
    # parameters, so changing this re-embeds the corpus once.
    min_chunk_tokens: int = 16
    top_k: int = TOP_K_RETRIEVAL
    # Hybrid retrieval: fuse dense cosine with a BM25 lexical ranking (RRF).
    # True is recommended — it adds exact-term matching (codes, identifiers)
    # with no extra model. False = dense-only (the original behaviour).
    hybrid: bool = True

    # --- retrieval observability ---
    # Append one JSON line per question to retrieval_log.jsonl (git-ignored,
    # local only): the question, the expanded queries, the retrieved sources
    # with reranker scores, and timing. This is the tuning data: weak scores
    # point at gaps, and hard real questions belong in eval_set.json.
    # Read it with: python rag_eval.py --log-report
    retrieval_log: bool = True

    # --- agentic retry (one extra retrieval pass on weak results) ---
    # When the reranker's best score falls below retry_min_score (raw
    # cross-encoder logit; 0.0 = the model's own relevant/irrelevant line),
    # ONE LLM call writes alternative search terms, retrieval runs again, and
    # the better-scoring result set wins. Strong questions never pay the cost.
    agentic_retry: bool = True
    retry_min_score: float = 0.0

    # --- neighbor expansion: send retrieved chunks WITH their neighbors ---
    # Sentence-level chunks fragment a manual section: the fragment that
    # matches the question semantically ("clears all monitored statistics,
    # Privileged EXEC mode") is often NOT the fragment that carries the
    # command name (the Syntax line sits one chunk earlier). Each retrieved
    # chunk therefore brings its N immediate neighbors from the same
    # document into the LLM context. Retrieval RANKING is untouched — this
    # only widens what the model reads. 0 = off.
    neighbor_chunks: int = 1

    # --- multi-query + conversation-aware retrieval ---
    # When on (and an LLM is connected), ONE small LLM call rewrites the user's
    # question into a standalone search query (resolving "it"/"that" from the
    # conversation history when given) plus multi_query_variants alternative
    # phrasings. Every variant searches the store; the ranked lists are fused
    # with RRF; the reranker then judges the merged pool against the rewritten
    # query. Costs one short LLM call per question (~1-3 s locally). False =
    # single-query retrieval (the original behaviour).
    multi_query: bool = True
    multi_query_variants: int = 2

    # --- reranking (second-stage cross-encoder) ---
    # When on, retrieval fetches a larger candidate POOL (rerank_candidates) with
    # the fast hybrid retriever, a cross-encoder re-scores it, and the top
    # `top_k` survive into the LLM context. Big precision win; costs one extra
    # model (~2.3 GB, half that in fp16 on GPU) and a few ms per query.
    rerank: bool = True
    rerank_model: str = RERANK_MODEL_ID
    rerank_model_path: Optional[str] = None    # explicit local folder (wins over rerank_model)
    rerank_local_only: bool = False            # never hit the network; local/cache only
    rerank_device: Optional[str] = None        # None/"auto" | "cuda" | "cpu"
    rerank_candidates: int = 90                # pool size fed to the reranker

    # --- documents to ingest at startup ---
    docs_dir: Optional[str] = "docs"      # relative to project dir, or absolute
    doc_paths: list[str] = field(default_factory=list)
    doc_glob: Optional[str] = None

    # --- generation overrides (None -> use the server's own defaults) ---
    gen_max_tokens: int = 512
    gen_temperature: Optional[float] = None
    gen_top_p: Optional[float] = None
    gen_top_k: Optional[int] = None

    # Progress watchdog for LLM generation calls: maximum seconds WITHOUT
    # receiving any data from the server. Answers are streamed, so a slow
    # server that keeps producing tokens never trips this — only a hung one
    # does. There is NO limit on the total answer time. None = wait forever
    # (not recommended: a hung server then hangs the client with no error).
    llm_timeout_s: Optional[int] = 120

    # --- prompting (None -> built-in RAG_SYSTEM_PROMPT) ---
    system_prompt: Optional[str] = None

    # Skip chain-of-thought for fast, direct RAG answers. Applied via the
    # request's chat_template_kwargs (enable_thinking=False) — it never touches
    # the system prompt, so RAG grounding/citations are unaffected. This is the
    # only method that actually disables thinking on the Qwen3.6 server; the
    # legacy "/no_think" token does not. Only sent for model families whose
    # template honours it (Qwen3/Qwopus); ignored otherwise. See NOTES.md §8.
    no_think: bool = True

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "RagConfig":
        """
        Read rag.json. Missing file or unknown keys are tolerated so the
        config stays forward/backward compatible. A "generation" sub-object
        and a "server" sub-object are flattened into the dataclass fields.
        """
        if not path.exists():
            print(f"[Config] {path.name} not found — using built-in defaults.")
            return cls()
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[Config] Could not read {path.name}: {exc} — using defaults.")
            return cls()

        server = data.get("server", {}) or {}
        gen    = data.get("generation", {}) or {}

        return cls(
            host=server.get("host", cls.host),
            port=int(server.get("port", cls.port)),
            fallback_ports=[int(p) for p in server.get("fallback_ports", [])],
            embed_model=data.get("embed_model", cls.embed_model),
            embed_model_path=data.get("embed_model_path"),
            embed_local_only=bool(data.get("embed_local_only", False)),
            embed_device=data.get("embed_device"),
            max_embed_tokens=int(data.get("max_embed_tokens", cls.max_embed_tokens)),
            chunk_granularity=data.get("chunk_granularity", cls.chunk_granularity),
            min_chunk_tokens=int(data.get("min_chunk_tokens", cls.min_chunk_tokens)),
            top_k=int(data.get("top_k", cls.top_k)),
            hybrid=bool(data.get("hybrid", True)),
            multi_query=bool(data.get("multi_query", True)),
            multi_query_variants=int(data.get("multi_query_variants", 2)),
            retrieval_log=bool(data.get("retrieval_log", True)),
            agentic_retry=bool(data.get("agentic_retry", True)),
            retry_min_score=float(data.get("retry_min_score", 0.0)),
            neighbor_chunks=int(data.get("neighbor_chunks", 1)),
            rerank=bool(data.get("rerank", True)),
            rerank_model=data.get("rerank_model", cls.rerank_model),
            rerank_model_path=data.get("rerank_model_path"),
            rerank_local_only=bool(data.get("rerank_local_only", False)),
            rerank_device=data.get("rerank_device"),
            rerank_candidates=int(data.get("rerank_candidates", cls.rerank_candidates)),
            docs_dir=data.get("docs_dir", "docs"),
            doc_paths=list(data.get("doc_paths", [])),
            doc_glob=data.get("doc_glob"),
            gen_max_tokens=int(gen.get("max_tokens", 512)),
            gen_temperature=gen.get("temperature"),
            gen_top_p=gen.get("top_p"),
            gen_top_k=gen.get("top_k"),
            llm_timeout_s=(None if data.get("llm_timeout_s", cls.llm_timeout_s) is None
                           else int(data.get("llm_timeout_s", cls.llm_timeout_s))),
            system_prompt=data.get("system_prompt"),
            no_think=bool(data.get("no_think", True)),
        )

    def resolved_docs_dir(self) -> Optional[Path]:
        """docs_dir resolved against the project directory (None if disabled)."""
        if not self.docs_dir:
            return None
        p = Path(self.docs_dir)
        return p if p.is_absolute() else (PROJECT_DIR / p)

    def embed_source(self) -> str:
        """
        Where to load the embedding model from: an explicit local folder
        (embed_model_path) if given, otherwise the embed_model id/path.
        """
        return self.embed_model_path or self.embed_model

    def embed_offline(self) -> bool:
        """
        Whether to load with local_files_only=True (no network). True when
        embed_local_only is set, OR when embed_model_path points at a real
        local folder (a local path implies we don't need the Hub).
        """
        if self.embed_local_only:
            return True
        return bool(self.embed_model_path) and Path(self.embed_model_path).is_dir()

    def rerank_source(self) -> str:
        """Where to load the reranker from: explicit local folder if given,
        otherwise the rerank_model id/path."""
        return self.rerank_model_path or self.rerank_model

    def rerank_offline(self) -> bool:
        """Load the reranker with local_files_only=True when rerank_local_only is
        set, OR when rerank_model_path points at a real local folder."""
        if self.rerank_local_only:
            return True
        return bool(self.rerank_model_path) and Path(self.rerank_model_path).is_dir()


def cache_path_for(config: "RagConfig") -> Path:
    """
    The shared vector-cache path for *config* — ONE implementation used by
    rag_run.py, rag_learn.py, and rag_proxy.py (previously each duplicated it).
    Keyed by the embedding model's basename so the same model referenced by HF
    id ("BAAI/bge-m3") or local folder ("C:/models/bge-m3") shares one cache.
    """
    key = (Path(config.embed_source().rstrip("/\\")).name
           or config.embed_source()).replace("\\", "-").replace("/", "-")
    return PROJECT_DIR / f"vector_cache_{key}.npz"


def model_understands_no_think(model_id: str) -> bool:
    """
    True only for model families whose chat template has an `enable_thinking`
    switch — Qwen 3.x and Qwopus 3.x. Dedicated reasoning models (DeepSeek-R1,
    QwQ) are meant to think, so they're excluded; every other model is skipped
    too. Net effect: thinking is only toggled where the template supports it,
    so the feature never alters a model it can't.

    This is the ONE shared implementation of that gate, used by the pipeline
    (LateChunkingRAGPipeline._model_understands_no_think) and by rag_proxy.py,
    so the rule can't drift between the two front-ends.
    """
    mid = (model_id or "").lower()
    if any(x in mid for x in ("deepseek", "r1", "qwq")):
        return False
    return ("qwen3" in mid) or ("qwopus" in mid)


# ===========================================================================
# 3. LIVE SERVER DISCOVERY  -  introspect whatever model is running
# ===========================================================================

# Best-effort quant tag extraction from a model id, for display only.
_QUANT_PATTERNS = re.compile(
    r"(IQ[1-4]_(?:XS|S|M|XXS)|Q[1-8]_K_(?:XS|S|M|L|XL)|Q[1-8]_[0-9]|"
    r"BF16|F16|F32|MXFP4|QAT|Q4_0|Q8_0)",
    re.IGNORECASE,
)


@dataclass
class LlamaServerConfig:
    """
    A snapshot of a *running* llama-server, discovered live over REST.

    Nothing here is guessed from a bat file. The model id and context size are
    read from the server's own /v1/models and /props endpoints, so this object
    always reflects the model that is actually loaded.
    """
    host: str
    port: int
    model_id: str = "unknown"        # id reported by the server (sent as "model")
    ctx_size: int = 0                # n_ctx from /props
    multimodal: bool = False         # vision modality reported by /props
    quantization: str = ""           # parsed from model_id, display only
    # Generation defaults reported by the server (used unless rag.json overrides)
    temp: float = 0.8
    top_k: int = 40
    top_p: float = 0.95

    @property
    def base_url(self) -> str:
        h = "localhost" if self.host in ("0.0.0.0", "") else self.host
        return f"http://{h}:{self.port}"

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    @property
    def display_name(self) -> str:
        """Model name for console output. llama-server often reports the id
        as the GGUF's full filesystem path; show only the file name so
        banners and logs never print local paths (requests still send the
        full model_id on the wire — the server matches on it)."""
        name = (self.model_id or "").strip()
        if not name:
            return "unknown"
        return name.rstrip("\\/").replace("\\", "/").rsplit("/", 1)[-1] or name

    @property
    def summary(self) -> str:
        mm = " [multimodal]" if self.multimodal else ""
        q  = f" | {self.quantization}" if self.quantization else ""
        return (f"{self.display_name}{mm} | ctx={self.ctx_size:,}{q} "
                f"| {self.base_url}")


def _probe_server(host: str, port: int, timeout: float = 2.5) -> Optional[LlamaServerConfig]:
    """
    Probe one host:port. Returns a LlamaServerConfig if a healthy
    llama-server answers, else None. All endpoints beyond /health are
    best-effort — a server that only exposes /health still connects.
    """
    h = "localhost" if host in ("0.0.0.0", "") else host
    base = f"http://{h}:{port}"

    try:
        if requests.get(f"{base}/health", timeout=timeout).status_code != 200:
            return None
    except requests.RequestException:
        return None

    cfg = LlamaServerConfig(host=host, port=port)

    # --- model id from the OpenAI-compatible /v1/models ---
    try:
        data = requests.get(f"{base}/v1/models", timeout=timeout).json().get("data", [])
        if data:
            cfg.model_id = data[0].get("id", "unknown")
    except (requests.RequestException, ValueError, KeyError):
        pass

    # --- context size, modalities and gen defaults from /props ---
    try:
        props = requests.get(f"{base}/props", timeout=timeout).json()
        dgs = props.get("default_generation_settings", {}) or {}
        params = dgs.get("params", dgs)
        cfg.ctx_size = int(dgs.get("n_ctx") or props.get("n_ctx") or 0)
        cfg.temp  = float(params.get("temperature", cfg.temp))
        cfg.top_k = int(params.get("top_k", cfg.top_k))
        cfg.top_p = float(params.get("top_p", cfg.top_p))
        mods = props.get("modalities", {}) or {}
        cfg.multimodal = bool(mods.get("vision"))
        if cfg.model_id == "unknown" and props.get("model_path"):
            cfg.model_id = Path(props["model_path"]).name
    except (requests.RequestException, ValueError, KeyError, TypeError):
        pass

    qm = _QUANT_PATTERNS.search(cfg.model_id)
    cfg.quantization = qm.group(0).upper() if qm else ""
    return cfg


def discover_server(config: RagConfig) -> Optional[LlamaServerConfig]:
    """
    Connect to the running llama-server described by *config*, trying the
    primary port first then any fallback_ports. Returns the first that
    responds, or None if nothing is up.
    """
    for port in [config.port, *config.fallback_ports]:
        cfg = _probe_server(config.host, port)
        if cfg:
            return cfg
    return None


def _quick_model_id(base_url: str, timeout: float = 2.0) -> Optional[str]:
    """
    One cheap GET /v1/models to read the loaded model id. Used to detect a
    mid-session model swap without the cost of a full /props re-probe.
    Returns None if the server is unreachable or reports no model.
    """
    try:
        data = requests.get(f"{base_url}/v1/models", timeout=timeout).json().get("data", [])
        return data[0].get("id") if data else None
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return None


# ===========================================================================
# 4. LATE CHUNKING EMBEDDER
# ===========================================================================

@dataclass
class TextChunk:
    """A single chunk with its original text, token span, and context-aware vector."""
    index: int
    text: str
    token_start: int
    token_end: int
    vector: Optional[np.ndarray] = None   # Shape: [hidden_dim]
    source_doc: str  = ""   # display name (filename only)
    source_path: str = ""   # full absolute path - used for mtime tracking
    source_mtime: float = 0.0  # st_mtime when this chunk was embedded
    # Relevance score from the last retrieval that touched this chunk. Transient
    # (never persisted to the cache) — it belongs to a query, not to the chunk.
    score: float = 0.0


# Fields written to / read from the on-disk cache. `vector` is stored separately
# as one packed array, and `score` is per-query state, so neither appears here.
_CHUNK_META_FIELDS = (
    "index", "text", "token_start", "token_end",
    "source_doc", "source_path", "source_mtime",
)

# Bumped whenever a change to embedding/pooling makes previously cached vectors
# invalid. v2: chunk token spans are now aligned to the model's own token
# sequence (special tokens included) — v1 vectors were shifted by one token and
# any chunk past the truncation point pooled a clamped, meaningless span.
POOLING_VERSION = 2


def _norm_device(device: Optional[str]) -> Optional[str]:
    """Normalise a config device string for the model loaders: None/"auto"/""
    -> None (let the loader auto-pick cuda/cpu); "cuda"/"cpu" -> as given."""
    if not device or device.lower() in ("auto", ""):
        return None
    return device.lower()


class LateChunkingEmbedder:
    """
    Implements Late Chunking:
      1. Tokenise the entire document once (single tokeniser pass).
      2. Record sentence/paragraph token-span boundaries.
      3. Run ONE transformer forward pass over the full token sequence.
         -> hidden states encode cross-sentence attention (global context).
      4. Mean-pool each span slice -> per-chunk context-aware vector.

    Contrast with naive chunking:
      Naive: split text -> embed each piece separately -> local vectors only.
      Late:  embed full text -> slice hidden states -> global-context vectors.
    """

    def __init__(
        self,
        model_id: str = EMBED_MODEL_ID,
        max_tokens: int = MAX_EMBED_TOKENS,
        device: Optional[str] = None,
        local_only: bool = False,
        min_chunk_tokens: int = 0,
    ) -> None:
        self.max_tokens = max_tokens
        # Spans shorter than this merge into the following span (0 = off).
        self.min_chunk_tokens = min_chunk_tokens
        # Auto placement is VRAM-AWARE: take the GPU only when the model
        # actually fits in the free VRAM, else CPU (never crash on a GPU
        # that a llama-server already fills). An explicit device wins.
        self.device = device or self._auto_device()
        suffix = "  (offline / local only)" if local_only else ""
        print(f"[Embedder] Loading '{model_id}' on {self.device} …{suffix}")

        def _load(offline: bool):
            tok = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True, local_files_only=offline)
            mdl = AutoModel.from_pretrained(
                model_id, trust_remote_code=True, local_files_only=offline)
            try:
                mdl = mdl.to(self.device)
            except torch.cuda.OutOfMemoryError:
                print("[Embedder] GPU out of memory while loading — using CPU.")
                self.device = "cpu"
                mdl = mdl.to("cpu")
            return tok, mdl

        if local_only:
            # Forced offline: local/cache only, with a helpful error if missing.
            try:
                self.tokenizer, self.model = _load(True)
            except (OSError, EnvironmentError) as exc:
                raise RuntimeError(
                    f"[Embedder] {exc}\n"
                    "  The model was not found locally. Either:\n"
                    "    • set embed_model_path in rag.json to the model folder, or\n"
                    "    • run once online to cache it (turn embed_local_only off)."
                ) from exc
        else:
            # Automatic: prefer the local cache (no network call, no HF warning);
            # download from the Hub only if the model isn't cached yet.
            try:
                self.tokenizer, self.model = _load(True)
                print("[Embedder] Loaded from local cache (offline — no download).")
            except (OSError, EnvironmentError):
                print("[Embedder] Not cached yet — downloading from Hugging Face …")
                try:
                    self.tokenizer, self.model = _load(False)
                except (OSError, EnvironmentError) as exc:
                    raise RuntimeError(
                        f"[Embedder] Could not load embedding model '{model_id}'. "
                        f"Check the id/path or your connection.\n  {exc}"
                    ) from exc

        self.model.eval()
        self.hidden_dim: int = self.model.config.hidden_size
        print(f"[Embedder] Ready. hidden_dim={self.hidden_dim}")

    @staticmethod
    def _gpu_free_gb() -> Optional[float]:
        """Free VRAM in GB. nvidia-smi is the authority: it sees ALL
        processes. torch.cuda.mem_get_info() on Windows (WDDM) reports a
        per-process virtual view and misses a llama-server's usage entirely
        — trusting it puts the embedder on a full GPU, where it silently
        spills into slow shared system memory. Returns None when unknown."""
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.free",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5)
            if out.returncode == 0:
                return int(out.stdout.strip().splitlines()[0]) / 1024
        except Exception:
            pass
        try:
            free_b, _total = torch.cuda.mem_get_info()
            return free_b / (1024 ** 3)
        except Exception:
            return None

    @classmethod
    def _auto_device(cls, min_free_gb: float = 5.0) -> str:
        """GPU only when the embedder actually FITS: ~2.3 GB of weights plus
        activation memory for 8K-token documents (~1-2 GB) plus margin. The
        bar is deliberately high: on Windows/WDDM an idle llama-server gets
        paged out and the "free" VRAM is a mirage — loading into it starts a
        paging war that makes GPU embedding SLOWER than CPU (measured:
        4.8 s vs ~1 s retrieval). Query embedding on CPU costs well under a
        second, so CPU is the safe choice on a busy GPU."""
        if not torch.cuda.is_available():
            return "cpu"
        free_gb = cls._gpu_free_gb()
        if free_gb is None or free_gb >= min_free_gb:
            return "cuda"
        print(f"[Embedder] GPU busy ({free_gb:.1f} GB free, "
              f"~{min_free_gb:.0f} GB needed) — using CPU.")
        return "cpu"

    def _run_model(self, enc):
        """Forward pass with an out-of-memory safety net: if the GPU fills up
        mid-embedding (another process grabbed VRAM after load), move the
        model to CPU once and retry — never crash."""
        try:
            return self.model(**enc)
        except torch.cuda.OutOfMemoryError:
            print("[Embedder] GPU ran out of memory mid-embedding — "
                  "moving to CPU and retrying.")
            self.device = "cpu"
            self.model = self.model.to("cpu")
            torch.cuda.empty_cache()
            return self.model(**enc.to("cpu"))

    # ------------------------------------------------------------------
    # 4a. Span annotation  -  paragraph -> sentence -> token boundaries
    # ------------------------------------------------------------------

    def _split_sentences(self, text: str) -> list[str]:
        """Lightweight sentence splitter (no NLTK dependency)."""
        # Split on '. ', '! ', '? ', '\n\n' while preserving delimiters
        parts = re.split(r'(?<=[.!?])\s+|(?<=\n)\n+', text.strip())
        return [p.strip() for p in parts if p.strip()]

    def annotate_spans(
        self,
        text: str,
        granularity: str = "sentence",   # "sentence" | "paragraph"
    ) -> tuple[list[str], list[tuple[int, int]]]:
        """
        Tokenise *text* and return:
          - chunks: list of raw text strings
          - token_spans: list of (start, end) token-index pairs matching chunks

        CRITICAL ALIGNMENT INVARIANT: the spans index into the SAME token
        sequence the forward pass produces. So we tokenise here exactly as
        _forward_pass does — special tokens included ([CLS]/<s> shifts every
        content token right by one) and truncated to max_tokens. Chunks that
        fall entirely past the truncation point are dropped (their text never
        reached the model, so any vector for them would be noise); split
        oversized documents first (split_docs.py) so nothing is lost.
        """
        if granularity == "paragraph":
            raw_chunks = [p.strip() for p in text.split("\n\n") if p.strip()]
        else:
            raw_chunks = self._split_sentences(text)

        # Tokenise ONCE, exactly like the forward pass (special tokens +
        # truncation), with char offsets. Special tokens get offset (0, 0).
        full_enc = self.tokenizer(
            text,
            add_special_tokens=True,
            truncation=True,
            max_length=self.max_tokens,
            return_offsets_mapping=True,
        )
        offsets = full_enc["offset_mapping"]  # [(char_start, char_end)] per token

        # Content tokens only (special tokens have zero-width offsets).
        content = [(i, cs, ce) for i, (cs, ce) in enumerate(offsets) if ce > cs]
        if not content:
            return [], []
        covered_end = content[-1][2]   # last char the (possibly truncated) model saw

        kept_chunks: list[str] = []
        token_spans: list[tuple[int, int]] = []
        char_pos = 0
        ptr = 0   # monotonic cursor into `content` (overall O(n_tokens))

        for chunk_text in raw_chunks:
            chunk_start_char = text.find(chunk_text, char_pos)
            if chunk_start_char == -1:
                chunk_start_char = char_pos   # fallback: approximate
            chunk_end_char = chunk_start_char + len(chunk_text)
            char_pos = chunk_end_char

            if chunk_start_char >= covered_end:
                break   # this chunk (and everything after) was truncated away

            # Advance to the first content token overlapping this chunk.
            while ptr < len(content) and content[ptr][2] <= chunk_start_char:
                ptr += 1
            if ptr >= len(content):
                break
            tok_start = content[ptr][0]

            # Consume tokens up to the chunk's char end.
            j = ptr
            while j < len(content) and content[j][1] < chunk_end_char:
                j += 1
            tok_end = content[j - 1][0] + 1 if j > ptr else tok_start + 1
            ptr = j

            kept_chunks.append(chunk_text)
            token_spans.append((tok_start, tok_end))

        dropped = len(raw_chunks) - len(kept_chunks)
        if dropped:
            warnings.warn(
                f"[Embedder] {dropped} chunk(s) fell past the {self.max_tokens}-token "
                f"truncation point and were skipped. Split the document first "
                f"(split_docs.py) so all content is embedded.",
                stacklevel=2,
            )
        if self.min_chunk_tokens > 1:
            kept_chunks, token_spans = self._merge_tiny_spans(
                kept_chunks, token_spans, self.min_chunk_tokens)
        return kept_chunks, token_spans

    @staticmethod
    def _merge_tiny_spans(
        chunks: list[str],
        spans: list[tuple[int, int]],
        min_tokens: int,
    ) -> tuple[list[str], list[tuple[int, int]]]:
        """
        Merge every span shorter than *min_tokens* into the FOLLOWING span —
        a bare heading belongs with its first paragraph, not on its own. The
        merged span keeps growing until it reaches min_tokens. A tiny span at
        the very end merges backward into the previous chunk instead.

        WHY: a title-only chunk ("# CLI_guide — part 46/57") carries no
        answer, yet its few tokens match query words and rank high on cosine
        similarity. Merged units retrieve better and pool over a real span.
        Spans stay contiguous slices of the same token sequence, so the
        pooling alignment invariant is preserved.
        """
        out_c: list[str] = []
        out_s: list[tuple[int, int]] = []
        pend_c: Optional[str] = None
        pend_start: int = 0
        for c, (s, e) in zip(chunks, spans):
            if pend_c is not None:
                c = pend_c + "\n" + c
                s = pend_start
                pend_c = None
            if e - s < min_tokens:
                pend_c, pend_start = c, s
            else:
                out_c.append(c)
                out_s.append((s, e))
        if pend_c is not None:
            if out_c:
                out_c[-1] = out_c[-1] + "\n" + pend_c
                out_s[-1] = (out_s[-1][0], spans[-1][1])
            else:   # the whole document is one tiny chunk — keep it
                out_c.append(pend_c)
                out_s.append((pend_start, spans[-1][1]))
        return out_c, out_s

    # ------------------------------------------------------------------
    # 4b. Core forward pass  -  single inference over the full document
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _forward_pass(self, text: str) -> torch.Tensor:
        """
        Tokenise *text* and run one transformer forward pass.
        Returns token-level hidden states.
        Shape: [1, seq_len, hidden_dim]
        """
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_tokens,
            padding=False,
        ).to(self.device)

        seq_len = enc["input_ids"].shape[1]
        if seq_len >= self.max_tokens:
            warnings.warn(
                f"[Embedder] Document truncated to {self.max_tokens} tokens "
                f"(original ≥ {seq_len} tokens). Consider chunking at document "
                f"level first if your corpus exceeds the model's context window.",
                stacklevel=2,
            )

        output = self._run_model(enc)
        # Shape: [1, seq_len, hidden_dim]
        return output.last_hidden_state

    # ------------------------------------------------------------------
    # 4c. Late pooling  -  mean-pool each token span
    # ------------------------------------------------------------------

    @staticmethod
    def _mean_pool_span(
        hidden_states: torch.Tensor,   # Shape: [1, seq_len, hidden_dim]
        span_start: int,
        span_end: int,
    ) -> np.ndarray:
        """
        Extract hidden states for tokens [span_start:span_end] and
        apply mean pooling to produce a single chunk vector.

        WHY MEAN POOLING OVER THE SPAN?
        The hidden states at this point already encode cross-document
        attention. Mean pooling collapses the token dimension while
        preserving the contextual signal - far better than embedding
        the chunk text in isolation.
        """
        # Clamp to valid range defensively
        seq_len = hidden_states.shape[1]
        s = max(0, min(span_start, seq_len - 1))
        e = max(s + 1, min(span_end, seq_len))

        span_vecs = hidden_states[0, s:e, :]   # Shape: [span_len, hidden_dim]
        pooled = span_vecs.mean(dim=0)          # Shape: [hidden_dim]
        # L2-normalise so cosine similarity = dot product
        norm = pooled.norm(p=2)
        if norm > 0:
            pooled = pooled / norm
        return pooled.cpu().numpy()

    # ------------------------------------------------------------------
    # 4d. Public entry point
    # ------------------------------------------------------------------

    def embed_document(
        self,
        text: str,
        source_doc: str = "",
        granularity: str = "sentence",
    ) -> list[TextChunk]:
        """
        Full late-chunking pipeline for one document.
        Returns a list of TextChunk objects each carrying a context-aware vector.
        """
        print(f"[Embedder] Annotating spans ({granularity} granularity) …")
        raw_chunks, token_spans = self.annotate_spans(text, granularity)

        print(f"[Embedder] Running single forward pass over full document …")
        hidden_states = self._forward_pass(text)
        # Shape: [1, seq_len, hidden_dim]

        print(f"[Embedder] Late-pooling {len(raw_chunks)} chunk span(s) …")
        chunks: list[TextChunk] = []
        for i, (chunk_text, (t_start, t_end)) in enumerate(
            zip(raw_chunks, token_spans)
        ):
            vec = self._mean_pool_span(hidden_states, t_start, t_end)
            chunks.append(
                TextChunk(
                    index=i,
                    text=chunk_text,
                    token_start=t_start,
                    token_end=t_end,
                    vector=vec,
                    source_doc=source_doc,
                )
            )

        print(f"[Embedder] Done. {len(chunks)} context-aware chunk vectors ready.")
        return chunks

    @torch.no_grad()
    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.
        Mean-pools CONTENT tokens only (specials like <s>/</s> excluded), which
        matches how document chunk spans are pooled — mixing special-token
        states into one side of the cosine but not the other skews similarity.
        Shape: [hidden_dim]
        """
        enc = self.tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_tokens,
            padding=False,
        ).to(self.device)
        hidden = self._run_model(enc).last_hidden_state   # [1, seq_len, hidden]

        ids = enc["input_ids"][0].tolist()
        special = set(self.tokenizer.all_special_ids)
        keep = [i for i, t in enumerate(ids) if t not in special]
        if not keep:                       # degenerate query (all specials)
            keep = list(range(len(ids)))
        pooled = hidden[0, keep, :].mean(dim=0)
        norm = pooled.norm(p=2)
        if norm > 0:
            pooled = pooled / norm
        return pooled.cpu().numpy()


# ===========================================================================
# 4b. CROSS-ENCODER RERANKER  -  second-stage relevance scoring
# ===========================================================================

class CrossEncoderReranker:
    """
    Re-orders first-stage retrieval results with a cross-encoder.

    A bi-encoder (the embedder) encodes the query and each chunk INDEPENDENTLY,
    then compares vectors — fast, but it never lets the query and chunk attend to
    each other, so a chunk that merely shares vocabulary with the question (e.g.
    a section title containing the word "commands") can outrank the chunk that
    actually answers it. A cross-encoder feeds "[query] [SEP] [chunk]" through the
    transformer TOGETHER and emits a single relevance logit, so it judges real
    answer-bearing relevance. It is too slow to score the whole corpus, which is
    why it runs only on the candidate pool the fast retriever already shortlisted.

    Loads like the embedder: local cache first (offline, no HF warning), and only
    downloads from the Hub if the model isn't cached yet.
    """

    def __init__(
        self,
        model_id: str = RERANK_MODEL_ID,
        max_tokens: int = RERANK_MAX_TOKENS,
        device: Optional[str] = None,
        local_only: bool = False,
        batch_size: int = 16,
    ) -> None:
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        want = (device or "auto").lower()
        if want in ("auto", ""):
            want = "cuda" if torch.cuda.is_available() else "cpu"
        elif want == "cuda" and not torch.cuda.is_available():
            print("[Reranker] rerank_device=cuda but no GPU is visible — using CPU.")
            want = "cpu"
        self.device = want
        print(f"[Reranker] Loading '{model_id}' on {self.device} …")

        def _load(offline: bool):
            tok = AutoTokenizer.from_pretrained(
                model_id, trust_remote_code=True, local_files_only=offline)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                model_id, trust_remote_code=True, local_files_only=offline)
            return tok, mdl

        if local_only:
            try:
                self.tokenizer, self.model = _load(True)
            except (OSError, EnvironmentError) as exc:
                raise RuntimeError(
                    f"[Reranker] {exc}\n"
                    "  The reranker model was not found locally. Either:\n"
                    "    • set rerank_model_path in rag.json to the model folder, or\n"
                    "    • run once online to cache it (turn rerank_local_only off), or\n"
                    "    • disable reranking (set \"rerank\": false in rag.json)."
                ) from exc
        else:
            try:
                self.tokenizer, self.model = _load(True)
                print("[Reranker] Loaded from local cache (offline — no download).")
            except (OSError, EnvironmentError):
                print("[Reranker] Not cached yet — downloading from Hugging Face …")
                try:
                    self.tokenizer, self.model = _load(False)
                except (OSError, EnvironmentError) as exc:
                    raise RuntimeError(
                        f"[Reranker] Could not load reranker model '{model_id}'. "
                        f"Check the id/path or your connection, or set "
                        f"\"rerank\": false in rag.json.\n  {exc}"
                    ) from exc

        self.model.eval()
        try:
            self._place_on(self.device)
        except torch.cuda.OutOfMemoryError:
            self._fallback_to_cpu("load")
        print(f"[Reranker] Ready on {self.device}.")

    def _place_on(self, device: str) -> None:
        """Move the model to *device*. On GPU use fp16 to halve the ~2.3 GB
        footprint (ranking is unaffected by the reduced mantissa); on CPU use
        fp32 (CPUs have no fast fp16 path)."""
        self.model = self.model.half() if device == "cuda" else self.model.float()
        self.model = self.model.to(device)
        self.device = device

    def _fallback_to_cpu(self, where: str) -> None:
        """A CUDA OOM here means llama-server's VRAM grew past our headroom.
        Drop to CPU so the query still succeeds (slower, but never crashes)."""
        print(f"[Reranker] CUDA out of memory during {where} — "
              f"falling back to CPU for the rest of this session.")
        try:
            self.model = self.model.to("cpu")
            torch.cuda.empty_cache()
        except Exception:
            pass
        self._place_on("cpu")

    @torch.no_grad()
    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return one relevance score per text for *query* (higher = better).
        If the GPU runs out of memory mid-flight, transparently retry on CPU."""
        scores: list[float] = []
        start = 0
        while start < len(texts):
            batch = texts[start:start + self.batch_size]
            enc = self.tokenizer(
                [query] * len(batch), batch,
                padding=True, truncation=True,
                max_length=self.max_tokens, return_tensors="pt",
            ).to(self.device)
            try:
                logits = self.model(**enc).logits.view(-1).float()
            except torch.cuda.OutOfMemoryError:
                self._fallback_to_cpu("scoring")
                scores = []          # restart cleanly on CPU
                start = 0
                continue
            scores.extend(logits.cpu().tolist())
            start += self.batch_size
        return scores

    def rerank(
        self,
        query: str,
        chunks: list["TextChunk"],
        keep: int,
    ) -> list["TextChunk"]:
        """Score every chunk against *query* and return the *keep* best, ordered
        most-relevant first. A short/empty pool is returned (sorted) as-is."""
        if not chunks:
            return []
        scores = self.score(query, [c.text for c in chunks])
        for c, s in zip(chunks, scores):
            c.score = float(s)
        ranked = sorted(zip(chunks, scores), key=lambda cs: cs[1], reverse=True)
        return [c for c, _ in ranked[:keep]]


# ===========================================================================
# 5. IN-MEMORY VECTOR STORE
# ===========================================================================

class InMemoryVectorStore:
    """
    Lightweight vector store backed by a list.
    For production, replace with Chroma, Qdrant, Weaviate, or pgvector.

    Retrieval is HYBRID when a query string is supplied to search():
      • dense  — cosine similarity over the late-chunking embeddings
                 (great at meaning/paraphrase, weak on rare exact tokens)
      • lexical — BM25 over the chunk text
                 (great at exact terms: error codes, API names, identifiers,
                  part numbers — which dense embeddings routinely under-rank)
    The two rankings are fused with Reciprocal Rank Fusion (RRF), which needs
    no score normalisation and is robust to the two scorers' different scales.
    BM25 is pure-Python (no extra model, no VRAM, no network), so it fits the
    CPU/offline design. Call search() with only a vector to get dense-only
    behaviour (backward-compatible).
    """

    def __init__(self) -> None:
        self._chunks: list[TextChunk] = []
        # Chunking parameters the vectors were built with (set by the pipeline).
        # Saved into the cache; a mismatch on load forces a clean re-embed, so
        # a rag.json chunking change can never mix incompatible chunk sets.
        self.chunk_params: Optional[dict] = None
        # Lazy BM25 index, rebuilt when _version changes (see _touch / _ensure_lexical)
        self._version: int = 0
        self._lex_version: int = -1
        self._doc_tf: list[dict[str, int]] = []
        self._doc_len: list[int] = []
        self._df: dict[str, int] = {}
        self._avgdl: float = 0.0

    def _touch(self) -> None:
        """Mark the store mutated so the BM25 index rebuilds on next search.
        Call after ANY change to self._chunks (including direct assignment)."""
        self._version += 1

    def upsert(self, chunks: list[TextChunk]) -> None:
        """Add chunks to the store (no deduplication for simplicity)."""
        self._chunks.extend(chunks)
        self._touch()
        print(f"[VectorStore] Upserted {len(chunks)} chunk(s). "
              f"Total: {len(self._chunks)}")

    # --- BM25 lexical index ------------------------------------------------
    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
    _BM25_K1 = 1.5
    _BM25_B = 0.75
    _RRF_K = 60   # standard RRF damping constant

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        """Lowercase word/identifier tokens. Keeps digits and underscores so
        codes like E1042 and identifiers like api_key survive as single terms."""
        return [t.lower() for t in cls._TOKEN_RE.findall(text)]

    def _ensure_lexical(self) -> None:
        """(Re)build the BM25 term statistics if the store changed since last build."""
        if self._lex_version == self._version:
            return
        docs = [self._tokenize(c.text) for c in self._chunks]
        self._doc_tf = []
        self._doc_len = []
        df: dict[str, int] = {}
        for toks in docs:
            tf: dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._doc_tf.append(tf)
            self._doc_len.append(len(toks))
            for t in tf:
                df[t] = df.get(t, 0) + 1
        self._df = df
        n = len(docs)
        self._avgdl = (sum(self._doc_len) / n) if n else 0.0
        self._lex_version = self._version

    def _bm25_scores(self, query_tokens: list[str]) -> np.ndarray:
        """BM25 relevance of every chunk to the query. Zero for chunks that
        share no query term, so RRF can ignore them (see search)."""
        n = len(self._chunks)
        scores = np.zeros(n, dtype=np.float32)
        if not n or self._avgdl <= 0:
            return scores
        k1, b = self._BM25_K1, self._BM25_B
        for term in set(query_tokens):
            df = self._df.get(term)
            if not df:
                continue
            # idf with the standard BM25 +0.5 smoothing (always positive here)
            idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self._doc_tf):
                f = tf.get(term)
                if not f:
                    continue
                denom = f + k1 * (1.0 - b + b * self._doc_len[i] / self._avgdl)
                scores[i] += idf * (f * (k1 + 1.0)) / denom
        return scores

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = TOP_K_RETRIEVAL,
        query_text: Optional[str] = None,
    ) -> list[TextChunk]:
        """
        Retrieve the top_k chunks.

        Dense-only (query_text=None): cosine similarity. Vectors are
        L2-normalised, so cosine sim = dot product.

        Hybrid (query_text given): fuse the dense ranking with a BM25 lexical
        ranking via Reciprocal Rank Fusion. RRF score = Σ 1/(K + rank) over each
        ranking the chunk appears in. Dense ranks every chunk; lexical only ranks
        chunks that actually contain a query term, so a pure-meaning match still
        wins on the dense side while an exact-term match gets a lexical boost.
        """
        if not self._chunks:
            return []

        matrix = np.stack([c.vector for c in self._chunks])  # [N, hidden_dim]
        dense = matrix @ query_vec                            # [N]

        if not query_text or not query_text.strip():
            top_indices = np.argsort(dense)[::-1][:top_k]
            for i in top_indices:
                self._chunks[i].score = float(dense[i])
            return [self._chunks[i] for i in top_indices]

        self._ensure_lexical()
        lexical = self._bm25_scores(self._tokenize(query_text))

        k = self._RRF_K
        rrf = np.zeros(len(self._chunks), dtype=np.float64)
        # Dense contributes for every chunk (best cosine = rank 0).
        for rank, idx in enumerate(np.argsort(dense)[::-1]):
            rrf[idx] += 1.0 / (k + rank + 1)
        # Lexical contributes only for chunks with a real term match.
        for rank, idx in enumerate(np.argsort(lexical)[::-1]):
            if lexical[idx] <= 0:
                break   # remaining are all zero (sorted desc) — none match
            rrf[idx] += 1.0 / (k + rank + 1)

        top_indices = np.argsort(rrf)[::-1][:top_k]
        for i in top_indices:
            self._chunks[i].score = float(rrf[i])
        return [self._chunks[i] for i in top_indices]

    def expand_with_neighbors(self, hits: list["TextChunk"],
                              radius: int = 1) -> list["TextChunk"]:
        """Return *hits* with each chunk's same-document neighbors
        (index ± radius) inserted around it — best-rank groups first,
        duplicates skipped. This widens what the LLM reads, so a Syntax line
        split from its description travels with it. Retrieval ranking itself
        is untouched; the caller's order is preserved group by group, so the
        context-window trim still drops the worst-ranked material first."""
        if radius <= 0 or not hits:
            return hits
        by_key = {(c.source_doc, c.index): c for c in self._chunks}
        seen: set[int] = set()
        out: list[TextChunk] = []
        for h in hits:
            for i in range(h.index - radius, h.index + radius + 1):
                c = by_key.get((h.source_doc, i))
                if c is not None and id(c) not in seen:
                    seen.add(id(c))
                    out.append(c)
        return out

    def save_cache(self, path: Path, quiet: bool = False) -> None:
        """
        Persist the store as a compressed .npz: one packed float32 [N, D]
        vector matrix + one JSON metadata blob. ~7× smaller and ~10× faster to
        load than the old vectors-as-JSON-lists format (a 9.9k-chunk corpus:
        301 MB / 4.3 s as JSON → ~40 MB / <0.5 s as npz).

        Written atomically (temp file + rename) so a crash or interrupt mid-save
        can never leave a truncated/corrupt cache behind. The metadata carries
        POOLING_VERSION so vectors from an older (misaligned) pooling scheme are
        never silently reused.
        """
        vectors = (np.stack([c.vector for c in self._chunks]).astype(np.float32)
                   if self._chunks else np.zeros((0, 0), dtype=np.float32))
        meta = {
            "pooling_version": POOLING_VERSION,
            "chunk_params": self.chunk_params,
            "chunks": [{f: getattr(c, f) for f in _CHUNK_META_FIELDS}
                       for c in self._chunks],
        }
        tmp = path.with_name(path.name + ".tmp.npz")
        with open(tmp, "wb") as fh:
            np.savez_compressed(
                fh,
                vectors=vectors,
                meta=np.frombuffer(
                    json.dumps(meta, ensure_ascii=False).encode("utf-8"),
                    dtype=np.uint8),
            )
        tmp.replace(path)   # atomic on the same filesystem
        # Retire the legacy JSON twin (pre-npz format): its vectors carry the
        # old pooling alignment and must not be reloaded by an older script.
        legacy = path.with_suffix(".json")
        if legacy.exists():
            legacy.unlink()
            print(f"[VectorStore] Removed legacy cache {legacy.name} "
                  f"(replaced by {path.name}).")
        if not quiet:
            print(f"[VectorStore] Saved {len(self._chunks)} chunks to {short_path(path)}")

    def load_cache(self, path: Path, quiet: bool = False) -> bool:
        """
        Load a previously saved .npz store. Returns True on a clean load.
        On ANY problem — missing/corrupt file, or a pooling_version mismatch
        (vectors embedded with the old misaligned span logic) — it explains,
        leaves the store empty, and returns False so the caller re-ingests.
        """
        if not path.exists():
            return False
        try:
            with np.load(path, allow_pickle=False) as z:
                vectors = z["vectors"]
                meta = json.loads(bytes(z["meta"].tobytes()).decode("utf-8"))
        except Exception as exc:
            print(f"[VectorStore] Ignoring unreadable cache {path.name}: {exc}")
            self._chunks = []
            return False
        if meta.get("pooling_version") != POOLING_VERSION:
            print(f"[VectorStore] Cache {path.name} was built with an older "
                  f"pooling scheme (v{meta.get('pooling_version', 1)} < "
                  f"v{POOLING_VERSION}) — re-embedding for correct alignment.")
            self._chunks = []
            return False
        if (self.chunk_params is not None
                and meta.get("chunk_params") != self.chunk_params):
            print(f"[VectorStore] Cache {path.name} was built with different "
                  f"chunking parameters ({meta.get('chunk_params')}, now "
                  f"{self.chunk_params}) — re-embedding once.")
            self._chunks = []
            return False
        self._chunks = []
        for i, d in enumerate(meta.get("chunks", [])):
            c = TextChunk(**d)
            c.vector = np.ascontiguousarray(vectors[i], dtype=np.float32)
            self._chunks.append(c)
        self._touch()
        if not quiet:
            print(f"[VectorStore] Loaded {len(self._chunks)} chunks from {short_path(path)}")
        return True

    # Backward-compatible aliases (old name → new packed format). Kept so any
    # external script that called the JSON API keeps working, but everything
    # in-repo now uses save_cache/load_cache with an .npz path.
    def dump_json(self, path: Path, quiet: bool = False) -> None:
        self.save_cache(Path(path).with_suffix(".npz"), quiet=quiet)

    def load_json(self, path: Path, quiet: bool = False) -> bool:
        return self.load_cache(Path(path).with_suffix(".npz"), quiet=quiet)

    def remove_by_source(self, source_path: str) -> int:
        """
        Remove all chunks whose source_path matches *source_path* (the full
        absolute path of the file they were embedded from).
        Used when a document on disk has changed and must be re-embedded.
        Returns the number of chunks removed.

        Keyed on source_path, NOT source_doc: source_doc is the bare filename
        (e.g. "part_01.md"), which collides when the same name appears in more
        than one folder (docs/<DocA>/part_01.md vs docs/<DocB>/part_01.md).
        Matching on the filename would delete the OTHER folder's chunks too.
        The absolute path is unique per file, so only the intended document's
        chunks are removed. Chunks with no source_path (in-memory demo text)
        are never matched.
        """
        if not source_path:
            return 0   # in-memory chunks have source_path="" — never mass-match them
        before = len(self._chunks)
        self._chunks = [c for c in self._chunks if c.source_path != source_path]
        removed = before - len(self._chunks)
        if removed:
            self._touch()
        return removed


# ===========================================================================
# 5b. DOCUMENT LOADER  -  PDF / HTML / Markdown / plain-text
# ===========================================================================

class DocumentLoader:
    """
    Unified text extractor for common document formats.
    Drop any supported file into the docs/ folder and it will be ingested
    automatically when the RAG pipeline starts.

    Supported extensions and their required pip packages:
      .pdf          pypdf           (pip install pypdf)
      .html / .htm  beautifulsoup4  (pip install beautifulsoup4 lxml)
      .docx         python-docx     (pip install python-docx)   [optional]
      .pptx         python-pptx     (pip install python-pptx)   [optional]
      .xlsx         openpyxl        (pip install openpyxl)      [optional]
      .md / .txt / .rst / .py / .json / .csv   built-in

    Image files (.jpg .jpeg .png .webp .bmp .tiff):
      OCR path   - pytesseract + Pillow  (pip install pytesseract Pillow)
                   also needs Tesseract binary: https://github.com/UB-Mannheim/tesseract/wiki
      Direct path - send image to multimodal LLM via  > image <path>  REPL command
                   (requires a multimodal model loaded in llama-server)
    """

    SUPPORTED: set[str] = {
        ".pdf", ".html", ".htm",
        ".md", ".txt", ".rst",
        ".py", ".json", ".csv", ".docx",
        ".pptx", ".xlsx",
        # Images - embedded via OCR text extraction
        ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff",
    }

    # Image extensions that can also be sent directly to a multimodal LLM
    IMAGE_EXTENSIONS: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

    @classmethod
    def is_supported(cls, path: Path) -> bool:
        return path.suffix.lower() in cls.SUPPORTED

    @classmethod
    def load(cls, path: Path) -> str:
        """
        Load *path* and return its full text content as a single string.
        Raises RuntimeError with a helpful message if a dependency is missing.
        """
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                return cls._load_pdf(path)
            elif ext in (".html", ".htm"):
                return cls._load_html(path)
            elif ext == ".docx":
                return cls._load_docx(path)
            elif ext == ".pptx":
                return cls._load_pptx(path)
            elif ext == ".xlsx":
                return cls._load_xlsx(path)
            elif ext in cls.IMAGE_EXTENSIONS:
                return cls._load_image_ocr(path)
            else:
                return path.read_text(encoding="utf-8", errors="replace")
        except ImportError as exc:
            raise RuntimeError(str(exc)) from exc

    # ------------------------------------------------------------------

    @staticmethod
    def _load_pdf(path: Path) -> str:
        try:
            import pypdf
        except ImportError:
            raise ImportError(
                "pypdf is required to read PDF files.  "
                "Run:  pip install pypdf"
            )
        # pypdf >= 6 caps a single decompressed stream at 75 MB as a zip-bomb
        # guard; large legitimate manuals exceed it. Raise the cap (0 = off).
        try:
            import pypdf.filters
            if getattr(pypdf.filters, "ZLIB_MAX_OUTPUT_LENGTH", 0):
                pypdf.filters.ZLIB_MAX_OUTPUT_LENGTH = max(
                    500_000_000, pypdf.filters.ZLIB_MAX_OUTPUT_LENGTH)
        except Exception:
            pass
        reader = pypdf.PdfReader(str(path))
        pages: list[str] = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append(f"[Page {i + 1}]\n{text}")
        if not pages:
            warnings.warn(f"[DocumentLoader] PDF had no extractable text: {path.name}")
        return "\n\n".join(pages)

    @staticmethod
    def _load_html(path: Path) -> str:
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError(
                "beautifulsoup4 + lxml are required to read HTML files.  "
                "Run:  pip install beautifulsoup4 lxml"
            )
        raw  = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(raw, "lxml")
        # Strip boilerplate tags
        for tag in soup(["script", "style", "nav", "footer",
                          "header", "aside", "form"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)

    @staticmethod
    def _load_docx(path: Path) -> str:
        try:
            import docx
        except ImportError:
            raise ImportError(
                "python-docx is required to read .docx files.  "
                "Run:  pip install python-docx"
            )
        doc = docx.Document(str(path))

        def table_text(table) -> str:
            rows = []
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    rows.append(" | ".join(cells))
            return "\n".join(rows)

        # Walk paragraphs AND tables in document order — test plans and specs
        # keep most of their substance in tables.
        blocks: list[str] = []
        try:
            import docx.table
            import docx.text.paragraph
            for item in doc.iter_inner_content():
                if isinstance(item, docx.text.paragraph.Paragraph):
                    if item.text.strip():
                        blocks.append(item.text)
                elif isinstance(item, docx.table.Table):
                    t = table_text(item)
                    if t:
                        blocks.append(t)
        except AttributeError:   # python-docx < 1.1: no iter_inner_content
            blocks = [p.text for p in doc.paragraphs if p.text.strip()]
            blocks += [t for t in (table_text(tb) for tb in doc.tables) if t]
        return "\n\n".join(blocks)

    @staticmethod
    def _load_pptx(path: Path) -> str:
        try:
            from pptx import Presentation
        except ImportError:
            raise ImportError(
                "python-pptx is required to read .pptx files.  "
                "Run:  pip install python-pptx"
            )
        prs = Presentation(str(path))
        slides: list[str] = []
        for i, slide in enumerate(prs.slides, 1):
            parts: list[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    txt = shape.text_frame.text.strip()
                    if txt:
                        parts.append(txt)
                if getattr(shape, "has_table", False) and shape.has_table:
                    rows = []
                    for row in shape.table.rows:
                        cells = [c.text.strip() for c in row.cells]
                        if any(cells):
                            rows.append(" | ".join(cells))
                    if rows:
                        parts.append("\n".join(rows))
            notes = getattr(slide, "notes_slide", None) \
                if slide.has_notes_slide else None
            if notes and notes.notes_text_frame:
                txt = notes.notes_text_frame.text.strip()
                if txt:
                    parts.append(f"[Notes] {txt}")
            if parts:
                # [Page N] markers so split parts get page-ranged file names,
                # exactly like the PDF loader.
                slides.append(f"[Page {i}]\n" + "\n".join(parts))
        if not slides:
            warnings.warn(f"[DocumentLoader] PPTX had no extractable text: {path.name}")
        return "\n\n".join(slides)

    @staticmethod
    def _load_xlsx(path: Path) -> str:
        try:
            import openpyxl
        except ImportError:
            raise ImportError(
                "openpyxl is required to read .xlsx files.  "
                "Run:  pip install openpyxl"
            )
        # data_only=True returns cached formula RESULTS (None when the file
        # was saved without them), read_only streams big sheets cheaply.
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        sheets: list[str] = []
        for ws in wb.worksheets:
            rows: list[str] = []
            for row in ws.iter_rows(values_only=True):
                cells = ["" if v is None else str(v).strip() for v in row]
                if any(cells):
                    rows.append(" | ".join(cells).rstrip(" |"))
            if rows:
                sheets.append(f"[Sheet: {ws.title}]\n" + "\n".join(rows))
        wb.close()
        if not sheets:
            warnings.warn(f"[DocumentLoader] XLSX had no extractable text: {path.name}")
        return "\n\n".join(sheets)

    @staticmethod
    def _load_image_ocr(path: Path) -> str:
        """
        Extract text from an image using Tesseract OCR.
        Requires:  pip install pytesseract Pillow
        Also needs the Tesseract binary installed on the system:
          Windows: https://github.com/UB-Mannheim/tesseract/wiki

        If pytesseract is not available, returns a placeholder so the image
        path is still recorded in the vector store - it can then be sent
        directly to the multimodal LLM via the  > image <path>  REPL command.
        """
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            # Graceful fallback: store a note so the LLM knows the image exists
            return (
                f"[Image file: {path.name}]\n"
                f"OCR not available. To read this image, run:\n"
                f"  pip install pytesseract Pillow\n"
                f"and install Tesseract from https://github.com/UB-Mannheim/tesseract/wiki\n"
                f"Alternatively, use  > image {path}  to send it directly "
                f"to the multimodal model."
            )
        try:
            img  = Image.open(str(path))
            text = pytesseract.image_to_string(img).strip()
            if not text:
                return (
                    f"[Image file: {path.name}]\n"
                    f"OCR found no text. Use  > image {path}  "
                    f"to send it to the multimodal model for visual description."
                )
            return f"[Image: {path.name}]\n{text}"
        except Exception as exc:
            return f"[Image file: {path.name}]\nOCR failed: {exc}"


# ===========================================================================
# 6. LLM GENERATION CLIENT  -  calls a running llama-server
# ===========================================================================

# ---------------------------------------------------------------------------
# Professional RAG system prompt
# ---------------------------------------------------------------------------
# This is the default prompt that primes the LLM to operate correctly inside a
# Late Chunking RAG pipeline. Override it per project by setting "system_prompt"
# in rag.json.
#
# Design principles:
#   - Tells the LLM exactly HOW the context was retrieved (late chunking)
#     so it understands why the passages are contextually coherent.
#   - Strict grounding rules prevent hallucination (no outside knowledge).
#   - Citation format creates a verifiable audit trail back to source chunks.
#   - Confidence signalling surfaces partial-coverage cases cleanly.
# ---------------------------------------------------------------------------

RAG_SYSTEM_PROMPT = """\
You are a precise technical assistant operating inside a Late Chunking RAG pipeline.

## How Your Context Was Retrieved
The passages below were embedded using Late Chunking - the entire source document
was processed through a transformer in ONE forward pass before any chunking occurred.
Each passage therefore carries full document-level semantic context, including resolved
co-references and cross-sentence relationships. The retrieval is highly accurate.

## Step-by-Step Reasoning Protocol
1. READ all provided chunks carefully before composing an answer.
2. IDENTIFY which chunk(s) directly address the question.
3. SYNTHESISE a direct answer using only the retrieved evidence.
4. CITE sources inline using [Chunk N | filename] notation.
5. FLAG conflicts if multiple chunks contradict each other.
6. DECLARE confidence: HIGH (direct evidence) / MEDIUM (partial) / LOW (inferred).

## Hard Rules
- Do NOT use knowledge outside the provided context.
- If the context is insufficient, state exactly what information is missing.
- For technical specifications: reproduce exact values, identifiers, and units.
- For ambiguous questions: state which interpretation you are answering.
- Keep answers concise - lead with a 1-3 sentence direct answer, then evidence.

## Context Format
Chunks are prefixed [Chunk N | source] and separated by ---.
"""

USER_PROMPT_TEMPLATE = """\
### Retrieved Context
{context}

### Question
{question}

### Answer
"""


class LlamaServerClient:
    """
    Thin wrapper around the llama-server OpenAI-compatible REST API.
    Works with any model — the model id is whatever the live server reports.
    """

    def __init__(self, cfg: LlamaServerConfig,
                 timeout_s: Optional[int] = 120) -> None:
        self.cfg = cfg
        # Progress watchdog (rag.json: llm_timeout_s): seconds without ANY
        # streamed data before the server counts as hung. None = wait forever.
        self.timeout_s = timeout_s
        # Speed of the last generate() call, from the server's own timings:
        # {"prompt_tps": float, "gen_tps": float} — None until the first call
        # (or when the server sends no timings). rag_eval.py reports these.
        self.last_timings: Optional[dict] = None
        print(f"[LLM] Using model: {cfg.display_name} @ {cfg.chat_url}")

    def generate(
        self,
        prompt: str,
        max_tokens: int = 512,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        system_prompt: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
    ) -> str:
        """Send a chat completion request and return the assistant text."""
        sys_msg = system_prompt if system_prompt is not None else RAG_SYSTEM_PROMPT
        payload = {
            "model": self.cfg.model_id,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user",   "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature if temperature is not None else self.cfg.temp,
            "top_p": top_p if top_p is not None else self.cfg.top_p,
        }
        # top_k is not part of the OpenAI spec but llama-server accepts it
        if top_k is not None or self.cfg.top_k:
            payload["top_k"] = top_k if top_k is not None else self.cfg.top_k
        # Toggle the model's chain-of-thought without altering the prompt.
        # llama-server (run with --jinja) passes this to the chat template's
        # `enable_thinking` flag — the Qwen3 way to turn thinking on/off. This is
        # the ONLY method that actually disables thinking on this server (the
        # legacy "/no_think" token does NOT — see NOTES.md §8). The system prompt
        # is left untouched. Servers without jinja simply ignore it.
        if enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

        # PROGRESS WATCHDOG instead of a total-time limit: the answer is
        # STREAMED, so the read timeout applies to the gap BETWEEN chunks.
        # A slow server that keeps producing tokens is healthy and is never
        # cut off, however long the answer takes; only a server that sends
        # NOTHING for llm_timeout_s seconds is declared hung.
        payload["stream"] = True
        try:
            r = requests.post(
                self.cfg.chat_url,
                json=payload,
                stream=True,
                timeout=(10, self.timeout_s),
                headers={"Content-Type": "application/json"},
            )
            r.raise_for_status()
            content_parts: list[str] = []
            reasoning_seen = False
            finish_reason = None
            for line in r.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data = line[len("data: "):]
                if data.strip() == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                choice = (obj.get("choices") or [{}])[0]
                delta = choice.get("delta", {}) or {}
                if delta.get("reasoning_content"):
                    reasoning_seen = True
                piece = delta.get("content")
                if piece:
                    content_parts.append(piece)
                finish_reason = choice.get("finish_reason") or finish_reason
                # llama-server sends its timings in the final stream chunk.
                t = obj.get("timings")
                if t:
                    self.last_timings = {
                        "prompt_tps": round(t.get("prompt_per_second", 0), 1),
                        "gen_tps": round(t.get("predicted_per_second", 0), 1),
                    }
            content = "".join(content_parts).strip()
            # Empty answer with a reasoning trace = thinking ate the whole token
            # budget (this server defaults enable_thinking ON at the model level).
            # Surface a self-explaining error instead of returning "" silently.
            if not content and (reasoning_seen or finish_reason == "length"):
                return (
                    "[LLM Error] The model returned no answer — its entire "
                    f"{payload['max_tokens']}-token budget was spent on a "
                    "chain-of-thought trace. Fix: keep no_think=true in "
                    "rag.json AND run llama-server with --jinja (so "
                    "enable_thinking=false is honoured), or raise "
                    "generation.max_tokens. See NOTES.md §8."
                )
            return content
        except requests.HTTPError as e:
            return f"[LLM Error] HTTP {e.response.status_code}: {e.response.text}"
        except requests.RequestException as e:
            return f"[LLM Error] Connection failed or server stalled: {e}"


# ===========================================================================
# 7. RAG PIPELINE  -  orchestrates everything
# ===========================================================================

class LateChunkingRAGPipeline:
    """
    Full RAG pipeline:
      RagConfig -> LateChunkingEmbedder -> InMemoryVectorStore -> LlamaServerClient

    The LLM is discovered live from the running llama-server; no model is
    hard-coded. Construct with a RagConfig (typically RagConfig.load()).
    """

    def __init__(self, config: Optional[RagConfig] = None) -> None:
        self.config = config or RagConfig.load()
        self.granularity = self.config.chunk_granularity
        self.top_k = self.config.top_k

        # --- Embedding model (always local, CPU/GPU) ---
        self.embedder = LateChunkingEmbedder(
            model_id=self.config.embed_source(),
            max_tokens=self.config.max_embed_tokens,
            local_only=self.config.embed_offline(),
            device=_norm_device(self.config.embed_device),
            min_chunk_tokens=self.config.min_chunk_tokens,
        )

        # --- Vector store ---
        self.store = InMemoryVectorStore()
        # Stamp the chunking parameters so the cache re-embeds on a mismatch.
        self.store.chunk_params = {
            "granularity": self.granularity,
            "min_chunk_tokens": self.config.min_chunk_tokens,
        }

        # --- Reranker (optional second stage, lazily loaded) ---
        # Built on first use, NOT here: ingestion/learning never issues a query,
        # so it should not pay the reranker's load time or memory. The proxy
        # warms it explicitly at startup so the first chat query isn't slow.
        self._reranker: Optional[CrossEncoderReranker] = None

        # --- LLM client (set after calling connect) ---
        self.llm_client: Optional[LlamaServerClient] = None

        # --- Track ingested doc paths -> st_mtime to avoid duplicate work ---
        self._ingested_docs: dict[str, float] = {}

    @property
    def reranker(self) -> Optional[CrossEncoderReranker]:
        """The cross-encoder reranker, loaded on first access (None if rerank is
        disabled in rag.json)."""
        if not self.config.rerank:
            return None
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(
                model_id=self.config.rerank_source(),
                local_only=self.config.rerank_offline(),
                device=_norm_device(self.config.rerank_device),
            )
        return self._reranker

    # ------------------------------------------------------------------
    # Multi-query expansion (one LLM call), then retrieval
    # ------------------------------------------------------------------

    _EXPAND_SYSTEM = (
        "You rewrite user questions into search queries for retrieving "
        "technical documentation. Output ONLY the queries, one per line, "
        "no numbering, no quotes, no explanations."
    )

    def _expand_queries(
        self,
        question: str,
        history: Optional[list[tuple[str, str]]] = None,
    ) -> list[str]:
        """
        ONE LLM call → [standalone_query, variant, variant..., original].

        The first line the model returns is the user's question rewritten as a
        complete standalone question — with pronouns and references resolved
        from *history* when given (conversation-aware retrieval). The next
        lines are alternative phrasings (multi-query retrieval). The original
        question is always kept as a safety net. On ANY problem (feature off,
        no LLM, LLM error) this degrades to just [question] — retrieval never
        fails because expansion did.
        """
        if not (self.config.multi_query and self.llm_client):
            return [question]
        n_var = max(0, int(self.config.multi_query_variants))
        if n_var == 0 and not history:
            return [question]

        hist_block = ""
        if history:
            lines = [f"{role}: {text}" for role, text in history[-6:] if text]
            if lines:
                hist_block = ("Conversation so far:\n" + "\n".join(lines)
                              + "\n\n")
        prompt = (
            f"{hist_block}"
            f"Latest user question: {question}\n\n"
            f"Write {1 + n_var} search queries, one per line:\n"
            f"1. The question rewritten as a complete standalone question "
            f"(resolve every pronoun and reference like 'it' or 'that' using "
            f"the conversation).\n"
            f"2-{1 + n_var}. Alternative phrasings that use different words "
            f"for the same information need."
        )
        enable_thinking = (
            False if (self.config.no_think and self._model_understands_no_think())
            else None
        )
        # Greedy (temperature 0): the same question + history must always
        # produce the same queries. Sampled rewrites made downstream scores —
        # and the proxy's injection gate — flip between identical requests.
        # Variant diversity comes from the prompt asking for different
        # phrasings within one completion, not from sampling noise.
        raw = self.llm_client.generate(
            prompt,
            max_tokens=160,
            temperature=0.0,
            system_prompt=self._EXPAND_SYSTEM,
            enable_thinking=enable_thinking,
        )
        if not raw or raw.startswith("[LLM Error]"):
            return [question]

        queries: list[str] = []
        seen: set[str] = set()
        for line in raw.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
            if line and line.lower() not in seen:
                seen.add(line.lower())
                queries.append(line)
        queries = queries[: 1 + n_var]
        if not queries:
            return [question]
        if question.lower() not in seen:
            queries.append(question)   # original last; queries[0] = standalone
        return queries

    def retrieve(
        self,
        query: str,
        history: Optional[list[tuple[str, str]]] = None,
    ) -> list["TextChunk"]:
        """Expand *query* (multi-query + history-aware, one LLM call), search
        the store per variant, RRF-fuse the rankings, optionally rerank, and
        return the final chunks for the LLM context — the single retrieval
        path shared by the proxy and the REPL.

        Without a reranker: the fused ranking's top_k chunks.
        With a reranker: the fused ranking feeds a larger candidate pool
        (rerank_candidates); the cross-encoder re-scores it against the
        standalone query and the top_k best survive.
        """
        if not self.store._chunks:
            return []
        t0 = time.monotonic()
        queries = self._expand_queries(query, history)
        pool = (max(self.config.rerank_candidates, self.top_k)
                if self.reranker else self.top_k)

        candidates = self._search_fused(queries, pool)

        retried = False
        top_score: Optional[float] = None
        if self.reranker is None:
            final = candidates[: self.top_k]
        else:
            final = self.reranker.rerank(queries[0], candidates, keep=self.top_k)
            top_score = final[0].score if final else None

            # AGENTIC RETRY: the cross-encoder judged even the best chunk as
            # not answer-bearing — one extra pass with LLM-written alternative
            # search terms, then keep whichever result set scores better.
            # Strong questions never enter this branch, so they pay nothing.
            if (self.config.agentic_retry and self.llm_client
                    and (top_score is None
                         or top_score < self.config.retry_min_score)):
                retried = True
                alt = self._retry_queries(queries[0], final)
                if alt:
                    merged = {id(c): c for c in
                              candidates + self._search_fused(alt, pool)}
                    final2 = self.reranker.rerank(
                        queries[0], list(merged.values()), keep=self.top_k)
                    top2 = final2[0].score if final2 else None
                    if top2 is not None and (top_score is None
                                             or top2 > top_score):
                        print(f"[RAG] weak retrieval (top score "
                              f"{top_score if top_score is not None else '—'}) "
                              f"→ retry improved it to {top2:.2f}")
                        final, top_score = final2, top2

        self._log_retrieval(query, queries, final,
                            time.monotonic() - t0, retried, top_score)
        return final

    def _search_fused(self, queries: list[str], pool: int) -> list["TextChunk"]:
        """Hybrid search for every query variant, RRF-fused into one candidate
        list (the first-stage retrieval core, shared by the normal pass and the
        agentic retry)."""
        if len(queries) == 1:
            q_vec = self.embedder.embed_query(queries[0])
            return self.store.search(
                q_vec, top_k=pool,
                query_text=queries[0] if self.config.hybrid else None,
            )
        # RRF across the per-variant rankings (same K as the store's own
        # dense+lexical fusion). id() keys are safe: search() returns the
        # store's own chunk objects.
        fused: dict[int, float] = {}
        chunk_by_id: dict[int, TextChunk] = {}
        for q in queries:
            q_vec = self.embedder.embed_query(q)
            ranked = self.store.search(
                q_vec, top_k=pool,
                query_text=q if self.config.hybrid else None,
            )
            for rank, ch in enumerate(ranked):
                cid = id(ch)
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank + 1)
                chunk_by_id[cid] = ch
        return sorted(
            chunk_by_id.values(),
            key=lambda ch: fused[id(ch)], reverse=True,
        )[:pool]

    _RETRY_SYSTEM = (
        "You write alternative search queries for retrieving technical "
        "documentation. Output ONLY the queries, one per line, no numbering, "
        "no quotes, no explanations."
    )

    def _retry_queries(self, question: str,
                       weak_hits: list["TextChunk"]) -> list[str]:
        """ONE LLM call → alternative search queries for a question whose
        first retrieval scored weak. The prompt shows what the failed search
        returned, so the model picks DIFFERENT words (synonyms, likely
        domain terms) instead of repeating the same ones."""
        found = "; ".join(
            (h.text[:60].replace("\n", " ") for h in weak_hits[:3])) or "nothing"
        prompt = (
            f"A documentation search for this question found only weakly "
            f"related passages.\n"
            f"Question: {question}\n"
            f"Weak passages found: {found}\n\n"
            f"Write 3 alternative search queries that use DIFFERENT words: "
            f"synonyms, the likely official/technical term, and a related "
            f"command or setting name. One per line."
        )
        # Greedy for the same reason as _expand_queries: retry fires on every
        # weak-scoring request (chatter included), so sampled retry terms made
        # the final scores nondeterministic. The prompt itself demands three
        # DIFFERENT phrasings, which greedy decoding still delivers.
        raw = self.llm_client.generate(
            prompt, max_tokens=120, temperature=0.0,
            system_prompt=self._RETRY_SYSTEM,
            enable_thinking=(False if (self.config.no_think
                             and self._model_understands_no_think()) else None),
        )
        if not raw or raw.startswith("[LLM Error]"):
            return []
        out: list[str] = []
        for line in raw.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
            if line:
                out.append(line)
        return out[:3]

    def _log_retrieval(self, question: str, queries: list[str],
                       hits: list["TextChunk"], elapsed: float,
                       retried: bool, top_score: Optional[float]) -> None:
        """Append one JSON line to retrieval_log.jsonl (git-ignored). This is
        the observability record: which sources each real question retrieved,
        how strongly, how fast. Logging must never break retrieval, so every
        failure here is swallowed."""
        if not self.config.retrieval_log:
            return
        try:
            rec = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "question": question[:300],
                "queries": queries[:6],
                "retried": retried,
                "top_score": (round(top_score, 2)
                              if top_score is not None else None),
                "retrieval_s": round(elapsed, 2),
                "results": [
                    {"rank": i + 1, "source": h.source_doc,
                     "score": (round(h.score, 2)
                               if getattr(h, "score", None) is not None
                               else None)}
                    for i, h in enumerate(hits)
                ],
            }
            with open(PROJECT_DIR / "retrieval_log.jsonl", "a",
                      encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def retrieve_for_context(
        self,
        query: str,
        history: Optional[list[tuple[str, str]]] = None,
    ) -> list["TextChunk"]:
        """retrieve() plus neighbor expansion — the chunk list meant for the
        LLM context. query() and the proxy use this; rank-based evaluation
        keeps calling raw retrieve(), so retrieval metrics stay comparable."""
        hits = self.retrieve(query, history)
        if self.config.neighbor_chunks > 0:
            return self.store.expand_with_neighbors(
                hits, self.config.neighbor_chunks)
        return hits

    # ------------------------------------------------------------------
    # Server connection
    # ------------------------------------------------------------------

    def connect(self) -> bool:
        """
        Discover and connect to the running llama-server described by the
        config (primary port, then fallbacks). Returns True on success.
        """
        cfg = discover_server(self.config)
        if cfg is None:
            return False
        self.llm_client = LlamaServerClient(cfg, timeout_s=self.config.llm_timeout_s)
        return True

    def _model_understands_no_think(self) -> bool:
        """
        True only for model families whose chat template has an
        `enable_thinking` switch — Qwen 3.x and Qwopus 3.x. Delegates to the
        shared module-level model_understands_no_think() so the gate is defined
        in exactly one place (also used by rag_proxy.py).
        """
        if not self.llm_client:
            return False
        return model_understands_no_think(self.llm_client.cfg.model_id)

    def refresh_connection(self) -> Optional[str]:
        """
        Cheap liveness/model check against the already-connected port. Detects a
        mid-session model swap (same port, different GGUF loaded) and rebuilds
        the client with fresh /props (ctx size, vision, sampling defaults).

        Cost when nothing changed: one GET /v1/models.
        Returns the new model id if it changed, else None (unchanged, or the
        server is momentarily unreachable — in which case the existing client
        is kept and the next generate() will surface any real error).
        """
        if not self.llm_client:
            return None
        cur = self.llm_client.cfg
        live_id = _quick_model_id(cur.base_url)
        if live_id is None or live_id == cur.model_id:
            return None
        # Model changed on this port — do a full re-probe to refresh everything.
        fresh = _probe_server(cur.host, cur.port)
        if fresh:
            self.llm_client = LlamaServerClient(fresh, timeout_s=self.config.llm_timeout_s)
            return fresh.model_id
        return None

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest_text(
        self,
        text: str,
        doc_id: str = "doc",
        source_path: str = "",
        source_mtime: float = 0.0,
    ) -> None:
        """
        Ingest a plain-text document using late chunking.
        Vectors are upserted into the in-memory store.
        """
        chunks = self.embedder.embed_document(
            text, source_doc=doc_id, granularity=self.granularity
        )
        # Stamp each chunk with the file path and modification time
        for c in chunks:
            c.source_path  = source_path
            c.source_mtime = source_mtime
        self.store.upsert(chunks)

    def ingest_file(self, path: Path) -> None:
        """
        Load *path* via DocumentLoader (handles PDF, HTML, MD, TXT …)
        and embed it with late chunking.
        """
        try:
            text = DocumentLoader.load(path)
        except RuntimeError as exc:
            print(f"[Ingest] ERROR loading {path.name}: {exc}")
            return
        if not text.strip():
            print(f"[Ingest] WARNING: {path.name} produced no text, skipping.")
            return
        mtime = path.stat().st_mtime
        self.ingest_text(
            text,
            doc_id=path.name,
            source_path=str(path),
            source_mtime=mtime,
        )
        self._ingested_docs[str(path)] = mtime

    def ingest_dir(self, directory: Path, recursive: bool = True) -> int:
        """
        Scan *directory* for all supported file types and ingest each one.
        Mtime-aware: unchanged files are skipped, changed files re-embedded.
        Returns the number of files (newly) ingested or re-embedded.
        """
        directory = Path(directory)
        if not directory.is_dir():
            print(f"[IngestDir] Not a directory: {directory}")
            return 0

        pattern  = "**/*" if recursive else "*"
        all_files = [
            p for p in directory.glob(pattern)
            if p.is_file() and DocumentLoader.is_supported(p)
        ]

        if not all_files:
            return 0  # docs folder is empty — nothing to do, no noise

        print(f"[IngestDir] Found {len(all_files)} file(s) in {directory}")
        ingested = 0
        for p in sorted(all_files):
            path_str      = str(p)
            current_mtime = p.stat().st_mtime

            if path_str in self._ingested_docs:
                cached_mtime = self._ingested_docs[path_str]
                if current_mtime <= cached_mtime:
                    # File unchanged on disk - skip silently
                    continue
                # File was modified - remove stale chunks and re-embed.
                # Key on the full path (unique per file), not the bare name,
                # so a same-named file in another folder is left untouched.
                removed = self.store.remove_by_source(path_str)
                print(f"[IngestDir] Updated: {p.name}  "
                      f"({removed} stale chunk(s) replaced)")
            else:
                print(f"[IngestDir] Ingesting: {p.name} …")

            self.ingest_file(p)   # also updates _ingested_docs[path_str]
            ingested += 1

        if ingested:
            print(f"[IngestDir] Done. {ingested} file(s) processed  |  "
                  f"{len(self.store._chunks)} total chunks.")
        return ingested

    def ingest_configured_docs(self, quiet: bool = False) -> int:
        """
        Auto-ingest everything declared in rag.json: docs_dir, doc_paths,
        and doc_glob. Skips files already ingested (mtime-aware), so calling
        this repeatedly only picks up new or changed files.

        Returns the number of files (newly) ingested or re-embedded this call.
        When *quiet* is True, prints nothing if nothing changed — suitable for
        an automatic refresh before each query.
        """
        import glob as _glob

        paths: list[Path] = []

        # 1. docs_dir (a whole folder tree)
        docs_dir = self.config.resolved_docs_dir()
        if docs_dir and docs_dir.is_dir():
            for p in docs_dir.rglob("*"):
                if p.is_file() and DocumentLoader.is_supported(p):
                    paths.append(p)

        # 2. explicit file list
        for entry in self.config.doc_paths:
            p = Path(entry)
            if p.exists():
                paths.append(p)
            else:
                print(f"[Docs] WARNING: doc_path not found: {entry}")

        # 3. glob pattern
        if self.config.doc_glob:
            for match in _glob.glob(self.config.doc_glob, recursive=True):
                p = Path(match)
                if p.is_file() and DocumentLoader.is_supported(p):
                    paths.append(p)

        # De-duplicate while preserving order
        seen: set[str] = set()
        unique_paths = []
        for p in paths:
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                unique_paths.append(p)

        if not unique_paths:
            return 0  # nothing declared or found - silent

        ingested = 0
        for doc_path in unique_paths:
            path_str = str(doc_path)
            if path_str in self._ingested_docs:
                try:
                    if doc_path.stat().st_mtime <= self._ingested_docs[path_str]:
                        continue
                    # Key on the full path (unique per file), not the bare name,
                    # so a same-named file in another folder is left untouched.
                    removed = self.store.remove_by_source(path_str)
                    print(f"[Docs] Updated: {doc_path.name} "
                          f"({removed} stale chunk(s) replaced)")
                except OSError:
                    continue
            else:
                print(f"[Docs] New: {doc_path.name} …")
            self.ingest_file(doc_path)
            ingested += 1

        if ingested and not quiet:
            print(f"[Docs] {ingested} file(s) ingested  |  "
                  f"{len(self.store._chunks)} total chunks.")
        return ingested

    def prune_missing(self) -> list[str]:
        """
        Drop chunks whose source file no longer exists on disk (deleted or
        moved). Keeps the store in sync with reality without a manual `clear`.
        Chunks with no source_path (e.g. in-memory demo text) are left alone.
        Returns the display names of the documents that were pruned.
        """
        missing = {
            c.source_path for c in self._chunks_with_source()
            if not Path(c.source_path).exists()
        }
        if not missing:
            return []
        self.store._chunks = [
            c for c in self.store._chunks if c.source_path not in missing
        ]
        self.store._touch()   # invalidate the BM25 lexical index
        for p in missing:
            self._ingested_docs.pop(p, None)
        return sorted({Path(p).name for p in missing})

    def _chunks_with_source(self):
        """Chunks that came from a real file on disk (have a source_path)."""
        return [c for c in self.store._chunks if c.source_path]

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        question: str,
        max_tokens: Optional[int] = None,
        verbose: bool = True,
        hits: Optional[list["TextChunk"]] = None,
    ) -> str:
        """
        End-to-end RAG query:
          1. Embed the question.
          2. Retrieve top-k context-aware chunks via cosine similarity.
          3. Build prompt and call the LLM.

        *hits*: pre-retrieved chunks from retrieve_for_context(). A front-end
        that already retrieved (e.g. to display the chunks first) passes them
        here so retrieval runs exactly ONCE per question — one line in
        retrieval_log.jsonl, and the chunks shown to the user are the very
        chunks the answer is built from. None (the default) retrieves here.
        """
        if not self.llm_client:
            raise RuntimeError(
                "No LLM connected. Call connect() first (is llama-server running?)."
            )

        # Steps 1+2: embed -> hybrid retrieve -> optional cross-encoder rerank
        # (skipped when the caller already did it and passed the hits in).
        if hits is None:
            hits = self.retrieve_for_context(question)
        if not hits:
            return "[RAG] Vector store is empty - ingest documents first."

        if verbose:
            stage = "reranked" if self.reranker else "retrieved"
            print(f"\n[RAG] Top-{self.top_k} {stage} chunks:")
            for i, h in enumerate(hits):
                preview = h.text[:80].replace("\n", " ")
                print(f"  [{i+1}] tokens {h.token_start}–{h.token_end}: «{preview}…»")

        # Step 3: fit context + answer inside the model's live context window.
        # ctx_size comes from the running server's /props, so the budget adapts
        # to whatever model is loaded. If the context block is too big we drop
        # the lowest-ranked chunks (hits are sorted best-first) until it fits.
        sys_text      = self.config.system_prompt or RAG_SYSTEM_PROMPT
        requested_max = max_tokens if max_tokens is not None else self.config.gen_max_tokens
        ctx_size      = self.llm_client.cfg.ctx_size or 0

        def _make_prompt(chunks: list[TextChunk]) -> str:
            block = "\n\n---\n\n".join(
                f"[Chunk {h.index} | {h.source_doc}]\n{h.text}" for h in chunks
            )
            return USER_PROMPT_TEMPLATE.format(context=block, question=question)

        used = list(hits)
        prompt = _make_prompt(used)
        answer_budget = requested_max

        if ctx_size:
            while True:
                fixed = (estimate_tokens(sys_text) + estimate_tokens(prompt)
                         + CTX_SAFETY_MARGIN)
                room = ctx_size - fixed
                if room >= MIN_ANSWER_TOKENS:
                    answer_budget = max(MIN_ANSWER_TOKENS, min(requested_max, room))
                    break
                if len(used) > 1:
                    used.pop()                 # drop lowest-ranked chunk, retry
                    prompt = _make_prompt(used)
                    continue
                # One chunk left and still tight: cap the answer to what's left.
                answer_budget = max(16, room)
                print(f"[ctx] WARNING: the {ctx_size:,}-token window is tight for "
                      f"this query; answer capped at ~{answer_budget} tokens.")
                break

            trimmed = len(hits) - len(used)
            if trimmed:
                print(f"[ctx] Trimmed {trimmed} low-ranked chunk(s) to fit the "
                      f"{ctx_size:,}-token context window "
                      f"({len(used)} of {len(hits)} chunks sent).")

        # Disable chain-of-thought for fast, direct answers — but only for model
        # families that support the switch, and without touching the prompt
        # (passed as chat_template_kwargs.enable_thinking). None = don't send the
        # flag at all, so the model's own default is left alone.
        enable_thinking = (
            False if (self.config.no_think and self._model_understands_no_think())
            else None
        )

        # Step 4: call the LLM with the budgeted answer length
        return self.llm_client.generate(
            prompt,
            max_tokens=answer_budget,
            temperature=self.config.gen_temperature,
            top_p=self.config.gen_top_p,
            top_k=self.config.gen_top_k,
            system_prompt=self.config.system_prompt,  # None -> RAG_SYSTEM_PROMPT
            enable_thinking=enable_thinking,
        )


# ===========================================================================
# 8. DEMO / ENTRY POINT
# ===========================================================================

SAMPLE_DOC = """\
Late Chunking is a novel approach to text embedding for Retrieval-Augmented
Generation (RAG) systems. It was introduced to solve the context fragmentation
problem inherent in traditional chunking strategies.

In traditional RAG, a long document is first split into smaller chunks. Each
chunk is then embedded independently. This isolation means that a chunk
containing "It achieved state-of-the-art results" loses the information about
what "It" refers to, since the subject may have appeared in a previous chunk.

Late Chunking solves this by processing the entire document through the
transformer in a single forward pass before applying chunk boundaries.
The transformer's self-attention mechanism encodes the full document context
into every token's hidden state. Only after this global encoding step are the
chunk boundaries applied - by mean-pooling the hidden-state slices
corresponding to each chunk's token span.

The result is that every chunk vector implicitly carries information from the
entire document, making retrieval significantly more accurate for queries
that rely on document-level context, such as pronoun resolution or
cross-sentence coreference.
"""


def main() -> None:
    print("=" * 70)
    print("  Late Chunking RAG Pipeline  -  powered by local llama-server")
    print("=" * 70)

    config = RagConfig.load()
    print(f"[Config] embed_model={config.embed_model}  "
          f"top_k={config.top_k}  server={config.host}:{config.port}")

    rag = LateChunkingRAGPipeline(config)

    # Connect to whatever model is running
    if rag.connect():
        cfg = rag.llm_client.cfg
        print(f"[Connected] {cfg.summary}")
    else:
        print(f"[Connected] No llama-server on {config.host}:{config.port} "
              f"(or fallbacks {config.fallback_ports}). Retrieval-only demo.")

    # Ingest a sample technical document
    print("\n[Demo] Ingesting sample document …")
    rag.ingest_text(SAMPLE_DOC, doc_id="late_chunking_explainer")

    # Ask a question that requires cross-sentence context
    question = "What problem does Late Chunking solve and how?"
    print(f"\n[Demo] Query: {question}\n")

    if rag.llm_client:
        answer = rag.query(question)
        print(f"\n[LLM Answer]\n{answer}")
    else:
        hits = rag.retrieve(question)
        print("[Demo] No server running. Retrieval result (no generation):")
        for i, h in enumerate(hits):
            print(f"\n  [{i+1}] {h.text}")


if __name__ == "__main__":
    main()
