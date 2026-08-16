"""
split_docs.py — Keep docs/ in sync with the big originals in source_docs/
=========================================================================
bge-m3 embeds at most ~8192 tokens per document in ONE forward pass and
SILENTLY TRUNCATES the rest (see NOTES.md §13). So large documents must be cut
into parts before the pipeline embeds them.

THE WORKFLOW
  • You put your (big) documents in   source_docs/   — any format the pipeline
    reads (PDF, HTML, DOCX, MD, TXT, RST, PY, JSON, CSV). This is YOUR managed
    input; nothing here is ever embedded directly.
  • Run   python split_docs.py   — it splits each source document into
    token-budgeted .md parts under   docs/<name>/  .
  • docs/ is what the pipeline embeds. You then run  python rag_learn.py
    (or just start the proxy) to (re)embed.

IT IS A ONE-WAY SYNC  source_docs/  ->  docs/
  • New file in source_docs/         -> split into docs/<name>/
  • Changed file (newer mtime)       -> re-split (old parts replaced)
  • File removed from source_docs/   -> its docs/<name>/ parts are DELETED, so
                                        the pipeline prunes those chunks too
  • Unchanged file                   -> skipped (not re-done)

WHY mtime?  A small manifest (split_state.json) records each source file's
modification time, so only documents that actually changed are re-split — the
same mtime signal the rest of the pipeline uses. (Editing a file advances its
mtime; that is what marks its chunks for "remastering".)

Parts created from a PDF keep the loader's [Page N] markers, and when present
the part files are named with their page range (part_NN_pSTART-END.md) so a
citation like [Chunk 12 | part_02_p0013-0030.md] still maps back to real pages.

Usage
  python split_docs.py                 # sync source_docs/ -> docs/
  python split_docs.py --budget 6000   # target tokens per part
  python split_docs.py --dry-run       # report what WOULD change; write nothing
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

# Reuse the pipeline's own loaders + token estimate so behaviour matches exactly.
from late_chunking_rag import DocumentLoader, RagConfig, estimate_tokens, PROJECT_DIR

SOURCE_DIR = PROJECT_DIR / "source_docs"     # YOUR big originals (managed input)
DOCS_DIR   = PROJECT_DIR / "docs"            # generated parts (what gets embedded)
STATE_FILE = PROJECT_DIR / "split_state.json"

# bge-m3 hard limit is 8192 tokens/document. The default budget leaves headroom
# for the couple of special tokens and any residual counting drift.
DEFAULT_TOKEN_BUDGET = 6000

_PAGE_RE = re.compile(r"\[Page (\d+)\]")


# ---------------------------------------------------------------------------
# Token counting — EXACT when possible.
# The old ~4-chars/token estimate under-counts CLI/table-heavy text by up to
# ~40% (measured: one "6 000-token" part was really 8 294 tokens and got
# silently truncated by the embedder). The bge-m3 fast tokenizer is already a
# dependency and loads in <1 s with no model weights, so we count with it and
# only fall back to the estimate if it isn't cached locally.
# ---------------------------------------------------------------------------
def _load_tokenizer():
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(
            RagConfig.load().embed_source(),
            trust_remote_code=True, local_files_only=True)
        tok.model_max_length = sys.maxsize   # silence >8192 length warnings while counting
        return tok
    except Exception:
        return None


_TOKENIZER = _load_tokenizer()
if _TOKENIZER is None:
    print("[split] Embedding tokenizer not cached — using the rough ~4 chars/token "
          "estimate (parts may need a conservative --budget).")


def count_tokens(text: str) -> int:
    """Exact token count via the embedder's own tokenizer; estimate fallback."""
    if _TOKENIZER is None:
        return estimate_tokens(text)
    return len(_TOKENIZER(text, add_special_tokens=False)["input_ids"])


# ---------------------------------------------------------------------------
# State (manifest) — maps each source file (relative path) to its mtime + output
# ---------------------------------------------------------------------------
def load_state() -> dict:
    if not STATE_FILE.exists():
        return {"version": 1, "entries": {}}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        data.setdefault("entries", {})
        return data
    except (json.JSONDecodeError, OSError):
        print(f"[State] {STATE_FILE.name} unreadable — starting fresh.")
        return {"version": 1, "entries": {}}


def save_state(state: dict) -> None:
    tmp = STATE_FILE.with_name(STATE_FILE.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------
def split_text(text: str, token_budget: int) -> list[str]:
    """Group paragraphs into parts under token_budget REAL tokens (counted with
    the embedder's own tokenizer when cached; estimate fallback). A paragraph
    longer than the budget on its own is hard-split so nothing is lost. For
    PDFs the loader separates pages with blank lines, so whole pages stay
    together when they fit."""
    paras = re.split(r"\n\s*\n", text)
    parts: list[str] = []
    buf: list[str] = []
    buf_tok = 0
    # Small headroom: token counts of joined paragraphs can drift slightly
    # from the sum of the individual counts.
    limit = int(token_budget * 0.97)

    def flush():
        nonlocal buf, buf_tok
        if buf:
            parts.append("\n\n".join(buf))
            buf, buf_tok = [], 0

    def hard_split(para: str, n_tok: int):
        """Character-window split of one oversized paragraph, window sized
        from the paragraph's OWN chars-per-token ratio (safety factor 0.9)."""
        window = max(256, int(len(para) * limit / n_tok * 0.9))
        for i in range(0, len(para), window):
            parts.append(para[i:i + window])

    for para in paras:
        para = para.strip()
        if not para:
            continue
        n = count_tokens(para)
        if n > limit:
            flush()
            hard_split(para, n)
            continue
        if buf and buf_tok + n > limit:
            flush()
        buf.append(para)
        buf_tok += n
    flush()
    return parts


def part_filename(idx: int, pad: int, body: str) -> str:
    """part_NN_pSTART-END.md when the body carries [Page N] markers (PDFs),
    else part_NN.md."""
    pages = [int(m) for m in _PAGE_RE.findall(body)]
    if pages:
        return f"part_{idx:0{pad}d}_p{min(pages):04d}-{max(pages):04d}.md"
    return f"part_{idx:0{pad}d}.md"


def out_rel_for(rel: str) -> str:
    """docs/ sub-path for a source file: preserves any sub-folders, drops the
    extension. e.g. 'manuals/cli.pdf' -> 'manuals/cli'."""
    p = Path(rel)
    return (p.parent / p.stem).as_posix()


def write_parts(src: Path, out_dir: Path, budget: int) -> int:
    """Load src, split it, write the parts into out_dir. Returns part count."""
    text = DocumentLoader.load(src)
    parts = split_text(text, budget)
    out_dir.mkdir(parents=True, exist_ok=True)
    pad = len(str(len(parts)))
    for i, body in enumerate(parts, 1):
        name = part_filename(i, pad, body)
        header = f"# {src.stem} — part {i}/{len(parts)}\n\n"
        n_tok = count_tokens(header + body)
        if n_tok > 8190:   # bge-m3 hard limit minus specials — should not happen
            print(f"  WARNING: {name} is {n_tok} tokens (> embedder limit); "
                  f"lower --budget and re-run.")
        (out_dir / name).write_text(header + body, encoding="utf-8")
    return len(parts)


def prune_empty_dirs(start: Path) -> None:
    """Remove now-empty directories from *start* up toward DOCS_DIR (exclusive)."""
    d = start
    while d != DOCS_DIR and d.is_dir() and not any(d.iterdir()):
        d.rmdir()
        d = d.parent


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Sync source_docs/ -> docs/ by splitting oversized documents.")
    ap.add_argument("--budget", type=int, default=DEFAULT_TOKEN_BUDGET,
                    help=f"Target tokens per part (default {DEFAULT_TOKEN_BUDGET}; keep under 8192).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Report what would change; write/delete nothing.")
    args = ap.parse_args()

    if args.budget >= 8192:
        print(f"WARNING: --budget {args.budget} is at/over bge-m3's 8192 limit; "
              f"parts may truncate. Use <= 6500.")

    if not SOURCE_DIR.is_dir():
        SOURCE_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Created {SOURCE_DIR}. Put your (big) documents there, then re-run.")
        return

    state = load_state()
    entries: dict = state["entries"]

    # Current source files (recursive), excluding images (nothing to split).
    sources = sorted(
        p for p in SOURCE_DIR.rglob("*")
        if p.is_file()
        and DocumentLoader.is_supported(p)
        and p.suffix.lower() not in DocumentLoader.IMAGE_EXTENSIONS
    )
    seen: set[str] = set()

    tag = "  [DRY RUN]" if args.dry_run else ""
    print(f"Syncing source_docs/ -> docs/  (budget {args.budget} tok/part){tag}\n")

    changed = removed = 0

    # 1. New / changed / unchanged
    for src in sources:
        rel = src.relative_to(SOURCE_DIR).as_posix()
        seen.add(rel)
        mtime = src.stat().st_mtime
        prev = entries.get(rel)
        out_rel = out_rel_for(rel)
        out_dir = DOCS_DIR / out_rel

        up_to_date = (prev is not None
                      and mtime <= prev.get("mtime", -1)
                      and out_dir.is_dir())
        if up_to_date:
            print(f"  ok    {rel}  (unchanged — {prev.get('parts', '?')} part(s))")
            continue

        verb = "re-split" if prev else "split"
        tokens = count_tokens(DocumentLoader.load(src)) if args.dry_run else None
        if args.dry_run:
            print(f"  WOULD {verb.upper()}  {rel}  (~{tokens:,} tok) -> docs/{out_rel}/")
            changed += 1
            continue

        if out_dir.exists():
            shutil.rmtree(out_dir)          # replace stale parts wholesale
        n = write_parts(src, out_dir, args.budget)
        entries[rel] = {"mtime": mtime, "out": out_rel, "parts": n}
        print(f"  {verb.upper():8s} {rel}  -> {n} part(s) in docs/{out_rel}/")
        changed += 1

    # 2. Removed sources -> delete their generated parts
    for rel in sorted(set(entries) - seen):
        out_dir = DOCS_DIR / entries[rel]["out"]
        if args.dry_run:
            print(f"  WOULD REMOVE  {rel}  (delete docs/{entries[rel]['out']}/)")
            removed += 1
            continue
        if out_dir.exists():
            shutil.rmtree(out_dir)
            prune_empty_dirs(out_dir.parent)
        del entries[rel]
        print(f"  REMOVED  {rel}  (deleted docs/{out_dir.relative_to(DOCS_DIR).as_posix()}/)")
        removed += 1

    if not sources and not removed:
        print("  (source_docs/ is empty — nothing to do)")

    if not args.dry_run:
        save_state(state)

    print(f"\nDone. {changed} document(s) {'would be ' if args.dry_run else ''}"
          f"split/updated, {removed} removed.")
    if (changed or removed) and not args.dry_run:
        print("Next: python rag_learn.py   (re-embeds changed parts, prunes removed ones), "
              "or just start the proxy.")


if __name__ == "__main__":
    main()
