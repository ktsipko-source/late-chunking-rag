"""
rag_eval.py — golden-set evaluation harness for the Late Chunking RAG pipeline.

WHY THIS EXISTS
    Retrieval tuning without measurement is guesswork. This harness scores the
    pipeline against a fixed set of questions with known-correct sources and
    answer facts (the "golden set"). Run it before and after any change to
    chunking, retrieval, or prompts — the numbers, not impressions, tell you
    whether the change helped.

WHAT IT MEASURES
    Retrieval  hit@k  — is a correct source among the top-k retrieved chunks?
               MRR    — mean reciprocal rank of the first correct source
                        (1.0 = always first; 0.5 = typically second; ...)
    Answers    pass rate — the generated answer contains the required facts,
               contains none of the forbidden strings, and is not an error.
    Latency    per-question retrieval and answer times.

THE GOLDEN SET (eval_set.json — private, git-ignored like docs/)
    {
      "questions": [
        {
          "id": "reload-cancel",
          "question": "How do I cancel a scheduled switch reload?",
          "expected_sources": ["p0688"],
          "answer_all_of": ["reload cancel"],
          "answer_any_of": ["Privileged EXEC", "privileged"],
          "answer_none_of": ["I don't know"]
        }
      ]
    }
    expected_sources — substrings; a retrieved chunk whose source file name
        contains ANY of them counts as a hit. Use page markers ("p0688") —
        they survive re-splits, part numbers do not.
    answer_all_of  — every string must appear in the answer (case-insensitive).
    answer_any_of  — at least one must appear (optional).
    answer_none_of — none may appear (optional).
    See eval_set.example.json for a template to copy.

USAGE
    python rag_eval.py                          # full eval (needs llama-server)
    python rag_eval.py --retrieval-only        # no server needed
    python rag_eval.py --embed-device cpu      # keep the GPU free
    python rag_eval.py --save eval_results/baseline.json
    python rag_eval.py --compare eval_results/baseline.json
    python rag_eval.py --min-hit-rate 0.9 --min-answer-rate 0.8   # gate (exit 1)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))

from late_chunking_rag import (   # noqa: E402
    LateChunkingRAGPipeline, RagConfig, cache_path_for,
)

EVAL_SET_PATH = PROJ / "eval_set.json"
RESULTS_DIR = PROJ / "eval_results"
RETRIEVAL_LOG = PROJ / "retrieval_log.jsonl"


# ---------------------------------------------------------------------------
# Observability report (reads retrieval_log.jsonl — no models, no server)
# ---------------------------------------------------------------------------

def log_report() -> int:
    """Summarise retrieval_log.jsonl: volume, weak questions, popular sources,
    slow queries. Weak questions are eval_set.json candidates."""
    if not RETRIEVAL_LOG.exists():
        print("[report] retrieval_log.jsonl not found — ask some questions "
              "first (the proxy and REPL write it automatically).")
        return 1
    recs = []
    for line in RETRIEVAL_LOG.read_text(encoding="utf-8").splitlines():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not recs:
        print("[report] the log is empty.")
        return 1

    n = len(recs)
    retried = [r for r in recs if r.get("retried")]
    scored = [r for r in recs if r.get("top_score") is not None]
    print(f"================ RETRIEVAL LOG REPORT ================")
    print(f"  questions logged   : {n}")
    print(f"  agentic retries    : {len(retried)}  "
          f"({len(retried) / n:.0%} of questions)")
    print(f"  avg retrieval time : "
          f"{sum(r.get('retrieval_s', 0) for r in recs) / n:.2f}s")

    if scored:
        weakest = sorted(scored, key=lambda r: r["top_score"])[:5]
        print("\n  WEAKEST questions (eval_set.json candidates):")
        for r in weakest:
            print(f"    score {r['top_score']:>6}  {r['question'][:70]}")

    counts: dict[str, int] = {}
    for r in recs:
        for res in r.get("results", [])[:5]:
            src = res.get("source") or "?"
            counts[src] = counts.get(src, 0) + 1
    top_src = sorted(counts.items(), key=lambda kv: -kv[1])[:10]
    print("\n  MOST-RETRIEVED sources (top-5 positions):")
    for src, c in top_src:
        print(f"    {c:>4}×  {src}")

    slow = sorted(recs, key=lambda r: -r.get("retrieval_s", 0))[:3]
    print("\n  SLOWEST retrievals:")
    for r in slow:
        print(f"    {r.get('retrieval_s', 0):>5}s  {r['question'][:70]}")
    return 0


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

_PAGE_RANGE = re.compile(r"p(\d{2,5})-(\d{2,5})")


def _source_matches(src: str, expected: str) -> bool:
    """True when *expected* names this source. Two forms:
    - plain substring of the source file name;
    - a page marker ("p0688" or "688"): hits any split part whose
      pSSSS-EEEE file-name range CONTAINS that page. This survives
      re-splits with different token budgets, where part boundaries (and
      so the exact numbers in the name) move around."""
    s, e = src.lower(), expected.lower()
    if e in s:
        return True
    m = re.fullmatch(r"p?0*(\d+)", e)
    if m:
        page = int(m.group(1))
        r = _PAGE_RANGE.search(s)
        if r and int(r.group(1)) <= page <= int(r.group(2)):
            return True
    return False


def _first_hit_rank(hits, expected_sources: list[str]) -> int:
    """1-based rank of the first retrieved chunk whose source matches any
    expected entry; 0 = no hit in the retrieved list."""
    for rank, h in enumerate(hits, start=1):
        # Match against the full path when available: part file names alone
        # ("part_03_p0021-0040.md") repeat across documents, so a multi-document
        # corpus needs the document folder name to disambiguate.
        src = h.source_path or h.source_doc or ""
        if any(_source_matches(src, e) for e in expected_sources):
            return rank
    return 0


def _answer_pass(answer: str, q: dict) -> tuple[bool, str]:
    """Check the answer against the golden facts. Returns (pass, reason)."""
    if not answer or answer.startswith(("[LLM Error]", "[RAG]")):
        return False, "error or empty answer"
    low = answer.lower()
    for s in q.get("answer_all_of", []):
        if s.lower() not in low:
            return False, f"missing required fact: {s!r}"
    any_of = q.get("answer_any_of", [])
    if any_of and not any(s.lower() in low for s in any_of):
        return False, f"none of the alternatives present: {any_of}"
    for s in q.get("answer_none_of", []):
        if s.lower() in low:
            return False, f"forbidden string present: {s!r}"
    return True, "ok"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Golden-set RAG evaluation")
    ap.add_argument("--eval-set", default=str(EVAL_SET_PATH),
                    help="path to the golden set (default: eval_set.json)")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="skip answer generation (no llama-server needed)")
    ap.add_argument("--embed-device", default=None, choices=["auto", "cuda", "cpu"],
                    help="override rag.json embed_device (e.g. cpu while a "
                         "model server occupies the GPU)")
    ap.add_argument("--save", default=None,
                    help="write full results JSON to this path")
    ap.add_argument("--compare", default=None,
                    help="print deltas against a previously saved results JSON")
    ap.add_argument("--min-hit-rate", type=float, default=None,
                    help="exit 1 if retrieval hit rate falls below this")
    ap.add_argument("--min-answer-rate", type=float, default=None,
                    help="exit 1 if answer pass rate falls below this")
    ap.add_argument("--log-report", action="store_true",
                    help="summarise retrieval_log.jsonl and exit "
                         "(no models loaded)")
    args = ap.parse_args()

    if args.log_report:
        return log_report()

    set_path = Path(args.eval_set)
    if not set_path.exists():
        print(f"[eval] {set_path.name} not found.\n"
              f"  Copy eval_set.example.json to eval_set.json and fill it with\n"
              f"  questions about YOUR documents (it stays out of git).")
        return 1
    questions = json.loads(set_path.read_text(encoding="utf-8"))["questions"]
    if not questions:
        print("[eval] the golden set has no questions.")
        return 1

    config = RagConfig.load()
    if args.embed_device:
        config.embed_device = args.embed_device
    rag = LateChunkingRAGPipeline(config)

    # Load the same cache the proxy/REPL use; ingest if it is missing.
    # cache_path_for() is the single shared implementation (handles the
    # embed_model_path override and local-folder sanitisation), so the eval
    # harness always reads the exact cache the other front-ends write.
    cache = cache_path_for(config)
    if not rag.store.load_cache(cache, quiet=True):
        docs = config.resolved_docs_dir()
        if docs and docs.exists():
            print("[eval] cache missing or stale — ingesting docs/ first ...")
            rag.ingest_dir(docs)
            rag.store.save_cache(cache, quiet=True)
    if not rag.store._chunks:
        print("[eval] vector store is empty — run run_rag_learn first.")
        return 1
    print(f"[eval] {len(rag.store._chunks)} chunks | {len(questions)} questions")

    answering = not args.retrieval_only
    if answering and not rag.connect():
        print("[eval] no llama-server found — falling back to --retrieval-only.")
        answering = False
    elif not answering:
        rag.connect()   # optional: lets multi-query expansion work if a server is up

    rows = []
    for q in questions:
        qid = q.get("id") or q["question"][:32]
        t0 = time.monotonic()
        hits = rag.retrieve(q["question"])
        t_retr = time.monotonic() - t0
        # No expected_sources = a grounding-control question (e.g. "answer
        # must admit the context is missing") — retrieval is not scored.
        exp = q.get("expected_sources", [])
        rank = _first_hit_rank(hits, exp) if exp else None

        ans_pass, reason, answer, t_ans = None, "", "", 0.0
        gen_tps = None
        if answering:
            t0 = time.monotonic()
            answer = rag.query(q["question"], verbose=False)
            t_ans = time.monotonic() - t0
            ans_pass, reason = _answer_pass(answer, q)
            if rag.llm_client and rag.llm_client.last_timings:
                gen_tps = rag.llm_client.last_timings.get("gen_tps")

        rows.append({
            "id": qid, "rank": rank, "retrieval_s": round(t_retr, 2),
            "answer_pass": ans_pass, "answer_reason": reason,
            "answer_s": round(t_ans, 1),
            "gen_tok_s": gen_tps,
            "answer": answer[:500],
        })
        r_mark = "n/a  " if rank is None else (f"rank {rank}" if rank else "MISS")
        a_mark = ("" if ans_pass is None
                  else ("  answer PASS" if ans_pass else f"  answer FAIL ({reason})"))
        t_mark = f"  {gen_tps} tok/s" if gen_tps else ""
        print(f"  [{qid:<24}] {r_mark:<7}{a_mark}{t_mark}")

    # ---- Aggregate (grounding controls excluded from retrieval scores) ----
    n = len(rows)
    scored = [r for r in rows if r["rank"] is not None]
    hitrate = (sum(1 for r in scored if r["rank"]) / len(scored)) if scored else 0.0
    mrr = (sum(1.0 / r["rank"] for r in scored if r["rank"]) / len(scored)) if scored else 0.0
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "n_questions": n,
        "hit_rate": round(hitrate, 3),
        "mrr": round(mrr, 3),
        "answer_pass_rate": None,
        "avg_retrieval_s": round(sum(r["retrieval_s"] for r in rows) / n, 2),
        "avg_answer_s": None,
        "config": {
            "top_k": config.top_k, "hybrid": config.hybrid,
            "rerank": config.rerank, "multi_query": config.multi_query,
            "min_chunk_tokens": config.min_chunk_tokens,
            "chunk_granularity": config.chunk_granularity,
            "embed_model": config.embed_model,
            "model": rag.llm_client.cfg.model_id if rag.llm_client else None,
        },
    }
    if answering:
        answered = [r for r in rows if r["answer_pass"] is not None]
        summary["answer_pass_rate"] = round(
            sum(1 for r in answered if r["answer_pass"]) / len(answered), 3)
        summary["avg_answer_s"] = round(
            sum(r["answer_s"] for r in answered) / len(answered), 1)
        tps = [r["gen_tok_s"] for r in rows if r.get("gen_tok_s")]
        summary["avg_gen_tok_s"] = round(sum(tps) / len(tps), 1) if tps else None

    print("\n================ SUMMARY ================")
    print(f"  retrieval hit@{config.top_k:<3} : {summary['hit_rate']:.0%}")
    print(f"  MRR               : {summary['mrr']:.3f}")
    if summary["answer_pass_rate"] is not None:
        print(f"  answer pass rate  : {summary['answer_pass_rate']:.0%}")
        print(f"  avg answer time   : {summary['avg_answer_s']}s")
        if summary.get("avg_gen_tok_s"):
            print(f"  avg generation    : {summary['avg_gen_tok_s']} tok/s")
    print(f"  avg retrieval time: {summary['avg_retrieval_s']}s")

    # ---- Compare ----
    if args.compare:
        old = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        o = old["summary"]
        print(f"\n---- vs {Path(args.compare).name} "
              f"({o.get('timestamp', '?')}) ----")
        for key in ("hit_rate", "mrr", "answer_pass_rate"):
            a, b = o.get(key), summary.get(key)
            if a is not None and b is not None:
                d = b - a
                print(f"  {key:<17}: {a:.3f} -> {b:.3f}  ({d:+.3f})")
        old_rows = {r["id"]: r for r in old.get("rows", [])}
        for r in rows:
            prev = old_rows.get(r["id"])
            if (prev and r["rank"] is not None
                    and prev.get("rank") and not r["rank"]):
                print(f"  REGRESSION: {r['id']} was rank {prev['rank']}, now MISS")

    # ---- Save ----
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"summary": summary, "rows": rows},
                                  ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"\n[eval] results saved to {out}")

    # ---- Gate ----
    failed = ((args.min_hit_rate is not None and hitrate < args.min_hit_rate)
              or (args.min_answer_rate is not None
                  and summary["answer_pass_rate"] is not None
                  and summary["answer_pass_rate"] < args.min_answer_rate))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
