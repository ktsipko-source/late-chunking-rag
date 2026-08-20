# -*- coding: utf-8 -*-
"""
test_proxy_filter.py  —  Tests for the proxy's RAG ON/OFF decision
===================================================================
The proxy must inject document context for real user questions, and must
NOT inject it for the clients' internal housekeeping calls (chat titles,
history compaction). This file tests that decision at two levels:

  Stage 1-3 (unit, always run, no models, no server):
      The classifier functions are lifted out of rag_proxy.py by AST — the
      module itself is never imported, because importing it loads the
      embedder and the vector cache.

  Stage 4 (integration, auto-skipped when the proxy is not running):
      Real requests against http://127.0.0.1:8090. Injection is observed
      from the OUTSIDE via usage.prompt_tokens: an injected request carries
      the document excerpts (>1000 prompt tokens for a short question), a
      passthrough request stays small.

Usage:
    python test_proxy_filter.py

Exit code = number of failed checks (0 = all passed).
"""

import ast
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJ = Path(__file__).parent
PROXY_SRC = PROJ / "rag_proxy.py"
PROXY_URL = "http://127.0.0.1:8090"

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


# ---------------------------------------------------------------------------
# Lift the classifier out of rag_proxy.py WITHOUT importing the module.
# Importing rag_proxy loads the embedding model and the vector cache; the
# unit tests must run in milliseconds on any machine, including CI.
# ---------------------------------------------------------------------------
_WANTED = {
    "_ATTACH_RE", "_OPENFILE_RE", "_USERREQ_RE", "_WRAPPER_RES",
    "_UTILITY_MARKERS", "RAG_MIN_SCORE",
    "_utility_kind", "_last_user_text", "_clean_query", "_history_for",
    "_worth_injecting",
}

def lift_proxy_functions():
    tree = ast.parse(PROXY_SRC.read_text(encoding="utf-8"))
    picked = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _WANTED:
            picked.append(node)
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if names & _WANTED:
                picked.append(node)
    module = ast.Module(body=picked, type_ignores=[])
    namespace = {"re": __import__("re")}
    exec(compile(module, str(PROXY_SRC), "exec"), namespace)
    missing = _WANTED - set(namespace)
    if missing:
        raise RuntimeError(f"could not lift from rag_proxy.py: {missing}")
    return namespace


# ===========================================================================
print()
print("=" * 60)
print("  RAG proxy  —  utility-filter / injection-decision tests")
print("=" * 60)

# ---------------------------------------------------------------------------
# STAGE 1: internal housekeeping calls are recognized, with the right label
# ---------------------------------------------------------------------------
print("\n[Stage 1]  Internal calls are classified (RAG must stay OFF)")
ns = lift_proxy_functions()
_utility_kind = ns["_utility_kind"]
_last_user_text = ns["_last_user_text"]
_clean_query = ns["_clean_query"]

# Exact phrases the clients really send (from the dsh source and from
# observed Copilot traffic). If a client changes its wording, the matching
# marker in rag_proxy.py must be updated — these tests are the alarm.
INTERNAL_CALLS = [
    # (last user message, expected label)
    ('Generate the session title from this JSON array of human messages:\n'
     '["How do I cancel a scheduled switch reload?"]',
     "dsh session-title"),
    ("You are now acting as a compaction engine for this AI coding "
     "assistant. Condense the conversation ABOVE into a structured "
     "checkpoint that lets another model resume the work.",
     "dsh compaction"),
    ("Please reply with a title for the chat.", "Copilot chat-title"),
    ("Write a concise, short title for this.", "Copilot chat-title"),
    ("Summarize the conversation so far.", "Copilot summary"),
    # dsh runtime-context snapshot: injected as a user message before the
    # real question on every agent turn. Without this marker it leaks
    # through the filter and burns ~5 s of retrieval on every agent call.
    ("Current runtime context. This snapshot supersedes earlier "
     "runtime-context snapshots.\n\nCurrent DSH file policy: "
     "workspace-write.",
     "dsh runtime-context"),
]
for text, expected in INTERNAL_CALLS:
    got = _utility_kind(text)
    check(got == expected,
          f"{expected!r}: recognized",
          f"{expected!r}: got {got!r} for {text[:50]!r}")

# Detection must be case-insensitive (clients may re-case templates).
got = _utility_kind("GENERATE THE SESSION TITLE from these messages: []")
check(got == "dsh session-title",
      "case-insensitive match works",
      f"upper-case dsh title call not recognized (got {got!r})")

# ---------------------------------------------------------------------------
# STAGE 2: real questions are NOT classified as internal (RAG must be ON)
# ---------------------------------------------------------------------------
print("\n[Stage 2]  Real questions pass the filter (RAG must turn ON)")
REAL_QUESTIONS = [
    "How do I cancel a scheduled switch reload?",
    "How do I set the system clock manually on the switch?",
    # Near-misses: share words with the markers but are genuine questions.
    "How do I configure the login banner title on the switch?",
    "Which command shows the compaction engine status of the flash?",
    "Can you summarize the port mirroring section of the guide?",
    "What is a good title for chapter 16?",
    # Near-miss for the runtime-context marker: a real question that
    # happens to mention "runtime context" must NOT be suppressed.
    "How do I check the runtime context of the current session?",
]
for q in REAL_QUESTIONS:
    got = _utility_kind(q)
    check(got is None,
          f"not internal: {q[:55]!r}",
          f"FALSE POSITIVE — {q[:55]!r} classified as {got!r}")

# ---------------------------------------------------------------------------
# STAGE 3: the decision survives the OpenAI message shapes
# ---------------------------------------------------------------------------
print("\n[Stage 3]  Message-shape handling")

# Multimodal 'content as a list of parts' — dsh and Copilot both use it.
msgs = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": [
        {"type": "text", "text": "Generate the session title from this "
                                 "JSON array of human messages: []"},
    ]},
]
idx, text = _last_user_text(msgs)
check(idx == 1 and _utility_kind(text) == "dsh session-title",
      "list-of-parts content: internal call still recognized",
      f"list-of-parts content broke detection (idx={idx}, kind="
      f"{_utility_kind(text)!r})")

# Only the LAST user message decides. A compaction request replays the
# whole chat: earlier REAL questions must not turn RAG back on.
msgs = [
    {"role": "user", "content": "How do I cancel a scheduled switch reload?"},
    {"role": "assistant", "content": "Use reload cancel."},
    {"role": "user", "content": "You are now acting as a compaction engine "
                                "for this AI coding assistant."},
]
idx, text = _last_user_text(msgs)
check(idx == 2 and _utility_kind(text) == "dsh compaction",
      "replayed history: the final compaction instruction decides",
      "replayed history: wrong message picked or not classified")

# Copilot wrappers are stripped before the text is embedded; the marker
# check runs on the RAW text, so a marker inside an attachment must not
# suppress RAG for the real question around it.
raw = ("<attachments>reply with a title</attachments>"
       "How do I cancel a scheduled switch reload?")
check(_clean_query(raw) == "How do I cancel a scheduled switch reload?",
      "_clean_query strips <attachments> blocks",
      f"_clean_query returned {_clean_query(raw)!r}")

# ---------------------------------------------------------------------------
# STAGE 3b: Copilot agent-mode wrapper — <userRequest> is the real question
# ---------------------------------------------------------------------------
print("\n[Stage 3b]  Copilot agent-mode wrapper handling")
_history_for = ns["_history_for"]

# The shape observed in retrieval_log.jsonl from real agent-mode traffic:
# wrapper first, real question last.
WRAP_CTX = ("<context>\nThe current date is 2026-08-19.\nTerminals:\n"
            "Terminal: powershell\nTerminal: powershell\n</context>\n")
WRAP_REM = ("<reminderInstructions>\nWhen using the insert_edit_into_file "
            "tool, avoid repeating existing code, instead use a line comment "
            "with `...existing code...` to represent regions of unchanged "
            "code.\nIt is much faster to edit using the "
            "replace_string_in_file tool.\n</reminderInstructions>\n")
QUESTION = "How do I cancel a scheduled switch reload?"

# 1. Full wrapper: only the <userRequest> content survives.
wrapped = f"{WRAP_CTX}{WRAP_REM}<userRequest>\n{QUESTION}\n</userRequest>"
got = _clean_query(wrapped)
check(got == QUESTION,
      "full agent-mode wrapper: <userRequest> extracted",
      f"wrapper not stripped — got {got[:80]!r}")

# 2. Regression for the 2000-char embed cap: a wrapper longer than the cap
#    must not push the real question out of the embedded text.
huge = (f"<context>{'x' * 1500}</context>"
        f"<reminderInstructions>{'y' * 1500}</reminderInstructions>"
        f"<userRequest>{QUESTION}</userRequest>")
got = _clean_query(huge)[:2000]
check(QUESTION in got,
      "oversized wrapper: question survives the 2000-char embed cap",
      "oversized wrapper: question truncated away before embedding")

# 3. Wrapper blocks WITHOUT a <userRequest>: blocks are stripped, the loose
#    text around them is kept.
got = _clean_query(f"{WRAP_CTX}{WRAP_REM}{QUESTION}")
check(got == QUESTION,
      "no <userRequest>: <context>/<reminderInstructions> stripped",
      f"blocks not stripped — got {got[:80]!r}")

# 4. Degenerate input (wrapper only, no question): falls back to the
#    original text instead of returning an empty query.
got = _clean_query(WRAP_CTX)
check(got != "",
      "wrapper-only input: falls back to non-empty text",
      "wrapper-only input: returned an empty query")

# 5. UNCLOSED blocks (message truncated mid-wrapper, as seen in the
#    retrieval log) must still be stripped, not leaked into retrieval.
truncated = (f"{WRAP_CTX}<reminderInstructions>\nWhen using the "
             f"insert_edit_into_file tool, avoid repeating exi")
got = _clean_query(f"{QUESTION}\n{truncated}")
check(got == QUESTION,
      "unclosed wrapper block: stripped, no boilerplate leaks",
      f"unclosed block leaked — got {got[:80]!r}")

# 5b. Plain questions must pass through _clean_query untouched.
got = _clean_query(QUESTION)
check(got == QUESTION,
      "plain question: unchanged",
      f"plain question mangled — got {got[:80]!r}")

# 6. History turns are cleaned the same way, so the rewrite step sees real
#    conversation text, not harness boilerplate.
msgs = [
    {"role": "user",
     "content": f"{WRAP_CTX}{WRAP_REM}<userRequest>What is a TDR "
                f"test?</userRequest>"},
    {"role": "assistant", "content": "A TDR test checks copper cabling."},
    {"role": "user",
     "content": f"{WRAP_CTX}<userRequest>{QUESTION}</userRequest>"},
]
hist = _history_for(msgs, 2)
check(hist == [("user", "What is a TDR test?"),
               ("assistant", "A TDR test checks copper cabling.")],
      "_history_for: wrapped prior turns come out clean",
      f"_history_for returned {hist!r}")

# ---------------------------------------------------------------------------
# STAGE 3c: injection gate — irrelevant retrievals must NOT be injected
# ---------------------------------------------------------------------------
print("\n[Stage 3c]  Injection gate (reranker score threshold)")
from types import SimpleNamespace

_worth_injecting = ns["_worth_injecting"]
# The lifted function reads the module-global `config`; give it a stub.
ns["config"] = SimpleNamespace(rerank=True)

hit = lambda s: SimpleNamespace(score=s)
check(_worth_injecting([hit(5.7)]) is True,
      "strong match (+5.7): inject",
      "strong match wrongly gated OFF")
check(_worth_injecting([hit(-4.98)]) is False,
      "irrelevant best hit (-4.98, agent chatter): passthrough",
      "irrelevant hit was NOT gated — noise would be injected")
check(_worth_injecting([hit(-4.98), hit(-6.1), hit(-8.0)]) is False,
      "all-negative ranked list: passthrough",
      "all-negative list was NOT gated")
check(_worth_injecting([hit(None), hit(3.2), hit(-6.0)]) is True,
      "max over scored hits decides (stale/None entries ignored)",
      "mixed list wrongly gated OFF")
check(_worth_injecting([hit(ns["RAG_MIN_SCORE"])]) is True,
      f"boundary score ({ns['RAG_MIN_SCORE']:g}): inject (>= threshold)",
      "boundary score wrongly gated OFF")
# The weakest LEGITIMATE golden-set question (with query expansion) scores
# -3.73 — it must stay above the threshold and be injected.
check(_worth_injecting([hit(-3.73)]) is True,
      "weakest golden-set question (-3.73): inject",
      "golden-set question would lose its documents — threshold too high")
check(_worth_injecting([hit(None)]) is True,
      "missing score: fail open (inject)",
      "missing score wrongly gated OFF")
ns["config"] = SimpleNamespace(rerank=False)
check(_worth_injecting([hit(-9.0)]) is True,
      "rerank OFF: gate disabled (other score scale)",
      "gate fired with rerank off — wrong score scale applied")
ns["config"] = SimpleNamespace(rerank=True)

# ---------------------------------------------------------------------------
# STAGE 4: live integration (skipped when the proxy is not running)
# ---------------------------------------------------------------------------
print("\n[Stage 4]  Live proxy on :8090 (auto-skip when down)")
try:
    import requests
    requests.get(f"{PROXY_URL}/v1/models", timeout=3)
    proxy_up = True
except Exception:
    proxy_up = False

if not proxy_up:
    inf("proxy not running — integration checks skipped "
        "(start run_rag_proxy.bat to include them)")
else:
    # When the proxy requires API keys (opt-in), authenticate with the first
    # active token from the local key store; otherwise any value passes.
    token = "local"
    keys_file = PROJ / "proxy_keys.json"
    if keys_file.exists():
        try:
            entries = json.loads(
                keys_file.read_text(encoding="utf-8")).get("keys", [])
            active = [e["token"] for e in entries
                      if e.get("active", True) and str(e.get("token", ""))]
            if active:
                token = active[0]
        except Exception:
            pass

    def ask(messages, max_tokens=80):
        r = requests.post(
            f"{PROXY_URL}/v1/chat/completions",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {token}"},
            data=json.dumps({"model": "late-chunking-rag", "stream": False,
                             "max_tokens": max_tokens, "messages": messages}),
            timeout=180)
        r.raise_for_status()
        return r.json()

    # A real question: the proxy must inject document excerpts. Observable
    # from the outside: a one-line question arrives at the model carrying
    # well over 1000 prompt tokens.
    doc = ask([{"role": "user",
                "content": "How do I cancel a scheduled switch reload?"}])
    ptok = doc["usage"]["prompt_tokens"]
    check(ptok > 1000,
          f"real question: documents injected (prompt_tokens={ptok})",
          f"real question: prompt_tokens={ptok} — injection did NOT happen")
    answer = doc["choices"][0]["message"]["content"].lower()
    check("reload" in answer,
          "real question: answer grounded in the docs",
          f"real question: unexpected answer {answer[:80]!r}")

    # Agent-loop chatter retrieves nothing relevant — the score gate must
    # pass it through instead of injecting off-topic excerpts. The history
    # must be CLEARLY outside the corpus: the conversation-aware rewriter
    # expands "Continue" using it, and a doc-adjacent history can score
    # right at the threshold (observed: "write unit tests" history → -3.9
    # against a threshold of -4.0), which only tests the rewriter's dice.
    cont = ask([{"role": "user",
                 "content": "Fix the padding bug in my website's CSS."},
                {"role": "assistant", "content": "Working on it."},
                {"role": "user", "content": "Continue"}],
               max_tokens=40)
    ptok = cont["usage"]["prompt_tokens"]
    check(ptok < 500,
          f"agent chatter 'Continue': passthrough (prompt_tokens={ptok})",
          f"agent chatter: prompt_tokens={ptok} — irrelevant docs injected")

    # A dsh session-title call: passthrough, so the prompt stays small.
    title = ask([{"role": "system",
                  "content": "Create a concise title for an AI "
                             "coding-assistant session."},
                 {"role": "user",
                  "content": 'Generate the session title from this JSON '
                             'array of human messages:\n["hello"]'}],
                max_tokens=40)
    ptok = title["usage"]["prompt_tokens"]
    check(ptok < 500,
          f"dsh title call: passthrough (prompt_tokens={ptok})",
          f"dsh title call: prompt_tokens={ptok} — documents were injected")

    # A dsh compaction call: passthrough too.
    comp = ask([{"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user",
                 "content": "You are now acting as a compaction engine for "
                            "this AI coding assistant. Condense the "
                            "conversation ABOVE into a structured "
                            "checkpoint."}],
               max_tokens=40)
    ptok = comp["usage"]["prompt_tokens"]
    check(ptok < 500,
          f"dsh compaction call: passthrough (prompt_tokens={ptok})",
          f"dsh compaction call: prompt_tokens={ptok} — documents were "
          f"injected")

# ===========================================================================
print()
print("=" * 60)
if failures:
    print(f"  RESULT: {failures} check(s) FAILED")
else:
    print("  RESULT: all checks passed")
print("=" * 60)
sys.exit(failures)
