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
    "_ATTACH_RE", "_OPENFILE_RE", "_UTILITY_MARKERS",
    "_utility_kind", "_last_user_text", "_clean_query",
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
    def ask(messages, max_tokens=80):
        r = requests.post(
            f"{PROXY_URL}/v1/chat/completions",
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer local"},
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
