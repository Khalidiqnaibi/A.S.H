"""
tst_activityctx.py -- the 'what you've been doing' context is in the prompt only when the question is about it.

30 Nov: "Give me an example", "What?", "Like.", "You're watching YouTube..." -- six answers began "You've been exploring some interesting YouTube videos", because the recent-activity block was put
in every prompt and the small model talked about it. Run:  PYTHONIOENCODING=utf-8 python tests/tst_activityctx.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.brain import brain as b  # noqa: E402

check = tw.check


def a1():
    print("\n=== A1. When the activity context belongs in the prompt ===")
    for q in ("what am I watching", "what was I working on", "how long have I been at this", "what's on my screen", "what have I been doing today", "where did I stop yesterday", "summarise what I was reading"):
        check(f"about what the person is doing: {q!r}", bool(b._ABOUT_ACTIVITY.search(q)))
    for q in ("Give me an example", "What?", "Like.", "how does a stack work", "what's a push-down automaton", "explain that", "why", "tell me a joke", "how do I make matrix multiplication faster"):
        check(f"not about it: {q!r}", not b._ABOUT_ACTIVITY.search(q))
    import inspect
    src = inspect.getsource(b.Brain.think)
    check("think() drops the context when the question is not about it, before anything uses it", "_ABOUT_ACTIVITY.search" in src and src.index("_ABOUT_ACTIVITY") < src.index("context=context"), "")


if __name__ == "__main__":
    a1()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
