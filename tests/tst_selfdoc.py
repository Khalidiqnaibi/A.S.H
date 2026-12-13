# -*- coding: utf-8 -*-
"""
tst_selfdoc.py -- 5 Dec 15:26-15:28: "what does your productive model do" (x3, = predictive), "what does your predictive model do", "what does youtube.py do" all went to the model, which said "I don't have a predictive model" and "I don't know"
-- while the module's own docstring was on disk (codegraph.py reads it). Now these lines reach it: by meaning, by the frame of a question about one of my own parts, and with a misheard module name matched to the nearest one.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_selfdoc.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware import codegraph  # noqa: E402

check = tw.check


def s1_graph():
    print(chr(10) + "=== S1. Finding the module ===")
    g = codegraph.build()
    check("'youtube.py' and 'predictive' are found by name", codegraph._find(g, "what does youtube.py do") == ["youtube"] and "predictive" in codegraph._find(g, "what does your predictive model do"), str(codegraph._find(g, "what does youtube.py do")))
    check("a misheard name ('productive') finds the nearest module, not nothing", codegraph._find(g, "what does your productive model do") == ["predictive"], str(codegraph._find(g, "what does your productive model do")))
    check("a plain word that is not near any module finds nothing (no wild guess)", codegraph._find(g, "what does your banana model do") == [])
    d = codegraph.describe(g, "what does your productive model do")
    check("and the answer is the module's own description", d.startswith("predictive (src/brain/predictive.py") and "Predictive Model" in d, d[:120])
    for q in ["what does youtube.py do", "what does your predictive model do", "What does your productive model do?", "what is the chooser module for", "what does ambient.py do"]:
        check(f"the frame reads {q!r} as a question about one of my parts", codegraph.is_code_question(q), q)
    for q in ["what does the news say", "what does that mean", "what is a pushdown automaton", "what does he do for a living", "what is the weather"]:
        check(f"and not {q!r}", not codegraph.is_code_question(q), q)


def s2_runtime():
    print(chr(10) + "=== S2. In the runtime ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    for q, want in [("what does youtube.py do", "youtube (src/daemon/learn/youtube.py"), ("What does your productive model do?", "predictive (src/brain/predictive.py"), ("what does your predictive model do", "predictive (src/brain/predictive.py")]:
        took.clear()
        used, out = rt.say(q)
        check(f"{q!r} is answered from the source, no model, no web", not used and out and out[-1].startswith(want) and not any("looking it up" in o for o in out), f"model={used} took={took} {out[-1:] and out[-1][:100]}")
    for q in ["what does the news say about the election", "what does he do for a living"]:
        used, out = rt.say(q)
        check(f"{q!r} is not a question about my code", not any("src/" in o for o in out[-1:]), str(out[-1:]))


if __name__ == "__main__":
    s1_graph()
    s2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
