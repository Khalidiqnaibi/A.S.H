"""
tst_codegraph.py -- K0-K1: ASH reads its own source into a graph and answers from it: what a module is for, who uses it, what tests it, the weak spots, and what is next. The graph is built from the
real repository; the answers are reached by meaning with the real encoder, and the neighbouring features (the weekly report card, ordinary sentences about 'code') are not captured.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_codegraph.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon import codegraph  # noqa: E402

check = tw.check


def k1_graph():
    print(chr(10) + "=== K1. The graph is read from the source ===")
    g = codegraph.build()
    mods = g["modules"]
    check("the modules are found, with what each is for", g["ok"] and len(mods) > 100 and mods["chooser"]["doc"] and mods["chooser"]["lines"] > 50, str(len(mods)))
    check("who uses a module is read from the imports", "ambient" in mods["chooser"]["used_by"] and "chooser" in mods["ambient"]["uses"])
    check("the tests that name a module are found", any(t.startswith("tst_") for t in mods["meaning"]["tests"]))
    check("the handlers come from the coverage table", len(g["handlers"]) > 50)
    d = codegraph.describe(g, "how does your chooser work")
    check("a module is described: purpose, size, users, tests", d.startswith("chooser (src/daemon/chooser.py") and "Used by" in d and "Covered by" in d, d)
    check("no module named: the overall shape, and an invitation", "modules" in codegraph.describe(g, "how is your code organised") and "Name one" in codegraph.describe(g, "how is your code organised"))
    w = codegraph.weak(g)
    check("the weak spots are counted from the code, not invented", w.startswith("Reading my own code:") and "lines" in w, w)
    n = codegraph.next_steps(g)
    check("the next steps say which note they come from", "status note" in n or "recorded plan" in n, n)
    empty = codegraph.build(tempfile.mkdtemp())
    check("with no source on the machine it says so and does not guess", "isn't on this machine" in codegraph.describe(empty, "how does the chooser work") and not empty["ok"])


def k2_runtime():
    print(chr(10) + "=== K2. By meaning, in the runtime (real encoder) ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    want = {"code_weak": ["what are the weak spots in your code", "which parts of your own code have no tests", "where is your code fragile"],
            "code_next": ["what should be improved next in your code", "what is still missing from your code", "what would you build next in your own code"],
            "code_about": ["how does your chooser module work", "walk me through your own code", "how is your code base structured"]}
    marks = {"code_weak": "Reading my own code:", "code_next": "status note", "code_about": ("modules", "chooser", "lines")}
    for label, lines in want.items():
        for said in lines:
            took.clear()
            used, out = rt.say(said)
            r = out[-1] if out else ""
            m = marks[label]
            ok = (m in r) if isinstance(m, str) else any(x in r for x in m)
            check(f"{said!r} -> {label}, no model", not used and ok, f"model={used} took={took} {r[:150]!r}")
    for said in ["my code has a bug in it", "how does a hash table work", "what does the chooser at the restaurant recommend", "how good were you this week"]:
        used, out = rt.say(said)
        r = out[-1] if out else ""
        check(f"{said!r} is not an answer about my code", "Reading my own code" not in r and "status note" not in r and "src/daemon" not in r, r[:120])


if __name__ == "__main__":
    k1_graph()
    k2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
