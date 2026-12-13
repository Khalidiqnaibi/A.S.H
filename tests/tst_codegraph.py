"""
tst_codegraph.py -- K0-K1: ASH reads its own source into a graph and answers from it: what a module is for, who uses it, what tests it, the weak spots, and what is next. The graph is built from the
real repository; the answers are reached by meaning with the real encoder, and the neighbouring features (the weekly report card, ordinary sentences about 'code') are not captured.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_codegraph.py
"""

import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware import codegraph  # noqa: E402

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
    check("a module is described: purpose, size, users, tests", d.startswith("chooser (src/daemon/nlu/chooser.py") and "Used by" in d and "Covered by" in d, d)
    check("no module named: the overall shape, and an invitation", "modules" in codegraph.describe(g, "how is your code organised") and "Name one" in codegraph.describe(g, "how is your code organised"))
    w = codegraph.weak(g)
    check("the weak spots are counted from the code, not invented", w.startswith("Reading my own code:") and "lines" in w, w)
    n = codegraph.next_steps(g)
    check("the next steps say which note they come from", "status note" in n or "recorded plan" in n, n)
    empty = codegraph.build(tempfile.mkdtemp())
    check("with no source on the machine it says so and does not guess", "isn't on this machine" in codegraph.describe(empty, "how does the chooser work") and not empty["ok"])

def k3_features():
    print(chr(10) + "=== K3. Features, flows, mistaken names, taught vs mine (3 Dec) ===")
    g = codegraph.build()
    bad = [(f, m) for f, ms in codegraph._FEATURE_MODULES.items() for m in ms if m not in g["modules"]]
    check("every module a feature names exists in the source", not bad, str(bad))
    import re as _re
    gone = sorted({m for f in codegraph.FLOWS.values() for m in _re.findall(r"\b([a-z_]+)\.py", f) if m not in g["modules"]})
    check("every file a flow names exists in the source", not gone, str(gone))
    d = codegraph.describe(g, "list me what your learning feature's code does")
    check("'your learning feature's code' is the learning flow with its modules, not the lessons list", d.startswith("My learning:") and "learnweb" in d and "The code is in" in d, d[:160])
    d = codegraph.describe(g, "how does your chooser work")
    check("a module named stays that module (not its feature)", d.startswith("chooser (src/daemon/nlu/chooser.py"), d[:80])
    d = codegraph.describe(g, "so your knowme code and features are useless")
    check("a name that is no module is said so, with what it may mean", d.startswith("I have no module or file called knowme.") and "selfknow" in d, d)
    d = codegraph.describe(g, "how do you handle large output in your code", taught={"large output handling": "your folder KB"})
    check("something you taught me is not my code", "something you taught me (your folder KB)" in d, d)
    d = codegraph.describe(g, "how does your chooser work", taught={"large output handling": "your folder KB"})
    check("...and does not hide a real module", d.startswith("chooser ("), d[:60])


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
    for said, mark in [("list me what your learning feature's code does", "My learning:"), ("how do you learn stuff internally using your code", "My learning:"), ("what is your level of knowledge of your code", "My self knowledge:"),
                       ("so your knowme code and features are useless .. wow", "I have no module or file called knowme")]:
        took.clear()
        used, out = rt.say(said)
        r = out[-1] if out else ""
        check(f"3 Dec: {said!r} -> the code, no model", not used and mark in r, f"model={used} took={took} {r[:120]!r}")
    for said in ["my code has a bug in it", "how does a hash table work", "what does the chooser at the restaurant recommend", "how good were you this week"]:
        used, out = rt.say(said)
        r = out[-1] if out else ""
        check(f"{said!r} is not an answer about my code", "Reading my own code" not in r and "status note" not in r and "src/daemon" not in r, r[:120])


def k4_architecture():
    print(chr(10) + "=== K4. Architecture, unused parts, a function, a line's journey: read from the source, never the model ===")
    import tst_modellast as tm
    from src.daemon.selfaware import codegraph
    g = codegraph.build()
    check("the graph indexes functions by name", "response_sink" in g.get("funcs", {}) and g["funcs"]["response_sink"][0][0] == "ambient")
    check("an import from a package's __init__ counts as use: ambient is not an orphan", "(package)" in g["modules"]["ambient"]["used_by"] or g["modules"]["ambient"]["used_by"], str(g["modules"]["ambient"]["used_by"]))
    check("the layers are the real folders", all(d in codegraph.layers(g) for d in ("daemon", "senses", "brain", "concepts", "face")), codegraph.layers(g)[:120])
    un = codegraph.unused(g)
    check("the unused report names real modules only", all(w.strip("(,").split(" ")[0] in g["modules"] for w in re.findall(r"\b[a-z_]+ \(\d[\d,]* lines\)", un) for w in [w]), un[:160])
    check("a function is named with its place", "response_sink is in ambient.py at line" in (codegraph.function_about(g, "what does your response sink do") or ""))
    check("no function by those words: None", codegraph.function_about(g, "what does your name do") is None)
    # 4 Dec 13:01 "how doe your concepts connections work" (the capability list answered); "how do your eyes work" (the model); "how does a car engine work" (ASH's module count)
    check("a typo'd 'how doe your X work' is a question about a feature", codegraph.is_code_question("how doe your concepts connections work"))
    check("...answered by the mind's flow, not a module that only sounds like a word", codegraph.describe(g, "how does your concepts connections work").startswith("My mind:"),
          codegraph.describe(g, "how does your concepts connections work")[:80])
    check("the eyes have a flow, naming real modules", codegraph.describe(g, "how do your eyes work").startswith("My seeing:") and all(m in g["modules"] for m in codegraph._FEATURE_MODULES["seeing"]))
    check("'how does a car engine work' is not about ASH", not codegraph.is_code_question("how does a car engine work"))
    rt = tm.rig()
    for said, mark in (("describe your architecture", "built in layers"), ("which of your parts are never used", "imported by no other module"),
                       ("what happens to a line I say to you from start to finish", "rule handlers in order"), ("what does your response sink do", "response_sink is in ambient.py")):
        used, out = rt.say(said)
        r = out[-1] if out else ""
        check(f"{said!r} -> read from the source, no model", not used and mark in r, f"{used} {r[:140]!r}")


if __name__ == "__main__":
    k4_architecture()
    k1_graph()
    k3_features()
    k2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
