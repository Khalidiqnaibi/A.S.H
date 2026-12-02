"""
tst_coactivate.py -- E0-E2: things that happen together wire together. Tokens (an app at the front, something asked for, something ASH did) that follow each other within minutes strengthen a pair; a pair that
repeats over several days in a steady order is a pattern, named in words, and fades when it stops. By meaning ('what patterns have you noticed in what I do'), with the real encoder; no screen text, no titles.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_coactivate.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon import coactivate  # noqa: E402
from src.daemon.coactivate import CoActivation  # noqa: E402

check = tw.check
DAY = 86400.0
T0 = 1_800_000_000.0


def e1_wiring():
    print(chr(10) + "=== E1. The wiring grows with repetition and fades without it ===")
    co = CoActivation(window_s=180.0)
    for d in range(4):
        t = T0 + d * DAY
        co.note("app:opera", t)
        co.note("say:take screenshot", t + 20)
        co.note("app:outlook", t + 5 * 3600)                     # a different time of day: not together
    pats = co.patterns()
    check("opera then a screenshot, on four days, is one pattern", len(pats) == 1 and pats[0]["first"] == "app:opera" and pats[0]["second"] == "say:take screenshot" and pats[0]["days"] == 4, str(pats))
    check("the order is kept", pats[0]["ordered"] and co.next_after("app:opera") == "say:take screenshot" and co.next_after("say:take screenshot") is None)
    check("a thing far in time wires to nothing", co.next_after("app:outlook") is None)
    one = CoActivation()
    one.note("app:a", T0)
    one.note("app:b", T0 + 5)
    one.note("app:b", T0 + 6)
    check("once is not a pattern, and the same token again is one event", one.patterns() == [] and one.pairs["app:a|app:b"]["k"] == 1)
    busy = CoActivation()
    for d in range(4):
        t = T0 + d * DAY
        busy.note("app:chrome", t)
        busy.note("app:x", t + 10)
        for i in range(30):
            busy.note("app:chrome", t + 600 + i * 400)           # chrome is on all day: it must not wire to everything
    check("a token that is always there does not wire to every other token", all(p["strength"] < 1.01 for p in busy.patterns()) and len(busy.patterns()) <= 1)
    co._fade(T0 + 3 * DAY + 200 * DAY)
    check("with no new firings the wiring fades away", co.patterns() == [] and co.pairs == {}, str(co.pairs))
    check("the words are plain", "you open opera, then ask for" in CoActivation.sentence(co, {"first": "app:opera", "second": "say:take screenshot", "count": 4, "days": 4, "ordered": True}))


def e2_state():
    print(chr(10) + "=== E2. It is kept, only as tokens, and can be forgotten ===")
    d = tempfile.mkdtemp()
    p = os.path.join(d, "coact", "coact.json")
    co = CoActivation(p)
    for i in range(3):
        co.note("app:opera", T0 + i * DAY)
        co.note("say:take screenshot", T0 + i * DAY + 30)
    co.save()
    txt = open(p, encoding="utf-8").read()
    again = CoActivation(p)
    check("what was saved is what is loaded", again.patterns() == co.patterns() and len(again.patterns()) == 1)
    check("only tokens are on disk: no titles, no text", "opera" in txt and "http" not in txt and "password" not in txt)
    again.forget()
    check("forgetting empties it, on disk too", CoActivation(p).patterns() == [] and CoActivation(p).n == {})
    check("describe says so when nothing repeated", "haven't seen anything repeat" in CoActivation().describe())


def e3_runtime():
    print(chr(10) + "=== E3. In the runtime: events wire, and the question is answered by meaning (real encoder) ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    co = rt.coact
    check("the runtime has it", co is not None and rt.undo.on_push is not None)
    rt.undo.push("opening Opera", lambda: None)
    rt.undo.push("moving files", lambda: None)
    check("what ASH does (reversible acts) is an event", "act:app" in co.n and "act:file" in co.n, str(co.n))
    class Ev:
        def __init__(self, source, meta, text=""):
            self.source, self.meta, self.text = source, meta, text
    rt._coact_observe(Ev("active_window", {"process": "opera.exe"}), 1000.0)
    check("an app that comes to the front is an event, by its friendly name", "app:opera" in co.n, str(co.n))
    rt._coact_observe(Ev("active_window", {"process": "opera.exe", "blocked": True}), 1100.0)
    rt._coact_observe(Ev("active_window", {"process": "keepass.exe"}, ), 1100.0) if False else None
    rt.privacy.paused = True
    rt._coact_observe(Ev("active_window", {"process": "firefox.exe"}), 1200.0)
    rt.privacy.paused = False
    check("nothing is noted while privacy is on, nor for a blocked window", "app:firefox" not in co.n and co.n.get("app:opera") == 1.0, str(co.n))
    for d in range(4):
        co.note("app:opera", T0 + d * DAY)
        co.note("say:take screenshot", T0 + d * DAY + 25)
    for said in ["what patterns have you noticed in what I do", "what do I usually do together", "which apps do I use together"]:
        took.clear()
        used, out = rt.say(said)
        r = out[-1] if out else ""
        check(f"{said!r} -> the pattern, no model", not used and "you open opera, then ask for" in r, f"model={used} took={took} {r[:140]!r}")
    used, out = rt.say("what do I usually do after opening opera")
    check("'after opera' says what follows it", not used and out and "After opera you usually ask for" in out[-1], str(out[-1:]))
    for said in ["I have a habit of biting my nails", "what design patterns are used in python", "what are the habits of effective people"]:
        used, out = rt.say(said)
        check(f"{said!r} is not a question about my habits", not any("What I've noticed" in o or "repeat enough" in o for o in out[-1:]), str(out[-1:]))


if __name__ == "__main__":
    e1_wiring()
    e2_state()
    e3_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
