"""tst_triggers.py -- "when I open drawio remind me about the deadline", "if my battery drops below 20 percent tell me": kept by rule, checked on the tick, said once.
All went to the language model (6 Dec), which can only say it will. Fake window and machine numbers only.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_triggers.py"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.agenda import triggers  # noqa: E402

check = tw.check


def main():
    print("\n=== T1. Reading them ===")
    check("app, then what", triggers.parse("when I open drawio remind me about the deadline") == {"kind": "app", "app": "drawio", "say": "the deadline", "every": False})
    check("what, then app", (triggers.parse("remind me to stretch when I open chrome") or {}).get("app") == "chrome")
    check("whenever is every time", (triggers.parse("whenever I open discord remind me to be nice") or {}).get("every") is True)
    check("a level", triggers.parse("if my battery drops below 20 percent tell me") == {"kind": "level", "what": "battery", "op": "<", "n": 20, "say": "", "every": False})
    check("above", (triggers.parse("when memory goes above 90% tell me") or {}).get("op") == ">")
    for t in ("when I get home remind me to call mom", "remind me to call mom at 5", "what happens when I open drawio", "if it rains tell me"):
        check(f"{t!r} is not one (ASH can't sense it, or it is a time reminder)", triggers.parse(t) is None, str(triggers.parse(t)))

    print("\n=== T2. In the runtime ===")
    rt = tm.rig()
    out = []
    sink = rt.response_sink
    rt.response_sink = lambda text, meta: (out.append(text), sink(text, meta))
    used, said = rt.say("when I open drawio remind me about the deadline")
    check("kept, said back, no model", not used and said and "next time you open drawio I'll remind you: the deadline" in said[-1], f"{used} {said}")
    used, said = rt.say("if my battery drops below 20 percent tell me")
    check("a level kept", not used and said and "battery goes below 20%" in said[-1], f"{used} {said}")
    title = ["Notes - Opera"]
    rt._front_title = lambda: title[0]
    rt._trigger_stats = lambda: {"battery": 50.0}
    n = len(out)
    rt._trigger_step(rt.clock())
    check("not yet: nothing said", len(out) == n, str(out[n:]))
    title[0] = "Untitled Diagram.drawio - draw.io"
    rt._trigger_step(rt.clock() + 5)
    check("drawio in front: the reminder, once", any("remind you when you opened drawio: the deadline" in x for x in out[n:]), str(out[n:]))
    m = len(out)
    rt._trigger_step(rt.clock() + 10)
    check("not said again", len(out) == m, str(out[m:]))
    rt._trigger_stats = lambda: {"battery": 15.0}
    rt._trigger_step(rt.clock() + 60)
    check("the battery under 20: said", any("battery is at 15%" in x for x in out[m:]), str(out[m:]))
    used, said = rt.say("what are you watching for")
    check("nothing left after both fired once", not used and said and "haven't asked me to watch" in said[-1], f"{said}")
    rt.say("whenever I open discord remind me to be nice")
    used, said = rt.say("what are you watching for")
    check("listed", "when you open discord: be nice" in said[-1], said[-1])
    used, said = rt.say("clear my triggers")
    check("cleared", not used and "stopped watching for 1 thing" in said[-1], said[-1])
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
