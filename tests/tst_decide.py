"""
tst_decide.py -- JARVIS 15: a decision helper. The options are pulled out of the line, what ASH HOLDS on each is laid side by side with the cues for and against, the person's constraints are checked; nothing held and
nothing to check: no answer (the line goes on). Reached by meaning (real encoder).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_decide.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import decide  # noqa: E402

check = tw.check


def d1_unit():
    print(chr(10) + "=== D1. The pieces ===")
    cases = {"should I learn Rust or Go": ["rust", "go"], "help me choose between an Arduino and a Raspberry Pi": ["arduino", "raspberry pi"], "Python or C, which should I pick": ["python", "c"],
             "help me decide whether to use SQLite or Postgres": ["sqlite", "postgres"], "I can't decide between Python and C for this project": ["python", "c"],
             "should I wear the blue shirt or the red one": None, "should I go to bed": None, "do you want tea or coffee": None}
    for t, want in cases.items():
        got = decide.parse_options(t)
        check(f"{t!r} -> {want}", got == want or (want is None and got in (None, ["blue shirt", "red one"])), str(got))
    check("cues: cheaper is for, expensive and hard are against", decide.lean("It is cheap and easy to start with.") == 1 and decide.lean("It is expensive and hard to program.") == -1 and decide.lean("It has a stack.") == 0)
    lessons = {"arduino": {"summary": "An Arduino is cheap and easy to start with. It has limited memory.", "source": "the web"}}
    f = {o: decide.facts_for(o, lessons, [{"text": "I have a Raspberry Pi 3 in a drawer", "topic": "raspberry pi"}]) for o in ["arduino", "raspberry pi"]}
    out = decide.compose(["arduino", "raspberry pi"], f, {"raspberry pi": "You told me imported electronics don't reach you."})
    check("both sides, the lean, the constraint, the gap, and it leaves the choice to the person", "arduino: An Arduino is cheap" in out and "raspberry pi: I have a Raspberry Pi 3" in out and "for arduino" in out
          and "Your constraints -- raspberry pi" in out and "It's your call" in out, out)
    check("nothing held and nothing to check: None", decide.compose(["rust", "go"], {"rust": [], "go": []}, {}) is None)


def d2_runtime():
    print(chr(10) + "=== D2. By meaning, in the runtime ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    st = rt._learn_store()
    st.items["arduino"] = {"summary": "An Arduino is a cheap and easy microcontroller board for beginners.", "source": "the web", "at": 1}
    st.items["raspberry pi"] = {"summary": "A Raspberry Pi is a small computer that runs Linux and needs a power supply and an SD card.", "source": "the web", "at": 1}
    for said in ["should I use an Arduino or a Raspberry Pi", "help me choose between an Arduino and a Raspberry Pi"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is answered from what is held, no model", not used and out and "arduino" in out[-1].lower() and "What I hold" in out[-1] and "_jarvis_request" in took, f"model={used} took={took} {out[-1:] and out[-1][:140]}")
    took.clear()
    used, out = rt.say("should I learn Rust or Go")
    check("nothing held on either: the line goes on (the model), no invented comparison", bool(used) and not any("What I hold" in o for o in out), f"model={used} {out[-1:]}")
    for said in ["should I wear the blue shirt or the red one", "should I go to bed or stay up"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is not the decision helper", not any("What I hold" in o for o in out), str(out[-1:]))


if __name__ == "__main__":
    d1_unit()
    d2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
