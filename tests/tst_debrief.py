"""
tst_debrief.py -- JARVIS 17: 'wrap up' / 'recap my day' -- what was learned and told today, the quiz, the reviews due, tomorrow; read off what ASH keeps, no model, nothing invented. Reached by MEANING (real encoder).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_debrief.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.agenda import debrief  # noqa: E402

check = tw.check


def b1_unit():
    print("\n=== B1. What it says ===")
    now = time.mktime((2026, 12, 2, 18, 0, 0, 0, 0, -1))
    morning = now - 8 * 3600
    lessons = {"fpgas": {"at": morning, "summary": "x"}, "arm chip": {"at": morning + 60, "summary": "y"}, "old one": {"at": now - 3 * 86400, "summary": "z"}}
    claims = [{"at": morning + 100, "topic": "arm chip", "text": "I have a CPU on a motherboard"}, {"at": now - 2 * 86400, "topic": "neurons", "text": "old"}]
    out = debrief.build(now, lessons, claims, ["old one"], "3 right, 1 wrong so far")
    check("today's lessons are counted and named, yesterday's are not", "You learned 2 things today: fpgas, arm chip." in out and "old one" not in out.split("Tomorrow")[0], out)
    check("what you told me today, by topic", "You told me 1 thing about arm chip." in out, out)
    check("the quiz and tomorrow", "The quiz so far: 3 right, 1 wrong so far." in out and "Tomorrow:" in out and "go over old one" in out, out)
    check("nothing today: it says so instead of inventing a day", debrief.build(now, {}, [], []).startswith("I have nothing from today to sum up"), debrief.build(now, {}, [], []))


def b2_runtime():
    print("\n=== B2. By meaning, in the runtime ===")
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    st = rt._learn_store()
    st.items["use fpgas"] = {"summary": "An FPGA is a chip you can rewire in software.", "source": "the web", "at": rt.clock()}
    for said in ["wrap up my session", "give me a recap of today", "how did my study session go", "let's wrap up for the day"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is the debrief, no model", not used and bool(out) and "use fpgas" in out[-1] and "_jarvis_request" in took, f"model={used} took={took} said={(out[-1] if out else '')[:120]!r}")
    for said in ["what did you learn", "wrap the present in blue paper", "what did you do for me just now"]:
        took.clear()
        used, out = rt.say(said)
        reply = out[-1] if out else ""
        check(f"{said!r} is NOT the debrief", "You learned" not in reply and "nothing from today" not in reply, reply[:120])

if __name__ == "__main__":
    b1_unit()
    b2_runtime()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
