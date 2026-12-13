"""tst_sayagain.py -- "what?" / "huh?" / "come again?" right after ASH spoke: its last line again, by rule. 3 Dec 11:20, 11:22, 12:07: "what?" went to the model.
Also "how so" as "why" (3 Dec 11:56) and "shut down .. i need to fix ..." as a shutdown with a reason (3 Dec 12:44).
Run:  PYTHONIOENCODING=utf-8 python tests/tst_sayagain.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.selfaware import explain
from src.daemon.voice import voicectl  # noqa: E402

check = tw.check


def main():
    rt = tm.rig()
    rt.say("set a timer for 5 minutes")
    for q in ("what?", "what ?", "huh", "come again?", "sorry?"):
        used, said = rt.say(q)
        check(f"{q!r} right after: the last line again, no model", not used and said and said[-1] == "I said: Okay, a 5-minute timer, starting now.", f"{used} {said}")
    rt2 = tm.rig()
    used, said = rt2.say("what?")
    check("nothing said yet: not taken by this rule", not (said and said[-1].startswith("I said:")), str(said))
    for q in ("what is that", "what time is it"):
        u, s = rt.say(q)
        check(f"{q!r} is not a 'say again'", not (s and s[-1].startswith("I said: Okay, a 5-minute")), str(s))
    check("'how so' asks why", explain.asked_why("how so") and explain.asked_why("why is that?"))
    check("'shut down .. i need to fix alot about you still' is a shutdown with a reason", getattr(voicectl.parse("shut down .. i need to fix alot about you still"), "name", "") == "shutdown")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
