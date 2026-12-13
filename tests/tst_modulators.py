"""tst_modulators.py -- curiosity, arousal and patience change behaviour (userstate.modulators), and sleep consolidates episodes into interests (memrecall.consolidate).
Run:  PYTHONIOENCODING=utf-8 python tests/tst_modulators.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.companion.userstate import UserState  # noqa: E402
from src.daemon.memory.memrecall import Episodes  # noqa: E402

check = tw.check


def main():
    print("\n=== N1. Modulators ===")
    t = [1000.0]
    s = UserState(clock=lambda: t[0])
    check("calm at first", s.modulators()["arousal"] <= 0.5 and s.modulators()["patience"] == 1.0)
    for line in ("open chrome", "next tab", "close it", "scroll"):
        s.heard(line)
        t[0] += 8
    check("quick short lines: high arousal", s.modulators()["arousal"] >= 0.8, str(s.modulators()))
    t[0] += 600
    check("it calms down", s.modulators()["arousal"] <= 0.5)
    s.outcome(True)
    s.outcome(True)
    check("two misses in a row: low patience", s.modulators()["patience"] < 0.5)
    s.outcome(False)
    check("a good turn restores it", s.modulators()["patience"] == 1.0)
    print("\n=== N2. Busy: no tail ===")
    import tst_modellast as tm
    rt = tm.rig()
    rt.say("ash, talk more")
    for line in ("open chrome", "next tab", "close it"):
        rt.say(line)
    used, said = rt.say("how does a quantum computer work?")
    check("arousal high: the answer alone", said and said[-1].strip() == "MODEL", str(said))
    print("=== N2b. Busy: the answer is cut to two sentences; doing it yourself counts as a miss ===")
    rt2 = tm.rig()
    for line in ("open chrome", "next tab", "close it"):
        rt2.say(line)
    check("a long answer is cut", rt2._clip_busy("One. Two. Three. Four.") == "One. Two.")
    check("a short one is left", rt2._clip_busy("One. Two.") == "One. Two.")
    rt3 = tm.rig()
    rt3.say("what do you remember about quasars")
    rt3.say("never mind, I'll do it myself")
    check("doing it yourself scores the last handler", any(n == 1 for (k, r), n in (getattr(rt3, "_rewards", {}) or {}).items()), str(getattr(rt3, "_rewards", {})))

    print("\n=== N3. Sleep consolidates episodes ===")
    t = [1_700_000_000.0]
    eps = Episodes(None, clock=lambda: t[0])
    eps.add("tell me about raspberry pi", topic="raspberry pi")
    eps.add("one-off thing", topic="quasars")
    t[0] += 86400
    eps.add("raspberry pi camera again", topic="raspberry pi")
    t[0] += 40 * 86400
    r = eps.consolidate()
    check("a subject on two days is an interest", eps.interests == ["raspberry pi"], str(eps.interests))
    check("an old one-off is let go, the interest is kept", [e["topic"] for e in eps.items] == ["raspberry pi", "raspberry pi"] and r["dropped"] == 1, str(r))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
