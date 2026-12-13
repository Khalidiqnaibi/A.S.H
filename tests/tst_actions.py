"""tst_actions.py -- JARVIS 13 and 14: ASH verifies its own steps and keeps one action ledger. A window switch is read back (the front window's process); a miss is retried the second way and the answer says
what happened; a second miss says so and is logged for the weekly report. "Undo that" reverses a volume step and a window switch; "what did you just do" reads the ledger. Fake executors only: nothing is pressed
or focused. Run:  PYTHONIOENCODING=utf-8 python tests/tst_actions.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import featurerig  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.daemon.devices.actledger import ActionLedger  # noqa: E402
from src.daemon.agenda.verify import Verifier  # noqa: E402

check = tw.check


def main():
    print("\n=== A1. Verifier ===")
    v = Verifier(clock=lambda: 5.0)
    o = v.run("x", [lambda: True], lambda: True)
    check("first way works: done", o.state == "done" and o.say("Done.") == "Done.")
    o = v.run("x", [lambda: True, lambda: True], iter([False, True]).__next__)
    check("first way did not take, second did: says it needed a second try", o.state == "second" and "second try" in o.say("Done."), o.say("Done."))
    o = v.run("bring X forward", [lambda: True, lambda: True], lambda: False)
    check("neither took: failed, logged", o.state == "failed" and "tried 2 ways" in o.say("") and len(v.failures()) == 1, o.say(""))
    check("cannot tell (check None): the executor's word is believed", v.run("x", [lambda: True], lambda: None).ok)
    print("\n=== A2. Ledger ===")
    t = [100.0]
    L = ActionLedger(clock=lambda: t[0])
    box = []
    L.record("volume", "turning the volume up", lambda: box.append("down"))
    L.push("opening Word", lambda: box.append("close"))
    check("kinds are known", [r[1] for r in L.recent(2)] == ["app", "volume"], str(L.recent(2)))
    t[0] = 400.0
    check("describe says what and how long ago", "opening Word (5 min ago)" in L.describe(2) and "undo that" in L.describe(2), L.describe(2))
    check("undo reverses the newest and marks it", "Undone: opening Word" in L.undo() and box == ["close"] and L.recent(1)[0][3] is True)
    print("\n=== A3. Through the real runtime ===")
    rt, took, f = featurerig.rig()
    rt.media.on_act = lambda label, fn: rt.undo.record("volume", label, fn)
    keys = []
    rt.media.ex.key = lambda k: (keys.append(k), True)[1]
    rt.say("turn it up")
    used, out = rt.say("undo that")
    check("undo reverses a volume step (the opposite key is pressed)", keys == ["volume_up", "volume_down"] and "Undone" in out[-1], f"{keys} {out[-1]}")
    d = rt.desktop
    d.on_act = lambda label, fn: rt.undo.push(label, fn)       # (the rig swaps the desktop in after the runtime wired its own)
    ex = d.ex
    state = {"fg": "chrome.exe", "calls": []}
    ex.procs = {"chrome.exe", "winword.exe"}
    ex.foreground = lambda: state["fg"]

    def focus(p):
        state["calls"].append(("focus", p))
        return True
    ex.focus = focus

    def alt(p):
        state["calls"].append(("alt", p))
        state["fg"] = p
        return True
    ex.focus_alt = alt
    used, out = rt.say("switch to word")
    check("a switch that did not take is retried the second way and says so", state["calls"] == [("focus", "winword.exe"), ("alt", "winword.exe")] and "second try" in out[-1], f"{state['calls']} {out[-1]}")
    used, out = rt.say("what did you just do")
    check("'what did you just do' reads the ledger, no model", not used and "switching to" in out[-1].lower() and "undo" in out[-1].lower(), f"{took} {out[-1]}")
    used, out = rt.say("undo that")
    check("undo goes back to the window that was in front", state["calls"][-1] == ("focus", "chrome.exe") and "Undone" in out[-1], f"{state['calls'][-1]} {out[-1]}")
    state["fg"] = "chrome.exe"
    ex.focus_alt = lambda p: (state["calls"].append(("alt", p)), True)[1]
    used, out = rt.say("switch to word")
    check("neither way took: says so, logs the failure", "still not in front" in out[-1] and len(d.verifier.failures()) == 1, out[-1])
    for said in ["what did you just say", "my brother did the dishes lately"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} is not a question about the ledger", "Lately I did" not in " ".join(out), str(out)[-100:])
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
