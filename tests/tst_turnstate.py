"""tst_turnstate.py -- working memory and the turn's situation (turnstate.py): slots fade, "it" is resolved against a fresh topic and nothing else.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_turnstate.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu.turnstate import WorkingMemory, resolve  # noqa: E402

check = tw.check


def main():
    print("\n=== S1. Slots fade ===")
    t = [1000.0]
    wm = WorkingMemory(clock=lambda: t[0])
    wm.put("topic", "raspberry pi")
    check("held while fresh", wm.get("topic") == "raspberry pi")
    t[0] += 400
    check("gone once faded", wm.get("topic") is None)
    print("\n=== S2. 'it' points to the topic ===")
    wm.put("topic", "raspberry pi")
    cases = [("how does it work?", "how does raspberry pi work?"), ("Ash, what is it used for?", "Ash, what is raspberry pi used for?"),
             ("tell me more about it", "tell me more about raspberry pi"), ("why is that so slow?", "why is raspberry pi so slow?"),
             ("it's fine", None), ("is it raining?", None), ("how does the kernel scheduler handle it?", None), ("open notepad", None), ("what time is it?", None)]
    for said, want in cases:
        got = resolve(said, wm)
        check(f"{said!r} -> {want!r}", got == want, str(got))
    t[0] += 400
    check("nothing fresh: left alone", resolve("how does it work?", wm) is None)
    print("\n=== S3. Through the runtime ===")
    import tst_modellast as tm
    rt = tm.rig()
    rt.say("what is a raspberry pi?")
    rt.say("how does it work?")
    check("the model is asked about the subject, not 'it'", rt.calls and "raspberry pi" in rt.calls[-1].lower(), str(rt.calls[-2:]))
    check("the moment is built for the turn, with working memory in it", getattr(rt, "moment", None) is not None and dict(rt.moment.turn.held).get("topic"), str(getattr(rt, "moment", None)))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
