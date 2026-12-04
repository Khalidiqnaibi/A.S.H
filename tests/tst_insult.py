"""
tst_insult.py -- a line that is only an insult is taken plainly (it was an empty reply on 3 Dec); and the other replay gaps: 'what concepts do you understand' and the video-transcript questions are answered for real.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_insult.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402

check = tw.check


def i1():
    print(chr(10) + "=== I1. Replay gaps ===")
    import tst_modellast as tm
    rt = tm.rig()
    for t in ["dumbass", "you stupid bot", "useless", "you are so dumb"]:
        used, out = rt.say(t, source="console")
        check(f"{t!r} gets a plain answer, not silence and not the model", bool(out and out[-1]) and not used and "missed" in out[-1], str(out[-1:]))
    used, out = rt.say("dumbass, open the pod bay doors", source="console")
    check("an insult with a request in it is not swallowed by this rule", not (out and "that last one missed" in out[-1]), str(out[-1:]))
    used, out = rt.say("cant you transcript the video and learn on what the youtube contetents are", source="console")
    check("the video question is answered for real", out and "video link" in out[-1], str(out[-1:]))
    used, out = rt.say("what concepts do you understand", source="console")
    check("the concept question is not the canned teach text", out and "from Google" not in out[-1], str(out[-1:]))


if __name__ == "__main__":
    i1()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
