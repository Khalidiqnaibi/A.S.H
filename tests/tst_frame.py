"""
tst_frame.py -- the frame of a line: what it asks ASH to do, what that needs, what is missing right now (an honest line instead of a guess). Then in the runtime.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_frame.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import frame as fr  # noqa: E402
from src.daemon.nlu.classified_input import ClassifiedInput  # noqa: E402

check = tw.check
said = ClassifiedInput("said_to_ash", "console", "", True, "answer")


def f1_needs():
    print(chr(10) + "=== F1. What a line needs, and what is missing ===")
    f = fr.build(said, "command", "read my screen and tell me what tab is open", {"memory"})
    check("a screen request needs the screen", "screen" in f.needs)
    check("with the screen unavailable it is missing and ASH says so", f.missing == ["screen"] and f.line() == "I can't see your screen right now.", f.line())
    check("with the screen available nothing is missing", fr.build(said, "command", "what is on my screen", {"screen"}).line() == "")
    f = fr.build(said, "command", "google the latest news then press enter", {"web"})
    check("web is had, the keyboard is not", f.needs == ["web", "keyboard"] and f.missing == ["keyboard"], str(f.needs) + str(f.missing))
    check("plain talk needs nothing", fr.build(said, "chatter", "how was your day", set()).needs == [])
    check("a risky ask is marked", fr.build(said, "command", "delete my downloads folder", {"files"}).risky)
    check("side talk is never framed as a request", fr.build(ClassifiedInput("side_talk", "mic"), "statement", "open the screen", set()).needs == [])
    check("the trace says it", "missing screen" in fr.build(said, "command", "my screen", set()).trace())


def f2_runtime():
    print(chr(10) + "=== F2. In the runtime ===")
    import tst_modellast as tm
    rt = tm.rig()
    rt.say("what is on my screen right now", source="console")
    f = getattr(rt, "_frame", None)
    check("the frame of the last line is kept", f is not None and "screen" in f.needs, str(f and f.trace()))


if __name__ == "__main__":
    f1_needs()
    f2_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
