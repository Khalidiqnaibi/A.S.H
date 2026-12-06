"""tst_showself.py -- 'switch to Ash' / 'switch to yourself' / 'show yourself' bring ASH's own console forward (opened again if it was closed), checked before it is said.
4 Dec 20:27: 'Switch to Ash.' -> 'Switch to what?'; 'Switch to yourself.' -> the model. Fake executors only: nothing on this machine is touched.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_showself.py"""
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.ambient import AmbientRuntime  # noqa: E402

check = tw.check


def rig(found=True):
    rt = tm.rig()
    calls = {"focus": [], "open": 0}

    def focus_title(t):
        calls["focus"].append(t)
        return found
    rt.desktop = types.SimpleNamespace(ex=types.SimpleNamespace(focus_title=focus_title))

    def opener():
        calls["open"] += 1
        return "app"
    rt.console_opener = opener
    return rt, calls


def main():
    print("\n=== S1. What is asked ===")
    R = AmbientRuntime._SHOW_SELF
    for t in ("Switch to Ash.", "switch to yourself", "Ash, switch to your window", "show yourself", "bring up your console", "go back to ASH", "come back up"):
        check(f"{t!r} is this", bool(R.match(t)))
    for t in ("switch to chrome", "show me yourself in the mirror please now", "switch to ashes of creation", "open your mind"):
        check(f"{t!r} is not", not R.match(t))
    print("\n=== S2. Window found: brought forward, said after ===")
    rt, calls = rig(found=True)
    used, said = rt.say("Switch to Ash.")
    check("brought forward by its title, no model", not used and calls["focus"] == ["A.S.H"] and said and said[-1] == "Here I am.", f"{used} {calls} {said}")
    print("\n=== S3. Window closed: opened again ===")
    rt, calls = rig(found=False)
    used, said = rt.say("switch to yourself")
    check("opened again and said so", not used and calls["open"] == 1 and said and "opened it again" in said[-1], f"{used} {calls} {said}")
    rt, calls = rig(found=False)
    rt.console_opener = None
    used, said = rt.say("show yourself")
    check("no way to open it: said, not claimed", not used and said and "couldn't find my window" in said[-1], f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
