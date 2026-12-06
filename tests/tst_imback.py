"""tst_imback.py -- "I'm back" gets one welcome, by rule: a welcome that was waiting is said in answer and not again.
Before: the model answered "I'm back", then the welcome-back moment came as well.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_imback.py"""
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


def main():
    print("\n=== B1. What is asked ===")
    R = AmbientRuntime._IM_BACK
    for t in ("I'm back", "Ash, I'm back.", "hey I'm back now", "im home", "I am back"):
        check(f"{t!r}", bool(R.match(t)))
    for t in ("I'm back at work tomorrow", "back up my files", "my back hurts"):
        check(f"{t!r} is not", not R.match(t))
    print("\n=== B2. A welcome was waiting: said now, once ===")
    rt = tm.rig()
    rt.dwell = types.SimpleNamespace(welcome_back=lambda b: "Welcome back. You were away about 40 minutes.")
    rt._welcome_due = types.SimpleNamespace(since=rt.clock() - 2400, at=rt.clock(), away_s=2400.0)
    used, said = rt.say("I'm back")
    check("the welcome, with how long, no model", not used and said and said[-1].startswith("Welcome back. You were away about 40 minutes"), f"{used} {said}")
    check("and it is not waiting to be said again", rt._welcome_due is None)
    print("\n=== B3. Nothing waiting: a short welcome ===")
    rt = tm.rig()
    used, said = rt.say("I'm back")
    check("'Welcome back.', no model", not used and said and said[-1] == "Welcome back.", f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
