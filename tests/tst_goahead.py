"""tst_goahead.py -- 'Go ahead.' with nothing waiting, and 'Try.' as a retry, by rule; never the model.
5 Dec 22:51: 'Go ahead.' was parked, replayed to an empty room and answered with CPU figures. 4 Dec 19:16: 'Try.' got a generic model answer.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_goahead.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    print("\n=== G1. Go ahead, with nothing waiting ===")
    rt = tm.rig()
    for t in ("Go ahead.", "Ash, go ahead", "okay do it", "proceed"):
        used, said = rt.say(t)
        check(f"{t!r}: asked what for, no model", not used and said and "with what" in said[-1], f"{used} {said}")
    print("\n=== G2. Go ahead, with something waiting: that still wins ===")
    rt = tm.rig()
    rt.say("shut down")
    used, said = rt.say("go ahead")
    check("a pending confirmation takes it", not used and said and "with what" not in said[-1], f"{used} {said}")
    print("\n=== G3. Try / retry ===")
    rt = tm.rig()
    used, said = rt.say("Try.")
    check("nothing to retry: said so, no model", not used and said and "Try what again" in said[-1], f"{used} {said}")
    rt = tm.rig()
    rt.say("shut down")
    rt._shutdown_asked = None
    used, said = rt.say("try again")
    check("something to retry: it is run again", not used and said and "Shut ASH down" in said[-1], f"{used} {said}")
    rt = tm.rig()
    rt.say("go ahead")
    used, said = rt.say("Try.")
    check("'go ahead' itself is not what is retried", not used and said and "Try what again" in said[-1], f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
