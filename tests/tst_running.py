"""tst_running.py -- 3 Dec: the live copy ran 2 Dec's code and nothing said so, and 'diagnose my pc' was answered 'I can't give a diagnosis because I don't have access to your health data' by the model.
'what version are you' says the commit it is on and whether the checkout has moved since it started; 'diagnose my pc' is the machine's health (why is it slow), not medicine. Real encoder.
Run: PYTHONIOENCODING=utf-8 python tests/tst_running.py"""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.selfaware import selfmodel  # noqa: E402

check = tw.check


def main():
    a = selfmodel.running_line(None)
    check("it says the commit it is on", a.startswith("I'm on commit ") and "(" in a, a)
    b = selfmodel.running_line(time.time() - 86400 * 30)
    check("a process older than the files on disk says it is stale and to restart", "restart me to load it" in b, b)
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    for said in ["what version are you running", "which commit are you on", "are you up to date"]:
        took.clear()
        used, out = rt.say(said)
        check(f"{said!r} -> the commit, no model", not used and out and out[-1].startswith("I'm on commit "), f"model={used} took={took} {out[-1:]}")
    for said in ["diagnose my pc", "run a diagnosis on my computer"]:
        took.clear()
        used, out = rt.say(said)
        r = out[-1] if out else ""
        check(f"{said!r} is the machine, not medicine", "health data" not in r and "licensed" not in r and "diagnosis because" not in r, f"model={used} took={took} {r[:120]!r}")
    for said in ["can you diagnose a cough", "diagnose my rash"]:
        used, out = rt.say(said)
        check(f"{said!r} is not taken as a machine check", not any("memory" in o.lower() and "cpu" in o.lower() for o in out[-1:]), str(out[-1:]))
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
