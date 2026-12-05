"""tst_barestop.py -- a bare 'stop' that nothing else owns is answered by rule and says plainly there is nothing to stop.
Live run (real model): 'stop' -> 25-45 s -> 'Alright, I'll stop for now.' -- as if something had been stopped.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_barestop.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.ambient import AmbientRuntime  # noqa: E402

check = tw.check


def main():
    print("\n=== B1. What is a bare stop ===")
    R = AmbientRuntime._BARE_STOP
    for t in ("stop", "Stop.", "Ash, stop it", "okay stop that please", "stop now"):
        check(f"{t!r} is a bare stop", bool(R.match(t)))
    for t in ("stop the music", "stop listening", "don't stop", "what is a stop word", "stop talking about work", "bus stop"):
        check(f"{t!r} is not", not R.match(t))
    print("\n=== B2. In the runtime ===")
    rt = tm.rig()
    used, said = rt.say("stop")
    check("answered by rule, no model, and honest", not used and said and "nothing running" in said[-1], f"{used} {said}")
    used, said = rt.say("stop listening")
    check("'stop listening' is still the listening control's", not used and said and "nothing running" not in said[-1], f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
