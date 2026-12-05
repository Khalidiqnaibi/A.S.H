"""tst_resumelisten.py -- 'resume listening' with privacy not on is the microphone's pair of 'pause listening', not a music key and not the model.
Live run (real model): 'resume listening' -> "I'm ready to resume listening." with nothing switched on.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_resumelisten.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    print("\n=== R1. Privacy not on ===")
    rt = tm.rig()
    used, said = rt.say("resume listening")
    check("not the model, and it says what happened to the microphone", not used and said and "microphone" in said[-1].lower(), f"{used} {said}")
    used, said = rt.say("Ash, resume listening please")
    check("with a polite word too", not used and said and "microphone" in said[-1].lower(), f"{used} {said}")
    print("\n=== R2. Privacy on: resume lifts it, as before ===")
    rt = tm.rig()
    rt.privacy.pause() if hasattr(rt.privacy, "pause") else setattr(rt.privacy, "paused", True)
    used, said = rt.say("resume listening")
    check("privacy mode comes off", not used and said and "Privacy mode off" in said[-1], f"{used} {said}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
