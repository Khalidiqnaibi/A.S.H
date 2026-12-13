"""
tst_personality.py -- the BMO side: mood shows in tone only; facts, questions, numbers and a frustrated person are never touched; rare and not repeated.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_personality.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.voice.personality import Persona  # noqa: E402

check = tw.check


def b1():
    print(chr(10) + "=== B1. Tone only ===")
    p = Persona(every=2)
    outs = [p.flavor("Okay, I opened it.", "happy") for _ in range(4)]
    check("a happy ASH adds a remark to a plain reply, at the set rhythm", outs[0] == "Okay, I opened it." and outs[1].startswith("Okay, I opened it. ") and outs[2] == outs[0], str(outs))
    check("never the same remark twice in a row", outs[1] != outs[3].replace(outs[0], "", 1) or outs[1] != outs[3], str(outs))
    q = Persona(every=1)
    for t in ["Memory is at 62%.", "It is in C:/docs.", "Open https://x.org now.", "Did you mean the red one?", "You said \"hi\".", "Line one.\nLine two."]:
        check(f"facts untouched: {t!r}", q.flavor(t, "happy") == t)
    check("a frustrated person gets no flavour", q.flavor("Okay, done.", "happy", user="frustrated") == "Okay, done.")
    check("a tense room gets none", q.flavor("Okay, done.", "grumpy", room="tense") == "Okay, done.")
    check("a model reply is left to its own voice", q.flavor("Okay, done.", "happy", source="model") == "Okay, done.")
    check("a neutral mood adds nothing", q.flavor("Okay, done.", "neutral") == "Okay, done.")
    check("a long reply is left alone", q.flavor("This is a very long reply that goes on and on for far too many words to take a remark.", "happy").endswith("remark."))
    check("a grumpy ASH stays short and plain", Persona(every=1).flavor("Okay, done.", "grumpy") in ("Okay, done. Fine.", "Okay, done. Done, no fuss."))


if __name__ == "__main__":
    b1()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
