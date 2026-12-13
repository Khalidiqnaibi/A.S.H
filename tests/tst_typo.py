"""tst_typo.py -- a word one slip away from an ordinary word is a typing slip, not a concept to look up (3 Dec: 'give me an exaple' went to the web). Real encoder for the runtime part.
Run: PYTHONIOENCODING=utf-8 python tests/tst_typo.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import typo  # noqa: E402
from src.daemon.nlu.commands import english_words  # noqa: E402

check = tw.check


def main():
    w = english_words()
    for s in ["exaple", "examlple", "untill", "transcripe", "definately"]:
        check(f"{s!r} is a slip of an ordinary word", typo.near_word(s, w))
    for s in ["iwr", "arm", "pushdown", "arduino", "neuromorphic", "xyzzyq"]:
        check(f"{s!r} is not forgiven (short or really unknown)", not typo.near_word(s, w))
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    calls = []
    orig = rt._learn_fetch
    rt._learn_fetch = lambda: (calls.append(1) or orig())
    for said in ["give me an exaple", "give me an examlple"]:
        calls.clear()
        used, out = rt.say(said)
        check(f"{said!r} is not looked up on the web", not calls and not any("looking it up" in o for o in out[-2:]), f"{out[-2:]} calls={calls}")
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
