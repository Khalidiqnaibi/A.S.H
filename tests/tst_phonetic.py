"""
tst_phonetic.py -- how a word sounds, so a misheard name still finds what was meant.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_phonetic.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import phonetic as ph  # noqa: E402

check = tw.check


def p1():
    print("\n=== P1. Sounds like ===")
    for a, b in (("obra", "opera"), ("cloud", "claude"), ("calude", "claude"), ("chorme", "chrome"), ("spotifi", "spotify")):
        check(f"{a!r} sounds like {b!r}", ph.sounds_like(a, b), f"{ph.skeleton(a)} {ph.skeleton(b)}")
    for a, b in (("open", "discord"), ("door", "opera"), ("cat", "chrome"), ("zip", "zoom")):
        check(f"{a!r} does not sound like {b!r}", not ph.sounds_like(a, b))
    check("repeats collapse and the skeleton drops vowels", ph.skeleton("bookkeeper") == ph.skeleton("pokeper") and ph.skeleton("Claude") == "slt")
    names = ["Claude", "Discord", "Opera Browser"]
    check("the one name that sounds like it, by any of its words", ph.nearest("cloud", names) == "Claude" and ph.nearest("obra", names) == "Opera Browser")
    check("two that fit: none (never a guess between two)", ph.nearest("cloud", ["Claude", "Clod"]) is None)
    check("none that fit: none", ph.nearest("zxqv", names) is None)


if __name__ == "__main__":
    p1()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
