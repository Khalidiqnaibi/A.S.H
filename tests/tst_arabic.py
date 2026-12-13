# -*- coding: utf-8 -*-
"""
tst_arabic.py -- C2b: mixed Arabic and English. An Arabic yes or no answers the confirmation questions; the recogniser is leaned towards yalla, inshallah, habibi ... only when asked (arabic_hints).

Run:  PYTHONIOENCODING=utf-8 python tests/tst_arabic.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.devices import arabic
from src.daemon.nlu import yesno  # noqa: E402

check = tw.check


def a1_words():
    print(chr(10) + "=== A1. Yes and no ===")
    for t in ["اه", "ايوه", "تمام", "يلا", "aywa", "yalla"]:
        check(f"a yes: {t!r}", yesno.is_yes(t), t.encode("unicode_escape").decode())
    for t in ["لا", "لأ", "لا شكراً"]:
        check(f"a no: {t!r}", yesno.is_no(t) and not yesno.is_yes(t), t.encode("unicode_escape").decode())
    check("'yes' and 'no' in English still are", yesno.is_yes("yes") and yesno.is_no("no") and not yesno.is_yes("hello") and not yesno.is_no("hello"))
    check("a plain English 'ah' is not a yes", not yesno.is_yes("ah interesting"))
    check("anything else is returned unchanged", arabic.yes_no("open Chrome") == "open Chrome" and arabic.yes_no("") == "")


def a2_hints():
    print(chr(10) + "=== A2. The recogniser's hint ===")
    h = arabic.hints(3)
    check("Latin and Arabic script, most common first", h[:2] == ["yalla", "يلا"] and len(h) == 6, str(h))
    rt = te.rig()
    check("off by default: not in the vocabulary", "yalla" not in rt.vocab_hint())
    rt2 = te.rig(arabic_hints=True)
    v = rt2.vocab_hint()
    check("on: in the vocabulary, in both scripts", "yalla" in v and "يلا" in v, str(v[:12]))


if __name__ == "__main__":
    a1_words()
    a2_hints()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
