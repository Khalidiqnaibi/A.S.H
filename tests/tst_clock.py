"""tst_clock.py -- 'what year is it' and typos of the date and time questions are answered from the clock, by rule.
Live run (real model): 'what year is it' -> a false 'I haven't actually done that -- I can't send messages...'; 'whats teh date' -> 'I don't know that one.'
Run:  PYTHONIOENCODING=utf-8 python tests/tst_clock.py"""
import datetime
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check


def main():
    rt = tm.rig()
    t = datetime.datetime.fromtimestamp(rt.clock())
    print("\n=== T1. Year, and typos ===")
    for said, want in (("what year is it", str(t.year)), ("What's the year?", str(t.year)), ("which year", str(t.year)), ("Ash, what year is it now", str(t.year)),
                       ("whats teh date", t.strftime("%B")), ("wat tiem is it", ":"), ("what's the dat", t.strftime("%B")), ("tell me the year", str(t.year))):
        used, said_ = rt.say(said)
        check(f"{said!r} -> from the clock, no model", not used and said_ and want in said_[-1], f"{used} {said_}")
    print("\n=== T2. Not these ===")
    for said in ("what year did world war two end", "what is the time complexity of quicksort", "what is the day of the dead", "what year was I born"):
        used, said_ = rt.say(said)
        check(f"{said!r} is left alone", not (said_ and said_[-1].startswith("It's ") and str(t.year) in said_[-1]), f"{used} {said_}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
