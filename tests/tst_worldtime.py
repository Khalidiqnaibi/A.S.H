"""tst_worldtime.py -- "what time is it in Tokyo?" from the clock and the zone table, and "and in London?" carries the last question (156 in ideas-2026-12-06-more.md).
Run:  PYTHONIOENCODING=utf-8 python tests/tst_worldtime.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.nlu import followup  # noqa: E402

check = tw.check


def main():
    c = followup.carry
    check("a place added", c("what time is it", "and in Tokyo?") == "what time is it in Tokyo?", str(c("what time is it", "and in Tokyo?")))
    check("the same preposition replaced", c("what time is it in London?", "what about in Dubai") == "what time is it in Dubai?")
    check("until replaced", c("how many days until Christmas", "and until new year") == "how many days until new year?")
    check("a time word replaced", c("what's the weather today", "and tomorrow?") == "what's the weather tomorrow?")
    check("not that shape: None", c("what time is it", "and then I left") is None and c("", "and in Tokyo") is None)
    rt = tm.rig()
    used, said = rt.say("what time is it in Tokyo")
    check("by rule, with the difference", not used and said and " in Tokyo -- " in said[-1] and "ahead of you" in said[-1], f"{used} {said}")
    used, said = rt.say("and in London?")
    check("'and in London?' carries the question", not used and said and " in London -- " in said[-1], f"{used} {said}")
    used, said = rt.say("what time is it in Narnia")
    check("an unknown place is said, not guessed", said and "don't know the time zone" in said[-1], str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
