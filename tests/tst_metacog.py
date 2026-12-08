"""tst_metacog.py -- 'how sure are you?' from how the last answer was made, 'where was I?' from the episodes, and the check on anything said unasked.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_metacog.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402

check = tw.check


def main():
    import tst_modellast as tm
    print("\n=== C1. How sure ===")
    rt = tm.rig()
    rt.say("what is a quasar?")
    used, said = rt.say("how sure are you?")
    check("a model answer with nothing held: not very", not used and said and said[-1].startswith("Not very"), str(said))
    rt.say("what do you remember about quasars")
    used, said = rt.say("are you sure?")
    check("a rule answer: sure, and which rule", said and said[-1].startswith("Sure") and "rule" in said[-1], str(said))
    print("\n=== C2. Where was I ===")
    rt = tm.rig()
    rt.say("I'm debugging the parser in my compiler project")
    rt.clock[0] if hasattr(rt, "clock") and isinstance(rt.clock, list) else None
    rt._episode_store().items[-1]["at"] -= 3600                  # an hour ago, then a break
    used, said = rt.say("where was I?")
    check("before the break: what was said", not used and said and "debugging the parser" in said[-1], str(said))
    print("\n=== C3. Nothing said unasked twice ===")
    now = rt.clock()
    check("the first time it may be said", rt._may_volunteer("Want a riddle?", now))
    check("not again within six hours", not rt._may_volunteer("Want a riddle?", now + 600))
    check("but later it may", rt._may_volunteer("Want a riddle?", now + 7 * 3600))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
