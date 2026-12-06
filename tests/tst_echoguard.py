"""tst_echoguard.py -- the guard against a model that copies what it was handed must not count the reply itself as handed. The brain puts the reply in
working memory ("ash: ...") before the reply reaches the guard; 6 Dec (live run) every chat reply was replaced with "I don't have a good answer to that one".
Run:  PYTHONIOENCODING=utf-8 python tests/tst_echoguard.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402

check = tw.check
REPLY = "You sound exhausted. It might be a good idea to rest for a bit and get some sleep before you carry on tonight."
BRIEF = "Yes -- remind me in ten minutes to call mom, set a timer for five minutes, wake me at seven, and tell me the weather."


def rig(reply, block):
    rt = tm.rig()

    class Memory:
        _last_context = {}

        def working_block(self):
            return block()

    rt.brain.memory = Memory()

    def think(query, image=None, context=""):
        r = tw.Resp(reply)
        r.pathway = type("P", (), {"value": "slow"})()
        return r
    rt.ash.think = think
    return rt


def main():
    print("\n=== G1. The reply in working memory is not something it was handed ===")
    rt = rig(REPLY, lambda: "user: i am so tired\nash: " + REPLY)
    used, said = rt.say("i am so tired")
    check("the model's answer is said", said and "exhausted" in said[-1] and "another way" not in said[-1], str(said))
    print("\n=== G2. A reply that copies the briefing is still caught ===")
    rt = rig(BRIEF, lambda: "retrieved: " + BRIEF)
    used, said = rt.say("hello there friend")
    check("a copy of what it was handed is replaced", said and "another way" in said[-1], str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
