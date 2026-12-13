"""tst_tail.py -- the answer's tail (tail.py): at most one more thing after an answer, by the engagement dial; a memory only when it is real; a liked kind offered more.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_tail.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.companion.tail import Tails  # noqa: E402

check = tw.check


def main():
    print("\n=== T1. The rules ===")
    t = [1000.0]
    tl = Tails(clock=lambda: t[0])
    mem = {"callback": lambda s: "We talked about raspberry pi on 3 December too." if s == "raspberry pi" else None}
    check("quiet: nothing", tl.pick("raspberry pi", "quiet", mem) is None)
    got = tl.pick("raspberry pi", "normal", mem)
    check("normal: the memory, said as it is", got == ("callback", "We talked about raspberry pi on 3 December too."), str(got))
    t[0] += 60
    check("normal: nothing without a memory", tl.pick("black holes", "normal", {}) is None)
    t[0] += 700
    check("the same subject is not tailed again within half an hour", tl.pick("raspberry pi", "chatty", mem) is None)
    got = tl.pick("black holes", "chatty", {})
    check("chatty with no memory: a curious question", got and got[0] == "curious" and "black holes" in got[1], str(got))
    t[0] += 30
    check("chatty: at most one every two minutes", tl.pick("quasars", "chatty", {}) is None)
    print("\n=== T2. A kind the person takes up is offered first ===")
    tl = Tails(clock=lambda: t[0])
    src = {"suggest": lambda s: f"Want me to look into {s} more?"}
    for subj in ("alpha", "bravo", "charlie"):
        t[0] += 200
        k, _ = tl.pick(subj, "chatty", src)
        if k == "suggest":
            tl.taken("suggest")
    t[0] += 200
    check("suggestions taken up come first", tl.pick("delta", "chatty", src)[0] == "suggest")
    print("\n=== T3. Through the runtime ===")
    import tst_modellast as tm
    rt = tm.rig()
    used, said = rt.say("what is a raspberry pi?")
    check("normal and no memory: the answer alone", said and said[-1].strip() == "MODEL", str(said))
    rt.say("ash, talk more")
    used, said = rt.say("how does a quantum computer work?")
    check("chatty: the answer and one more thing", said and said[-1].startswith("MODEL ") and "quantum computer" in said[-1], str(said))
    used, said = rt.say("which part of you answered that?")
    check("which part answered: the model, and how the line was read", said and said[-1].startswith("The language model answered") and "question" in said[-1], str(said))
    used, said = rt.say("open notepad")
    check("never after a command", not said or not any("?" in x and "notepad" in x.lower() and "MODEL" in x for x in said), str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
