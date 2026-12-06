"""tst_toldyou.py -- 'what do you remember about what I told you?' reads back what was said, and a recall never quotes the question itself.
5 Dec 23:00: 'You haven't told me anything about what you told you.'  23:02: 'From what you've said before: “What do you remember about phone motherboard?”'.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_toldyou.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.ambient import AmbientRuntime  # noqa: E402

check = tw.check


def main():
    print("\n=== T1. What is asked ===")
    Q = AmbientRuntime._TOLD_YOU
    for t in ("Ash, what do you remember about what I told you?", "what do you remember about everything I said", "what did I tell you", "what did I tell you earlier?",
              "what have I told you so far"):
        check(f"{t!r} reads back", bool(Q.match(t)))
    for t in ("what do you remember about phone motherboard", "what did I tell you about my brother", "what do you remember"):
        check(f"{t!r} is not this", not Q.match(t))

    print("\n=== T2. Read back from what was said ===")
    rt = tm.rig()
    rt._said_log = ["I'm trying to make a project out of the broken phones motherboard.", "Okay.", "I told you something about ARM CPUs and the board."]
    used, said = rt.say("Ash, what do you remember about what I told you?")
    check("the real things, no scrambled pronouns, no model", not used and said and "motherboard" in said[-1] and "ARM CPUs" in said[-1] and "you told you" not in said[-1], f"{used} {said}")
    check("a fragment ('Okay.') is not read back", "Okay" not in said[-1], str(said))
    rt = tm.rig()
    rt._said_log = []
    used, said = rt.say("what did I tell you?")
    check("nothing said: it says so", not used and said and "haven't told me anything" in said[-1], f"{used} {said}")

    print("\n=== T3. A recall never quotes the question itself ===")
    rt = tm.rig()
    rt._said_log = ["What do you remember about phone motherboard?"]
    used, said = rt.say("What do you remember about phone motherboard?")
    check("the question is not the evidence", not said or "From what you've said before" not in said[-1], str(said))
    rt = tm.rig()
    rt._said_log = ["I'm making a project out of a broken phone motherboard.", "What do you remember about phone motherboard?"]
    used, said = rt.say("What do you remember about phone motherboard?")
    check("what was really said is", said and "project out of a broken phone motherboard" in said[-1] and "What do you remember" not in said[-1], str(said))

    print("\n=== T4. 'I told you something about ARM CBUs.' (5 Dec 23:00: ignored) ===")
    rt = tm.rig()
    rt._said_log = ["I'm trying to make a project out of the broken phones motherboard with ARM CPUs."]
    used, said = rt.say("I told you something about ARM CBUs.")
    check("found in what was said, though the recogniser heard CBUs", not used and said and "ARM CPUs" in said[-1], f"{used} {said}")
    used, said = rt.say("I told you about my sister")
    check("nothing found: said so, and asked to be told again", not used and said and "can't find" in said[-1], f"{said}")
    from src.senses import address
    c = address.Conversation()
    c.note_ash_spoke(1000.0, asked=False)
    check("and it is heard as said to ASH while the exchange is warm", address.score("I told you something about ARM CBUs.", 1018.0, convo=c).confidence >= address.LIKELY_AT)

    print("\n=== 'What was the last thing I asked you?' (6 Dec probe: to the model) ===")
    rt = tm.rig()
    rt.say("remind me to call mom in 10 minutes")
    used, said = rt.say("what was the last thing i asked you")
    check("the last line said to ASH, by rule", not used and said and said[-1] == "The last thing you asked me was “remind me to call mom in 10 minutes”.", f"{used} {said}")
    used, said = rt.say("what did I just ask you")
    check("questions about what was said are never what was said", said and "remind me to call mom" in said[-1], str(said))
    used, said = rt.say("what did i say")
    check("and they are not read back among the last things told", said and "last thing i asked" not in said[-1] and "just ask you" not in said[-1], str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
