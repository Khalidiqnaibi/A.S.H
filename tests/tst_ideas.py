"""tst_ideas.py -- "what's the last idea I talked to you about?" / "what ideas have I told you?": from what ASH holds, newest first. 2 Dec 22:37: to the model.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_ideas.py"""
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
    used, said = rt.say("whats the last idea i talked to you about")
    check("nothing yet: said so, no model", not used and said and "haven't told me an idea" in said[-1], f"{used} {said}")
    rt._said_log = ["I think we could build a robot arm out of old servos and an arduino", "what time is it", "I'm trying to make a project out of the broken phones motherboard"]
    used, said = rt.say("whats the last idea i talked to you about")
    check("the last one", not used and said and "broken phones motherboard" in said[-1] and "robot arm" not in said[-1], f"{said}")
    used, said = rt.say("what ideas have I told you")
    check("all of them, newest first, not the questions", not used and said and said[-1].index("motherboard") < said[-1].index("robot arm") and "what time" not in said[-1], f"{said}")
    used, said = rt.say("what is the best idea for a party")
    check("'the best idea for a party' is not it", not (said and "Your ideas" in said[-1]), str(said))
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
