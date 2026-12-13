"""tst_plainq.py -- a question in a polite wrapper is asked plainly before any rule sees it: "can you tell me what time it is" -> "what time is it" (152 in
ideas-2026-12-06-more.md). 6 Dec probe: these went to the model, or "do you know ..." was read as a question about what ASH can do.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_plainq.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_modellast as tm  # noqa: E402
from src.daemon.nlu.commands import plain_question  # noqa: E402

check = tw.check


def main():
    print("\n=== Q1. The rewrite ===")
    for said, want in (("can you tell me what time it is", "what time is it"), ("do you know what the date is", "what is the date"),
                       ("would you mind telling me what year it is", "what year is it"), ("I was wondering what day it is", "what day is it"),
                       ("could you tell me how much memory I am using", "how much memory am I using"), ("do you know where my keys are", "where are my keys"),
                       ("Ash, tell me what time it is please", "what time is it")):
        check(f"{said!r} -> {want!r}", plain_question(said) == want, repr(plain_question(said)))
    for said in ("tell me what you think", "tell me a joke", "can you tell me about postgres", "how are you", "what time is it", "do you know anything about cars"):
        check(f"{said!r} is left as it is", plain_question(said) == "", repr(plain_question(said)))

    print("\n=== Q2. In the runtime ===")
    rt = tm.rig()
    used, said = rt.say("would you mind telling me what year it is")
    check("answered by the plain question's rule, no model", not used and said and said[-1] == "It's 2026." or (said and "It's 20" in said[-1] and not used), f"{used} {said}")
    from src.senses.base import Modality, SensorEvent
    ev = SensorEvent(source="console", modality=Modality.TEXT, text="can you tell me what time it is", addressed=True)
    rt._plain_question(ev)
    check("the words as said are kept", ev.text == "what time is it" and ev.meta.get("heard_as") == "can you tell me what time it is", f"{ev.text} {ev.meta}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
