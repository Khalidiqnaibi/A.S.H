"""tst_selfreport.py -- "how did you do today?": how many lines ASH answered by its own rules and how many it handed to the model, and how many it corrected; counted, not guessed.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_selfreport.py"""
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
    used, said = rt.say("how did you do today?")
    check("nothing yet: said so, no model", not used and said and "haven't answered anything" in said[-1], f"{used} {said}")
    rt.response_sink("It's 2026.", {"addressed": True, "pathway": "wonder", "source": "console"})
    rt.response_sink("Paris is the capital of France.", {"addressed": True, "pathway": "slow", "source": "console"})
    rt.response_sink("Beep boop, thinking.", {"addressed": True, "pathway": "cue", "outcome": "thinking_cue", "source": "cue"})
    rt.response_sink("I noticed you switched windows.", {"addressed": False, "pathway": "watch", "source": "watch"})
    used, said = rt.say("how did you do today?")
    check("counts what was answered, by rule and by the model; cues and unprompted lines are not answers (the first report was one, by rule)", not used and said and "3 lines: 2 by my own rules" in said[-1] and "1 with the language model" in said[-1], f"{said[-1:]}")
    used, said = rt.say("how many of my questions went to the model today")
    check("another way to ask", not used and said and "with the language model" in said[-1], f"{said[-1:]}")
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
