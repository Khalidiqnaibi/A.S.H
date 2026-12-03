"""tst_opinion.py -- found on the first live run of the Mind work (2 Dec): 'What do you think about my idea and my conspiracy theory?' was read back as a memory lookup ('About my idea...: what you told me -- your own sentence')
by the loose pass and the know-about rule, instead of being a view asked for. An opinion or a belief is never repaired into a command; the model gets it (with what is held as a note). 'What do you remember about ...'
is still a lookup, and 'Why?' after a memory answer is explained as one. Real encoder.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_opinion.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
import tst_realclassifier as trc  # noqa: E402

check = tw.check
BELIEF = "I believe, and this is my conspiracy theory, that LMs, or really the idea of a neural network, is the most inefficient way to solve a problem ever."


def main():
    rt, took = trc.rig_with_encoder()
    rt.say(BELIEF)
    for q in ["What do you think about my idea and my conspiracy theory?", "What do you think about my conspiracy theory about the neural networks?", "What do you think?"]:
        took.clear()
        used, out = rt.say(q)
        check(f"{q!r} goes to the model, not to a memory lookup", used and "_know_about_request" not in took and "_notes_request" not in took and "_memdesk_request" not in took, f"model={used} took={took} {out[-1:]}")
    took.clear()
    used, out = rt.say("What do you remember about my conspiracy theory about the neural network?")
    check("'what do you remember about ...' is still a lookup", not used and "_memdesk_request" in took and "You believe" in out[-1], f"{took} {out[-1:]}")
    used, out = rt.say("Why?")
    check("'Why?' after a memory answer says where it came from", not used and "from my own memory" in out[-1], str(out[-1:]))
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
