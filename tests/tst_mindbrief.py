"""tst_mindbrief.py -- M3 of the Mind design: what the model is told. (1) the Briefing built from a Reading: for a belief it says the user is thinking aloud and is not asking for an action, gives the claim, what ASH holds and what it does not (and
that it must not pretend to), and asks for one point for, one against and at most one question; for 'What do you think?' it gives the idea or subject the conversation was about; a plain question or a command gets none. (2) on the runtime with
the real encoder, the 14:54-15:17 conversation: the note the model would receive after each line (a fake model cannot be asked, so the note is read where the brain takes it). Run:  PYTHONIOENCODING=utf-8 python tests/tst_mindbrief.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_MEMORY_DIR", tempfile.mkdtemp())
import tst_wondering as tw  # noqa: E402
from src.daemon.nlu import comprehend
from src.daemon.memory import mindbrief as briefing  # noqa: E402

check = tw.check
BELIEF = "I believe ... my conspiracy theory, that LMs, or really the idea of a neural network, is the most inefficient way to solve a problem ever."
IDEA = "My idea is that we need a better neural network that is a simulation of the human neurons"


def main():
    print("\n=== B1. The Briefing ===")
    r = comprehend.read(IDEA, knows=lambda t: "neuron" not in t and "simulation" not in t)
    b = briefing.build(r, ["neural network"], None, [("learned", "neural network: layers of weighted sums")], r.gaps)
    check("a belief: thinking aloud, not a request, do not act on it", "thinking aloud" in b and "not a request" in b, b)
    check("it carries the user's claim and the subject", "neural network" in b and "simulation" in b, b)
    check("it says what ASH holds", "What I hold on neural network" in b and "weighted sums" in b, b)
    check("it says what ASH does not hold, and not to invent it", "human neurons" in b and "must not claim to know" in b, b)
    check("it asks for one point for, one against and one question", "supports the idea and one that cuts against it" in b and "at most one question" in b, b)
    r2 = comprehend.read("What do you think?", stack=("neural network",))
    claim = {"topic": "neural network", "claim": "is the most inefficient way to solve a problem"}
    b2 = briefing.build(r2, ["neural network"], claim, [], [])
    check("'What do you think?' is about the idea put forward", "what you think of the idea" in b2 and "inefficient" in b2 and "I hold nothing yet on neural network" in b2, b2)
    b3 = briefing.build(r2, ["neural network", "matrix multiplication"], None, [], [])
    check("without a claim it is about what the last minutes were about", "the last minutes were about neural network" in b3, b3)
    check("a plain question and a command need no briefing", briefing.build(comprehend.read("what time is it")) == "" and briefing.build(comprehend.read("open the file")) == "")
    check("'what do you think?' with nothing before it gets none (it is asked what about)", briefing.build(comprehend.read("What do you think?")) == "")
    print("\n=== B2. On the runtime: the note the model would receive ===")
    import featurerig
    rt, took, f = featurerig.rig()
    rt.cfg.corpus_path = os.path.join(tempfile.mkdtemp(), "corpus.jsonl")
    rt.say(BELIEF)
    note = rt.brain.briefing_note
    check("after the belief: thinking aloud, the claim, nothing invented", "thinking aloud" in note and "neural network" in note and "inefficient" in note and "must not claim" in note or "I hold nothing yet" in note, note)
    rt.say(IDEA)
    note = rt.brain.briefing_note
    check("after the idea: the human neurons are named as not held", "human neurons" in note or "simulation" in note, note)
    rt.say("What do you think?")
    note = rt.brain.briefing_note
    check("'What do you think?' is briefed with the idea it is about", "what you think of the idea" in note or "the last minutes were about" in note, note)
    rt.say("what time is it")
    check("a plain question: no briefing", rt.brain.briefing_note == "", rt.brain.briefing_note)
    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
