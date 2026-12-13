"""
tst_routing.py -- M6: routing by what the line IS, decided by evidence (routing.py): the acts the rules answer reliably, the acts that mostly go to the model (and so are always briefed from the mind), the corpus recording each line's act.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_routing.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.nlu import routing, comprehend
from src.daemon.memory import mindbrief  # noqa: E402
from src.daemon.nlu.corpus import Corpus  # noqa: E402

check = tw.check


def r1_evidence():
    print("\n=== R1. The numbers decide ===")
    rows = [{"via": "rule", "act": "command", "n": 25}, {"via": "model", "act": "command", "n": 1}, {"via": "model", "act": "opinion", "n": 9}, {"via": "rule", "act": "opinion", "n": 1},
            {"via": "model", "act": "question", "n": 4}, {"via": "rule", "act": "question", "n": 6}, {"via": "model", "act": "", "n": 50}]
    check("commands earn the front: 26 lines, 96% by a rule", routing.rule_acts(rows) == ["command"], str(routing.rule_acts(rows)))
    check("opinions mostly go to the model (10 lines, 90%): always briefed; questions (60/40 the other way) are not", routing.model_acts(rows) == ["opinion"], str(routing.model_acts(rows)))
    check("too few lines is no evidence", routing.rule_acts([{"via": "rule", "act": "command", "n": 5}]) == [] and routing.model_acts([{"via": "model", "act": "x", "n": 3}]) == [])
    c = Corpus(None)
    c.add("how to use them", "model", act="question")
    c.add("how to use them", "model")
    check("the corpus keeps the act of a line and does not lose it on a repeat", c.rows()[0].get("act") == "question" and c.rows()[0]["n"] == 2, str(c.rows()))


def r2_plain_briefing():
    print("\n=== R2. A plain question to the model is briefed too ===")
    rd = comprehend.read("how do I use a motherboard as a circuit", addressed=True, stack=["arm chip"])
    note = mindbrief.build_plain(rd, ["arm chip"], [("what you told me", "I have a CPU on the working motherboard")], ["motherboard"])
    check("the subject, what is held, what is not, and not to invent", "about" in note and "What I hold" in note and "What I do not hold: motherboard" in note and "invent" in note, note)
    check("nothing held: it is told to say so", "I hold nothing yet on" in mindbrief.build_plain(rd, [], [], []))
    check("no subject: no briefing", mindbrief.build_plain(comprehend.read("hmm", addressed=True), [], [], []) == "")
    rt = te.rig()
    rt.corpus._rows.clear()
    for i in range(12):
        rt.corpus.add("what is the thing number %d about it all" % i, "model", act="question")
    rt._model_acts_cache = None
    check("the runtime asks the corpus which acts to brief", "question" in rt._model_acts(rt.clock()), str(rt._model_acts(rt.clock())))


if __name__ == "__main__":
    r1_evidence()
    r2_plain_briefing()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
