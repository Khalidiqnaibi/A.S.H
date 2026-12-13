"""
tst_mindlink.py -- M7: lessons and claims are joined into the relationship graph as subjects; a subject ASH holds nothing on is OFFERED (never looked up by itself for a belief); a yes learns it.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_mindlink.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
import tst_effects as te  # noqa: E402
from src.daemon.memory import mindlink  # noqa: E402
from src.daemon.memory.graphstore import GraphStore  # noqa: E402

check = tw.check


def m1_unit():
    print("\n=== M1. Lessons become linked subjects ===")
    g = GraphStore(None)
    n = mindlink.link_lesson(g, "use fpga's", "A field-programmable gate array is built from logic gates and programmed in Verilog.", ["logic gates", "verilog", "matrix multiplication", "use fpga's"])
    check("the subjects its text mentions are joined (and not the ones it does not)", n == 2, str(n))
    a, b, c = g.find("fpga's"), g.find("logic gates"), g.find("matrix multiplication")
    check("'built from' / 'programmed in' make the other subject a prerequisite", b is not None and any(e["id"] == a and e["type"] == "prerequisite_of" for e in g.neighbours(b, direction="out")), str(g.neighbours(b or "", direction="out")))
    check("a subject the text does not mention is not linked", c is None or not g.path(a, c, 3))
    g2 = GraphStore(None)
    mindlink.link_lesson(g2, "pushdown automata", "A pushdown automaton is a finite automaton with a stack. Compared with a Turing machine it is weaker.", ["finite automata", "turing machine", "stack"])
    check("a plain mention is related_to, with the sentence as evidence", any(e["type"] == "related_to" for e in g2.neighbours(g2.find("pushdown automata"), direction="out")), str(g2.counts()))
    g3 = GraphStore(None)
    k = mindlink.link_claim(g3, "neural networks", "I believe neural networks are the most inefficient way to solve a problem, compared with a stack machine.", ["stack machine", "logic gates"])
    check("a claim is joined to its topic and to the lessons it names", k == 2 and g3.counts().get("edges", 0) >= 2, str(g3.counts()))
    check("one offer for a subject nothing holds, never twice, never a long phrase", mindlink.offer_gaps(["human neurons", "x"], None, asked=[]) == "human neurons" and mindlink.offer_gaps(["human neurons"], None, asked=["human neurons"]) is None
          and mindlink.offer_gaps(["a b c d e f"], None) is None)


def m2_runtime():
    print("\n=== M2. In the runtime ===")
    rt = te.rig()
    rt.cfg.life_dir = tempfile.mkdtemp()
    rt._claims_obj = None
    st = rt._learn_store()
    st.items["logic gates"] = {"summary": "A logic gate is a device that performs a Boolean function.", "source": "the web", "at": 1}
    st.items["use fpgas"] = {"summary": "An FPGA is a chip built from logic gates that you rewire in software.", "source": "the web", "at": 1}
    rt._learn_undo_push(["use fpgas"])
    g = rt.graph
    check("after something is kept the lessons are linked in graph.db", g.find("fpgas") and g.neighbours(g.find("logic gates"), direction="out") != [], str(g.counts()))
    rt.say("Ash, what do you think of chips?")
    rt._tick()
    rt.say("I believe that simulating human neurons would be better than a neural network, my idea is spiking networks.")
    for _ in range(3):
        rt._tick()
    go = getattr(rt, "_gap_offer", None)
    check("a belief about a subject nothing holds is OFFERED, not looked up", go is not None and not any("looking it up" in o.lower() for o in rt.out[-3:]), str((go, rt.out[-2:])))
    from src.daemon.nlu import dialogue
    check("the offer is on the conversation card with Yes / No", any(p["kind"] == "learn" and p["options"] == ["yes", "no"] for p in dialogue.card(rt)["pending"]), str(dialogue.card(rt)["pending"]))
    if go:
        rt.say("yes")
        for _ in range(3):
            rt._tick()
        check("a yes starts the lookup", "looking up" in " ".join(rt.out[-4:]).lower() and getattr(rt, "_gap_offer", None) is None, str(rt.out[-3:]))


if __name__ == "__main__":
    m1_unit()
    m2_runtime()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
