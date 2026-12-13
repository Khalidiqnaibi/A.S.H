"""
tst_conceptual.py -- the concepts of every line and every answer, part by part, with the real sentence encoder and a real concept graph: what a line evokes, which concept each content phrase is,
what the answer is about, what they share; hubs and rule sentences never named; and 'why did you say that' says it.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_conceptual.py
"""
import os
import sys
import tempfile
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import numpy as np  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.concepts.model import Origin  # noqa: E402
from src.concepts.network import ConceptNetwork  # noqa: E402
from src.daemon.memory import conceptual as cn  # noqa: E402

check = tw.check


def rig():
    import tst_realclassifier as trc
    rt, took = trc.rig_with_encoder()
    embed = rt.cfg.chooser_embed
    net = ConceptNetwork(dim=int(np.asarray(embed(["x"])).shape[1]))
    for seed in ["Linux pipes pass text between programs", "Chrome browser tabs", "sourdough bread baking", "my dentist appointment"]:
        net.add_concept(np.asarray(embed([seed]))[0], origin=Origin.GROWN, seed_text=seed)
    rule = net.add_concept(np.asarray(embed(["Lightweight Operation: no heavy runtime retraining"]))[0], label="rule:Lightweight", origin=Origin.CORE, seed_text="Lightweight Operation: no heavy runtime retraining")
    rt.brain.concepts = NS(net=net)
    return rt, net, rule


def c1():
    print(chr(10) + "=== C1. The concepts of a line, whole and part by part ===")
    rt, net, rule = rig()
    u = cn.Understanding(rt)
    r = u.of("tell me how linux pipes work")
    check("the whole line evokes the pipes concept", any("inux" in n for n, _w in r["whole"]), str(r))
    check("a content phrase is tied to its concept", any("inux" in n for _p, n, _w in r["parts"]), str(r["parts"]))
    check("a rule sentence is never named", not any("ightweight" in n for n, _w in r["whole"]) and not any("ightweight" in n for _p, n, _w in r["parts"]))
    check("nothing is written or counted while reading", all((c.activations or 0) == 0 for c in net.concepts.values()))
    check("no graph, no concepts, no error", cn.Understanding(NS(brain=NS(), cfg=rt.cfg)).of("hello") == {"whole": [], "parts": []})


def c2():
    print(chr(10) + "=== C2. The answer against the line ===")
    rt, net, rule = rig()
    u = cn.Understanding(rt)
    on = u.link("how do linux pipes work", "A pipe passes the text one program prints to the next program.")
    check("an answer on the same subject shares a concept with the line", bool(on["shared"]), str(on["shared"]))
    off = u.link("how do linux pipes work", "Sourdough needs a long slow rise before baking.")
    check("an answer that drifted shares none, and says so", not off["shared"] and "drifted" in cn.describe(off), cn.describe(off))
    check("the description names line, parts and answer", all(w in cn.describe(on) for w in ("brought to mind", "Part by part", "My answer is about")), cn.describe(on))


def c3():
    print(chr(10) + "=== C3. In the runtime: 'why did you say that' names the concepts ===")
    rt, net, rule = rig()
    used, out = rt.say("what is the weather like for baking sourdough bread", source="console")
    used, out = rt.say("why did you say that", source="console")
    check("the reason names concepts of the line", out and ("brought to mind" in out[-1] or "I understood it as" in out[-1]), str(out[-1:]))


if __name__ == "__main__":
    c1()
    c2()
    c3()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
