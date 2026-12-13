"""
tst_hubs.py -- concept-first reading: what a line evokes, with hubs, core-rule sentences and chatter concepts left out, and named by content. Offline, nothing real touched.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_hubs.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
import numpy as np  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.concepts import hubs  # noqa: E402
from src.concepts.model import Activation, Origin  # noqa: E402
from src.concepts.network import ConceptNetwork  # noqa: E402

check = tw.check


def h1_filter():
    print(chr(10) + "=== H1. Hubs, rules and chatter are not what a line evokes ===")
    net = ConceptNetwork(dim=8)
    v = lambda i: np.eye(8)[i].astype("float32")
    rule = net.add_concept(v(0), label="rule:Lightweight Operation", origin=Origin.CORE, seed_text="Lightweight Operation: no heavy runtime retraining")
    chat = net.add_concept(v(1), origin=Origin.GROWN, seed_text="you are literally saying nothing but in alot of words")
    hub = net.add_concept(v(2), origin=Origin.GROWN, seed_text="something about pizza")
    good = net.add_concept(v(3), origin=Origin.GROWN, seed_text="Linux pipes pass text")
    good2 = net.add_concept(v(4), origin=Origin.GROWN, seed_text="Chrome tabs")
    net.cycles = 200
    hub.activations, good.activations, good2.activations = 150, 12, 5
    check("a core rule is noise", hubs.is_noise(net, rule.id))
    check("a complaint sentence is noise", hubs.is_noise(net, chat.id))
    check("a concept active in most cycles is a hub", hubs.is_hub(net, hub.id) and hubs.is_noise(net, hub.id))
    check("a young network has no hubs yet", not hubs.is_hub(ConceptNetwork(dim=8), 0))
    act = Activation(initial={}, spread={rule.id: 0.9, chat.id: 0.8, hub.id: 0.7, good.id: 0.6, good2.id: 0.5})
    ev = hubs.evoke(net, act, 3)
    check("only what says something is evoked, in strength order", [e[1] for e in ev] == ["Linux pipes pass", "Chrome tabs"] or [e[1].lower() for e in ev][0].startswith("linux"), str(ev))
    check("nothing evoked when only noise lit", hubs.evoke(net, Activation(initial={}, spread={rule.id: 0.9, chat.id: 0.8}), 3) == [])
    check("no activation, no evocation", hubs.evoke(net, None) == [])


def h2_describe():
    print(chr(10) + "=== H2. 'What concepts do you understand' is answered from the ones that mean something ===")
    net = ConceptNetwork(dim=8)
    v = lambda i: np.eye(8)[i].astype("float32")
    check("with nothing grown it says so", hubs.describe_concepts(net).startswith("Nothing has grown"))
    net.add_concept(v(0), label="rule:A", origin=Origin.CORE, seed_text="A rule sentence here")
    c = net.add_concept(v(1), origin=Origin.GROWN, seed_text="Linux pipes")
    c.activations = 9
    d = net.add_concept(v(2), origin=Origin.GROWN, seed_text="you are literally useless")
    d.activations = 99
    s = hubs.describe_concepts(net)
    check("the list names the real one, not the rule or the complaint", "Linux pipes" in s and "literally" not in s and "rule" not in s.lower(), s)


def h3_runtime():
    print(chr(10) + "=== H3. The concept question answers from the filtered list ===")
    from types import SimpleNamespace
    from src.daemon.selfaware import selfmodel
    net = ConceptNetwork(dim=8)
    v = lambda i: np.eye(8)[i].astype("float32")
    net.add_concept(v(0), label="rule:A", origin=Origin.CORE, seed_text="A rule sentence here")
    c = net.add_concept(v(1), origin=Origin.GROWN, seed_text="Linux pipes")
    c.activations = 9
    rt = SimpleNamespace(brain=SimpleNamespace(concepts=SimpleNamespace(net=net)))
    s = selfmodel.say("concepttree", rt)
    check("it names what grew, not rule text", "Linux pipes" in s and "rule sentence" not in s.lower(), s)


if __name__ == "__main__":
    h1_filter()
    h2_describe()
    h3_runtime()
    print(chr(10) + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
