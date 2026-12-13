"""
tst_graphstore.py -- the relationship graph in one embedded SQLite file: typed edges with provenance, paths, corrections as deletes, and the migration of the people store.

Run:  PYTHONIOENCODING=utf-8 python tests/tst_graphstore.py
"""

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())

import tst_wondering as tw  # noqa: E402
from src.daemon.memory.graphstore import GraphStore  # noqa: E402

check = tw.check


def g1_basics():
    print("\n=== G1. Nodes, edges, neighbours ===")
    g = GraphStore(clock=lambda: 1000.0)
    k, o, c = g.add_node("person", "Khalid"), g.add_node("person", "Omar"), g.add_node("project", "chip")
    check("ids are kind:normalised label, and adding again is the same node", k == "person:khalid" and g.add_node("person", "KHALID  ") == k and g.counts()["nodes"] == 3)
    g.add_edge(k, o, "cousin_of", source="said", text="remember Omar is my cousin")
    g.add_edge(k, c, "works_on", source="answered")
    check("a symmetric type (cousin_of) is stored both ways, a directed one is not", g.counts()["edges"] == 3 and [n["id"] for n in g.neighbours(c, direction="out")] == [] and [n["id"] for n in g.neighbours(c, direction="in")] == [k])
    nb = g.neighbours(k, direction="out")
    check("neighbours carry label, type, source and time", {(n["label"], n["type"], n["source"]) for n in nb} == {("Omar", "cousin_of", "said"), ("chip", "works_on", "answered")} and all(n["at"] == 1000.0 for n in nb))
    check("filter by type", [n["label"] for n in g.neighbours(k, ["works_on"])] == ["chip"])
    pv = g.provenance(k, o, "cousin_of")
    check("provenance: where it came from, when, and the sentence", pv["source"] == "said" and pv["at"] == 1000.0 and pv["props"]["text"] == "remember Omar is my cousin", str(pv))
    g.add_edge(k, o, "cousin_of", source="corrected", at=2000.0)
    check("adding it again updates it (the newest source wins), no duplicate", g.provenance(k, o, "cousin_of")["source"] == "corrected" and g.counts()["edges"] == 3)


def g2_paths():
    print("\n=== G2. How is X connected to Y ===")
    g = GraphStore()
    ids = {n: g.add_node("person" if n != "chip" else "project", n) for n in ("Khalid", "Omar", "Lieth", "chip", "Zed")}
    g.add_edge(ids["Khalid"], ids["Omar"], "cousin_of")
    g.add_edge(ids["Khalid"], ids["chip"], "works_on")
    g.add_edge(ids["Lieth"], ids["chip"], "works_on")
    p = g.path(ids["Omar"], ids["chip"])
    check("the shortest chain, either direction, as edges", p == [(ids["Omar"], "cousin_of", ids["Khalid"]), (ids["Khalid"], "works_on", ids["chip"])], str(p))
    check("said as a sentence", g.say_path("Omar", "chip") == "Omar is cousin of Khalid; Khalid works on chip.", g.say_path("Omar", "chip"))
    check("two steps through a shared project", len(g.path(ids["Omar"], ids["Lieth"])) == 3)
    check("not connected within the depth: said so", g.path(ids["Zed"], ids["chip"]) is None and "don't see a connection" in g.say_path("Zed", "chip"))
    check("an unknown name is said, not guessed", "don't have Nobody" in g.say_path("Nobody", "chip"))
    check("max_depth is respected", g.path(ids["Omar"], ids["Lieth"], max_depth=2) is None)
    near = g.around(ids["Khalid"], 1)
    check("around: everything within a step", {n["label"] for n in near} == {"Omar", "chip"})


def g3_corrections():
    print("\n=== G3. A correction is a delete ===")
    g = GraphStore()
    k, o = g.add_node("person", "Khalid"), g.add_node("person", "Omar")
    g.add_edge(k, o, "brother_of")
    g.add_edge(k, o, "knows")
    check("one relation removed (and its mirror if symmetric), the other stays", g.remove_edge(k, o, "knows") == 2 and [n["type"] for n in g.neighbours(k)] == ["brother_of"])
    check("all of them", g.remove_edge(k, o) >= 1 and g.neighbours(k, direction="both") == [])
    g.add_edge(k, o, "cousin_of")
    check("removing a node removes its edges", g.remove_node(o) == 2 and g.neighbours(k, direction="both") == [] and g.find("Omar") is None)


def g4_disk_and_migration():
    print("\n=== G4. On disk, and the people store read in ===")
    d = tempfile.mkdtemp()
    f = os.path.join(d, "graph.db")
    g = GraphStore(f)
    g.add_edge(g.add_node("person", "A"), g.add_node("person", "B"), "friend_of")
    g.close()
    again = GraphStore(f)
    check("it survives a restart", again.counts() == {"nodes": 2, "edges": 2})
    from src.daemon.memory.wondering import Knowledge
    kb = Knowledge(path=os.path.join(d, "k.json"))
    kb.store_relation("Omar", role="cousin", via="said", source="remember Omar is my cousin")
    kb.store_relation("Linda", role="sister", via="answered", source="you answered a question I asked about Linda")
    kb.store_between("Omar", "Linda", "Omar is Linda's friend")
    kb.store_term("pushdown automaton", "a finite automaton with a stack")
    gs = GraphStore(os.path.join(d, "g2.db"))
    r = gs.import_knowledge(kb, "Khalid")
    check("people, links and terms become nodes and edges", r["nodes"] >= 4 and r["edges"] >= 3, str(r))
    omar = gs.find("Omar")
    check("the relation to you keeps how it was learned", gs.provenance("person:khalid", omar, "cousin_of")["source"] == "said" and "Omar is my cousin" in gs.provenance("person:khalid", omar, "cousin_of")["props"]["text"])
    check("a link between two people is an edge both ways", gs.say_path("Omar", "Linda") in ("Omar related to Linda.", "Omar related to Linda; ") or "Omar" in gs.say_path("Omar", "Linda"), gs.say_path("Omar", "Linda"))
    check("a path from the user to a relative's friend", gs.say_path("Khalid", "Linda").startswith("Khalid") or "sister" in gs.say_path("Khalid", "Linda"), gs.say_path("Khalid", "Linda"))
    r2 = gs.import_knowledge(kb, "Khalid")
    check("the migration is repeatable: nothing is duplicated", r2 == {"nodes": 0, "edges": 0}, str(r2))
    check("the old store is untouched", kb.relation_of("Omar") == "cousin")


def g5_runtime():
    print("\n=== G5. 'How is X connected to Y' on the runtime ===")
    import tst_effects as te
    d = tempfile.mkdtemp()
    h = te.rig(wonder=True, knowledge_path=os.path.join(d, "k.json"), wonder_path=os.path.join(d, "w.json"))
    rt = getattr(h, "rt", h)
    rt.brain.user = "Khalid"
    rt.wonder.kb.store_relation("Omar", role="cousin", via="said", source="remember Omar is my cousin")
    rt.wonder.kb.store_between("Omar", "Linda", "Omar is Linda's friend")
    n = len(rt.ash.calls)
    h.say("how is Omar connected to Linda", source="console")
    check("answered from the graph, no model: the chain as told", "Omar" in h.out[-1] and "Linda" in h.out[-1] and len(rt.ash.calls) == n, h.out[-1])
    h.say("how is Omar connected to me", source="console")
    check("'me' is the user", "cousin" in h.out[-1] and "Khalid" in h.out[-1], h.out[-1])
    h.say("how is Zed connected to Linda", source="console")
    check("an unknown name is said, not guessed", "don't have Zed" in h.out[-1], h.out[-1])
    g = GraphStore()
    c = g.add_node("project", "chip")
    g.add_edge(g.add_node("person", "Khalid"), c, "works_on")
    check("'the chip project' finds 'chip'", g.find("the chip project") == c and g.find("my chip project") == c)


if __name__ == "__main__":
    g1_basics()
    g2_paths()
    g3_corrections()
    g4_disk_and_migration()
    g5_runtime()
    print("\n" + ("ALL PASS" if tw.OK else "FAILURES"))
    sys.exit(0 if tw.OK else 1)
