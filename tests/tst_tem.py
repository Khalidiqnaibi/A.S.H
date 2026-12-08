"""tst_tem.py -- the "where" half of ASH's hippocampus (src/concepts/tem.py), on the video's own tests: a grid walked by
actions alone, the family tree ("John's sister is Mary, Mary's daughter is Kate -- who is Kate's uncle?"), the lookup-table
comparison (accuracy grows with the places visited, not every link), switching maps, remapping, and the cost per event.
Plan: documentation/design-2026-12-08-hippocampus-tem.md, phases A and B. Nothing on this machine is touched.
Run:  PYTHONIOENCODING=utf-8 python tests/tst_tem.py"""
import os
import random
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("ASH_BRAIN_STATE", tempfile.mkdtemp())
os.environ.setdefault("ASH_NO_VIDEO_TOOLS", "1")
import numpy as np  # noqa: E402
import tst_wondering as tw  # noqa: E402
from src.concepts import tem as T  # noqa: E402
from src.concepts.hippocampus import Hippocampus  # noqa: E402

check = tw.check
MOVES = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}


def grid_walk(m, name, n, steps, rng, count=None):
    """Walk an n x n grid whose cells hold unique labels; score each first crossing of a link before it is seen."""
    labels = {(x, y): f"{name}-{rng.randrange(10**9)}" for x in range(n) for y in range(n)}
    pos = (0, 0)
    m.teleport(name, "grid", labels[pos])
    seen_edges, seen_nodes = set(), {pos}
    hits = tries = 0
    curve = []
    for _ in range(steps):
        a = rng.choice([k for k, (dx, dy) in MOVES.items() if (pos[0] + dx, pos[1] + dy) in labels])
        nxt = (pos[0] + MOVES[a][0], pos[1] + MOVES[a][1])
        first = (pos, a) not in seen_edges
        r = m.observe(name, "grid", a, labels[nxt])
        if first and nxt in seen_nodes:          # a link never crossed, into a place already seen: only structure can tell
            tries += 1
            hits += 1 if r["hit"] else 0
            if count is not None:
                count.append((len(seen_nodes) / len(labels), len(seen_edges) / (len(labels) * 4), 1 if r["hit"] else 0))
        seen_edges.add((pos, a))
        seen_nodes.add(nxt)
        pos = nxt
    return hits, tries


def family_tree(m, name, rng, tell_all=True):
    """Grandparents, three children (each with a partner), two grandchildren each. Returns the people and the true links."""
    def person(g):
        return (f"{name}-{rng.randrange(10**9)}", g)
    gp = [person("m"), person("f")]
    kids = [person(rng.choice("mf")) for _ in range(3)]
    links = []

    def rel(a, r, b):
        links.append((a, r, b))
    rel(gp[0], "wife", gp[1])
    rel(gp[1], "husband", gp[0])
    grand = []
    for k in kids:
        for p in gp:
            rel(p, "son" if k[1] == "m" else "daughter", k)
            rel(k, "father" if p[1] == "m" else "mother", p)
        for o in kids:
            if o != k:
                rel(k, "brother" if o[1] == "m" else "sister", o)
        mate = person("f" if k[1] == "m" else "m")
        rel(k, "wife" if mate[1] == "f" else "husband", mate)
        rel(mate, "wife" if k[1] == "f" else "husband", k)
        gk = [person(rng.choice("mf")) for _ in range(2)]
        for g in gk:
            for p in (k, mate):
                rel(p, "son" if g[1] == "m" else "daughter", g)
                rel(g, "father" if p[1] == "m" else "mother", p)
            for o in gk:
                if o != g:
                    rel(g, "brother" if o[1] == "m" else "sister", o)
            for o in kids:
                if o != k:
                    rel(g, "uncle" if o[1] == "m" else "aunt", o)
            grand.append((g, k))
    if tell_all:
        rng.shuffle(links)
        for a, r, b in links:
            m.tell(name, "people", a[0], r, b[0], a[1], b[1])
    return gp, kids, grand, links


def main():
    rng = random.Random(7)
    print("\n=== T1. Events and vocabulary ===")
    m = T.TEM()
    check("an action outside the family is refused, never guessed", m.observe("g0", "grid", "jump", "a").get("refused"))
    check("plurals and everyday words map to the family's actions", m.families["people"].action("sisters") == "sister" and m.families["people"].action("mum") == "mother"
          and m.families["people"].action("best buddy") is None)

    print("\n=== T2. A grid, by actions alone (path integration) ===")
    for i in range(6):
        grid_walk(m, f"train{i}", 5, 400, rng)
    fam = m.families["grid"]
    check("east is the reverse of west, learned and shared", any(r == (("west", False),) for r, _ in fam.trusted_rules("east")), str([T.say_path(r) for r, _ in fam.trusted_rules("east")[:3]]))
    check("closing a loop: east = north, east, south", any(r == (("north", True), ("east", True), ("south", True)) for r, _ in fam.trusted_rules("east")))
    h, t = grid_walk(m, "fresh", 6, 300, rng)
    check("on a grid it has never seen, a link never crossed is predicted from the rules (>= 90%)", t >= 20 and h / t >= 0.9, f"{h}/{t}")

    print("\n=== T3. The family tree (video 09:01-11:17) ===")
    fm = T.TEM()
    for i in range(8):
        family_tree(fm, f"tree{i}", rng)
    fm.tell("new", "people", "John", "sister", "Mary", "m", "f")
    fm.tell("new", "people", "Mary", "daughter", "Kate", "f", "f")
    p = fm.predict("new", "uncle", frm="Kate")
    check("John's sister is Mary, Mary's daughter is Kate: Kate's uncle is John, never told", p and p[0].obs == "John" and not p[0].direct, str(p[:2]))
    check("and it can say why, step by step", p and "Kate" in p[0].why(fm.envs["new"]) and "Mary" in p[0].why(fm.envs["new"]), p[0].why(fm.envs["new"]) if p else "")
    p2 = fm.predict("new", "brother", frm="Mary")
    check("Mary's brother is John (the reverse of 'sister', by his gender)", p2 and p2[0].obs == "John", str(p2[:2]))
    check("a woman is not anyone's uncle", not any(x.obs == "Mary" for x in fm.predict("new", "uncle", frm="Kate")))

    print("\n=== T4. Against a lookup table (video 12:05-13:16) ===")
    # A lookup table knows a link only after crossing it: on first crossings it scores 0. TEM knows the structure.
    curve = []
    grid_walk(m, "curve", 6, 500, rng, count=curve)
    early = [h for nodes, edges, h in curve if edges < 0.5]
    check("with under half the links crossed, TEM already predicts most new links; the lookup table predicts none",
          len(early) >= 10 and sum(early) / len(early) >= 0.8, f"{sum(early)}/{len(early)}")
    trees = T.TEM()
    for i in range(8):
        family_tree(trees, f"t{i}", rng)
    _gp, _kids, grand, links = family_tree(trees, "half", rng, tell_all=False)
    told = [l for l in links if l[1] not in ("uncle", "aunt")]
    for a, r, b in told:
        trees.tell("half", "people", a[0], r, b[0], a[1], b[1])
    asked = [(a, r, b) for a, r, b in links if r in ("uncle", "aunt")]
    right = sum(1 for a, r, b in asked if b[0] in {x.node for x in trees.predict("half", r, frm=a[0])})
    check("every uncle and aunt in a new tree, never told one: worked out from the other links", right / len(asked) >= 0.9, f"{right}/{len(asked)}")

    print("\n=== T5. Switching maps ===")
    sw = T.TEM()
    for i in range(4):
        grid_walk(sw, f"a{i}", 5, 300, rng)
        family_tree(sw, f"p{i}", rng)
    before = len(sw.families["grid"].trusted_rules("east"))
    h1, t1 = grid_walk(sw, "g-after-trees", 5, 300, rng)
    check("learning family trees in between did not disturb the grid rules", len(sw.families["grid"].trusted_rules("east")) >= before and h1 / max(1, t1) >= 0.9, f"{h1}/{t1}")
    check("each map keeps its own places", all(not (set(sw.envs["a0"].nodes) & set(sw.envs[n].nodes)) for n in ("a1", "p0")))
    check("forgetting one map keeps the rules", sw.forget_env("a0") and "a0" not in sw.envs and sw.families["grid"].trusted_rules("east"))

    print("\n=== T6. What and where, both ways (video 08:16-08:52) ===")
    hip = Hippocampus()
    mw = T.TEM(hippocampus=hip)
    rv = np.random.default_rng(3)
    vecs = {k: rv.standard_normal(384).astype(np.float32) for k in ("coffee", "desk", "door")}
    mw.teleport("home", "place", "door")
    mw.observe("home", "place", "arrive", "coffee", vec=vecs["coffee"])
    mw.observe("office", "place", "arrive", "coffee", vec=vecs["coffee"])
    a, b = [t for t in hip.traces.values() if t.text == "coffee"]
    check("the same thing in two places is two memories (remapping)", hip.overlap(a.sparse, a.values, b.sparse, b.values) < 0.5)
    check("where was I when I saw it: both places", sorted(w for w, _s, _t in mw.where_like(vecs["coffee"])) == [("home", "coffee"), ("office", "coffee")])
    check("what was at that place", hip.recall_what(("home", "coffee"))[0].text == "coffee" and mw.what_at("home", "coffee") == "coffee")
    check("and by name", sorted(mw.where("Coffee")) == [("home", "coffee"), ("office", "coffee")])

    print("\n=== T6b. Habits: the link taken most ===")
    hb = T.TEM()
    for nxt in ("chrome", "chrome", "slack", "chrome"):
        hb.teleport("pc:x", "pc", "code")
        hb.observe("pc:x", "pc", "switch_app", nxt)
    p = hb.predict("pc:x", "switch_app", frm="code")
    check("after code: chrome 3 times of 4, then slack", [x.obs for x in p] == ["chrome", "slack"] and abs(p[0].conf - 0.75) < 1e-9, str(p))
    check("only a habit with more than one way out is scored (the 4th step), so it can earn the right to speak", hb.accuracy("pc") == (1.0, 1), str(hb.accuracy("pc")))
    hb.path = os.path.join(tempfile.mkdtemp(), "hb.json")
    hb.save()
    check("and the counts survive a restart", T.TEM(path=hb.path).predict("pc:x", "switch_app", frm="code")[0].conf == 0.75)

    print("\n=== T7. Saved and loaded; cost ===")
    path = os.path.join(tempfile.mkdtemp(), "tem.json")
    fm.path = path
    fm.save()
    back = T.TEM(path=path)
    p = back.predict("new", "uncle", frm="Kate")
    check("rules and maps survive a restart", p and p[0].obs == "John", str(p[:1]))
    open(path, "w").write("{not json")
    check("a damaged file starts fresh instead of crashing", not T.TEM(path=path).envs)
    t0 = time.perf_counter()
    n = 0
    for i in range(3):
        n += 300
        grid_walk(m, f"cost{i}", 6, 300, rng)
    per = (time.perf_counter() - t0) / n * 1000
    check("under 2 ms an event", per < 2.0, f"{per:.2f} ms")
    check("status per family", m.status()["families"]["grid"]["rules_trusted"] > 0, str(m.status()))

    print("\n" + ("ALL PASS" if tw.OK else "FAILED"))
    sys.exit(0 if tw.OK else 1)


if __name__ == "__main__":
    main()
