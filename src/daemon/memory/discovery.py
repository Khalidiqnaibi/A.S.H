"""
src/daemon/memory/discovery.py

What ASH works out for itself from what it has read and been told, kept apart from what it was told.

    Discovery(graph)
      .ingest(title, texts)          documents arriving: recipes (and anything an extractor in EXTRACTORS recognises) become baskets of items
      .mine()                        items that keep turning up together, scored against how common each is on its own -> goes_with edges
      .merge_candidates()            two nodes that are probably one thing (tomato / tomatoes) -> same_as
      .analogies()                   A and B share most of their neighbours, A has one B lacks -> proposed for B
      .derive()                      forward rules over the graph: chains (is_a, part_of, implies ...) and inheritance, each with the chain that gave it
      .sweep()                       all of the above, at most every few hours
      .ask_next() / .confirm() / .reject()   the questions it is least sure of, and what a yes or a no does
      .explain(a, b) / .say_goes_with(x) / .say_leads_to(x)   answers that say where each link came from

The rules that keep it honest:
    * Every link it makes carries its source: "inferred" (seen together, with the counts), "derived" (with the chain), "answered" (you confirmed it).
      A link you told it ("said", "you said", ...) is never replaced by one of these, and one you rejected is never proposed again.
    * Evidence is counted per document: a pair needs `min_support` baskets from `min_sources` different documents, and must be seen together
      more than chance would give (lift), so salt and oil do not pair with everything.
    * Only direct evidence is made a link at once. Analogies and merges stay hypotheses until a yes (or more evidence) turns them into links.
    * Derived links are limited in depth, weaker the longer the chain, and skipped when a contradicts link joins the two things.
"""

from __future__ import annotations

import difflib
import itertools
import json
import logging
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .graphstore import SYMMETRIC, norm

logger = logging.getLogger("ash.daemon.memory.discovery")

NOT_TOLD = ("inferred", "derived")                          # sources that are ASH's own, and may be replaced by what it is told
TRANSITIVE = ("is_a", "part_of", "implies", "prerequisite_of", "leads_to", "causes")
INHERITED = ("has_property", "made_of", "requires", "can", "used_for")
ASKABLE = ("goes_with",)


# ---- reading recipes ----------------------------------------------------------------------------------------------------------------------------------------------
_UNITS = (r"(?:cups?|c|tbsps?|tablespoons?|tsps?|teaspoons?|oz|ounces?|lbs?|pounds?|g|grams?|kg|ml|l|liters?|litres?|pinch(?:es)?|dash(?:es)?|cloves?|slices?|"
          r"sticks?|cans?|packages?|pkgs?|bunch(?:es)?|sprigs?|heads?|stalks?|pieces?|handfuls?|jars?|bottles?)")
_LEAD = re.compile(r"^[\s\-\*\u2022\u25cf\u00bc-\u00be\u2150-\u215e\d/.,]+")
_FILLER = frozenset("""fresh large small medium big ripe finely roughly coarsely thinly freshly chopped minced diced sliced grated shredded crushed peeled cubed halved
    optional to taste of a an the and or for serving extra whole boneless skinless plus more about some few good quality best cold warm hot softened melted
    room temperature divided packed heaping level""".split())
_STOP = frozenset({"water", "ice", "salt", "oil", "cooking spray", "nonstick spray", "garnish", "serving"})
_HEAD_ING = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?ingredients?(?:\*\*)?\s*(?::\s*(?:\*\*)?\s*(?P<rest>.*))?$", re.I)
_HEAD_END = re.compile(r"^\s*(?:#+\s*)?(?:\*\*)?(?:instructions?|directions?|method|steps?|preparation|procedure|notes?|nutrition|tips?|equipment|serves|servings|yield)\b", re.I)


def singular(word: str) -> str:
    w = word.lower()
    if w == "leaves":
        return "leaf"
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("oes", "ches", "shes", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def ingredient_names(line: str) -> List[str]:
    """The ingredients one list line names: '2 cups finely chopped fresh basil, plus more' -> ['basil']; 'salt and pepper' -> ['salt', 'pepper']."""
    s = re.sub(r"\([^)]*\)", " ", str(line or ""))
    if len(re.findall(r"\w+", s)) > 14:                       # a sentence, not a list line
        return []
    s = re.split(r"[,;]", s)[0]
    s = _LEAD.sub("", s).strip()
    s = re.sub(r"^" + _UNITS + r"\b\.?\s*(?:of\s+)?", "", s, flags=re.I).strip()
    out: List[str] = []
    for part in re.split(r"\s+(?:and|or|&)\s+", s, flags=re.I):
        words = [w for w in re.findall(r"[a-zA-Z][a-zA-Z'-]*", part.lower()) if w not in _FILLER]
        if not words:
            continue
        words = words[-3:]
        words[-1] = singular(words[-1])
        if len(words) > 1 and words[-1] == "leaf" and words[-2] != "bay":           # "basil leaves" is basil
            words = words[:-1]
        name = " ".join(words)
        if len(name) >= 3 and name not in _STOP:
            out.append(name)
    return out


def extract_recipes(text: str) -> List[Tuple[str, List[str]]]:
    """[('ingredient', [names...])] for every 'Ingredients' list in `text` (one basket per recipe)."""
    lines = str(text or "").splitlines()
    out: List[Tuple[str, List[str]]] = []
    i = 0
    while i < len(lines):
        m = _HEAD_ING.match(lines[i])
        if not m:
            i += 1
            continue
        items: List[str] = []
        rest = (m.group("rest") or "").strip()
        if rest.count(",") >= 2:                                # "Ingredients: flour, eggs, milk"
            for piece in rest.split(","):
                items += ingredient_names(piece)
        j, blanks = i + 1, 0
        while j < len(lines) and j - i <= 45:
            ln = lines[j]
            if _HEAD_END.match(ln):
                break
            if not ln.strip():
                blanks += 1
                if blanks >= 2 and items:
                    break
                j += 1
                continue
            blanks = 0
            if len(ln) > 140:
                break
            items += ingredient_names(ln)
            j += 1
        names = list(dict.fromkeys(x for x in items if x))
        if 2 <= len(names) <= 40:
            out.append(("ingredient", names))
        i = max(j, i + 1)
    return out


EXTRACTORS: List[Callable[[str], List[Tuple[str, List[str]]]]] = [extract_recipes]      # add one to teach it another kind of list (parts, symptoms, tools ...)


# ---- the store ------------------------------------------------------------------------------------------------------------------------------------------------
class Discovery:
    def __init__(self, graph, clock: Callable[[], float] = time.time, min_support: int = 3, min_sources: int = 2, min_lift: float = 2.0,
                 staple: float = 0.5, auto_conf: float = 0.6, max_depth: int = 3):
        self.g = graph
        self.clock = clock
        self.min_support, self.min_sources, self.min_lift = int(min_support), int(min_sources), float(min_lift)
        self.staple, self.auto_conf, self.max_depth = float(staple), float(auto_conf), int(max_depth)
        with self.g._lock:
            self.g.db.executescript(
                "CREATE TABLE IF NOT EXISTS baskets(id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, doc TEXT NOT NULL, items TEXT NOT NULL, at REAL NOT NULL, "
                "UNIQUE(kind, doc, items));"
                "CREATE TABLE IF NOT EXISTS hyps(src TEXT NOT NULL, dst TEXT NOT NULL, type TEXT NOT NULL, score REAL NOT NULL DEFAULT 0, support INTEGER NOT NULL DEFAULT 0, "
                "sources INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL DEFAULT 'pending', why TEXT NOT NULL DEFAULT '', at REAL NOT NULL DEFAULT 0, PRIMARY KEY(src, dst, type));"
                "CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT);")
            self.g.db.commit()

    # -- small helpers ----------------------------------------------------------------------------------------------------------------------------------------------
    def _meta(self, key: str, default: str = "") -> str:
        with self.g._lock:
            r = self.g.db.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return default if r is None else str(r[0])

    def _set_meta(self, key: str, value: Any) -> None:
        with self.g._lock:
            self.g.db.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, str(value)))
            self.g.db.commit()

    def _find(self, label: str, kind: Optional[str] = None) -> Optional[str]:
        return (self.g.find(label, kind) if kind else None) or self.g.find(label)

    def _order(self, a: str, b: str, rel: str) -> Tuple[str, str]:
        return (b, a) if (rel in SYMMETRIC and a > b) else (a, b)

    def _blocked(self, a: str, b: str, rel: str) -> bool:
        """Rejected before, or a contradicts link joins them."""
        a2, b2 = self._order(a, b, rel)
        with self.g._lock:
            rej = self.g.db.execute("SELECT 1 FROM hyps WHERE src=? AND dst=? AND type=? AND status='rejected'", (a2, b2, rel)).fetchone()
            con = self.g.db.execute("SELECT 1 FROM edges WHERE type='contradicts' AND ((src=? AND dst=?) OR (src=? AND dst=?))", (a, b, b, a)).fetchone()
        return bool(rej or con)

    # -- documents -> baskets ------------------------------------------------------------------------------------------------------------------------------------------
    def observe(self, kind: str, doc: str, items: Sequence[str]) -> bool:
        names = sorted({norm(x) for x in items if norm(x)})
        if not 2 <= len(names) <= 40:
            return False
        with self.g._lock:
            try:
                self.g.db.execute("INSERT INTO baskets(kind, doc, items, at) VALUES(?,?,?,?)", (kind, str(doc)[:160], json.dumps(names, ensure_ascii=False), self.clock()))
                self.g.db.commit()
                return True
            except sqlite3.IntegrityError:
                return False

    def ingest(self, title: str, texts: Sequence[str]) -> int:
        """A document was read: keep the lists in it. How many baskets were new."""
        text = "\n".join(str(t) for t in texts)
        n = 0
        for ex in EXTRACTORS:
            try:
                for kind, items in ex(text):
                    n += 1 if self.observe(kind, title, items) else 0
            except Exception:
                logger.debug("extractor failed", exc_info=True)
        return n

    # -- hypotheses -> links ----------------------------------------------------------------------------------------------------------------------------------------
    def _propose_ids(self, ia: str, ib: str, rel: str, conf: float, support: int, sources: int, why: str, auto: bool) -> Optional[str]:
        """Record that ia --rel--> ib looks true. Returns 'active' (made a link), 'pending' (waits for a yes), or None (told already, rejected, or a contradiction)."""
        if ia == ib:
            return None
        a, b = self._order(ia, ib, rel)
        with self.g._lock:
            row = self.g.db.execute("SELECT status FROM hyps WHERE src=? AND dst=? AND type=?", (a, b, rel)).fetchone()
        if row is not None and row[0] in ("confirmed", "rejected"):
            return None
        told = self.g.provenance(a, b, rel)
        if told is not None and told["source"] not in NOT_TOLD:
            return None                                                # what it was told stands
        if self._blocked(a, b, rel):
            return None
        status = "active" if (auto and conf >= self.auto_conf) else "pending"
        with self.g._lock:
            self.g.db.execute(
                "INSERT INTO hyps(src,dst,type,score,support,sources,status,why,at) VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(src,dst,type) DO UPDATE SET score=excluded.score, "
                "support=excluded.support, sources=excluded.sources, status=CASE WHEN hyps.status IN ('confirmed','rejected') THEN hyps.status ELSE excluded.status END, "
                "why=excluded.why, at=excluded.at", (a, b, rel, float(conf), int(support), int(sources), status, why, self.clock()))
            self.g.db.commit()
        if status == "active":
            self.g.add_edge(a, b, rel, weight=round(float(conf), 3), source="inferred", directed=(None if rel in SYMMETRIC else True), why=why, support=int(support), sources=int(sources))
        return status

    def mine(self, kind: str = "ingredient", rel: str = "goes_with", max_baskets: int = 2000) -> Dict[str, int]:
        """Pairs that turn up together more than chance, in enough baskets from enough documents -> `rel` links (source 'inferred', with the counts)."""
        with self.g._lock:
            rows = self.g.db.execute("SELECT doc, items FROM baskets WHERE kind=? ORDER BY id DESC LIMIT ?", (kind, int(max_baskets))).fetchall()
        n = len(rows)
        out = {"baskets": n, "pairs": 0, "linked": 0, "pending": 0}
        if n < self.min_support:
            return out
        count: Counter = Counter()
        pair: Counter = Counter()
        docs: Dict[Tuple[str, str], set] = defaultdict(set)
        for doc, blob in rows:
            items = json.loads(blob)[:25]                              # sorted already, so a < b in every pair
            count.update(items)
            for a, b in itertools.combinations(items, 2):
                pair[(a, b)] += 1
                docs[(a, b)].add(doc)
        for (a, b), c in pair.items():
            if c < self.min_support or len(docs[(a, b)]) < self.min_sources:
                continue
            if n >= 20 and (count[a] / n > self.staple or count[b] / n > self.staple):
                continue                                               # a staple goes with everything, which says nothing
            lift = c * n / (count[a] * count[b])
            if lift < self.min_lift:
                continue
            out["pairs"] += 1
            conf = min(0.9, 0.3 + 0.15 * math.log2(c / self.min_support + 1) + 0.05 * min(lift, 8.0))
            ia = self.g.find(a, kind) or self.g.add_node(kind, a)
            ib = self.g.find(b, kind) or self.g.add_node(kind, b)
            why = f"seen together in {c} {kind} lists from {len(docs[(a, b)])} documents, {lift:.1f}x more often than chance"
            st = self._propose_ids(ia, ib, rel, conf, c, len(docs[(a, b)]), why, True)
            out["linked" if st == "active" else "pending"] += 1 if st else 0
        return out

    # -- two names, one thing -----------------------------------------------------------------------------------------------------------------------------------------
    def _nbrs(self, nid: str) -> set:
        return {x["id"] for x in self.g.neighbours(nid, None, "both") if x["type"] not in ("same_as", "similar_to")}

    def merge_candidates(self, limit: int = 60) -> int:
        """Nodes whose names are the same once plurals are dropped (tomato / tomatoes / a term and an ingredient called the same) -> same_as; near spellings stay hypotheses."""
        with self.g._lock:
            nodes = [(r["id"], r["kind"], r["label"]) for r in self.g.db.execute("SELECT id, kind, label FROM nodes LIMIT 5000").fetchall()]
        by_stem: Dict[str, List[Tuple[str, str, str]]] = defaultdict(list)
        for nid, kind, label in nodes:
            by_stem[" ".join(singular(w) for w in norm(label).split())].append((nid, kind, label))
        made = 0
        for stem, grp in by_stem.items():
            if len(grp) < 2 or len(grp) > 4 or not stem:
                continue
            for (ia, ka, la), (ib, kb, lb) in itertools.combinations(grp, 2):
                shared = len(self._nbrs(ia) & self._nbrs(ib))
                # the same kind of thing under two spellings is one thing; a person called Rose and a rose are only a question
                st = self._propose_ids(ia, ib, "same_as", 0.9 if shared else 0.75, shared, 1, f"“{la}” and “{lb}” are the same word{' and share ' + str(shared) + ' neighbours' if shared else ''}", ka == kb)
                made += 1 if st else 0
                if made >= limit:
                    return made
        buckets: Dict[Tuple[str, str], List[Tuple[str, str]]] = defaultdict(list)
        for nid, kind, label in nodes:
            nl = norm(label)
            if len(nl) >= 5:
                buckets[(kind, nl[:2])].append((nid, nl))
        for grp in buckets.values():
            if len(grp) > 60:
                continue
            for (ia, la), (ib, lb) in itertools.combinations(grp, 2):
                if la == lb or abs(len(la) - len(lb)) > 2:
                    continue
                ratio = difflib.SequenceMatcher(None, la, lb).ratio()
                if ratio >= 0.92:
                    st = self._propose_ids(ia, ib, "same_as", round(ratio * 0.7, 2), 0, 1, f"“{la}” and “{lb}” are spelled almost the same", False)
                    made += 1 if st else 0
                    if made >= limit:
                        return made
        return made

    # -- what one has that its twin lacks ---------------------------------------------------------------------------------------------------------------------------------
    def analogies(self, rel: str = "goes_with", min_shared: int = 3, min_sim: float = 0.5, limit: int = 60) -> int:
        """A and B share most of what they go with; A also goes with X -> perhaps B does too. Always a hypothesis (a question), never a link by itself."""
        with self.g._lock:
            rows = self.g.db.execute("SELECT src, dst, weight FROM edges WHERE type=?", (rel,)).fetchall()
        nb: Dict[str, Dict[str, float]] = defaultdict(dict)
        for r in rows:
            nb[r["src"]][r["dst"]] = float(r["weight"])
        nodes = sorted((n for n in nb if min_shared <= len(nb[n]) <= 80), key=lambda n: -len(nb[n]))[:300]
        made = 0
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                A, B = nodes[i], nodes[j]
                sa, sb = set(nb[A]), set(nb[B])
                shared = sa & sb
                if len(shared) < min_shared:
                    continue
                sim = len(shared) / len(sa | sb)
                if sim < min_sim:
                    continue
                if sim >= 0.6 and len(shared) >= 4:
                    self._propose_ids(A, B, "similar_to", round(sim, 2), len(shared), 1, f"{self.g.label(A)} and {self.g.label(B)} go with {len(shared)} of the same things", True)
                for src, dst, extra in ((A, B, sa - sb), (B, A, sb - sa)):         # `src` has these, `dst` lacks them
                    for x in extra:
                        if x == dst:
                            continue
                        conf = round(0.5 * sim * nb[src][x], 2)
                        why = f"{self.g.label(src)} and {self.g.label(dst)} go with {len(shared)} of the same things, and {self.g.label(src)} also goes with {self.g.label(x)}"
                        st = self._propose_ids(dst, x, rel, conf, len(shared), 1, why, False)
                        made += 1 if st else 0
                        if made >= limit:
                            return made
        return made

    # -- forward rules --------------------------------------------------------------------------------------------------------------------------------------------------
    def derive(self, max_depth: Optional[int] = None, cap: int = 200) -> int:
        """Chains (A is_a B, B is_a C -> A is_a C; the same for part_of, implies ...) and inheritance (A is_a B, B has_property P -> A has_property P), as 'derived' links that keep the chain
        in props['via']. Chains are built from links that are not themselves derived, so depth is a real limit, and each step weakens the result."""
        depth = int(max_depth or self.max_depth)
        added = 0
        for rel in TRANSITIVE:
            with self.g._lock:
                rows = self.g.db.execute("SELECT src, dst, weight, source FROM edges WHERE type=?", (rel,)).fetchall()
            adj: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
            have = {(r["src"], r["dst"]) for r in rows}
            for r in rows:
                if r["source"] != "derived":
                    adj[r["src"]].append((r["dst"], float(r["weight"])))
            for start in list(adj):
                frontier: List[Tuple[str, float, List[Tuple[str, str, str]]]] = [(start, 1.0, [])]
                seen = {start}
                for level in range(1, depth + 1):
                    nxt = []
                    for node, w, chain in frontier:
                        for d, wt in adj.get(node, ()):
                            if d in seen:
                                continue
                            seen.add(d)
                            c = chain + [(node, rel, d)]
                            ww = min(w, wt)
                            if level >= 2 and (start, d) not in have and not self._blocked(start, d, rel):
                                self.g.add_edge(start, d, rel, weight=round(ww * 0.9 ** (level - 1), 3), source="derived", directed=True, via=c, depth=level)
                                have.add((start, d))
                                added += 1
                                if added >= cap:
                                    return added
                            nxt.append((d, ww, c))
                    frontier = nxt
        with self.g._lock:
            isa = self.g.db.execute("SELECT src, dst, weight FROM edges WHERE type='is_a'").fetchall()
        for r in isa:
            a, b, w1 = r["src"], r["dst"], float(r["weight"])
            for t in INHERITED:
                for nb in self.g.neighbours(b, [t], "out"):
                    if nb["source"] == "derived" or self.g.provenance(a, nb["id"], t) is not None or self._blocked(a, nb["id"], t):
                        continue
                    self.g.add_edge(a, nb["id"], t, weight=round(min(w1, float(nb["weight"])) * 0.9, 3), source="derived", directed=True,
                                    via=[(a, "is_a", b), (b, t, nb["id"])], depth=2)
                    added += 1
                    if added >= cap:
                        return added
        return added

    # -- questions and answers --------------------------------------------------------------------------------------------------------------------------------------------
    def ask_next(self) -> Optional[Dict[str, Any]]:
        """The pending hypothesis ASH is surest of, as a question; None when there is nothing to ask."""
        with self.g._lock:
            r = self.g.db.execute("SELECT * FROM hyps WHERE status='pending' AND type IN (%s) ORDER BY score DESC, support DESC LIMIT 1" % ",".join("?" * len(ASKABLE)), ASKABLE).fetchone()
        if r is None:
            return None
        a, b = self.g.label(r["src"]), self.g.label(r["dst"])
        return {"a": a, "b": b, "type": r["type"], "score": r["score"], "why": r["why"], "text": f"Does {a} go with {b}? {r['why'][:1].upper() + r['why'][1:]}."}

    def _decide(self, a_label: str, b_label: str, rel: str, status: str) -> bool:
        ia, ib = self._find(a_label), self._find(b_label)
        if ia is None or ib is None:
            return False
        a, b = self._order(ia, ib, rel)
        with self.g._lock:
            self.g.db.execute("INSERT INTO hyps(src,dst,type,score,support,sources,status,why,at) VALUES(?,?,?,?,0,0,?,?,?) ON CONFLICT(src,dst,type) DO UPDATE SET status=excluded.status, at=excluded.at",
                              (a, b, rel, 1.0 if status == "confirmed" else 0.0, status, "you said so", self.clock()))
            self.g.db.commit()
        if status == "confirmed":
            self.g.add_edge(a, b, rel, weight=1.0, source="answered", directed=(None if rel in SYMMETRIC else True))
        else:
            old = self.g.provenance(a, b, rel)
            if old is not None and old["source"] in NOT_TOLD:
                self.g.remove_edge(a, b, rel)
        return True

    def confirm(self, a_label: str, b_label: str, rel: str = "goes_with") -> bool:
        return self._decide(a_label, b_label, rel, "confirmed")

    def reject(self, a_label: str, b_label: str, rel: str = "goes_with") -> bool:
        return self._decide(a_label, b_label, rel, "rejected")

    def explain(self, a_label: str, b_label: str) -> str:
        """Why ASH thinks two things are linked: told, confirmed, seen together (with the counts) or derived (with the chain). '' when it holds no link between them."""
        ia, ib = self._find(a_label), self._find(b_label)
        if ia is None or ib is None:
            return ""
        la, lb = self.g.label(ia), self.g.label(ib)
        with self.g._lock:
            rows = self.g.db.execute("SELECT type, source, weight, props FROM edges WHERE src=? AND dst=?", (ia, ib)).fetchall()
        bits = []
        for r in rows:
            rel = r["type"].replace("_", " ")
            props = json.loads(r["props"] or "{}")
            if r["source"] == "inferred":
                bits.append(f"Nobody told me, but {props.get('why') or 'I have seen them together'} -- I'm about {int(round(float(r['weight']) * 100))}% sure that {la} {rel} {lb}.")
            elif r["source"] == "derived":
                chain = "; ".join(f"{self.g.label(s)} {t.replace('_', ' ')} {self.g.label(d)}" for s, t, d in props.get("via", []))
                bits.append(f"I worked out that {la} {rel} {lb}: {chain}.")
            elif r["source"] == "answered":
                bits.append(f"You confirmed that {la} {rel} {lb}.")
            else:
                bits.append(f"You told me {la} {rel} {lb}.")
        return " ".join(bits)

    def say_goes_with(self, label: str, limit: int = 6) -> str:
        nid = self._find(label)
        if nid is None:
            return ""
        ids = [nid] + [x["id"] for x in self.g.neighbours(nid, ["same_as"], "both")]
        told: Dict[str, float] = {}
        seen: Dict[str, float] = {}
        for i in ids:
            for x in self.g.neighbours(i, ["goes_with"], "both"):
                if x["id"] in ids:
                    continue
                (seen if x["source"] in NOT_TOLD else told)[x["label"]] = max(float(x["weight"]), (seen if x["source"] in NOT_TOLD else told).get(x["label"], 0.0))
        for k in told:
            seen.pop(k, None)
        name = self.g.label(nid)
        bits = []
        if told:
            bits.append(f"{name} goes with " + ", ".join(sorted(told, key=lambda k: -told[k])[:limit]) + " -- you told me.")
        if seen:
            bits.append(("Also, " if told else "") + f"{name} keeps turning up with " + ", ".join(sorted(seen, key=lambda k: -seen[k])[:limit]) + " in what I've read. Nobody told me that; it's what I noticed.")
        return " ".join(bits)

    def say_leads_to(self, label: str, limit: int = 6) -> str:
        nid = self._find(label)
        if nid is None:
            return ""
        outs = [x for x in self.g.neighbours(nid, list(TRANSITIVE), "out")]
        if not outs:
            return ""
        outs.sort(key=lambda x: (-float(x["weight"]), x["label"]))
        name = self.g.label(nid)
        return "; ".join(f"{name} {x['type'].replace('_', ' ')} {x['label']}" + (" (worked out)" if x["source"] == "derived" else "") for x in outs[:limit]) + "."

    # -- all of it, now and then ------------------------------------------------------------------------------------------------------------------------------------------
    def sweep(self, now: Optional[float] = None, every: float = 6 * 3600.0, force: bool = False) -> Optional[Dict[str, Any]]:
        now = self.clock() if now is None else now
        if not force and now - float(self._meta("last_sweep", "0")) < every:
            return None
        self._set_meta("last_sweep", now)
        out: Dict[str, Any] = {}
        for name, fn in (("mine", self.mine), ("merge", self.merge_candidates), ("analogies", self.analogies), ("derived", self.derive)):
            try:
                out[name] = fn()
            except Exception:
                logger.exception("Discovery step %s failed", name)
        return out
