"""
src/daemon/memory/mindlink.py

M7 of documentation/design-2026-12-01-mind-as-the-driver.md: the learning loop. A lesson is a note on a shelf until it is joined to the rest: when something is learned (or said), its subject becomes a NODE in the
relationship graph (graphstore.py), joined to the other subjects it mentions -- 'fpgas' to 'logic gates' because the text about FPGAs says "logic gates" -- with where the link came from, and to what the person has
said about it. Then 'how are FPGAs connected to logic gates', 'what should I learn before X' and the briefing the model is given all read the same links.

    link_lesson(graph, name, text, others, source)   edges from a lesson to the subjects its text mentions: related_to, or prerequisite_of when the text says it needs / is built on / uses them
    link_claim(graph, topic, claim, lessons)         a claim about a topic is joined to the lessons it names
    relink(rt)                                       every lesson in the store, idempotent; what the runtime calls after something was kept
    offer_gaps(reading_gaps, known)                  "I don't hold X; want me to look it up?" for the subjects a line mentions and nothing holds (at most one, only for concept-shaped ones)
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

_NEEDS = re.compile(r"\b(?:requires?|needs?|built\s+(?:on|from|with)|based\s+on|made\s+of|made\s+from|uses?|using|composed\s+of|depends?\s+on|consists?\s+of|programmed\s+(?:in|with|using))\b", re.I)


def _clean(name: str) -> str:
    n = re.sub(r"^(?:use|how\s+to\s+use|learn|what\s+(?:is|are)\s+(?:an?\s+)?|make|the)\s+", "", str(name or "").strip(), flags=re.I)
    return re.sub(r"\s+", " ", n).strip(" .?!").lower()


def _mentions(text: str, name: str) -> bool:
    n = _clean(name)
    if len(n) < 3:
        return False
    stem = n[:-1] if n.endswith("s") and len(n) > 4 else n
    return bool(re.search(r"\b" + re.escape(stem) + r"s?\b", str(text or "").lower()))


def link_lesson(graph: Any, name: str, text: str, others: Iterable[str], source: str = "learned") -> int:
    """Edges from lesson `name` to every other subject its text mentions. Returns how many were added or refreshed."""
    me = _clean(name)
    if not me or graph is None:
        return 0
    n = 0
    a = graph.add_node("concept", me)
    sentences = re.split(r"(?<=[.!?])\s+", str(text or ""))
    for o in others:
        other = _clean(o)
        if not other or other == me:
            continue
        hit = [s for s in sentences if _mentions(s, other)]
        if not hit:
            continue
        b = graph.add_node("concept", other)
        kind = "prerequisite_of" if any(_NEEDS.search(s) for s in hit) else "related_to"
        if kind == "prerequisite_of":
            graph.add_edge(b, a, "prerequisite_of", weight=0.8, source=source, evidence=hit[0][:140])      # what the text says this is built on comes first
        else:
            graph.add_edge(a, b, "related_to", weight=0.6, source=source, evidence=hit[0][:140])
        n += 1
    return n


def link_claim(graph: Any, topic: str, claim: str, lessons: Iterable[str]) -> int:
    """A claim the person made about `topic` is joined to the lessons its sentence names."""
    t = _clean(topic)
    if not t or graph is None:
        return 0
    n = 0
    a = graph.add_node("claim", str(claim)[:80])
    graph.add_edge(a, graph.add_node("concept", t), "about", weight=0.7, source="said")
    for l in lessons:
        if _mentions(claim, l) and _clean(l) != t:
            graph.add_edge(a, graph.add_node("concept", _clean(l)), "about", weight=0.6, source="said")
            n += 1
    return n + 1


def link_documents(graph: Any, store: Any, docs) -> int:
    """A learned document reaches the concepts: it becomes a source node, its own terms (frequent in it, rare elsewhere) become concept nodes, joined to it ('covers') and to each other when they sit in the same passage -- the graph
    that 'how is X connected to Y' and 'what should I learn before X' read."""
    if graph is None or store is None:
        return 0
    n = 0
    for d in docs or []:
        title = str(d.get("title") or "").strip()
        terms = [t for t in (d.get("terms") or []) if t]
        if not title or not terms:
            continue
        src = graph.add_node("source", title)
        ids = []
        for t in terms[:10]:
            c = graph.add_node("concept", _clean(t))
            ids.append((t, c))
            graph.add_edge(src, c, "covers", weight=0.7, source="read")
            n += 1
        for i, (ta, ca) in enumerate(ids):
            for tb, cb in ids[i + 1:]:
                try:
                    hits = store.search(f"{ta} {tb}", 1, doc=title)
                except Exception:
                    hits = []
                if hits and hits[0]["covers"] >= 1.0:
                    graph.add_edge(ca, cb, "related_to", weight=0.5, source="read", evidence=f"{title} p.{hits[0]['page']}")
                    n += 1
    return n


def relink(rt: Any) -> int:
    """Join every lesson to the others and every claim to its subjects. Safe to run again."""
    graph = getattr(rt, "graph", None)
    if graph is None:
        return 0
    total = 0
    try:
        items = rt._learn_store().items
        names = list(items)
        for name, v in items.items():
            total += link_lesson(graph, name, str(v.get("summary", "")), [x for x in names if x != name], source=str(v.get("source", "learned"))[:20])
        for c in rt._claims().all():
            total += link_claim(graph, c.get("topic", ""), c.get("text", ""), names)
    except Exception:
        return total
    return total


def offer_gaps(gaps: Iterable[str], known: Optional[Any] = None, asked: Iterable[str] = ()) -> Optional[str]:
    """One offer for the subjects a line mentions and nothing holds: 'I don't hold X. Want me to look it up?' Never for a subject already offered, never more than one."""
    done = {_clean(a) for a in asked}
    for g in gaps:
        c = _clean(g)
        if not c or c in done or len(c) < 4 or len(c.split()) > 4:
            continue
        if known is not None and known(c):
            continue
        return c
    return None
