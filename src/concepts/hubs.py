"""
src/concepts/hubs.py

Concept-first reading: what an input EVOKES, with the noise taken out. 3 Dec: two core-rule concepts lit in most episodes and the most-used grown concept was a complaint sentence, so "what the line
evoked" said nothing. A hub (active in a large share of all cycles), a core-rule sentence and a chatter concept (named after a whole sentence of complaint or filler) are skipped; what is left is named
by its content words (naming.noun_phrase), so an evoked concept reads "linux pipes", not "c35<What do you see?>". No model is used.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from .model import Origin
from .naming import noun_phrase

_CHATTER = re.compile(r"\b(?:literally|dumb\w*|stupid|useless|wtf|bruh|lol|nothing but|you are|you're|why (?:are|do) you|shut up|whatever)\b", re.I)


def is_hub(net, cid: int, min_cycles: int = 50, share: float = 0.35) -> bool:
    """True when the concept fires in more than `share` of all cycles -- it tells nothing about this input."""
    c = net.concepts.get(cid)
    if c is None or getattr(net, "cycles", 0) < min_cycles:
        return False
    return (c.activations or 0) / max(1, net.cycles) > share


def is_noise(net, cid: int) -> bool:
    c = net.concepts.get(cid)
    if c is None:
        return True
    if c.origin == Origin.CORE or str(c.label or "").startswith("rule:"):
        return True
    if c.origin == Origin.GROWN and _CHATTER.search(c.seed_text or ""):
        return True
    return is_hub(net, cid)


def name_of(net, cid: int) -> str:
    c = net.concepts.get(cid)
    if c is None:
        return ""
    if c.origin == Origin.INTENT and c.label:
        return str(c.label).replace("_", " ")
    return noun_phrase(c.seed_text or (c.label or ""))


def evoke(net, act, n: int = 3) -> List[Tuple[int, str, float]]:
    """The strongest `n` concepts this input lit that say something: (id, name, weight). Empty when only noise lit."""
    out: List[Tuple[int, str, float]] = []
    seen = set()
    if act is None:
        return out
    for cid, w in act.top(12):
        if is_noise(net, cid):
            continue
        nm = name_of(net, cid)
        if not nm or nm in seen:
            continue
        seen.add(nm)
        out.append((cid, nm, float(w)))
        if len(out) >= n:
            break
    return out


def describe_concepts(net, n: int = 12) -> str:
    """What ASH holds, from the concepts that mean something (grown, most used first, noise left out)."""
    cs = [c for c in net.concepts.values() if not is_noise(net, c.id) and c.origin == Origin.GROWN]
    cs.sort(key=lambda c: -(c.activations or 0))
    names: List[str] = []
    for c in cs:
        nm = name_of(net, c.id)
        if nm and nm not in names:
            names.append(nm)
        if len(names) >= n:
            break
    if not names:
        return "Nothing has grown yet from what we've talked about; I only hold the concepts built in for my tools and rules."
    return "What I've picked up from our talks, most used first: " + ", ".join(names) + "."
