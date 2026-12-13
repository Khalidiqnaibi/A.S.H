"""
src/daemon/memory/mindnames.py

M0 of documentation/design-2026-12-01-mind-as-the-driver.md: name the concepts the mind grew. A grown concept is a cluster of sentences (its `seed_text` and up to three `exemplars`) with no label, so nothing can say what it is
ABOUT. This reads the sentences, keeps the words that carry the topic (no model, no tagger: stop words, filler, auxiliaries and bare gerunds are dropped, capitalised and longer words weigh more), and gives each cluster
a name, a kind (question / statement / command / personal), a one-line gloss (its most typical sentence) and a `junk` flag for clusters that are not subjects at all ("That didn't happen.", "So, here we go, hush in, move it.").
Nothing is written into the concept graph: the names live in a small sidecar file that is rebuilt (cheap) whenever the graph changes, so a bad name can never corrupt the brain.

    name_text(sentence) -> (name, quality 0..1)
    build(graph_dict) -> {concept_id: {"name","kind","gloss","junk","support"}}
    Names(path).refresh(graph_dict) / .get(id) / .find(phrase) -> concept ids whose name matches
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

_STOP = set("""a an the and or but if so then than that this these those it its it's i i'm i've i'll i'd me my mine you your yours you're we us our they them their he she him her his hers is am are was were be been being
do does did done doing have has had having can could will would shall should may might must to of in on at by for with from into onto over under about as not no yes ok okay please just really very also too again still
what when where who whom whose which why how there here any some more most much many other such only own same all both each few every one ones thing things stuff something anything nothing everything lot bit little kind sort
now today tonight tomorrow yesterday soon later already yet ever never always often sometimes maybe perhaps actually basically especially currently exactly mostly mainly simply honestly literally probably definitely
out up down off away back over nope nah yeah yep hey hi hello well oh uh um hmm like likes love loves hate hates get got go going gone went come came let lets let's make made want wanted need needed know knew think thought say said tell told see saw look looked take took give gave
didn't don't doesn't isn't wasn't aren't can't won't wouldn't couldn't shouldn't hadn't hasn't haven't happen happened happens here's there's that's what's who's how's""".split())
_COMMAND = set("open close play pause stop start switch find search learn teach remember remind set turn check clean undo run call try test show list forget read".split())
_Q = re.compile(r"^\W*(?:what|who|whom|whose|which|why|how|when|where|is|are|do|does|did|can|could|will|would|should)\b|\?\s*$", re.I)
_PERSONAL = re.compile(r"\b(?:i|i'm|i've|my|me|we|we'll|user|khalid)\b", re.I)
_WORD = re.compile(r"[A-Za-z0-9+#][A-Za-z0-9+#'.-]*")


def _content(word: str, first: bool) -> Optional[float]:
    """Weight of a word as a topic word, or None when it cannot name a topic."""
    w = word.strip(".-'").lower()
    w = re.sub(r"'s$", "", w)
    if len(w) < 2 or w in _STOP or w.replace("'", "") in _STOP:
        return None
    if first and w in _COMMAND:
        return None                                   # a leading command verb ("clean a little") is not a subject
    if w.endswith("ing") and len(w) <= 9 and not word[0].isupper():
        return None                                   # "trying", "watching": what is being done, not what it is about
    weight = 1.0
    if word[0].isupper() and not first:
        weight += 2.0                                 # a name in the middle of a sentence
    if any(ch.isdigit() for ch in w):
        weight += 1.0
    if len(w) >= 6:
        weight += 0.5
    return weight


def name_text(sentence: str) -> Tuple[str, float]:
    """The topic of one sentence in up to three words, and how sure that is (0..1)."""
    ws = _WORD.findall(sentence or "")
    runs: List[List[Tuple[str, float]]] = []
    cur: List[Tuple[str, float]] = []
    for i, w in enumerate(ws):
        c = _content(w, i == 0)
        if c is None:
            if cur:
                runs.append(cur)
            cur = []
        else:
            cur.append((re.sub(r"'s$", "", w.strip(".-'")), c))
    if cur:
        runs.append(cur)
    if not runs:
        return "", 0.0
    best = max(runs, key=lambda r: (sum(c for _, c in r[:3]), len(r)))[:3]
    score = sum(c for _, c in best)
    return " ".join(w for w, _ in best).lower(), min(1.0, score / 2.0)


def _kind(sentence: str) -> str:
    s = sentence or ""
    if _Q.search(s) or re.search(r"^\W*(?:\w+\s+){0,2}(?:what|who|which|how|why|where|when)\b", s, re.I):
        return "question"
    first = (_WORD.findall(s) or [""])[0].lower()
    if first in _COMMAND:
        return "command"
    if _PERSONAL.search(s):
        return "personal"
    return "statement"


def _vote(sentences: List[str]) -> Tuple[str, float]:
    """The name most of a cluster's sentences agree on, else the best single one."""
    cands: Dict[str, List[float]] = {}
    for s in sentences:
        n, q = name_text(s)
        if n:
            cands.setdefault(n, []).append(q)
    if not cands:
        return "", 0.0
    n = max(cands, key=lambda k: (len(cands[k]), max(cands[k])))
    return n, max(cands[n])


def build(graph: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
    cs = graph.get("concepts") or {}
    items = list(cs.values()) if isinstance(cs, dict) else list(cs)
    out: Dict[int, Dict[str, Any]] = {}
    for c in items:
        cid = int(c.get("id"))
        if c.get("label"):                                # core/intent concepts already have a name
            out[cid] = {"name": str(c["label"]), "kind": "system", "gloss": "", "junk": False, "support": int(c.get("activations") or 0)}
            continue
        sents = [str(e[1]) for e in (c.get("exemplars") or []) if len(e) == 2] + [str(c.get("seed_text") or "")]
        sents = [s for s in sents if s.strip()]
        name, q = _vote(sents)
        gloss = sents[0].strip() if sents else ""
        try:
            from .mind import is_system
            system = is_system(c)
        except Exception:
            system = False
        kind = _kind(gloss)
        junk = system or not name or q < 0.45 or len(name) < 3
        if name and " " not in name and kind != "question" and not re.search(r"(?<!^)(?<![.!?] )\b" + re.escape(name) + r"\b", " ".join(w for w in _WORD.findall(gloss) if w[:1].isupper()), re.I):
            junk = True                                   # a lone lower-case word from a statement ("clean", "hush") is not a subject
        out[cid] = {"name": name or f"c{cid}", "kind": "system" if system else kind, "gloss": gloss[:140], "junk": bool(junk), "support": int(c.get("activations") or 0)}
    return out


class Names:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.by_id: Dict[int, Dict[str, Any]] = {}
        if path and os.path.exists(path):
            try:
                self.by_id = {int(k): v for k, v in json.load(open(path, encoding="utf-8")).items()}
            except (OSError, ValueError):
                self.by_id = {}

    def refresh(self, graph: Dict[str, Any]) -> int:
        self.by_id = build(graph)
        if self.path:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                tmp = self.path + ".tmp"
                json.dump({str(k): v for k, v in self.by_id.items()}, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
                os.replace(tmp, self.path)
            except OSError:
                pass
        return sum(1 for v in self.by_id.values() if not v["junk"])

    def get(self, cid: int) -> Optional[Dict[str, Any]]:
        return self.by_id.get(int(cid))

    def find(self, phrase: str) -> List[int]:
        p = re.sub(r"\s+", " ", (phrase or "").lower()).strip()
        if not p:
            return []
        return [i for i, v in self.by_id.items() if not v["junk"] and (p == v["name"] or p in v["name"].split() or v["name"] in p.split())]
