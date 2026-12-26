"""
src/daemon/recommender/engine.py

The model proposes, the code decides. Evidence is a numbered list built from what ASH holds (E1, E2, ...); the model is asked for JSON candidates that cite evidence ids; the code then drops what is
a duplicate, what ASH can already do, what was turned down before, and anything that cites evidence that does not exist -- and ranks what is left. A candidate that cites real evidence is "sourced";
one that cites none is a guess, shown as one, and only if the kind allows it. With no model (not installed, or the machine too full) the evidence itself is the candidate list, so the answer is
still something ASH recorded rather than something invented. No network anywhere in here.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

from .spec import Kind

logger = logging.getLogger("ash.daemon.recommender.engine")

SYSTEM = ("You recommend what comes next, using ONLY the evidence you are given. You do not invent evidence. "
          "You output exactly one JSON object and nothing else.")


@dataclass
class Evidence:
    id: str
    text: str
    weight: float = 1.0                 # how strong it is: times asked, times missing


@dataclass
class Item:
    title: str
    why: str
    evidence: List[str] = field(default_factory=list)
    sourced: bool = False
    effort: str = ""
    risk: str = ""
    score: float = 0.0


@dataclass
class Result:
    items: List[Item]
    used_model: bool
    note: str = ""


def tokens(s: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9']{3,}", (s or "").lower()))


def similar(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def covers(a: str, b: str) -> bool:
    """One says no more than the other (two words at least, or the match means nothing): "read mail aloud" against "You asked me to be able to: read my mail aloud"."""
    ta, tb = tokens(a), tokens(b)
    return len(ta) >= 2 and len(tb) >= 2 and (ta <= tb or tb <= ta)


def number(evidence: Sequence[Any]) -> List[Evidence]:
    """(text, weight) pairs or Evidence made into E1, E2, ... in the order given."""
    out: List[Evidence] = []
    for i, e in enumerate(evidence, 1):
        if isinstance(e, Evidence):
            out.append(Evidence(f"E{i}", e.text, e.weight))
        else:
            text, w = (e if isinstance(e, tuple) else (e, 1.0))
            out.append(Evidence(f"E{i}", str(text), float(w)))
    return out


def build_prompt(kind: Kind, goal: str, evidence: Sequence[Evidence], have: Sequence[str], turned_down: Sequence[str], n: int) -> str:
    ev = "\n".join(f"{e.id}: {e.text}" for e in evidence) or "(none)"
    hv = "; ".join(list(have)[:40]) or "(nothing listed)"
    td = "; ".join(list(turned_down)[:15]) or "(nothing)"
    return (f"Recommend up to {n} {kind.noun}s. {kind.aim}\n"
            f"GOAL: {goal or '(none stated: use the evidence)'}\n"
            f"EVIDENCE (cite these ids, never anything else):\n{ev}\n"
            f"ALREADY HAVE OR DONE (do not repeat): {hv}\n"
            f"TURNED DOWN BEFORE (do not repeat): {td}\n"
            'Answer as {"items": [{"title": "<short>", "why": "<one sentence>", "evidence": ["E1"], "effort": "small|medium|large", "risk": "low|medium|high"}]}\nJSON:')


_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S)


def parse(text: str) -> List[Dict[str, Any]]:
    """The candidates in a model's answer; [] when it holds none. Tolerates a fence and words around the object."""
    t = (text or "").strip()
    m = _FENCE.search(t)
    if m:
        t = m.group(1)
    else:
        a, b = t.find("{"), t.rfind("}")
        if a < 0 or b <= a:
            return []
        t = t[a:b + 1]
    try:
        obj = json.loads(t)
    except ValueError:
        return []
    items = obj.get("items") if isinstance(obj, dict) else None
    return [i for i in items if isinstance(i, dict)] if isinstance(items, list) else []


def check_and_rank(kind: Kind, goal: str, raw: Iterable[Dict[str, Any]], evidence: Sequence[Evidence], have: Sequence[str], turned_down: Sequence[str],
                   n: Optional[int] = None) -> List[Item]:
    n = n or kind.shown
    known = {e.id: e for e in evidence}
    out: List[Item] = []
    for r in raw:
        title = re.sub(r"\s+", " ", str(r.get("title") or "")).strip()
        why = re.sub(r"\s+", " ", str(r.get("why") or "")).strip()
        if not title or not why or len(title) > 120:
            continue
        cited = [str(x) for x in (r.get("evidence") or []) if str(x) in known] if isinstance(r.get("evidence"), list) else []
        sourced = bool(cited)
        if not sourced and not kind.unsourced_ok:
            continue
        if any(similar(title, h) >= 0.7 or covers(title, h) for h in have) or any(similar(title, d) >= 0.6 or covers(title, d) for d in turned_down):
            continue
        if any(similar(title, o.title) >= 0.6 or covers(title, o.title) for o in out):
            continue
        strength = sum(known[c].weight for c in cited)
        score = (2.0 if sourced else 0.0) + min(strength, 6.0) * 0.4 + 3.0 * similar(goal, f"{title} {why}")
        out.append(Item(title, why, cited, sourced, str(r.get("effort") or "")[:12], str(r.get("risk") or "")[:12], round(score, 3)))
    out.sort(key=lambda i: -i.score)
    return out[:n]


def from_evidence(kind: Kind, goal: str, evidence: Sequence[Evidence], have: Sequence[str], turned_down: Sequence[str]) -> List[Item]:
    """No model: the strongest evidence, as it was recorded."""
    raw = [{"title": e.text, "why": "from what I recorded", "evidence": [e.id]} for e in sorted(evidence, key=lambda e: -e.weight)]
    return check_and_rank(kind, goal, raw, evidence, have, turned_down)


def run(kind: Kind, goal: str, evidence: Sequence[Any], have: Sequence[str], turned_down: Sequence[str], llm: Optional[Callable[[str, str], str]]) -> Result:
    ev = number(evidence)
    if llm is None:
        return Result(from_evidence(kind, goal, ev, have, turned_down), False, "model unavailable")
    try:
        text = llm(build_prompt(kind, goal, ev, have, turned_down, kind.shown), SYSTEM)
    except Exception:
        logger.debug("recommender model call failed", exc_info=True)
        return Result(from_evidence(kind, goal, ev, have, turned_down), False, "model failed")
    items = check_and_rank(kind, goal, parse(text), ev, have, turned_down)
    if not items:
        return Result(from_evidence(kind, goal, ev, have, turned_down), False, "model gave nothing usable")
    return Result(items, True)
