"""
src/daemon/agenda/planning.py

Planning and separating tasks (ideas-2026-12-01 items 9-12), on top of the projects space (projects.py):

    parse(text)                 ("breakdown", goal) | ("next", "") | ("blocking", "") | ("tick", ordinal|text) | ("timebox", minutes) | ("howlong", "")  or None
    steps_from_learned(store, goal)   3-7 ordered steps from a learned plan (a lesson whose summary is a numbered or first/then list), or []
    strict_prompt(goal)         what the model is asked, once, in a strict list format
    parse_list(text)            the numbered / bulleted lines of the model's answer -> up to 7 steps
    propose(goal, steps)        what is said and kept pending a yes
    commit(projects, name, steps)   the steps become the project's to-dos, with ids (order kept)
    blockers(project, logic)    {todo text: [prerequisite texts not yet done]} read from the to-do order and the logic engine's implies rules
    next_up(project, logic)     the first undone to-do whose prerequisites are done
    blocking(project, logic)    the undone to-do that blocks the most others
    tick(project, which)        mark the nth / the matching to-do done
    timebox(project, minutes)   [(start_offset_min, minutes, text)] with a break after every second box; howlong = their sum
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but|now)[,\s]+)*(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?"
_BREAK = re.compile(_Q + r"(?:break|chunk|split|divide|cut)\s+(?:this|that|it|(?P<g>.{3,100}?))\s+(?:down|up)(?:\s+into\s+(?:smaller\s+)?(?:steps|tasks|pieces|chunks|parts))?\W*$|"
                    + _Q + r"(?:break|chunk|split|divide)\s+(?:down\s+)?(?P<g2>.{3,100}?)\s+(?:down\s+)?into\s+(?:smaller\s+)?(?:steps|tasks|pieces|chunks|parts)\W*$|"
                    + _Q + r"(?:plan|list)\s+(?:the\s+)?steps\s+(?:for|to)\s+(?P<g3>.{3,100}?)\W*$", re.I)
_NEXT = re.compile(_Q + r"(?:what(?:'s|\s+is)|what\s+should\s+i\s+do|which\s+is)\s+(?:my\s+)?next(?:\s+(?:step|task|thing|to-?do))?(?:\s+to\s+do)?\W*$|" + _Q + r"what\s+(?:do|should)\s+i\s+(?:do|work\s+on|tackle)\s+next\W*$", re.I)
_BLOCK = re.compile(_Q + r"what(?:'s|\s+is)\s+blocking\s+(?:me|us|the\s+project|my\s+project)\W*$|" + _Q + r"what(?:'s|\s+is)\s+(?:holding|stopping)\s+me\s+(?:up|back)\W*$|" + _Q + r"what\s+is\s+the\s+bottleneck\W*$", re.I)
_ORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "last": -1, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}
_TICK = re.compile(_Q + r"(?:i(?:'m|\s+am|'ve|\s+have)\s+)?(?:done|finished|through)\s+(?:with\s+)?(?:the\s+)?(?P<o>" + "|".join(_ORDS) + r")\s+(?:one|step|task|thing)\W*$|"
                   + _Q + r"(?:tick|check|cross)\s+off\s+(?:the\s+)?(?P<o2>" + "|".join(_ORDS) + r")\s+(?:one|step|task|thing)\W*$|"
                   + _Q + r"(?:tick|check|cross)\s+off\s+(?P<t>.{3,80}?)\W*$", re.I)
_BOX = re.compile(_Q + r"(?:give|make|set|put)\s+(?:each|every)\s+(?:of\s+)?(?:those|these|them|one|task|step)?\s*(?:of\s+them\s+)?(?:a\s+)?(?:box\s+of\s+)?(?P<m>\d{1,3})\s*(?:minutes?|mins?)\b.*$|"
                  + _Q + r"time[\s-]?box\s+(?:them|those|these|each|the\s+(?:tasks|steps))\s*(?:at|to|for)?\s*(?P<m2>\d{1,3})?\s*(?:minutes?|mins?)?\W*$", re.I)
_HOWLONG = re.compile(_Q + r"how\s+long\s+(?:will|would|does|is)\s+(?:this|that|it|the\s+project|my\s+project)\s*(?:take|going\s+to\s+take)?\W*$", re.I)


def parse(text: str) -> Optional[Tuple[str, Any]]:
    t = (text or "").strip()
    if not t or len(t.split()) > 22:
        return None
    m = _BREAK.match(t)
    if m:
        return "breakdown", (m.group("g") or m.group("g2") or m.group("g3") or "").strip(" .?!")
    if _NEXT.match(t):
        return "next", ""
    if _BLOCK.match(t):
        return "blocking", ""
    m = _TICK.match(t)
    if m:
        o = (m.group("o") or m.group("o2") or "").lower()
        return "tick", _ORDS[o] if o else (m.group("t") or "").strip()
    m = _BOX.match(t)
    if m:
        return "timebox", int(m.group("m") or m.group("m2") or 25)
    if _HOWLONG.match(t):
        return "howlong", ""
    return None


def _words(s: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9+#]{3,}", s.lower()) if w not in ("how", "the", "and", "for", "make", "build", "with", "this", "that")]


def parse_list(text: str) -> List[str]:
    out: List[str] = []
    for ln in (text or "").splitlines():
        m = re.match(r"^\s*(?:\d{1,2}[.)]|[-*•])\s*(?P<s>.{3,140})$", ln)
        if m:
            out.append(re.sub(r"\s+", " ", m.group("s")).strip(" .;"))
    return out[:7]


def strict_prompt(goal: str) -> str:
    return (f"Break this goal into 3 to 7 ordered sub-tasks: {goal}\nAnswer ONLY as a numbered list, one short imperative step per line, no introduction, no commentary, no sub-points.")


def steps_from_learned(store: Any, goal: str) -> List[str]:
    ws = _words(goal)
    if not ws:
        return []
    for k, v in (getattr(store, "items", None) or {}).items():
        hay = (k + " " + str(v.get("summary", ""))).lower()
        if not all(w in hay for w in ws[:2]):
            continue
        summ = str(v.get("summary", ""))
        got = parse_list(chr(10).join(re.split(r"\s+(?=\d{1,2}[.)]\s)", summ)))
        if len(got) < 3:
            parts = [p.strip(" .;") for p in re.split(r"\b(?:first|then|next|after that|finally|lastly)\b[,:]?", summ, flags=re.I) if len(p.strip(" .;")) > 3]
            got = parts[:7] if len(parts) >= 3 else []
        if len(got) >= 3:
            return got[:7]
    return []


def propose(goal: str, steps: List[str], source: str) -> str:
    return f"Here's {goal or 'the goal'} in {len(steps)} steps ({source}): " + "; ".join(f"{i}. {s}" for i, s in enumerate(steps, 1)) + ". Keep them as a project? Say yes."


def commit(pj: Any, name: str, steps: List[str]) -> str:
    pj.create(name)
    k = pj.find(name) or name.lower()
    for i, s in enumerate(steps, 1):
        pj.add(k, "todo", s, extra=f"step {i}")
    return k


def _todos(p: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(p.get("todo", []))


def blockers(p: Dict[str, Any], logic: Any = None) -> Dict[str, List[str]]:
    """Each undone to-do waits for the ones before it that are not done (the order is the plan), and for any whose text an 'implies' rule names as a premise of it."""
    ts = _todos(p)
    out: Dict[str, List[str]] = {}
    for i, t in enumerate(ts):
        if t.get("done"):
            continue
        wait = [u["text"] for u in ts[:i] if not u.get("done")]
        for r in (getattr(logic, "rules", None) or []):
            concl = str(r.get("then", "")).lower()
            if concl and all(w in t["text"].lower() for w in _words(concl)[:2]) and _words(concl):
                for prem in r.get("if", []):
                    for u in ts:
                        if not u.get("done") and u is not t and _words(str(prem)) and all(w in u["text"].lower() for w in _words(str(prem))[:2]) and u["text"] not in wait:
                            wait.append(u["text"])
        out[t["text"]] = wait
    return out


def next_up(p: Dict[str, Any], logic: Any = None) -> Optional[str]:
    b = blockers(p, logic)
    for t in _todos(p):
        if not t.get("done") and not b.get(t["text"]):
            return t["text"]
    return None


def blocking(p: Dict[str, Any], logic: Any = None) -> Optional[Tuple[str, int]]:
    b = blockers(p, logic)
    count: Dict[str, int] = {}
    for waits in b.values():
        for w in waits:
            count[w] = count.get(w, 0) + 1
    if not count:
        return None
    k = max(count, key=lambda x: count[x])
    return k, count[k]


def tick(pj: Any, key: str, which: Any) -> Optional[str]:
    ts = [t for t in pj.items[key]["todo"] if not t.get("done")]
    if isinstance(which, int):
        if which == -1 and ts:
            t = ts[-1]
        else:
            alls = pj.items[key]["todo"]
            t = alls[which - 1] if 1 <= which <= len(alls) and not alls[which - 1].get("done") else None
    else:
        w = re.sub(r"\W+", " ", str(which).lower()).strip()
        t = next((x for x in ts if w and (w in re.sub(r"\W+", " ", x["text"].lower()) or re.sub(r"\W+", " ", x["text"].lower()) in w)), None)
    if t is None:
        return None
    t["done"] = True
    pj.save()
    return t["text"]


def timebox(p: Dict[str, Any], minutes: int) -> List[Tuple[int, int, str]]:
    out, at = [], 0
    for i, t in enumerate([t for t in _todos(p) if not t.get("done")]):
        out.append((at, minutes, t["text"]))
        at += minutes
        if i % 2 == 1:
            at += 5                                   # a five minute break after every second box
    return out


def total_minutes(boxes: List[Tuple[int, int, str]]) -> int:
    return (boxes[-1][0] + boxes[-1][1]) if boxes else 0
