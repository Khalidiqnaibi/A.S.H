"""
src/daemon/learn/learned.py

L0 of documentation/plan-2026-11-30-remaining.md: one numbered list of what ASH has learned (lessons, then skills), each with where it came from and how long ago, so that a thing can be forgotten or
corrected BY NUMBER while the list is on the screen: "forget number 2", "drop the third one", "change number 1 to <text>". The list is the context those short lines need.

    rows(store, skills, now)             [{"n", "kind", "name", "source", "age", "text"}] newest first
    listing(rows, limit)                 the text said or shown
    pick(text, rows)                     ("forget"|"edit"|"miss"|None, [row], new_text)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5, "sixth": 6, "6th": 6, "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10,
        "last": -1}
_N = r"(?:number\s+|no\.?\s+|#\s*|item\s+|lesson\s+)?(?P<n>\d{1,3}|" + "|".join(sorted(_ORD, key=len, reverse=True)) + r")(?:\s+(?:one|lesson|item|skill))?"
_FORGET = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:forget|drop|delete|remove|get\s+rid\s+of|scrap)\s+(?:the\s+)?" + _N + r"\W*$", re.I)
_EDIT = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:change|edit|correct|fix|rewrite)\s+(?:the\s+)?" + _N + r"\s+(?:to|so\s+it\s+says|:)\s+(?P<t>.{4,400})$", re.I)
_SHOW = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:show|list|give)\s+(?:me\s+)?(?:everything|all|what)\s+(?:that\s+)?(?:you(?:'ve|\s+have)?\s+)?learn", re.I)


def asks(text: str) -> bool:
    return bool(_SHOW.match((text or "").strip()))


def age(at: float, now: float) -> str:
    if not at:
        return "some time ago"
    d = max(0.0, now - float(at))
    for secs, name in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if d >= secs:
            n = int(d // secs)
            return f"{n} {name}{'s' if n != 1 else ''} ago"
    return "just now"


def rows(store, skills, now: float) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for k in sorted(store.items, key=lambda k: -float(store.items[k].get("at", 0) or 0)):
        v = store.items[k]
        out.append({"kind": "lesson", "name": k, "source": str(v.get("source", "")), "age": age(v.get("at", 0), now), "text": str(v.get("summary", ""))})
    for k, v in sorted((getattr(skills, "skills", None) or {}).items()):
        out.append({"kind": "skill", "name": k, "source": "a skill", "age": "", "text": str((v or {}).get("description", "") if isinstance(v, dict) else "")})
    for i, r in enumerate(out, 1):
        r["n"] = i
    return out


def listing(rs: List[Dict[str, Any]], limit: int = 12) -> str:
    if not rs:
        return "I haven't learned anything yet."
    lines = [f"{r['n']}. {r['name']} -- {r['source'] or 'unknown source'}{', ' + r['age'] if r['age'] else ''}" for r in rs[:limit]]
    more = f" ...and {len(rs) - limit} more." if len(rs) > limit else ""
    return "What I've learned:\n" + "\n".join(lines) + more + "\nSay “forget number 2” or “change number 1 to ...”."


def _index(m, rs) -> Optional[Dict[str, Any]]:
    w = m.group("n").lower()
    n = int(w) if w.isdigit() else _ORD.get(w)
    if n == -1:
        return rs[-1] if rs else None
    return rs[n - 1] if n and 1 <= n <= len(rs) else None


def pick(text: str, rs: List[Dict[str, Any]]) -> Tuple[Optional[str], List[Dict[str, Any]], str]:
    t = (text or "").strip()
    m = _EDIT.match(t)
    if m:
        r = _index(m, rs)
        return ("edit", [r], m.group("t").strip()) if r else ("miss", [], "")
    m = _FORGET.match(t)
    if m:
        r = _index(m, rs)
        return ("forget", [r], "") if r else ("miss", [], "")
    return None, [], ""
