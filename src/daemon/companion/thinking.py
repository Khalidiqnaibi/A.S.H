"""
src/daemon/companion/thinking.py

T2 of documentation/plan-2026-11-30-remaining.md: thinking out loud. "Let me think out loud" starts a session in which ASH stays quiet and keeps what is said, in order; "summarise that" gives the three points
that carry the most and the open questions (what was asked, doubted or left with "maybe"); "note that as an idea" keeps the last stretch under ideas; "I'm done thinking" ends it and says how much was kept.
Extractive and offline: no model is asked, nothing is rewritten, every point is a sentence the person said.

    Session            .start(now) .hear(text, now) .stop() .active
    points(lines, n)   the n sentences that carry the most (words that recur, once the filler is removed)
    open_questions(lines)
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional

_STOP = set("""a an the of to in on for and or but is are was were be been being it its this that these those with as by from at into than then so such can could will would may might shall should do does did
has have had not no only also very more most some any each every both other another which who whom what when where why how their there they them you your we our i me my he she his her just like really actually
basically kind sort yeah okay ok um uh well right""".split())
_OPEN = re.compile(r"\?\s*$|\b(?:i\s+wonder|not\s+sure|maybe|perhaps|should\s+i|what\s+if|i\s+don'?t\s+know|unclear|how\s+would|how\s+do\s+i|why\s+does|is\s+it\s+possible)\b", re.I)


def sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if len(s.split()) >= 3]


def points(lines: List[str], n: int = 3) -> List[str]:
    sents = [s for l in lines for s in sentences(l)]
    if not sents:
        return []
    freq = Counter(w for s in sents for w in re.findall(r"[a-z']{3,}", s.lower()) if w not in _STOP)
    scored = []
    for i, s in enumerate(sents):
        ws = [w for w in re.findall(r"[a-z']{3,}", s.lower()) if w not in _STOP]
        if not ws:
            continue
        scored.append((sum(freq[w] for w in set(ws)) / (len(ws) ** 0.5), i, s))
    top = sorted(scored, reverse=True)[:n]
    return [s for _, _, s in sorted(top, key=lambda x: x[1])]            # in the order they were said


def open_questions(lines: List[str], limit: int = 3) -> List[str]:
    out = []
    for l in lines:
        for s in sentences(l) or ([l.strip()] if l.strip().endswith("?") else []):
            if _OPEN.search(s) and s not in out:
                out.append(s)
    return out[:limit]


class Session:
    def __init__(self):
        self.active = False
        self.lines: List[str] = []
        self.started = 0.0
        self.last = 0.0

    def start(self, now: float) -> None:
        self.active, self.lines, self.started, self.last = True, [], now, now

    def hear(self, text: str, now: float) -> None:
        self.lines.append(re.sub(r"\s+", " ", text).strip())
        self.last = now

    def stop(self) -> int:
        n = len(self.lines)
        self.active = False
        return n

    def timed_out(self, now: float, idle_s: float = 1800.0) -> bool:
        return self.active and now - self.last > idle_s


class Ideas:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.items: List[Dict[str, Any]] = []
        if path and os.path.exists(path):
            try:
                self.items = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                self.items = []

    def add(self, text: str, now: float) -> int:
        self.items.append({"text": text[:1200], "at": round(now, 1)})
        if self.path:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                json.dump(self.items, open(self.path, "w", encoding="utf-8"), ensure_ascii=False)
            except OSError:
                pass
        return len(self.items)
