"""
src/daemon/learn/proposals.py

N1 of documentation/plan-2026-11-30-remaining.md: the coverage queue shrinks itself. Lines really said to ASH that the language model answered (state/corpus.jsonl, via=model) are the ones no feature
reached. For each, the nearest feature by the sentence encoder is found; ASH asks "I had to ask the model about 'x' (3 times). Is that <feature>?" -- a yes teaches that wording to the meaning chooser
(which keeps it), a no is remembered so it is not offered again. No wording is written by hand and nothing is run: a yes only teaches.

    asks(text)                                   "what have you not understood", "teach yourself from what you missed"
    candidates(rows, nearest, declined, ...)     [{"text", "n", "label", "score"}] best first
    Declined(path)                               the lines already said no to
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Set

_ASK = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what\s+have\s+you\s+not\s+understood|what\s+(?:lines\s+)?(?:did|do)\s+you\s+(?:not\s+understand|miss)|teach\s+yourself(?:\s+from\s+what\s+you\s+missed)?|what\s+should\s+you\s+learn\s+from\s+me)\W*$", re.I)
MIN_SCORE = 0.38          # nearer than this to a feature is worth asking about; further is simply a question for the model


def asks(text: str) -> bool:
    return bool(_ASK.match((text or "").strip()))


class Declined:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self.items: Set[str] = set()
        if path and os.path.exists(path):
            try:
                self.items = set(json.load(open(path, encoding="utf-8")))
            except (OSError, ValueError):
                pass

    def add(self, text: str) -> None:
        self.items.add(" ".join((text or "").lower().split()))
        if self.path:
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                json.dump(sorted(self.items), open(self.path, "w", encoding="utf-8"))
            except OSError:
                pass

    def __contains__(self, text: str) -> bool:
        return " ".join((text or "").lower().split()) in self.items


def candidates(rows: Iterable[Dict[str, Any]], nearest: Callable[[str], Dict[str, Any]], declined: Declined, limit: int = 5) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        t = str(r.get("text", ""))
        if r.get("via") != "model" or r.get("expect") or not t or t in declined or asks(t) or len(t.split()) < 2 or len(t.split()) > 14:
            continue
        near = nearest(t) or {}
        if near.get("near") and near["near"] != "proposals" and float(near.get("near_score", 0)) >= MIN_SCORE:
            out.append({"text": t, "n": int(r.get("n", 1)), "label": near["near"], "score": float(near["near_score"])})
    out.sort(key=lambda c: (-c["n"], -c["score"]))
    return out[:limit]


def question(c: Dict[str, Any], phrase: str) -> str:
    times = "" if c["n"] <= 1 else f" ({c['n']} times)"
    return f"I had to ask the model about “{c['text']}”{times}. Is that “{phrase}”? Say yes and I'll know it next time, no and I won't ask again."
