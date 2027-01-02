"""
src/daemon/memory/wishes.py

T3 of documentation/plan-2026-11-30-remaining.md: idea capture. "I want you to be able to read my emails aloud", "you should be able to track my gym days", "I wish you could translate what I say" is kept as a
request (state/wishes.json) with when it was said; if ASH can already do it (the meaning router reaches a feature with it) it says so instead; "what have I asked you to add" lists them, "forget wish 2" removes one,
"I asked you for that" (done) marks one done. Nothing is installed or changed: the list is what a person (or a coding session) reads next.

    capture(text)            -> the wish said, or None when the line is not one
    Wishes(path, clock).add(text) / .rows() / .remove(n) / .done(n)
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

_LEAD = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|also|oh|okay|ok)[,\s]+)*"
_WISH = [
    re.compile(_LEAD + r"(?:i\s+(?:want|need|would\s+like|'d\s+like)\s+(?:you|ash)\s+to\s+be\s+able\s+to|(?:you|ash)\s+(?:should|ought\s+to|must)\s+(?:also\s+)?be\s+able\s+to|(?:i\s+)?wish\s+(?:you|ash)\s+could|it\s+would\s+be\s+(?:great|nice|cool|useful|good)\s+if\s+(?:you|ash)\s+could|(?:you|ash)\s+should\s+(?:also\s+)?learn\s+to)\s+(?P<w>.{4,200})$", re.I),
    re.compile(_LEAD + r"(?:add|build|make)\s+(?:a\s+|an\s+)?(?:new\s+)?(?:feature|ability|skill|capability)\s+(?:to|for|that|so\s+that|where)\s+(?P<w>.{4,200})$", re.I),
]
# 29 Dec: "What are the things I told you to add?" was answered from a research paper.
_LIST = re.compile(_LEAD + r"(?:what\s+(?:(?:are|were)\s+(?:all\s+)?the\s+(?:things|features)\s+(?:that\s+)?)?(?:have\s+i|did\s+i|i(?:['\u2019]ve|\s+have)?)\s+(?:ask(?:ed)?|tell|told)\s+(?:you|ash)\s+to\s+add"
                   r"(?:\s+to\s+(?:you|yourself|ash))?|(?:tell|show|read|give)\s+(?:me\s+)?(?:all\s+)?(?:the|my)\s+wishes|list\s+(?:all\s+)?(?:the\s+|my\s+)?wishes|what\s+are\s+(?:all\s+)?(?:the|my)\s+wishes|what(?:'s|\s+is)\s+on\s+(?:my|the)\s+wish\s*list|show\s+(?:me\s+)?(?:my|the)\s+wish\s*list|what\s+features\s+have\s+i\s+(?:asked|wished)\s+for)\W*$", re.I)
_FORGET_MANY = re.compile(_LEAD + r"(?:forget|drop|remove|delete|cancel)\s+(?:wish(?:es)?\s+)?(?:numbers?\s+)?(?P<ns>\d{1,3}(?:\s*(?:,|and|&|to|-|through)\s*\d{1,3})+)\W*$", re.I)
_FORGET_BARE = re.compile(_LEAD + r"(?:forget|drop|remove|delete|cancel)\s+(?P<ns>\d{1,3}(?:\s*(?:,|and|&|to|-|through)\s*\d{1,3})*)\W*$", re.I)
_FORGET_ALL = re.compile(_LEAD + r"(?:forget|drop|remove|delete|clear)\s+(?:all|every)\s+(?:of\s+)?(?:the\s+|my\s+)?wish(?:es)?\W*$", re.I)
_FORGET = re.compile(_LEAD + r"(?:forget|drop|remove|delete|cancel)\s+wish\s+(?:number\s+)?(?P<n>\d{1,3})\W*$", re.I)


def capture(text: str) -> Optional[str]:
    t = (text or "").strip()
    if len(t) > 300:
        return None
    for rx in _WISH:
        m = rx.match(t)
        if m:
            return re.sub(r"\s+", " ", m.group("w")).strip(" .!?")
    return None


def asks_list(text: str) -> bool:
    return bool(_LIST.match((text or "").strip()))


def forget_many(text: str, bare_ok: bool = False, count: int = 0) -> List[int]:
    """The wish numbers a line drops: "delete wishes 1, 2 and 3", "forget 1 to 3", "forget all wishes"; bare numbers ("delete 1, 2 and 3") only right after the list was read out."""
    t = (text or "").strip()
    if _FORGET_ALL.match(t):
        return list(range(1, count + 1))
    m = _FORGET_MANY.match(t) or (_FORGET_BARE.match(t) if bare_ok else None)
    if not m:
        return []
    out = set()
    for tok in re.findall(r"\d{1,3}(?:\s*(?:to|through|-)\s*\d{1,3})?", m.group("ns")):
        ends = [int(x) for x in re.split(r"\s*(?:to|through|-)\s*", tok)]
        out.update(range(ends[0], ends[-1] + 1) if len(ends) == 2 and 0 <= ends[-1] - ends[0] <= 50 else ends)
    return sorted(out)


def forget_n(text: str) -> Optional[int]:
    m = _FORGET.match((text or "").strip())
    return int(m.group("n")) if m else None


_ABOUT = re.compile(_LEAD + r"(?:what|which|how|when|why|tell\s+me|show\s+me|read|explain)\b(?P<mid>.{0,60}?)\b(?:request|wish)\s+(?:number\s+|#\s*)?(?P<n>\d{1,3})\W*$", re.I)


def about_n(text: str) -> Optional[int]:
    """The number in a question about one request: "how would we go about doing request 7", "what is wish 2". ASH says "Noted as request 7" and then did not know what request 7 was."""
    m = _ABOUT.match((text or "").strip())
    if not m or re.search(r"\b(?:forget|drop|remove|delete|cancel)\b", m.group("mid"), re.I):
        return None
    return int(m.group("n"))


class Wishes:
    def __init__(self, path: Optional[str] = None, clock=time.time):
        self.path, self.clock = path, clock
        self.items: List[Dict[str, Any]] = []
        if path and os.path.exists(path):
            try:
                self.items = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                self.items = []

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump(self.items, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def add(self, text: str) -> Dict[str, Any]:
        for it in self.items:
            if it["text"].lower() == text.lower():
                it["n"] = it.get("n", 1) + 1                   # said again: counted, not listed twice
                self.save()
                return it
        it = {"text": text, "at": round(self.clock(), 1), "n": 1}
        self.items.append(it)
        self.save()
        return it

    def remove(self, n: int) -> Optional[Dict[str, Any]]:
        if 1 <= n <= len(self.items):
            it = self.items.pop(n - 1)
            self.save()
            return it
        return None

    def say_list(self) -> str:
        if not self.items:
            return "You haven't asked me to add anything yet. Say “I want you to be able to ...” and I'll keep it."
        return "What you've asked me to add:\n" + "\n".join(f"{i}. {w['text']}" + (f" (asked {w['n']} times)" if w.get("n", 1) > 1 else "") for i, w in enumerate(self.items, 1))
