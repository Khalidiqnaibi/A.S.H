"""
src/daemon/claims.py

M4 of documentation/design-2026-12-01-mind-as-the-driver.md: what the person SAYS is kept as a claim, with who said it, how strongly and when -- not only as an episode nobody can ask for.

2 Dec 13:35: "I have a CBU on the working motherboard for an ARM chip for a phone" was said at 13:30; at 13:35 "what did I tell you about my ARM chips and CPU" got "You haven't told me anything".
1 Dec 15:15: "what do you remember about my conspiracy theory" returned the sentence as a quote. A claim is a statement about a subject, kept apart from questions, found by topic, with a status
(open, supported, challenged, dropped) so the next day "what do you remember about my idea" gives the claim, its parts and where it stands.

    Claims(path, clock).add(text, topic, kind="fact"|"belief", strength, polarity) -> id    (the same sentence again strengthens, never duplicates)
    .for_topic(topic)  .all()  .set_status(id, status)  .drop(id)  .describe(claim) -> one line
    sentences(text)    the statements of a line, without its questions
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional

STATUSES = ("open", "supported", "challenged", "dropped")
_STOP = {"the", "and", "for", "with", "about", "from", "that", "this", "what", "how", "your", "you", "are", "was", "were", "have", "has", "had", "but", "not", "can", "will", "all", "any"}


def sentences(text: str) -> List[str]:
    """The statements of a line: split into sentences, questions dropped ("I have a CBU on the motherboard. How can I use it?" -> the first)."""
    q = re.compile(r"^\W*(?:(?:and|so|but|ok(?:ay)?)[,\s]+)*(?:ash[,\s]+)?(?:what|who|whom|whose|which|how|why|when|where|tell\s+me|show\s+me|do\s+you|can\s+you|could\s+you|did\s+you|have\s+you|is\s|are\s|was\s|were\s|does\s|should\s|shall\s|would\s|could\s|will\s|may\s|might\s|am\s|help\s+me|can\s|any\s)", re.I)
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", str(text or "").strip()) if p.strip() and not p.strip().endswith("?") and not q.match(p.strip())]


def _words(s: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9+#]{3,}", str(s or "").lower()):
        if w not in _STOP:
            out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def _key(text: str) -> str:
    return " ".join(_words(text))


class Claims:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path = path
        self.clock = clock
        self.items: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                self.items = {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
        except (OSError, ValueError):
            self.items = {}

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as fh:
                json.dump(self.items, fh, ensure_ascii=False, indent=1)
        except OSError:
            pass

    def add(self, text: str, topic: str = "", kind: str = "fact", strength: float = 0.65, polarity: int = 1) -> Optional[str]:
        t = " ".join(str(text or "").split()).strip()
        k = _key(t)
        if not t or len(k.split()) < 3:
            return None
        for cid, c in self.items.items():
            if c.get("key") == k and c.get("status") != "dropped":
                c["n"] = int(c.get("n", 1)) + 1
                c["at"] = self.clock()
                c["strength"] = max(float(c.get("strength", 0.0)), float(strength))
                self.save()
                return cid
        cid = "c%d" % (len(self.items) + 1)
        while cid in self.items:
            cid += "x"
        self.items[cid] = {"text": t[:300], "key": k, "topic": (topic or "").strip().lower(), "kind": kind, "strength": round(float(strength), 2), "polarity": int(polarity),
                           "status": "open", "holder": "user", "at": self.clock(), "n": 1}
        self.save()
        return cid

    def all(self, live: bool = True) -> List[Dict[str, Any]]:
        rows = [dict(c, id=i) for i, c in self.items.items() if not live or c.get("status") != "dropped"]
        return sorted(rows, key=lambda r: -float(r.get("at", 0.0)))

    def for_topic(self, topic: str, limit: int = 4) -> List[Dict[str, Any]]:
        """The claims about a topic, newest first: the topic's own words (plurals matched) all appear in the claim, or it is the claim's recorded topic."""
        ws = _words(topic)
        if not ws:
            return []
        out = []
        for c in self.all():
            hay = set(_words(c.get("text", "")) + _words(c.get("topic", "")))
            if all(w in hay for w in ws):
                out.append(c)
        return out[:limit]

    def replace(self, old: str, new: str) -> bool:
        """A correction ("I meant CPU") rewrites the claim it corrects instead of keeping the misheard one beside it."""
        k = _key(old)
        for c in self.items.values():
            if c.get("key") == k and c.get("status") != "dropped":
                c["text"], c["key"] = " ".join(str(new).split())[:300], _key(new)
                self.save()
                return True
        return False

    def set_status(self, cid: str, status: str) -> bool:
        if cid in self.items and status in STATUSES:
            self.items[cid]["status"] = status
            self.save()
            return True
        return False

    def drop(self, cid: str) -> bool:
        return self.set_status(cid, "dropped")

    @staticmethod
    def describe(c: Dict[str, Any]) -> str:
        how = "strongly" if float(c.get("strength", 0)) >= 0.8 else "tentatively" if float(c.get("strength", 0)) < 0.5 else ""
        kind = "You believe" if c.get("kind") == "belief" else "You told me"
        st = "" if c.get("status") == "open" else f" [{c.get('status')}]"
        return f"{kind}{' ' + how if how else ''}: “{str(c.get('text', ''))[:160]}”{st}"
