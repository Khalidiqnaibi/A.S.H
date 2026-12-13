"""
src/daemon/memory/memrecall.py

One recall over everything ASH keeps (documentation/brain-50-changes.md #5, #11, #12, #17): episodes of what happened, the people, the notes, what was learned,
and the where-engine's day maps -- each hit with where it came from, when, and how sure.

    eps = Episodes(path, clock)              every exchange as an episode: when, what was said, what ASH did, the subject, where (the window), how it went
    eps.add(heard, said, topic, where, route, sure)
    recall(rt, cue, k=5) -> [Hit]            a partial cue ("the pi thing") brings back the whole of what matched, best first

Nothing here calls a model. Matching is by shared content words (stemmed), so "raspberry" finds "Raspberry Pi"; the where-engine adds meaning when an embedder is set.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

KEEP = 4000
_STOP = {"the", "a", "an", "and", "or", "to", "of", "is", "it", "i", "you", "in", "on", "for", "that", "this", "what", "how", "my", "me", "your", "about", "with",
         "do", "does", "did", "was", "are", "be", "thing", "stuff", "ash", "can", "could", "would", "tell", "know", "remember", "we", "talked"}


def words(text: str) -> List[str]:
    out = []
    for w in re.findall(r"[a-z0-9']+", (text or "").lower()):
        if w in _STOP or len(w) < 2:
            continue
        out.append(re.sub(r"(?:ing|ed|es|s)$", "", w) if len(w) > 4 else w)
    return out


@dataclass
class Hit:
    text: str
    source: str             # "episode" | "person" | "note" | "lesson" | "talked"
    at: float = 0.0
    score: float = 0.0
    sure: bool = True


class Episodes:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        self.items: List[Dict[str, Any]] = []
        self.interests: List[str] = []
        self._lock = threading.Lock()
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    self.items = [json.loads(x) for x in f if x.strip()][-KEEP:]
            except Exception:
                self.items = []

    def add(self, heard: str, said: str = "", topic: str = "", where: str = "", route: str = "", sure: bool = True) -> Optional[Dict[str, Any]]:
        heard = " ".join((heard or "").split())[:240]
        if not heard:
            return None
        e = {"at": self.clock(), "heard": heard, "said": " ".join((said or "").split())[:240], "topic": (topic or "")[:60], "where": (where or "")[:80],
             "route": route[:40], "sure": bool(sure)}
        with self._lock:
            self.items.append(e)
            del self.items[:-KEEP]
            if self.path:
                try:
                    os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                    with open(self.path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(e) + "\n")
                except OSError:
                    pass
        return e

    def outcome(self, bad: bool) -> None:
        """The next line said how the last exchange went (misslog's reaction)."""
        with self._lock:
            if self.items:
                self.items[-1]["bad"] = bool(bad)

    def consolidate(self, now: Optional[float] = None, keep_days: float = 30.0) -> Dict[str, Any]:
        """Sleep: subjects that came back on two or more days become interests (kept, used for callbacks); one-off episodes older than `keep_days` that
        were never recalled and did not go badly are let go (brain-50-changes.md #9, #16)."""
        now = self.clock() if now is None else now
        import datetime as _dt
        days: Dict[str, set] = {}
        with self._lock:
            for e in self.items:
                t = (e.get("topic") or "").strip().lower()
                if t and e.get("sure", True):
                    days.setdefault(t, set()).add(_dt.date.fromtimestamp(e["at"]).isoformat())
            self.interests = sorted((t for t, d in days.items() if len(d) >= 2), key=lambda t: -len(days[t]))[:40]
            before = len(self.items)
            self.items = [e for e in self.items if now - e["at"] <= keep_days * 86400 or e.get("recalled") or e.get("bad")
                          or (e.get("topic") or "").strip().lower() in self.interests]
            dropped = before - len(self.items)
            if self.path and dropped:
                try:
                    with open(self.path + ".tmp", "w", encoding="utf-8") as f:
                        for e in self.items:
                            f.write(json.dumps(e) + chr(10))
                    os.replace(self.path + ".tmp", self.path)
                except OSError:
                    pass
        return {"interests": len(self.interests), "dropped": dropped}

    def search(self, cue: str, k: int = 5, before: Optional[float] = None) -> List[Hit]:
        want = set(words(cue))
        if not want:
            return []
        out = []
        with self._lock:
            items = list(self.items)
        for e in items:
            if before is not None and e["at"] >= before:
                continue
            have = set(words(e["heard"] + " " + e.get("topic", "")))
            n = len(want & have)
            if n:
                e["recalled"] = True                         # recalled once: kept past the forgetting
                out.append(Hit(f"you said “{e['heard']}”" + (f" and I said “{e['said'][:120]}”" if e.get("said") else ""), "episode", e["at"],
                               n / len(want) + 0.01 * (e["at"] / 1e10), e.get("sure", True)))
        out.sort(key=lambda h: -h.score)
        return out[:k]


def recall(rt: Any, cue: str, k: int = 5, before: Optional[float] = None) -> List[Hit]:
    """Everything ASH holds that matches the cue, from every store, best first, each with its source."""
    want = set(words(cue))
    hits: List[Hit] = []
    eps = getattr(rt, "_episodes", None)
    if eps is not None:
        hits += eps.search(cue, k=k, before=before)
    kb = getattr(getattr(rt, "wonder", None), "kb", None)
    for name, p in ((getattr(kb, "people", None) or {}).items() if kb is not None else []):
        if name in want or any(w in want for w in words(name)):
            rel = (p or {}).get("relation")
            hits.append(Hit(f"{name.title()}" + (f" is your {rel}" if rel else " is someone you mentioned"), "person", float((p or {}).get("at", 0) or 0), 1.0))
    notes = getattr(rt, "notes", None)
    for n in (getattr(notes, "items", None) or []):
        text = str(getattr(n, "back", "") or getattr(n, "said", "") or (n.get("back", "") if isinstance(n, dict) else ""))
        have = set(words(text))
        if want and have and len(want & have) / len(want) >= 0.5:
            hits.append(Hit(f"you told me: {text[:160]}", "note", float(getattr(n, "at", 0) or 0), len(want & have) / len(want)))
    try:
        st = rt._learn_store() if hasattr(rt, "_learn_store") else None
        for name, v in ((getattr(st, "items", None) or {}).items() if st is not None else []):
            have = set(words(name))
            if want and have and len(want & have) / max(1, len(have)) >= 0.5:
                hits.append(Hit(f"I learned about {name}: {' '.join(str(v.get('summary', '')).split())[:160]}", "lesson", float(v.get("at", 0) or 0),
                                0.9 * len(want & have) / max(1, len(have))))
    except Exception:
        pass
    try:
        lk = rt._tem_link() if hasattr(rt, "_tem_link") else None
        emb = getattr(getattr(rt, "cfg", None), "chooser_embed", None)
        if lk is not None and emb is not None:
            for d, t in lk.talked_about(emb([cue])[0], n=2):
                hits.append(Hit(f"we talked about {t} on {d}", "talked", 0.0, 0.6))
    except Exception:
        pass
    hits.sort(key=lambda h: (-h.score, -h.at))
    return hits[:k]
