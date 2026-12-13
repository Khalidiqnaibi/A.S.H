"""
src/daemon/KnowledgeBase.py

One reading of everything ASH holds. What it knows lives in separate stores (claims the person made, what it learned from the web or a folder, notes, people it was told about, what was said, the concept
graph); each caller used to gather its own slice. `KnowledgeBase(rt)` is the single door:

    KnowledgeBase.about(topic)        [(source, text)]  everything held on a topic, with where each part came from (knowabout.gather)
    KnowledgeBase.confidence(topic)   "none" | "thin" | "held": nothing, one source, or two or more different sources -- so ASH can say "I hold nothing on that" or ask before it answers
    KnowledgeBase.said()              what the person said recently and their claims and notes (support for statements about them)
    KnowledgeBase.holds()             the claims and lessons ASH holds (for noticing when a reply goes against them)
    KnowledgeBase.evidence(given)     all of it as a groundcheck.Evidence for one reply
    KnowledgeBase.sources_line(topic) 'from what you told me and your notes' -- where an answer on this topic comes from, for "why did you say that"

Pure reading; nothing is written. Each store is optional: one that is missing or broken is left out, never an error.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from ..voice import groundcheck
from . import knowabout


class KnowledgeBase:
    def __init__(self, rt: Any):
        self.rt = rt

    def about(self, topic: str) -> List[Tuple[str, str]]:
        try:
            return knowabout.gather(self.rt, topic)
        except Exception:
            return []

    # The where-engine (temlink.py): where something was seen, what is at a place, what usually comes next.
    def where(self, thing: str) -> List[str]:
        lk = self.rt._tem_link() if hasattr(self.rt, "_tem_link") else None
        return lk.where_seen(thing) if lk is not None else []

    def what_at(self, env: str, place: str) -> Optional[str]:
        lk = self.rt._tem_link() if hasattr(self.rt, "_tem_link") else None
        return lk.engine.what_at(env, place) if lk is not None else None

    def next(self, env: str, action: str) -> Optional[str]:
        lk = self.rt._tem_link() if hasattr(self.rt, "_tem_link") else None
        p = lk.engine.predict(env, action) if lk is not None else []
        return p[0].obs if p else None

    def confidence(self, topic: str) -> str:
        n = len({src.split(",")[0] for src, _t in self.about(topic)})
        return "none" if n == 0 else "thin" if n == 1 else "held"

    def _claim_texts(self) -> List[str]:
        try:
            return [str(c.get("text", "")) for c in list(self.rt._claims().items.values()) if c.get("status") != "dropped"]
        except Exception:
            return []

    def said(self) -> List[str]:
        out = list(getattr(self.rt, "_recent_user", []) or [])[-40:] + self._claim_texts()[-60:]
        try:
            out += [str(getattr(n, "said", "")) for n in list(getattr(getattr(self.rt, "notes", None), "items", []) or [])][-60:]
        except Exception:
            pass
        return out

    def holds(self) -> List[str]:
        out = self._claim_texts()[-60:]
        try:
            out += [str(v.get("summary", "")) for v in list(self.rt._learn_store().items.values())][-60:]
        except Exception:
            pass
        return out

    def evidence(self, given: str = "", memory_has=None) -> groundcheck.Evidence:
        return groundcheck.Evidence(said=self.said(), given=given, holds=self.holds(), memory_has=memory_has)

    def sources_line(self, topic: str) -> str:
        srcs = list(dict.fromkeys(src.split(",")[0] for src, _t in self.about(topic)))
        return ("from " + " and ".join(srcs[:3])) if srcs else "from general knowledge, nothing I hold"
