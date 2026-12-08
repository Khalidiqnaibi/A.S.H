"""
src/daemon/turnstate.py

The turn's one picture of the world (documentation/brain-50-changes.md #1, #4): what was heard and how sure, how it was read, the person's state, what is
open, what ASH is in the middle of -- and a working memory of a few slots that fade, against which "it", "that" and "this" are resolved.

    wm = WorkingMemory(clock)
    wm.put("topic", "raspberry pi")          slots: topic, last_answer, last_command, open_question, screen_target, task
    wm.get("topic")                          None once it has faded (each slot has its own lifetime)
    resolve(text, wm) -> Optional[str]       "how does it work?" -> "how does raspberry pi work?" when the topic is fresh; None when nothing to resolve

    s = Situation.build(rt, ev, now)         read-only snapshot every handler can look at (rt.situation)
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

TTL = {"topic": 180.0, "last_answer": 300.0, "last_command": 300.0, "open_question": 120.0, "screen_target": 60.0, "task": 1800.0}


class WorkingMemory:
    """A handful of slots, each fading after its own time: what a person holds in mind during a conversation."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._slots: Dict[str, Tuple[Any, float]] = {}

    def put(self, slot: str, value: Any, now: Optional[float] = None) -> None:
        if value in (None, ""):
            return
        self._slots[slot] = (value, self.clock() if now is None else now)

    def get(self, slot: str, now: Optional[float] = None) -> Any:
        v = self._slots.get(slot)
        if v is None:
            return None
        now = self.clock() if now is None else now
        if now - v[1] > TTL.get(slot, 120.0):
            return None
        return v[0]

    def age(self, slot: str, now: Optional[float] = None) -> Optional[float]:
        v = self._slots.get(slot)
        return None if v is None else (self.clock() if now is None else now) - v[1]

    def drop(self, slot: str) -> None:
        self._slots.pop(slot, None)

    def snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        return {k: self.get(k, now) for k in list(self._slots) if self.get(k, now) is not None}


# A question whose only subject is a pronoun: "how does it work?", "what is that used for?", "tell me more about it", "why is this so slow?"
_PRONOUN_Q = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?P<lead>(?:how|what|why|tell\s+me|explain|does|is)\b[^?.!]*?)\b(?P<p>it|that|this|them|they)\b(?P<rest>[^?.!]*)[?.!]*\s*$", re.I)
_NOT_REFERENT = re.compile(r"\b(?:who(?:'s|\s+(?:is|was))\s+(?:that|this|it)|what\s+(?:is|was)\s+that|it'?s|that'?s|what\s+is\s+it\s+like|is\s+it\s+(?:raining|cold|hot|late|early|time)|what\s+(?:time|year|day|date|month|week)|(?:year|day|date|month|week|time)\s+is\s+it|that\s+(?:is|was)\s+(?:it|all)|it\s+(?:is|was)\s+(?:fine|ok(?:ay)?|good|bad))\b", re.I)
_CONTENT = re.compile(r"\b[a-z]{5,}\b", re.I)
_STOPWORDS = {"about", "there", "their", "which", "would", "could", "should", "where", "these", "those", "explain", "tell", "work", "works", "working", "mean", "means",
              "doing", "going", "really", "thing", "things", "something", "anything", "everything", "again", "other", "still", "first", "after", "before", "called",
              "used", "using", "better", "worse", "different", "difference", "happen", "happens", "happened", "matter", "important", "start", "started", "related"}


def resolve(text: str, wm: WorkingMemory, now: Optional[float] = None) -> Optional[str]:
    """The line with its pronoun replaced by the fresh topic; None when the line names its own subject, is not a question about a pronoun, or nothing fresh is held."""
    t = (text or "").strip()
    m = _PRONOUN_Q.match(t)
    if not m or _NOT_REFERENT.search(t) or len(t.split()) > 14:
        return None
    topic = wm.get("topic", now)
    if not topic:
        return None
    others = [w for w in _CONTENT.findall(m.group("lead") + " " + m.group("rest")) if w.lower() not in _STOPWORDS]
    if others:
        return None                                          # "how does the kernel handle it" names something else: not ours to rewrite
    p = m.group("p")
    return t[:m.start("p")] + str(topic) + t[m.end("p"):]


@dataclass
class Situation:
    text: str = ""
    heard_conf: Optional[float] = None       # the recogniser's doubt (0 = certain), when the line was spoken
    source: str = ""
    act: str = ""
    focus: str = ""
    tier: str = "normal"
    mood: Optional[float] = None
    open_questions: List[Dict[str, Any]] = field(default_factory=list)
    memory: Dict[str, Any] = field(default_factory=dict)
    window: str = ""
    at: float = 0.0

    @classmethod
    def build(cls, rt: Any, ev: Any, now: float) -> "Situation":
        meta = getattr(ev, "meta", None) or {}
        rd = getattr(rt, "_last_reading", None)
        us = getattr(rt, "_userstate", None)
        try:
            from . import dialogue
            oq = dialogue.pending(rt, now)
        except Exception:
            oq = []
        wm = getattr(rt, "_wm", None)
        try:
            tier = us.tier(now=now) if us is not None else "normal"
        except Exception:
            tier = "normal"
        return cls(text=str(getattr(ev, "text", "") or ""), heard_conf=meta.get("asr_conf"), source=str(getattr(ev, "source", "") or ""),
                   act=str(getattr(rd, "act", "") or ""), focus=str(getattr(rd, "focus", "") or ""), tier=tier,
                   mood=getattr(us, "mood", None) if us is not None else None, open_questions=oq,
                   memory=wm.snapshot(now) if wm is not None else {}, window=str(getattr(rt, "_last_title", "") or ""), at=now)
