"""
src/daemon/learn/lecture.py

JARVIS item 18 (documentation/ideas-2026-12-01c.md): a lecture or meeting companion. Only when the person says so ("take notes while I listen to this lecture"), the lines the microphone hears that are NOT said to ASH are
kept in memory (never to disk until the end, never off the machine); when told to stop ("that's the end of the lecture") they become one note: the lines in order, the action items (homework, due dates, exams,
things to read or submit, "don't forget"), and the questions asked. It switches itself off after three hours, and never listens while privacy is on.

    Session(now)            .add(text, now) -> bool    .items() .questions() .body(title) .count
"""

from __future__ import annotations

import re
from typing import List

MAX_S = 3 * 3600.0
MAX_LINES = 600
_ACTION = re.compile(r"\b(?:homework|assignment|due\s+(?:on|by|next|tomorrow|friday|monday|tuesday|wednesday|thursday|saturday|sunday)|deadline|exam|quiz|midterm|final|test\s+(?:on|next)|submit|hand\s+in|read\s+chapter|"
                     r"chapter\s+\d+|remember\s+to|don'?t\s+forget|make\s+sure\s+(?:you|to)|next\s+(?:week|class|lecture|time)|by\s+tomorrow|project\s+(?:is|due)|please\s+(?:read|bring|prepare|send))\b", re.I)
_QUESTION = re.compile(r"\?\s*$|^\W*(?:what|why|how|when|where|who|which)\b.{4,}|\bi\s+(?:don'?t|do\s+not)\s+(?:understand|get)\b|\bcould\s+you\s+(?:repeat|explain)\b", re.I)
_NOISE = re.compile(r"^\W*(?:uh+|um+|hm+|mm+|ok(?:ay)?|yeah|yes|no|right|so|and|the)\W*$", re.I)


class Session:
    def __init__(self, now: float):
        self.t0 = now
        self.lines: List[str] = []

    @property
    def count(self) -> int:
        return len(self.lines)

    def expired(self, now: float) -> bool:
        return now - self.t0 > MAX_S

    def add(self, text: str, now: float) -> bool:
        t = " ".join(str(text or "").split())
        if self.expired(now) or len(t.split()) < 3 or _NOISE.match(t) or len(self.lines) >= MAX_LINES:
            return False
        if self.lines and self.lines[-1].lower() == t.lower():
            return False
        self.lines.append(t[:300])
        return True

    def items(self) -> List[str]:
        return [l for l in self.lines if _ACTION.search(l)]

    def questions(self) -> List[str]:
        return [l for l in self.lines if _QUESTION.search(l) and l not in self.items()]

    def body(self, title: str = "Lecture notes") -> str:
        parts = [f"{title} ({len(self.lines)} lines)"]
        it = self.items()
        if it:
            parts.append("Action items: " + " | ".join(i[:140] for i in it[:8]))
        q = self.questions()
        if q:
            parts.append("Questions: " + " | ".join(x[:120] for x in q[:5]))
        parts.append("Notes: " + " ".join(self.lines)[:600])
        return ". ".join(parts)
