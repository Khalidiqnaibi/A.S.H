"""
src/daemon/companion/tail.py

The answer's tail: after ASH answers a question about something, at most ONE more thing, the way JARVIS adds the one fact that matters and BMO asks back
(documentation/session-2026-12-08-night-wishes-hippocampus-and-brain-review.md, part 3).

    t = Tails(clock)
    t.pick(topic, tier, sources) -> Optional[(kind, line)]
    t.taken(kind) / t.let_go(kind)          the person took it up or let it go: the kinds they like are chosen more (a learned preference)

The kinds:
    callback     "We talked about raspberry pi on 3 December."    from memory only (the where-engine's day maps, what was learned)
    suggest      "Want me to look up more about it?"              a yes really does it (the caller keeps the pending action)
    curious      "What are you using it for?"                     a question ASH really wants answered (the answer is kept like any other line)

Rules, all deterministic:
    quiet  -> nothing;  normal -> a callback only, at most every ten minutes;  chatty -> any kind, at most one every two minutes
    never the same subject twice in half an hour, never the same question twice for a subject, nothing on a command, a greeting or ASH's own question
    a tail only says what a source really returned: no source, no tail
"""

from __future__ import annotations

import time
from typing import Callable, Dict, List, Optional, Tuple

GAP_CHATTY_S = 120.0
GAP_NORMAL_S = 600.0
SUBJECT_S = 1800.0

_CURIOUS = ["What got you into {t}?", "What are you working on with {t}?", "What made you think of {t}?", "How did you come across {t}?"]


class Tails:
    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.last_at = -1e9
        self.subjects: Dict[str, float] = {}
        self.asked: Dict[str, List[int]] = {}
        self.offered: Dict[str, int] = {"callback": 0, "suggest": 0, "curious": 0}
        self.accepted: Dict[str, int] = {"callback": 0, "suggest": 0, "curious": 0}
        self.last_kind: Optional[str] = None

    def _liked(self, kind: str) -> float:
        return (self.accepted.get(kind, 0) + 1.0) / (self.offered.get(kind, 0) + 2.0)

    def pick(self, topic: str, tier: str, sources: Dict[str, Callable[[str], Optional[str]]], now: Optional[float] = None) -> Optional[Tuple[str, str]]:
        now = self.clock() if now is None else now
        t = (topic or "").strip()
        k = t.lower()
        if tier == "quiet" or len(k.replace(" ", "")) < 3:
            return None
        if now - self.last_at < (GAP_CHATTY_S if tier == "chatty" else GAP_NORMAL_S):
            return None
        if now - self.subjects.get(k, -1e9) < SUBJECT_S:
            return None
        kinds = ["callback"] if tier == "normal" else sorted(["callback", "suggest", "curious"], key=lambda x: (-self._liked(x), ["callback", "suggest", "curious"].index(x)))
        for kind in kinds:
            line = self._line(kind, t, k, sources)
            if line:
                self.last_at, self.subjects[k], self.last_kind = now, now, kind
                self.offered[kind] = self.offered.get(kind, 0) + 1
                return kind, line
        return None

    def _line(self, kind: str, t: str, k: str, sources: Dict[str, Callable[[str], Optional[str]]]) -> Optional[str]:
        if kind == "callback":
            for name in ("callback", "lesson"):
                fn = sources.get(name)
                try:
                    got = fn(t) if fn else None
                except Exception:
                    got = None
                if got:
                    return got
            return None
        if kind == "suggest":
            fn = sources.get("suggest")
            try:
                return fn(t) if fn else None
            except Exception:
                return None
        done = self.asked.setdefault(k, [])
        left = [i for i in range(len(_CURIOUS)) if i not in done]
        if not left:
            return None
        i = left[len(self.subjects) % len(left)]
        done.append(i)
        return _CURIOUS[i].format(t=t)

    def taken(self, kind: Optional[str] = None) -> None:
        kind = kind or self.last_kind
        if kind:
            self.accepted[kind] = self.accepted.get(kind, 0) + 1
