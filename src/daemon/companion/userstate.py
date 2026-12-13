"""
src/daemon/companion/userstate.py

One record of how the person is right now, read by everything that decides how much ASH says (documentation/session-2026-12-08-night-wishes-hippocampus-and-brain-review.md,
part 3). Before this, mood lived in five places and only touched the free moments and a one-word remark.

    s = UserState(clock)
    s.heard(text)                  every line the person says to ASH
    s.tail_offered()               ASH added something unasked after an answer (a suggestion, a question, a memory)
    s.tier(busy=False)             "quiet" | "normal" | "chatty"  -- the engagement dial
    s.set_dial(text)               "talk more" / "talk less" / "be quiet for a while": the person sets it (TARS's humour setting)

Engagement is one number in [0, 1]. It rises when the person answers what ASH offered, says longer things, laughs, asks back; it falls when they answer an offer with
"ok" or let three offers go; it drifts back to the middle over about twenty minutes. Deterministic: no model reads it.
"""

from __future__ import annotations

import re
import time
from typing import Callable, Optional

BASE = 0.45
HALF_LIFE_S = 1200.0
QUIET, CHATTY = 0.3, 0.65
TAIL_WINDOW_S = 90.0

_LAUGH = re.compile(r"\b(?:ha(?:ha)+|lol|lmao|haha\w*|hehe\w*)\b", re.I)
_WARM = re.compile(r"\b(?:cool|awesome|nice|interesting|tell me more|really|wow|love|amazing|curious|fun|great)\b", re.I)
_FLAT = re.compile(r"^\W*(?:ok(?:ay)?|k|kk|sure|fine|whatever|mhm|mm|yeah|got it|thanks?|thx|cool)\W*$", re.I)
_NO_MORE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please\s+)?(?:talk|speak)\s+less|(?:be\s+)?(?:quiet|quieter)(?:\s+for\s+a\s+while)?|less\s+chat(?:ty)?|stop\s+(?:chatting|rambling))\W*$", re.I)
_MORE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:please\s+)?(?:talk|speak)\s+more|be\s+(?:more\s+)?(?:chatty|talkative)|(?:let'?s|i\s+want\s+to)\s+(?:chat|talk)|i'?m\s+in\s+the\s+mood\s+to\s+(?:chat|talk))\W*$", re.I)


class UserState:
    def __init__(self, clock: Callable[[], float] = time.time):
        self.clock = clock
        self.engagement = BASE
        self._at = clock()
        self._tail_at: Optional[float] = None
        self.ignored = 0
        self.mood: Optional[float] = None            # -1 .. 1, from the sentiment the brain already reads (freemoment.mood_of)
        self.pinned_until = 0.0                      # the person set the dial: it does not drift until then
        self._lines: list = []                       # (at, words) of the last lines: the pace
        self.misses = 0                              # bad turns in a row (misslog's verdict on the line before)

    def _decay(self, now: float) -> None:
        if now < self.pinned_until:
            self._at = now
            return
        dt = max(0.0, now - self._at)
        self.engagement = BASE + (self.engagement - BASE) * (0.5 ** (dt / HALF_LIFE_S))
        self._at = now

    def _add(self, d: float) -> None:
        self.engagement = max(0.0, min(1.0, self.engagement + d))

    def heard(self, text: str, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        self._decay(now)
        t = (text or "").strip()
        if not t:
            return
        n = len(t.split())
        self._lines = (self._lines + [(now, n)])[-6:]
        after_tail = self._tail_at is not None and now - self._tail_at <= TAIL_WINDOW_S
        if after_tail:
            self._tail_at = None
            if _FLAT.match(t):
                self._add(-0.1)
                self.ignored += 1
            else:
                self._add(0.15)                       # the strongest sign: they took up what ASH offered
                self.ignored = 0
        if n >= 8:
            self._add(0.05)
        if _LAUGH.search(t) or _WARM.search(t):
            self._add(0.05)
        if t.endswith("?") and n >= 5:
            self._add(0.03)

    def outcome(self, bad: bool) -> None:
        self.misses = self.misses + 1 if bad else 0

    def modulators(self, now: Optional[float] = None) -> dict:
        """Three signals that change behaviour together (brain-50-changes.md #8), each 0..1:
        curiosity  (dopamine-like)     engagement, and the person taking up what was offered: more questions and tails
        arousal    (noradrenaline-like) short lines in quick succession: the person is busy or in a hurry -> shorter answers, nothing extra
        patience   (serotonin-like)    falls with bad turns in a row -> doubtful lines are checked before acting, not guessed"""
        now = self.clock() if now is None else now
        self._decay(now)
        recent = [(a, n) for a, n in self._lines if now - a <= 120]
        quick = len(recent) >= 3 and sum(n for _, n in recent) / len(recent) <= 5
        arousal = 0.8 if quick else (0.5 if len(recent) >= 3 else 0.2)
        return {"curiosity": round(self.engagement, 3), "arousal": arousal, "patience": round(max(0.0, 1.0 - 0.3 * self.misses), 3)}

    def note_mood(self, value: Optional[float]) -> None:
        if value is not None:
            self.mood = max(-1.0, min(1.0, float(value)))

    def tail_offered(self, now: Optional[float] = None) -> None:
        now = self.clock() if now is None else now
        if self._tail_at is not None and now - self._tail_at > TAIL_WINDOW_S:
            self.ignored += 1                         # the last one was let go
        self._tail_at = now
        if self.ignored >= 3:
            self._add(-0.2)
            self.ignored = 0

    def lapse(self, now: Optional[float] = None) -> None:
        """No answer came to the last offer within the window."""
        now = self.clock() if now is None else now
        if self._tail_at is not None and now - self._tail_at > TAIL_WINDOW_S:
            self._tail_at = None
            self.ignored += 1
            if self.ignored >= 3:
                self._add(-0.2)
                self.ignored = 0

    def tier(self, busy: bool = False, now: Optional[float] = None) -> str:
        now = self.clock() if now is None else now
        self._decay(now)
        if busy:
            return "quiet"
        e = self.engagement
        if self.mood is not None and self.mood < -0.5 and now >= self.pinned_until:
            e = min(e, 0.5)                           # low and unhappy: answer, don't chatter
        if e < QUIET:
            return "quiet"
        return "chatty" if e >= CHATTY else "normal"

    def set_dial(self, text: str, now: Optional[float] = None) -> Optional[str]:
        """The person sets it: the line to say, or None when the words are not about the dial."""
        now = self.clock() if now is None else now
        if _MORE.match(text or ""):
            self.engagement, self.pinned_until, self.ignored = 0.85, now + 3600.0, 0
            self._at = now
            return "Okay -- I'll talk more for a while. Tell me to talk less any time."
        if _NO_MORE.match(text or ""):
            self.engagement, self.pinned_until = 0.1, now + 3600.0
            self._at = now
            return "Okay, I'll keep it short."
        return None
