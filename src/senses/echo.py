"""
src/senses/echo.py

ASH hearing itself.

With speakers instead of headphones, the microphone picks up what ASH says
and transcribes it as if the user had said it -- and ASH then answers its own
words ("My current status is warm and upbeat." heard back, scored as
addressed, answered). This keeps what ASH said and when, and the microphone
drops an utterance that

  * BEGAN while ASH was speaking (or half a second after: the room's echo), and
  * is mostly ASH's own words.

Something the user says over ASH ("stop", "no, the other one") is not made
of ASH's words, so it still gets through: talking over it keeps working.
Whisper mishears, so the match is by words in common, not the exact text.

When it was said is what counts, not when its words were ready: the microphone
passes the moment the utterance ended, so a slow transcription changes nothing.
Until 28 Dec a close match was dropped for 25 seconds after ASH stopped, and the
user reading ASH's own suggestion back to it ("take notes from this video",
"who's the family of Hadi?") was ignored, three times in a row.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from typing import Callable, Deque, Dict, List, Optional

TAIL_S = 0.5            # an utterance that began this soon after ASH stopped can still be the room's echo
OVERLAP = 0.6           # share of heard words found in what ASH said

_STOP = {"the", "a", "an", "and", "or", "to", "of", "is", "it", "i", "you", "in", "on", "for", "that", "this"}
_YES_NO = {"yes", "yeah", "yep", "no", "nope", "ok", "okay", "sure"}
_INVITES = re.compile(r"\byes\s+or\s+no\b|\bsay\W{1,4}(?:yes|no|ok(?:ay)?)\b", re.I)      # 'Say "yes" and I will': a "Yes." said over the end of it is the answer
# A line that asks for a repeat ("I'm not sure I heard “windows and up” right -- say it again"): the repeat is made of the same words, so only the asking part of the line gives an echo away.
_AGAIN = re.compile(r"\bsay\s+(?:it|that|the\s+rest)\b|\brepeat\b|\bcome\s+again\b|\bone\s+more\s+time\b", re.I)
_ASKING = {"sure", "heard", "again", "sorry", "caught", "repeat", "lost", "rest"}


def words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9']+", (text or "").lower().replace("’", "'"))


class EchoGuard:
    def __init__(self, clock: Callable[[], float] = time.time, keep: int = 6):
        self.clock = clock
        self._said: Deque[Dict] = deque(maxlen=keep)     # {"words": set, "start", "end", "dur", "done": is `end` the real one, or still the guess}
        self._lock = threading.Lock()
        self.dropped = 0

    def said(self, text: str, start: Optional[float] = None, seconds: Optional[float] = None):
        """ASH started saying `text`; `seconds` is a guess at how long."""
        start = self.clock() if start is None else start
        ws = set(words(text))
        if not ws:
            return
        dur = seconds if seconds is not None else max(1.5, len(text) / 14.0)
        with self._lock:
            if self._said and not self._said[-1]["done"]:      # a new line cuts off the one still being said
                self._said[-1].update(end=max(self._said[-1]["start"], start), done=True)
            self._said.append({"words": ws, "start": start, "end": start + dur, "dur": dur, "done": False,
                               "asked": (text or "").rstrip().endswith("?"), "invites": bool(_INVITES.search(text or "")),
                               "again": bool(_AGAIN.search(text or ""))})

    def done(self, at: Optional[float] = None):
        """ASH stopped speaking (finished, or was cut off)."""
        at = self.clock() if at is None else at
        with self._lock:
            if self._said:
                self._said[-1].update(end=at, done=True)

    def awaiting(self, at: Optional[float] = None, window: float = 20.0) -> bool:
        """ASH's last line was a question and it ended a moment ago: what comes next is most likely the answer, so it is heard without the wake word."""
        at = self.clock() if at is None else at
        with self._lock:
            last = self._said[-1] if self._said else None
        return bool(last and last.get("asked") and last["start"] <= at <= last["end"] + window)

    def is_echo(self, text: str, heard_at: Optional[float] = None, duration: float = 0.0) -> bool:
        """Was this utterance ASH's own voice coming back? `heard_at` is when the utterance ended (not when its words were ready), `duration` how long it was."""
        heard_at = self.clock() if heard_at is None else heard_at
        began = heard_at - max(0.0, duration)
        ws = [w for w in words(text) if w not in _STOP] or words(text)
        if not ws:
            return False
        with self._lock:
            said = list(self._said)
        for s in said:
            if len(ws) < 3 and began > s["end"] and not set(ws) >= s["words"] - _STOP:
                # a short reply ("Yes.") is not ASH's voice just because a longer sentence of ASH's
                # contains the word and it came after ASH finished; an echo only if ASH said just that
                continue
            if s["invites"] and set(ws) <= _YES_NO:
                continue
            if s["again"] and not set(ws) & _ASKING:
                continue                         # asked to say it again, and it was
            if s["done"] and duration and s["end"] + TAIL_S - began < 0.5 * duration:
                # ASH had stopped (finished, or was talked over) before half of this was said: the rest cannot be ASH's voice. 29 Dec: "Click Windows and up.", said over ASH reading it
                # back, stopped ASH 0.2 s in -- and was then dropped as ASH's own words.
                continue
            # Still being said, as far as anyone told us: the guess at its length may be short (and the first words take a moment to come out).
            end = s["end"] if s["done"] else max(s["end"], s["start"] + 1.5 * s["dur"] + 2.0)
            share = sum(1 for w in ws if w in s["words"]) / len(ws)
            if began <= end + TAIL_S and heard_at >= s["start"] - 0.5 and share >= OVERLAP:
                self.dropped += 1
                return True
        return False


# One per process: the speaker notes what it says, the microphone checks.
guard = EchoGuard()
