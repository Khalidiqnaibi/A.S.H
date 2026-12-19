"""
src/daemon/compose/goals.py

A request that asks ASH to watch for something over a stretch of time -> a Goal, by rule.

    "I'm going to be away till 7, tell me if you see anyone get into the room"   watch the camera until 19:00, for people
    "let me know if you hear anything while I'm out for two hours"               watch the microphone for two hours
    "tell me if anyone comes in tonight"                                         the camera, until I'm back (twelve hours at most)

Both halves are optional and found independently: WHAT to look for (people, movement, sound) and UNTIL when. A line that asks for neither is not a goal (None), and goes on to the
rest of ASH. Questions about the past ("did anyone come in?") are not goals either; they are answered from the ledger.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional

MAX_S = 12 * 3600.0

_TELLISH = re.compile(r"\b(?:tell\s+me|let\s+me\s+know|notify\s+me|warn\s+me|alert\s+me|ping\s+me|message\s+me|text\s+me|report|keep\s+an\s+eye|look\s+out|watch\s+out)\b", re.I)
_PEOPLE = re.compile(r"\b(?:anyone|anybody|someone|somebody|any\s+one|who|a\s+person|people|strangers?|visitors?|intruders?|burglars?)\b", re.I)
_ENTER = re.compile(r"\b(?:get(?:s|ting)?\s+(?:in|into)|enter(?:s|ed|ing)?|come(?:s)?\s+(?:in|into)|came\s+in|walk(?:s|ed)?\s+(?:in|into)|show(?:s|ed)?\s+up|break(?:s)?\s+in|"
                    r"(?:is|are)\s+in\s+(?:the|my)\s+(?:room|house|flat|apartment|place|office|lab)|in\s+(?:the|my)\s+(?:room|house|flat|apartment|place|office|lab))\b", re.I)
_SEE = re.compile(r"\b(?:see|spot|notice|detect|catch|find)\b", re.I)
_HEAR = re.compile(r"\b(?:hear|noise|noises|sound|sounds|loud|voices?|knock(?:ing)?|bang(?:ing)?)\b", re.I)
_MOVE = re.compile(r"\b(?:movement|motion|moves|moving|something\s+moves)\b", re.I)
_UNTIL = re.compile(r"\b(?:till|until|til|'til|by|back\s+(?:at|by))\s+(?:about\s+|around\s+)?(?P<w>(?:at\s+)?\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?|o'?clock)?|noon|midnight)", re.I)
_FOR = re.compile(r"\b(?:for|in)\s+(?:the\s+next\s+|about\s+|around\s+)?(?P<d>(?:an?|\d+|one|two|three|four|five|six|seven|eight|nine|ten|half\s+an?)\s*(?:hours?|hrs?|minutes?|mins?))\b", re.I)
_CLOCK = re.compile(r"^(?:at\s+)?(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>a\.?m\.?|p\.?m\.?)?\s*(?:o'?clock)?$", re.I)


@dataclass
class Goal:
    text: str
    watch: List[str] = field(default_factory=list)       # registry block names
    until: Optional[float] = None                        # when to stop, or None: until the person is back
    people: bool = False


def _clock_time(w: str, now: float) -> Optional[float]:
    """The next time the clock says `w`: "7" is 07:00 or 19:00, whichever comes first from now; "7 pm" is 19:00."""
    w = w.strip().lower()
    d = datetime.fromtimestamp(now)
    if w in ("noon", "midnight"):
        c = d.replace(hour=12 if w == "noon" else 0, minute=0, second=0, microsecond=0).timestamp()
        return c if c > now else c + 86400.0
    m = _CLOCK.match(w)
    if not m:
        return None
    h, mi, ap = int(m.group("h")), int(m.group("m") or 0), (m.group("ap") or "").replace(".", "")
    if h > 24 or mi > 59:
        return None
    hours = [(h % 12) + (12 if ap == "pm" else 0)] if ap else ([h, h + 12] if h < 12 else [h % 24])
    cands = [d.replace(hour=x % 24, minute=mi, second=0, microsecond=0).timestamp() for x in hours]
    later = sorted(c for c in cands if c > now)
    return later[0] if later else min(cands) + 86400.0


def _until(low: str, now: float) -> Optional[float]:
    from ..nlu.numwords import digits
    m = _UNTIL.search(low)
    if m:
        t = _clock_time(m.group("w"), now)
        if t is not None:
            return t
    m = _FOR.search(low)
    if m:
        d = digits(m.group("d")).strip()
        d = re.sub(r"^half\s+an?\s*", "0.5 ", d)
        n = re.match(r"^(?:an?\s+|(?P<n>[\d.]+)\s*)(?P<u>hours?|hrs?|minutes?|mins?)$", d)
        if n:
            q = float(n.group("n") or 1)
            return now + q * (3600.0 if n.group("u").startswith(("h",)) else 60.0)
    return None


def parse(text: str, now: float) -> Optional[Goal]:
    t = (text or "").strip()
    if not t or len(t) > 240 or t.endswith("?") and re.match(r"^\W*(?:did|has|was|were|who|what)\b", t, re.I):
        return None
    low = t.lower()
    if not _TELLISH.search(low):
        return None
    people, hear, move = bool(_PEOPLE.search(low)), bool(_HEAR.search(low)), bool(_MOVE.search(low))
    if not (people or hear or move) or not (_ENTER.search(low) or _SEE.search(low) or hear or move):
        return None
    watch: List[str] = []
    if people or move:
        watch.append("room_people")
    if hear:
        watch.append("room_sound")
    return Goal(t, watch, _until(low, now), people)