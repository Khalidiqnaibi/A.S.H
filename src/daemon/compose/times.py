"""
src/daemon/compose/times.py

The time formats the plan language uses (the planner turns "till seven" into one of these, knowing what time it is now; nothing here reads sentences):

    HH:MM                 the next time the clock says it (past=True: the most recent time it said it)
    +2h  +30m  +90s  +1d  that long from now      -2h: that long ago
    2024-05-01 19:00      an absolute local time
    now
"""

from __future__ import annotations

import re
import time
from datetime import datetime
from typing import Optional

UNIT = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_REL = re.compile(r"^([+-])\s*(\d+(?:\.\d+)?)\s*([smhd])$")
_CLOCK = re.compile(r"^(\d{1,2}):(\d{2})$")
_ABS = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[ T](\d{1,2}):(\d{2})$")


def parse_time(spec, now: float, past: bool = False) -> Optional[float]:
    s = str(spec or "").strip().lower()
    if not s:
        return None
    if s == "now":
        return now
    m = _REL.match(s)
    if m:
        sec = float(m.group(2)) * UNIT[m.group(3)]
        return now + sec if m.group(1) == "+" else now - sec
    m = _CLOCK.match(s)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 23 or mi > 59:
            return None
        t = datetime.fromtimestamp(now).replace(hour=h, minute=mi, second=0, microsecond=0).timestamp()
        if past:
            return t if t <= now else t - 86400.0
        return t if t > now else t + 86400.0
    m = _ABS.match(s)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))).timestamp()
        except ValueError:
            return None
    return None


def hm(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def span(seconds: float) -> str:
    m = max(1, int(round(seconds / 60.0)))
    h, m = divmod(m, 60)
    if h and m:
        return f"{h} hour{'s' if h != 1 else ''} {m} minute{'s' if m != 1 else ''}"
    return f"{h} hour{'s' if h != 1 else ''}" if h else f"{m} minute{'s' if m != 1 else ''}"
