"""
src/daemon/agenda/nudger.py

Putting together what ASH already notices, so it can say the one thing that matters right now -- by rule, no model.

Each part of ASH sees one thing: the calendar knows the 3 o'clock, the activity tracker knows you are gaming, the
battery knows it is at 9%. None of them alone knows that "your 3 o'clock is in ten minutes and you're still in a
game". This does, from a snapshot of all of them (NudgeContext), and offers at most one line at a time through the attention
gate -- so muting, privacy, quiet hours, focus and the hourly budget all still apply.

    a meeting soon         "Heads up: Standup starts in 10 minutes -- and you're still gaming."     once per event
    a meeting started      "Standup started 2 minutes ago."  (only if you are at the computer and not working)
    battery low            "The battery's at 12% -- worth plugging in."  (urgent at 5%)             every 30 min at most
    memory nearly full     "Memory is 94% full, so things may slow down. Ask me why it's slow ..."   two readings in a row
    a birthday             "It's your sister's birthday today." / "Your sister's birthday is tomorrow."  from notes
    late at it             "It's past 1 -- the coding can wait till morning?"                        once a night

Long stretches of work are the care nudges' job (care.py), not this one's.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Dict, Iterable, List, Optional, Tuple

MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                      "september", "october", "november", "december"], 1)}
MONTHS.update({m[:3]: i for m, i in list(MONTHS.items())})
MONTHS["sept"] = 9
_MONTH_PATTERN = r"(?P<mon>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DAY_OF_MONTH_PATTERN = r"(?P<day>[0-3]?\d)(?:st|nd|rd|th)?"
_BIRTHDAY_SENTENCE = re.compile(r"^(?P<who>.+?)(?:'s|’s)?\s+birthday\s+is\s+(?:on\s+)?(?:the\s+)?(?:" + _MONTH_PATTERN + r"\s+" + _DAY_OF_MONTH_PATTERN + r"|" +
                   _DAY_OF_MONTH_PATTERN.replace("day>", "day2>") + r"(?:\s+of)?\s+" + _MONTH_PATTERN.replace("mon>", "mon2>") + r")\b", re.I)

LEISURE_ACTIVITY_PHRASES = {"gaming": "gaming", "video": "watching something", "leisure": "browsing"}
WORK_ACTIVITIES = {"working", "coding", "writing", "reading", "designing", "studying"}


@dataclass
class NudgeContext:
    """What is true right now, gathered by the daemon each time."""
    now: float
    idle_s: Optional[float] = None
    activity: str = ""                                   # coding / gaming / leisure / "" (from occasion.py)
    events: List[Tuple[float, str]] = field(default_factory=list)      # (start, title) for today and tomorrow
    battery: Optional[Tuple[float, bool]] = None         # (percent, plugged in)
    mem_percent: Optional[float] = None
    birthdays: List[Tuple[str, int, int]] = field(default_factory=list)  # (whose, month, day): "your sister's", 5, 3


@dataclass
class Nudge:
    key: str
    say: str
    strength: float = 0.7
    urgency: float = 0.3


def parse_birthday(note_back: str) -> Optional[Tuple[str, int, int]]:
    """("your sister's", 5, 3) from "your sister's birthday is on May 3rd", or None."""
    m = _BIRTHDAY_SENTENCE.match((note_back or "").strip())
    if not m:
        return None
    mon = (m.group("mon") or m.group("mon2") or "").lower()
    day = int(m.group("day") or m.group("day2") or 0)
    month = MONTHS.get(mon) or MONTHS.get(mon[:3])
    if not month or not 1 <= day <= 31:
        return None
    who = m.group("who").strip()
    who = who if who.lower() in ("your", "my") else (who if who.endswith(("'s", "’s")) else who + "'s")
    who = "your" if who.lower() in ("your", "my") else who
    return who, month, day


def _whole_minutes(s: float) -> int:
    return max(1, int(round(s / 60.0)))


class Nudger:
    '''
    nudge the user with a line about something that matters right now, from ash's state snapshot
    '''
    def __init__(self, clock: Callable[[], float] = time.time, cooldowns: Optional[Dict[str, float]] = None):
        self.clock = clock
        self.cooldown_seconds = {"battery": 1800.0, "memory": 7200.0, "late": 6 * 3600.0}
        self.cooldown_seconds.update(cooldowns or {})
        self.last_offered_at: Dict[str, float] = {}                 # key -> when it was last offered
        self._consecutive_high_memory_readings = 0                               # consecutive high readings
        self.stats = {"offered": 0}

    # -- the rules ------------------------------------------------------------------------------------------
    def candidates(self, context: NudgeContext) -> List[Nudge]:
        nudges: List[Nudge] = []
        at_computer = context.idle_s is not None and context.idle_s < 300   # at the computer
        leisure_phrase = LEISURE_ACTIVITY_PHRASES.get(context.activity, "")
        for start, title in context.events:
            seconds_ahead = start - context.now
            day = datetime.fromtimestamp(start).strftime("%Y%m%d%H%M")
            if 4 * 60 < seconds_ahead <= 15 * 60:
                suffix = f" -- and you're still {leisure_phrase}." if leisure_phrase and at_computer else "."
                nudges.append(Nudge(f"event-soon:{day}:{title}", f"Heads up: {title} starts in {_whole_minutes(seconds_ahead)} minutes{suffix}",
                                 0.9 if leisure_phrase else 0.8, 0.5))
            elif -3 * 60 <= seconds_ahead <= -30 and at_computer and context.activity not in WORK_ACTIVITIES:
                nudges.append(Nudge(f"event-now:{day}:{title}", f"{title} started {_whole_minutes(-seconds_ahead)} minute"
                                 f"{'s' if _whole_minutes(-seconds_ahead) != 1 else ''} ago.", 0.92, 0.6))
        if context.battery is not None and not context.battery[1]:
            battery_percent = context.battery[0]
            if battery_percent <= 5:
                nudges.append(Nudge("battery", f"The battery's at {battery_percent:.0f}% -- plug in now or it'll shut down.", 0.99, 0.95))
            elif battery_percent <= 15:
                nudges.append(Nudge("battery", f"The battery's at {battery_percent:.0f}% -- worth plugging in.", 0.85, 0.5))
        if context.mem_percent is not None:
            self._consecutive_high_memory_readings = self._consecutive_high_memory_readings + 1 if context.mem_percent >= 93 else 0
            if self._consecutive_high_memory_readings >= 2:
                nudges.append(Nudge("memory", f"Memory is {context.mem_percent:.0f}% full, so things may slow down. Ask me "
                                           "\"why is my computer slow\" and I'll tell you what's using it.", 0.7, 0.3))
        today = datetime.fromtimestamp(context.now)
        tomorrow = today + timedelta(days=1)
        for who, month, day in context.birthdays:
            name = "your" if who == "your" else who
            if (month, day) == (today.month, today.day) and 7 <= today.hour < 21 and at_computer:
                nudges.append(Nudge(f"bday:{today:%Y%m%d}:{who}", f"It's {name} birthday today.", 0.85, 0.4))
            elif (month, day) == (tomorrow.month, tomorrow.day) and 17 <= today.hour < 22 and at_computer:
                capitalised_name = name[:1].upper() + name[1:]
                nudges.append(Nudge(f"bday-eve:{today:%Y%m%d}:{who}", f"{capitalised_name} birthday is tomorrow.", 0.8, 0.3))
        if 1 <= today.hour < 5 and at_computer and context.activity in ("coding", "gaming", "working", "writing"):
            activity_phrase = {"gaming": "the game", "coding": "the coding", "working": "the work", "writing": "the writing"}[context.activity]
            nudges.append(Nudge("late", f"It's past {today.hour} -- {activity_phrase} can wait till morning?", 0.6, 0.2))
        return nudges

    def due(self, nudge: Nudge, now: float) -> bool:
        last = self.last_offered_at.get(nudge.key)
        if last is None:
            return True
        cooldown_seconds_for_key = self.cooldown_seconds.get(nudge.key.split(":")[0])
        return cooldown_seconds_for_key is not None and now - last >= cooldown_seconds_for_key       # one-off keys (an event, a birthday) never repeat

    def tick(self, context: NudgeContext) -> Optional[Nudge]:
        """The one line worth offering now, or None. Marks it as said."""
        best = None
        for nudge in self.candidates(context):
            if self.due(nudge, context.now) and (best is None or nudge.strength > best.strength):
                best = nudge
        if best is not None:
            self.last_offered_at[best.key] = context.now
            self.stats["offered"] += 1
            for stale_key in [key for key, offered_at in self.last_offered_at.items() if context.now - offered_at > 3 * 86400]:
                del self.last_offered_at[stale_key]
        return best

    def status(self) -> Dict[str, int]:
        return dict(self.stats)


def birthdays_from(notes: Iterable) -> List[Tuple[str, int, int]]:
    out = []
    for n in notes or ():
        b = parse_birthday(getattr(n, "back", "") or "")
        if b is not None:
            out.append(b)
    return out
