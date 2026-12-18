"""
src/daemon/agenda/reminders.py

Reminders, timers and alarms that actually go off.

The reminder tool parsed "remind me in 20 minutes to check the oven" and
returned a due time -- and nothing ever looked at it again. This keeps them
and says them when they are due:

    reminder   "remind me to call mom in 20 minutes", "remind me tomorrow at
               9 to send the report"      -> "Reminder: call mom."
    timer      "set a timer for 5 minutes", "timer for half an hour"
                                          -> "Your 5-minute timer is done."
    alarm      "wake me up at 7", "set an alarm for 6:30am"
                                          -> "Good morning -- it's 07:00."

Then "snooze" (or "snooze 10 minutes") right after one goes off brings it
back later; "cancel the timer" / "cancel my reminders" drops them; "what
are my reminders?" lists them. Times are read with the same rules as
follow-ups. They are kept under state/, so a restart does not lose them, and
one that came due while ASH was off is said late rather than never. Being
asked for, they are said even in quiet hours; muted or paused, they wait.
No model is used.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from .followups import resolve_when
from ..nlu.numwords import digits
from ..voice.phrasing import Fresh

logger = logging.getLogger("ash.daemon.agenda.reminders")

_REMIND = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+|can you\s+|could you\s+)?"
                     r"(?:remind me|set (?:a |an )?reminder)\b(?P<rest>.*)$", re.I)
_TIMEFIRST = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?P<when>(?:at|in|on|tomorrow|today|tonight|next|this)\b[^,]{1,40}?)[,\s]+(?:please\s+)?remind\s+me\s+(?P<what>.+)$", re.I)
_UNTIL = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?how\s+(?:much\s+time|long)\s+(?:is\s+)?(?:left\s+)?(?:until|till|before|to)\s+(?:the|my)\s+(?:next\s+)?(?:reminder|alarm|timer)\W*$", re.I)
_TIMER = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+|can you\s+)?(?:set |start )?(?:a |an )?timer\s+"
                    r"(?:for\s+)?(?P<rest>.+)$", re.I)
_TIMER_N = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+|can you\s+)?(?:set |start )?(?:a |an )?"
                      r"(?P<n>\d{1,3})[\s-]*(?P<u>min(?:ute)?s?|h(?:ou)?rs?|hours?|sec(?:ond)?s?)\s+timer\s*[.!]?\s*$", re.I)
_ALARM = re.compile(r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+|can you\s+)?(?:wake me(?: up)?|set (?:an |a )?alarm"
                    r"(?: for)?)\s+(?P<rest>.+)$", re.I)
_SNOOZE = re.compile(r"^\s*snooze(?:\s+(?:for\s+)?(?P<n>\d{1,3})\s*(?:min(?:ute)?s?))?\s*[.!]?\s*$", re.I)
# More ways to ask for it again, said right after one goes off: "again in 10", "give me five more minutes", "remind me again in
# ten", "later", "not now".
_SNOOZE_MORE = re.compile(
    r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|yeah|yes|no|not now|sorry)[,\s]+)?(?:please\s+)?"
    r"(?:(?:remind|ask|ping|tell)\s+me\s+)?(?:(?:give|gimme|i\s+need|i'?ll\s+need|just|another)\s+(?:me\s+)?)?"
    r"(?:(?:again|later)\s+(?:in\s+|after\s+)?(?P<n1>\d{1,3})\s*(?:min(?:ute)?s?)|(?P<n2>\d{1,3})\s*(?:more\s+)?min(?:ute)?s?(?:\s+more)?|"
    r"(?:a\s+)?(?:few|bit)\s+more\s+min(?:ute)?s?|later|not\s+now|in\s+a\s+bit|remind\s+me\s+(?:again\s+)?later)\s*[.!]*\s*$", re.I)
_CANCEL = re.compile(r"^\s*(?:cancel|delete|stop|clear|never ?mind)\s+(?:the\s+|my\s+|all\s+(?:my\s+)?)?"
                     r"(?P<k>timers?|alarms?|reminders?)\b(?P<rest>.*)$", re.I)
_CANCEL_FILLER = {"to", "about", "that", "for", "the", "my", "a", "an", "called", "named", "please", "reminder", "reminders",
                  "me", "i", "of", "on", "at", "in", "and", "set"}
# The time words, taken out of a reminder to leave what it is about.
_WD = r"(?:mon|tues?|wed(?:nes)?|thu(?:rs?)?|fri|sat(?:ur)?|sun)(?:day)?"
_TIME_PHRASES = [re.compile(p, re.I) for p in (
    r"\bin\s+(?:(?:\d{1,3}|an?|one|two|three|four|five|six|seven|eight|nine|ten|a couple of|a few)\s+"
    r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?)\b(?:(?:\s*,\s*|\s+and\s+|\s+)(?=\d))?)+",
    r"\b(?:the\s+)?day after tomorrow\b",
    r"\b(?:tomorrow|tonight|today|later today)(?:\s+(?:morning|afternoon|evening|night))?\b",
    r"\bthis\s+(?:morning|afternoon|evening|weekend)\b",
    r"\b(?:on\s+|next\s+|this\s+|coming\s+)?" + _WD + r"\b",
    r"\b(?:at|by|around)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)?",
    r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.)",
    r"\bat\s+(?:noon|midday|midnight)\b",
    r"\b(?:next week|next month|next weekend)\b",
)]
# "What's left for today?" / "what do I have left today?" / "anything else today?": what is still to come before midnight (6 Dec probe: to the model).
_LEFT_TODAY = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:what(?:'s|\s+is)\s+(?:left|still\s+(?:to\s+come|on|coming))(?:\s+(?:for|on|in))?\s+(?:today|tonight|the\s+(?:rest\s+of\s+the\s+)?day)|"
                         r"what\s+(?:do\s+i\s+have|have\s+i\s+got)\s+(?:left|still\s+to\s+do|coming\s+up)(?:\s+(?:for|on))?\s+(?:today|tonight)|anything\s+(?:else\s+)?(?:left\s+)?(?:for\s+)?(?:today|tonight)|"
                         r"what(?:'s|\s+is)\s+(?:on|coming\s+up)\s+(?:for\s+)?(?:the\s+rest\s+of\s+(?:the\s+|to)?day|tonight))\W*$", re.I)
_LIST = re.compile(r"\b(?:what(?:'s| are| is)?|list|any|show|check)\s+(?:of\s+)?(?:my\s+|the\s+)?(?:upcoming\s+)?(?:reminders?|timers?|alarms?)\b"
                   r"|\b(?:do i have|have i got)\s+(?:any\s+|got\s+any\s+)?(?:upcoming\s+)?(?:reminders?|timers?|alarms?)\b"
                   r"|\bwhat\s+(?:reminders?|timers?|alarms?)\s+(?:do i have|have i got|are (?:set|there)|did i set)\b"
                   r"|\b(?:reminders?|timers?|alarms?)\s+(?:do i have|have i (?:got|set))\b", re.I)

# "Remind me to call my mom": said back and spoken later to the person, so my is your.
_FLIP = [(re.compile(p, re.I), r) for p, r in (
    (r"\bI'm\b", "you're"), (r"\bI've\b", "you've"), (r"\bI'll\b", "you'll"), (r"\bI'd\b", "you'd"),
    (r"\bmyself\b", "yourself"), (r"\bmine\b", "yours"), (r"\bmy\b", "your"),
    (r"\bme\b", "you"), (r"\bI\b", "you"))]


def to_second_person(text: str) -> str:
    """"call my mom and tell her I'm late" -> "call your mom and tell her you're late"."""
    out = text
    for rx, r in _FLIP:
        out = rx.sub(r, out)
    return out


def is_request(text: str) -> bool:
    """Is this sentence a reminder, timer, alarm, snooze, cancel or list request? (For code that must refuse them, a guest's.)"""
    s = (text or "").strip()
    return bool(s and (any(rx.match(s) for rx in (_REMIND, _TIMER, _TIMER_N, _ALARM, _SNOOZE, _CANCEL, _LEFT_TODAY)) or (_LIST.search(s) and len(s.split()) <= 8)))


@dataclass
class Reminder:
    id: str
    kind: str              # reminder | timer | alarm
    text: str              # what to be reminded of ("" for timers and alarms)
    due: float
    created: float
    label: str = ""        # "5-minute" for a timer
    status: str = "set"    # set | fired | cancelled
    fired_at: float = 0.0
    snoozes: int = 0


def _minutes_label(seconds: float) -> str:
    if seconds < 60:
        return f"{max(1, int(round(seconds)))}-second"
    m = int(round(seconds / 60.0))
    if m < 60:
        return f"{m}-minute"
    h, mm = divmod(m, 60)
    return f"{h}-hour" if mm == 0 else f"{h}-hour {mm}-minute"


_LENGTH_WORDS = re.compile(r"\b(?:in\s+)?(?:(?:a\s+)?(?:couple\s+of|few)|[a-z]+(?:[-\s]+[a-z]+)?)\s+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?)\b",
                           re.I)


def _normalise_time(rest: str, whole: bool = False) -> str:
    """The time words in plain form: 'half an hour' is 30 minutes, 'fifteen minutes' is 15. `whole`: the text is only the time (a
    timer's or an alarm's), so every number word in it is one; otherwise only the lengths of time are changed, never the reminder's
    own words ('call one friend')."""
    rest = digits(rest) if whole else _LENGTH_WORDS.sub(lambda m: digits(m.group(0)), rest)
    r = " " + rest.strip() + " "
    r = re.sub(r"\bhalf an hour\b", "30 minutes", r, flags=re.I)
    r = re.sub(r"\ban hour and a half\b", "90 minutes", r, flags=re.I)
    r = re.sub(r"\bquarter of an hour\b", "15 minutes", r, flags=re.I)
    return r.strip()


_SW_LEAD = r"^\s*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+|can\s+you\s+)?"
_SW_START = re.compile(_SW_LEAD + r"(?:start|begin|run|set)\s+(?:a\s+|the\s+)?stop\s*watch(?:\s+(?:now|for\s+me))?\W*$", re.I)
_SW_STOP = re.compile(_SW_LEAD + r"(?:stop|end|pause)\s+(?:the\s+)?stop\s*watch\W*$", re.I)
_SW_LAP = re.compile(_SW_LEAD + r"(?:lap|split|mark\s+a\s+lap)\W*$", re.I)
_SW_HOW = re.compile(_SW_LEAD + r"(?:how\s+long\s+(?:has\s+it\s+been|so\s+far|on\s+the\s+stop\s*watch)|what(?:'s|\s+is)\s+(?:the\s+)?stop\s*watch(?:\s+at)?|stop\s*watch\s+time)\W*$", re.I)


def _dur(secs: float) -> str:
    secs = int(round(secs))
    h, rem = divmod(secs, 3600)
    m, s_ = divmod(rem, 60)
    parts = ([f"{h} hour{'s' if h != 1 else ''}"] if h else []) + ([f"{m} minute{'s' if m != 1 else ''}"] if m else []) + ([f"{s_} second{'s' if s_ != 1 else ''}"] if s_ or not (h or m) else [])
    return " ".join(parts)


class Reminders:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time,
                 enabled: bool = True, snooze_s: float = 300.0, snooze_window_s: float = 180.0):
        self.path = path
        self.clock = clock
        self.fresh = Fresh()                       # the same kind of acknowledgement twice: a different opening word
        self.enabled = enabled
        self.snooze_s = snooze_s
        self.snooze_window_s = snooze_window_s
        self._lock = threading.RLock()
        self.items: Dict[str, Reminder] = {}
        self._last_fired: Optional[str] = None
        self.stats = {"set": 0, "fired": 0, "snoozed": 0, "cancelled": 0, "late": 0}
        self._load()

    # -- persistence ---------------------------------------------------------
    def _load(self):
        if not self.path or not os.path.exists(self.path):
            return
        try:
            with open(self.path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            for d in raw.get("items", []):
                r = Reminder(**{k: v for k, v in d.items() if k in Reminder.__dataclass_fields__})
                if r.status == "set":
                    self.items[r.id] = r
        except Exception:
            logger.exception("Reminder state unreadable; starting empty")
            try:
                os.replace(self.path, self.path + ".bad")
            except Exception:
                pass

    def save(self):
        if not self.path:
            return
        with self._lock:
            try:
                d = os.path.dirname(self.path)
                if d:
                    os.makedirs(d, exist_ok=True)
                tmp = f"{self.path}.{os.getpid()}.tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump({"items": [asdict(r) for r in self.items.values() if r.status == "set"]}, fh, indent=1)
                os.replace(tmp, self.path)
            except Exception:
                logger.exception("Could not save reminders")

    # -- the stopwatch (6 Dec: "start a stopwatch" went to the language model) ---------------------------------
    def stopwatch(self, t: str, now: float) -> Optional[str]:
        """'start a stopwatch' / 'how long has it been' / 'lap' / 'stop the stopwatch': counted from the clock, never guessed. None when the line is not about it."""
        started = getattr(self, "_sw_start", None)
        if _SW_START.match(t):
            self._sw_start, self._sw_laps = now, []
            return "Stopwatch started." if started is None else "Stopwatch started again from zero."
        if started is None:
            return "There's no stopwatch running. Say \u201cstart a stopwatch\u201d." if (_SW_STOP.match(t) or _SW_LAP.match(t)) else None
        if _SW_LAP.match(t):
            self._sw_laps.append(now - started)
            return f"Lap {len(self._sw_laps)}: {_dur(now - started)}."
        if _SW_STOP.match(t):
            self._sw_start = None
            return f"Stopped at {_dur(now - started)}."
        if _SW_HOW.match(t):
            return f"{_dur(now - started)} so far."
        return None

    # -- requests --------------------------------------------------------------
    def hear(self, text: str, now: Optional[float] = None) -> Optional[str]:
        """A reminder, timer or alarm request (or snooze, cancel, list):
        returns what to say back, or None."""
        if not self.enabled:
            return None
        t = (text or "").strip()
        if not t or len(t) > 160:
            return None
        now = self.clock() if now is None else now
        sw = self.stopwatch(t, now)
        if sw is not None:
            return sw
        m = _SNOOZE.match(t)
        if m:
            return self.snooze(int(m.group("n")) * 60 if m.group("n") else None, now)
        m = _SNOOZE_MORE.match(digits(t))
        if m and self._last_fired:
            n = m.group("n1") or m.group("n2")
            say = self.snooze(int(n) * 60 if n else None, now)
            if say:
                return say
        m = _CANCEL.match(t)
        if m:
            return self.cancel(m.group("k").lower().rstrip("s"), now, m.group("rest"))
        if _LEFT_TODAY.match(t):
            return self.left_today(now)
        if _UNTIL.match(t):
            rows = sorted((r for r in self.items.values() if r.status == "set" and r.due >= now), key=lambda r: r.due)
            if not rows:
                return "You don't have any reminders, timers or alarms set."
            h, mnt = divmod(int(rows[0].due - now) // 60, 60)
            span = (f"{h} hour{'s' if h != 1 else ''}" + (f" and {mnt} minute{'s' if mnt != 1 else ''}" if mnt else "")) if h else f"{mnt} minute{'s' if mnt != 1 else ''}"
            return f"{self._one(rows[0])} is in {span}."
        tf = _TIMEFIRST.match(t)
        if tf:                                            # "at one o'clock remind me to ..." is "remind me to ... at one o'clock" (number words read as digits)
            t = f"remind me {tf.group('what').strip()} {digits(tf.group('when')).strip()}"
        if _LIST.search(t) and len(t.split()) <= 8:
            return self.listing(now)
        n = _TIMER_N.match(digits(t))
        if n:
            t = f"set a timer for {n.group('n')} {n.group('u')}"
        m = _TIMER.match(t)
        if m:
            w = resolve_when("in " + _normalise_time(m.group("rest"), True), now)
            if w is None or not w.clock or w.start <= now:
                return "How long should the timer be? Say something like \"a timer for 5 minutes\"."
            secs = w.start - now
            return self._add("timer", "", w.start, now, label=_minutes_label(secs),
                             say=f"Okay, a {_minutes_label(secs)} timer, starting now.")
        m = _ALARM.match(t)
        if m:
            rest = _normalise_time(m.group("rest"), True).strip(" .!")
            bare = re.fullmatch(r"(?:at|for)?\s*(\d{1,2})(?::(\d{2}))?(?:\s*o'?clock)?", rest, re.I)
            if bare and int(bare.group(1)) < 24 and int(bare.group(2) or 0) < 60:
                # An alarm "at 7" is seven in the morning, the next time it comes round.
                d = datetime.fromtimestamp(now)
                due = d.replace(hour=int(bare.group(1)), minute=int(bare.group(2) or 0), second=0,
                                microsecond=0).timestamp()
            else:
                if not re.search(r"\b(?:at|in)\b", rest, re.I) and re.search(r"\d", rest):
                    rest = re.sub(r"(\d)", r"at \1", rest, count=1)       # "for 6 tomorrow" -> "for at 6 tomorrow"
                elif not re.search(r"\b(?:at|in|tomorrow)\b", rest, re.I):
                    rest = "at " + rest
                w = resolve_when(rest, now, alarm=True)
                if w is None or not w.clock:
                    return "What time should I wake you? Say something like \"wake me up at 7\"."
                due = w.start
            if due <= now:
                # "Tomorrow at 7" is seven o'clock on the wall, not 86400 seconds on: across a clock change that is an hour off.
                due = (datetime.fromtimestamp(due) + timedelta(days=1)).timestamp()
            hm = datetime.fromtimestamp(due).strftime("%H:%M")
            day = "tomorrow" if datetime.fromtimestamp(due).date() != datetime.fromtimestamp(now).date() else "today"
            return self._add("alarm", "", due, now, say=f"Okay, I'll wake you at {hm} {day}.")
        m = _REMIND.match(t)
        if m:
            rest = _normalise_time(m.group("rest"))
            w = resolve_when(rest, now)
            if w is None or w.start <= now:
                return "When should I remind you? Say something like \"in 20 minutes\" or \"tomorrow at 9\"."
            what = rest
            # "in 20 minutes" is the whole time: a day word in the reminder's own words ('plan tomorrow', 'sun cream') stays
            for rx in (_TIME_PHRASES[:1] if w.span.startswith("in ") else _TIME_PHRASES):
                what = rx.sub(" ", what)
            what = re.sub(r"\s+", " ", what).strip(" ,.")
            what = re.sub(r"^(?:to|that|about|of)\s+", "", what, flags=re.I)
            what = re.sub(r"\s+(?:to|that|about)$", "", what, flags=re.I).strip(" ,.")
            what = to_second_person(what)
            if not what:
                return "What should I remind you about?"
            when_s = datetime.fromtimestamp(w.start).strftime("%H:%M")
            if datetime.fromtimestamp(w.start).date() != datetime.fromtimestamp(now).date():
                when_s = datetime.fromtimestamp(w.start).strftime("%a %H:%M")
            return self._add("reminder", what, w.start, now, say=f"Okay, I'll remind you to {what} at {when_s}.")
        return None

    def schedule(self, text: str, due: float) -> str:
        """A reminder worked out elsewhere (the brain's set_reminder tool): set here, so it really goes off. Says what was set."""
        now = self.clock()
        if due <= now or not (text or "").strip():
            return ""
        when = datetime.fromtimestamp(due)
        when_s = when.strftime("%H:%M") if when.date() == datetime.fromtimestamp(now).date() else when.strftime("%a %H:%M")
        return self._add("reminder", to_second_person(text.strip()), due, now,
                         say=f"Okay, I'll remind you to {to_second_person(text.strip())} at {when_s}.")

    def _add(self, kind: str, text: str, due: float, now: float, label: str = "", say: str = "") -> str:
        with self._lock:
            r = Reminder(id=uuid.uuid4().hex[:6], kind=kind, text=text[:120], due=due, created=now, label=label)
            self.items[r.id] = r
            self.stats["set"] += 1
            self.save()
        return self.fresh.apply(say, now)

    def cancel(self, kind: str, now: float, about: str = "") -> str:
        # "Cancel my reminder to call mom" cancels that one, not every reminder: what is left of the sentence is matched
        # against the reminder's own words.
        words = {w for w in re.findall(r"[a-z0-9']+", digits(about or "").lower()) if w not in _CANCEL_FILLER}
        with self._lock:
            hit = [r for r in self.items.values() if r.status == "set" and r.kind == kind]
            if words and kind == "reminder":
                mine = [r for r in hit if words & set(re.findall(r"[a-z0-9']+", r.text.lower()))]
                if not mine:
                    return "I don't have a reminder like that."
                hit = mine
            for r in hit:
                r.status = "cancelled"
                self.stats["cancelled"] += 1
            self.save()
        if not hit:
            return f"You don't have any {kind}s set."
        return f"Cancelled your {kind}." if len(hit) == 1 else f"Cancelled your {len(hit)} {kind}s."

    def listing(self, now: float) -> str:
        rows = sorted((r for r in self.items.values() if r.status == "set"), key=lambda r: r.due)
        if not rows:
            return "You don't have any reminders, timers or alarms set."
        parts = []
        for r in rows[:6]:
            when = datetime.fromtimestamp(r.due).strftime("%H:%M")
            if r.kind == "timer":
                parts.append(f"a {r.label} timer ending at {when}")
            elif r.kind == "alarm":
                parts.append(f"an alarm at {when}")
            else:
                parts.append(f"{r.text} at {when}")
        return "You have " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]) + "."

    def left_today(self, now: float) -> str:
        """Reminders, timers and alarms still to come before midnight, in order."""
        day = datetime.fromtimestamp(now).date()
        rows = sorted((r for r in self.items.values() if r.status == "set" and r.due >= now and datetime.fromtimestamp(r.due).date() == day), key=lambda r: r.due)
        if not rows:
            later = [r for r in self.items.values() if r.status == "set" and r.due >= now]
            return "Nothing more today." + (f" Next: {self._one(min(later, key=lambda r: r.due))}." if later else "")
        return "Still to come today: " + ", ".join(self._one(r) for r in rows[:6]) + "."

    @staticmethod
    def _one(r: "Reminder") -> str:
        when = datetime.fromtimestamp(r.due).strftime("%H:%M")
        if r.kind == "timer":
            return f"your {r.label} timer at {when}"
        if r.kind == "alarm":
            return f"an alarm at {when}"
        return f"{r.text} at {when}"

    def snooze(self, seconds: Optional[float], now: float) -> Optional[str]:
        with self._lock:
            r = self.items.get(self._last_fired or "")
            if r is None or r.status != "fired" or now - r.fired_at > self.snooze_window_s:
                return None
            s = float(seconds) if seconds else self.snooze_s
            r.status = "set"
            r.due = now + s
            r.snoozes += 1
            self.stats["snoozed"] += 1
            self._last_fired = None
            self.save()
        mins = int(round(s / 60))
        return f"Okay, again in {mins} minute{'' if mins == 1 else 's'}."

    # -- firing ----------------------------------------------------------------
    def tick(self, now: Optional[float] = None) -> List[str]:
        if not self.enabled:
            return []
        now = self.clock() if now is None else now
        out: List[str] = []
        with self._lock:
            for r in sorted(self.items.values(), key=lambda r: r.due):
                if r.status != "set" or r.due > now:
                    continue
                late = now - r.due > 120.0
                r.status = "fired"
                r.fired_at = now
                self._last_fired = r.id
                self.stats["fired"] += 1
                if late:
                    self.stats["late"] += 1
                out.append(self._say(r, late))
            if out:
                self.save()
        return out

    @staticmethod
    def _say(r: Reminder, late: bool) -> str:
        when = datetime.fromtimestamp(r.due).strftime("%H:%M")
        if r.kind == "timer":
            s = f"Your {r.label} timer is done."
        elif r.kind == "alarm":
            s = f"Good morning -- it's {when}." if datetime.fromtimestamp(r.due).hour < 12 else f"It's {when} -- your alarm."
        else:
            s = f"Reminder: {r.text}."
        return f"I was off when this was due at {when}. {s}" if late else s

    def briefing_part(self, kind: str, now: float) -> Optional[str]:
        """Reminders still to come today (morning) or tomorrow (evening)."""
        day = datetime.fromtimestamp(now).date()
        if kind == "evening":
            from datetime import timedelta
            day = day + timedelta(days=1)
        rows = sorted((r for r in self.items.values() if r.status == "set" and r.kind == "reminder"
                       and datetime.fromtimestamp(r.due).date() == day), key=lambda r: r.due)
        if not rows:
            return None
        items = [f"{datetime.fromtimestamp(r.due).strftime('%H:%M')} {r.text}" for r in rows[:4]]
        return ("Reminders today: " if kind != "evening" else "Reminders tomorrow: ") + ", ".join(items) + "."

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {"enabled": self.enabled, "active": sum(1 for r in self.items.values() if r.status == "set"),
                    **self.stats}
