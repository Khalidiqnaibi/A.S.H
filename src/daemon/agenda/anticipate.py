"""
src/daemon/agenda/anticipate.py

JARVIS items 6-10 (documentation/ideas-2026-12-01c.md): things prepared before they are asked for. One engine, five rules, one budget:

    6  meeting prep       ten minutes before an event: the last notes that mention it, "open them?"; after it: "any action items?"
    7  start-of-work      when you sit down after a long gap (or say "let's work"): the routine's apps, the last project's folder, where you left off
    8  deadline radar     a goal with a due date: hours left against the free evenings left; weekly at most, silent when it is fine
    9  predict the next   from the hour you usually open an app (habits seen on several days): "you usually open X now -- open it?"
    10 care nudges        a long unbroken sitting, a late night before a morning event; joined to the same budget

Every one is offered ONCE (per key, per day), with its reason in the line, through the attention gate (the runtime submits it as an offer), at most `per_day` a day and `gap_s` apart, and never while a game,
a call or a presentation is up, in private mode, muted or in focus (jarvis.quiet_now). None acts without a yes: a nudge carries a `do` the caller runs only when the person says yes.

    Anticipator(clock, per_day=4, gap_s=1200).step(AnticipationContext, quiet) -> AnticipatedNudge | None
    Habits.observe(app, now) / Habits.usual(now)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

DAY = 86400.0


@dataclass
class AnticipationContext:
    now: float
    idle_s: float = 0.0
    activity: str = ""
    sitting_min: float = 0.0
    events: List[Tuple[float, str, float]] = field(default_factory=list)       # (start, title, end or 0)
    notes: Callable[[str], List[str]] = lambda q: []                          # notes that mention a word
    restore: Dict[str, Any] = field(default_factory=dict)                     # {"apps": [...], "folder": "", "where": ""} for the last stretch of work
    goals: List[Tuple[str, float, float]] = field(default_factory=list)       # (title, due ts, hours of work left)
    usual: List[Tuple[str, int]] = field(default_factory=list)                # (app, days seen at this hour), apps not already open
    gap_s: float = 0.0                                                        # how long the person was away before sitting down
    next_app: Tuple[str, str] = ("", "")                                      # (app, why): what usually comes after what is open now (temlink.py)
    expect: str = ""                                                          # what usually goes on at this hour of this weekday, when it is not what is going on


@dataclass
class AnticipatedNudge:
    key: str
    say: str                       # the whole line, reason included
    kind: str
    do: Optional[Callable[[], str]] = None
    reason: str = ""


class Habits:
    """Which app is opened at which hour, counted per distinct day: 'seen on 3 different days at this hour' is a habit, one evening is not."""
    def __init__(self):
        self.seen: Dict[Tuple[str, int], set] = {}

    def observe(self, app: str, now: float) -> None:
        d = datetime.fromtimestamp(now)
        self.seen.setdefault((app.lower(), d.hour), set()).add(d.date().isoformat())

    def usual(self, now: float, running=()) -> List[Tuple[str, int]]:
        h = datetime.fromtimestamp(now).hour
        run = {r.lower() for r in running}
        return sorted(((a, len(days)) for (a, hh), days in self.seen.items() if hh == h and len(days) >= 3 and a not in run), key=lambda x: -x[1])


class Anticipator:
    def __init__(self, clock: Callable[[], float] = time.time, per_day: int = 4, gap_s: float = 1200.0):
        self.clock = clock
        self.per_day, self.gap_s = per_day, gap_s
        self.done: Dict[str, float] = {}        # key -> when offered
        self.today: List[float] = []
        self.last = 0.0
        self.stats = {"offered": 0, "held": 0}

    def _fresh(self, key: str, now: float, within: float = DAY) -> bool:
        return key not in self.done or now - self.done[key] > within

    def budget_ok(self, now: float) -> bool:
        self.today = [t for t in self.today if now - t < DAY]
        return len(self.today) < self.per_day and now - self.last >= self.gap_s

    def step(self, context: AnticipationContext, quiet: bool = False) -> Optional[AnticipatedNudge]:
        now = context.now
        if quiet or not self.budget_ok(now):
            self.stats["held"] += 1 if quiet else 0
            return None
        for rule in (self._meeting, self._restore, self._deadline, self._predict, self._care):
            n = rule(context)
            if n is not None and self._fresh(n.key, now, 7 * DAY if n.kind == "deadline" else DAY):
                self.done[n.key] = now
                self.today.append(now)
                self.last = now
                self.stats["offered"] += 1
                return n
        return None

    # 6 -------------------------------------------------------------------------------------------------------------------------------------
    def _meeting(self, context: AnticipationContext) -> Optional[AnticipatedNudge]:
        for start, title, end in sorted(context.events):
            mins = (start - context.now) / 60.0
            if 0 < mins <= 10:
                notes = context.notes(title)
                line = f"{title} starts in {int(round(mins))} minutes."
                if notes:
                    line += f" Your last note about it: {notes[-1][:110]}. Want me to read the notes before you go in?"
                    return AnticipatedNudge(f"meet:{title}:{int(start)}", line, "meeting", lambda t=notes: " ".join(t[-3:])[:400], reason="it is about to start and you have notes on it")
                return AnticipatedNudge(f"meet:{title}:{int(start)}", line + " I have no notes on it.", "meeting", None, reason="it is about to start")
            done_at = end or start + 3600
            if 0 < (context.now - done_at) / 60.0 <= 10:
                return AnticipatedNudge(f"after:{title}:{int(start)}", f"{title} is over. Any action items? Say yes and tell me each one to keep as a to-do.", "meeting", lambda: "Go ahead: say each one as “add to my to-dos: ...”.", reason="the event just ended")
        return None

    # 7 -------------------------------------------------------------------------------------------------------------------------------------
    def _restore(self, context: AnticipationContext) -> Optional[AnticipatedNudge]:
        r = context.restore or {}
        if context.gap_s < 1800 or not (r.get("apps") or r.get("where")) or context.activity in ("gaming", "call"):
            return None
        bits = []
        if r.get("where"):
            bits.append(f"you left off at {r['where']}")
        if r.get("apps"):
            bits.append("you had " + ", ".join(r["apps"][:3]) + " open")
        return AnticipatedNudge(f"restore:{datetime.fromtimestamp(context.now).date()}", "Welcome back: " + " and ".join(bits) + ". Want me to open them again?", "restore", lambda: r.get("do", lambda: "Done.")(), reason="you sat down after a break")

    # 8 -------------------------------------------------------------------------------------------------------------------------------------
    def _deadline(self, context: AnticipationContext) -> Optional[AnticipatedNudge]:
        for title, due, hours in sorted(context.goals, key=lambda g: g[1]):
            days = (due - context.now) / DAY
            if hours <= 0 or days <= 0 or days > 7:
                continue
            evenings = max(1, int(days))
            if hours / evenings <= 2.0:
                continue                                    # fine: silent
            return AnticipatedNudge(f"deadline:{title}:{datetime.fromtimestamp(context.now).isocalendar()[1]}", f"{title} is due in {int(days)} day{'s' if int(days) != 1 else ''} with about {hours:g} hours left and {evenings} evening{'s' if evenings != 1 else ''}: starting tonight would be safest.", "deadline", None, reason="the hours left are more than the evenings left")
        return None

    # 9 -------------------------------------------------------------------------------------------------------------------------------------
    def _predict(self, context: AnticipationContext) -> Optional[AnticipatedNudge]:
        if context.idle_s > 300:
            return None
        if context.next_app[0]:
            app, why = context.next_app
            return AnticipatedNudge(f"after:{app}:{int(context.now // 3600)}", f"You usually open {app} next ({why}). Open it?", "predict", None, reason="what usually comes next")
        if context.expect:
            return AnticipatedNudge(f"expect:{context.expect}:{datetime.fromtimestamp(context.now).date()}", f"Around now you're usually on {context.expect}.", "predict", None, reason="what this hour usually is")
        if not context.usual:
            return None
        app, days = context.usual[0]
        return AnticipatedNudge(f"next:{app}:{datetime.fromtimestamp(context.now).hour}:{datetime.fromtimestamp(context.now).date()}", f"You usually open {app} around now (seen on {days} different days). Open it?", "predict", None, reason="a habit at this hour")

    # 10 ------------------------------------------------------------------------------------------------------------------------------------
    def _care(self, context: AnticipationContext) -> Optional[AnticipatedNudge]:
        h = datetime.fromtimestamp(context.now).hour
        if context.sitting_min >= 150:
            return AnticipatedNudge(f"care:sit:{int(context.now // 7200)}", f"You have been sitting for {int(context.sitting_min)} minutes straight. Stand up for two minutes?", "care", None, reason="a long unbroken sitting")
        if (h >= 23 or h < 4) and any(0 < s - context.now < 10 * 3600 and datetime.fromtimestamp(s).hour < 10 for s, _t, _e in context.events):
            t = next(t for s, t, _e in sorted(context.events) if 0 < s - context.now < 10 * 3600)
            return AnticipatedNudge(f"care:late:{datetime.fromtimestamp(context.now).date()}", f"It is late and {t} is in the morning. Worth stopping soon.", "care", None, reason="a late night before a morning event")
        return None
