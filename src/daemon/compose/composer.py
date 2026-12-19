"""
src/daemon/compose/composer.py

Goal + registry -> a Plan: which blocks will run, what each will and will not be able to tell, and what cannot be done at all -- in words the person can approve.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List

from . import registry
from .goals import Goal, MAX_S


@dataclass
class Plan:
    goal: Goal
    sources: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)
    until: float = 0.0

    def say(self) -> str:
        names = [registry.BLOCKS[s].phrase for s in self.sources]
        what = " and ".join(names)
        end = time.strftime("%H:%M", time.localtime(self.until))
        until = f"until {end}" if self.goal.until else f"until you're back (I'll stop at {end} at the latest)"
        bits = [f"Here's the plan: watch with {what} {until}."]
        bits += [n if n.endswith(".") else n + "." for n in self.notes]
        bits.append("When it's over, or when you're back, I'll give you a \u201cwhile you were away\u201d report from what I actually recorded.")
        if self.problems:
            bits.append("I can't do all of it: " + "; ".join(self.problems) + ".")
        bits.append("Go ahead?")
        return " ".join(bits)


def plan(rt: Any, goal: Goal, now: float) -> Plan:
    p = Plan(goal, until=goal.until or now + MAX_S)
    for name in goal.watch:
        why = registry.unavailable(rt, name)
        if why:
            p.problems.append(f"I can't use {registry.BLOCKS[name].phrase}: {why}")
        else:
            p.sources.append(name)
    if "room_people" in p.sources:
        p.notes.append("I'll tell you about someone I don't know and about movement in front of the camera" if registry.presence_known(rt)
                       else "I can't tell people apart here (vision.presence is off), so I'll report movement in front of the camera")
    if "room_sound" in p.sources:
        p.notes.append("and any sound well above the room's usual level")
    ph = getattr(rt, "phone", None)
    try:
        can_phone = bool(ph is not None and ph.can_alert())
    except Exception:
        can_phone = False
    p.notes.append("I'll message your phone as things happen" if can_phone else "I can't reach your phone, so it all waits for the report")
    return p