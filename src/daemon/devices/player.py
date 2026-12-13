"""
src/daemon/devices/player.py

V1 and V2 of documentation/plan-2026-11-30-remaining.md: the video in front as a remote -- like, subscribe, speed, captions, theater mode, and seeking by seconds ("back ten seconds", "skip ahead a
minute"). Only when a video page or player is the window in front (control.py's title test); the keys are the players' own (YouTube: j / l move ten seconds, left / right five, shift+. and shift+, change
speed, c captions, t theater, m mute); like and subscribe have no key, so the control layer finds the word on the screen and clicks it (the existing find-and-click action, which asks nothing a click
does not).

    canon(text) -> a canonical phrase | None     what a wording means, in the one phrasing action() reads (the meaning router's builders use it)
    action(text, title) -> control.Action | None
"""

from __future__ import annotations

import re
from typing import Optional

_NUMS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "sixty": 60,
         "ninety": 90, "half": 30}


def _secs(text: str) -> int:
    t = (text or "").lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(seconds?|secs?|s|minutes?|mins?|m)\b", t)
    if m:
        n = float(m.group(1))
        return int(n * (60 if m.group(2).startswith("m") else 1))
    m = re.search(r"\b(a|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|sixty|ninety|half)(?:\s+a)?\s+(seconds?|minutes?)\b", t)
    if m:
        n = _NUMS[m.group(1)]
        if m.group(1) == "half" and m.group(2).startswith("minute"):
            return 30
        return n * (60 if m.group(2).startswith("minute") else 1)
    if re.search(r"\bminute\b", t):
        return 60
    return 10


def canon(text: str) -> Optional[str]:
    """The canonical phrase for a wording, or None. The wording itself was already recognised by meaning; this only fills the slot (how many seconds, which way)."""
    t = (text or "").strip().lower()
    if re.search(r"\b(?:like|thumbs?\s+up|upvote)\b", t) and not re.search(r"\b(?:dislike|unlike)\b", t) and not re.search(r"\blike\s+(?:a|an|the|to|that|when|what)\b|\bwould\s+like\b|\bi\s+like\b|\blooks?\s+like\b", t):
        return "like this video"
    if re.search(r"\b(?:subscribe|follow\s+this\s+channel|follow\s+the\s+channel)\b", t) and not re.search(r"\bunsubscribe\b", t):
        return "subscribe to this channel"
    if re.search(r"\bcaptions?\b|\bsubtitles?\b|\bcc\b", t):
        return "turn the captions off" if re.search(r"\b(?:off|hide|disable|remove|without|stop|no)\b", t) else "turn the captions on"
    if re.search(r"\btheat(?:er|re)\s+(?:mode|view)\b|\bcinema\s+(?:mode|view)\b|\b(?:wider|widen|wide)\s+(?:the\s+)?(?:player|video)\b|\bput\s+(?:it|this)\s+in\s+theat(?:er|re)\b", t):
        return "theater mode"
    if re.search(r"\b(?:faster|speed\s+(?:it\s+)?up|quicker|1\.25|1\.5|2x|double\s+speed|hurry)\b", t) and not re.search(r"\bnot\b", t):
        return "play faster"
    if re.search(r"\b(?:slower|slow\s+(?:it\s+)?down|0\.75|half\s+speed)\b", t):
        return "play slower"
    if re.search(r"\b(?:back|rewind|go\s+back|replay|earlier|before)\b", t):
        return f"go back {_secs(t)} seconds"
    if re.search(r"\b(?:forward|skip|ahead|fast\s*forward|jump|advance|later)\b", t):
        return f"skip ahead {_secs(t)} seconds"
    return None


_CANON = re.compile(r"^(?:like this video|subscribe to this channel|turn the captions (?:on|off)|theater mode|play faster|play slower|go back (?P<b>\d+) seconds|skip ahead (?P<f>\d+) seconds)$")


def action(text: str, title: str = ""):
    """The control action for the canonical phrase (or for a line that is plainly one of them), or None."""
    from . import control
    if not control._VIDEO_TITLE.search(title or ""):
        return None
    t = (text or "").strip().rstrip(".!?").lower()
    t = re.sub(r"^(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?", "", t)
    m = _CANON.match(t)
    if not m:
        return None
    if t == "like this video":
        return control.Action("find_click", arg="Like", say="Liked it.")
    if t == "subscribe to this channel":
        return control.Action("find_click", arg="Subscribe", say="Subscribed.")
    if t.startswith("turn the captions"):
        return control.Action("keys", ("c",), say="Captions toggled.")
    if t == "theater mode":
        return control.Action("keys", ("t",), say="Theater mode.")
    if t == "play faster":
        return control.Action("keys", ("shift", "."), say="Faster.")
    if t == "play slower":
        return control.Action("keys", ("shift", ","), say="Slower.")
    if m.group("b") is not None or m.group("f") is not None:
        n = int(m.group("b") or m.group("f"))
        back = m.group("b") is not None
        steps = max(1, round(n / 10))
        return control.Action("keys", ("j",) if back else ("l",), repeat=min(steps, 18), say=f"{'Back' if back else 'Ahead'} {steps * 10} seconds.")
    return None
