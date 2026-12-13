"""
src/daemon/agenda/triggers.py

"When I open drawio, remind me about the deadline", "next time I open Spotify remind me to make a playlist", "if my battery drops below 20 percent tell me",
"when memory goes above 90% warn me": a condition on the world and what to say when it becomes true -- parsed by rule, kept, checked on the tick, said once.
All four went to the language model (6 Dec), which can only say it will, and then does nothing.

    parse(text) -> {"kind": "app", "app", "say", "every"} | {"kind": "level", "what", "op", "n", "say", "every"} | None
    Triggers(path, clock).add(t) / .due_app(front) / .due_level(stats) / .say_all() / .clear()
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional

_WHEN = r"(?:when(?:ever)?|next\s+time|once|as\s+soon\s+as|the\s+next\s+time|if)"
_APP = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?" + _WHEN + r"\s+i\s+(?:open|start|launch|switch\s+to|go\s+to|get\s+on|use)\s+(?P<app>[\w .+#-]{2,30}?)[,\s]+"
                  r"(?:please\s+)?(?:remind\s+me|tell\s+me|let\s+me\s+know)\s+(?:about\s+|to\s+|that\s+|of\s+)?(?P<say>.{2,160}?)\W*$", re.I)
_APP2 = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?(?:remind\s+me|tell\s+me)\s+(?:about\s+|to\s+|that\s+|of\s+)?(?P<say>.{2,160}?)\s+" + _WHEN
                   + r"\s+i\s+(?:open|start|launch|switch\s+to|go\s+to|get\s+on|use)\s+(?P<app>[\w .+#-]{2,30}?)\W*$", re.I)
_WHAT = {"battery": "battery", "charge": "battery", "memory": "memory", "ram": "memory", "cpu": "cpu", "processor": "cpu", "disk": "disk", "storage": "disk"}
_LEVEL = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:please\s+)?" + _WHEN + r"\s+(?:my\s+|the\s+)?(?P<what>battery|charge|memory|ram|cpu|processor|disk|storage)(?:\s+(?:level|use|usage|space))?\s+"
                    r"(?:is|gets|goes|drops|falls|rises|climbs|hits|reaches)?\s*(?P<op>below|under|less\s+than|above|over|more\s+than|to)\s+(?P<n>\d{1,3})\s*(?:%|percent|gb)?[,\s]*"
                    r"(?:please\s+)?(?:tell|warn|alert|remind|notify)\s+me(?:\s+.*)?\W*$", re.I)


def parse(text: str) -> Optional[Dict[str, Any]]:
    t = (text or "").strip()
    if len(t) > 220:
        return None
    every = bool(re.search(r"\bwhenever\b|\bevery\s+time\b", t, re.I))
    m = _APP.match(t) or _APP2.match(t)
    if m:
        app = m.group("app").strip(" .").lower()
        say = re.sub(r"^(?:my|the)\s+", lambda x: x.group(0), m.group("say").strip(" ."))
        if app in ("it", "that", "this", "something"):
            return None
        return {"kind": "app", "app": app, "say": say, "every": every}
    m = _LEVEL.match(t)
    if m:
        what = _WHAT[m.group("what").lower()]
        op = m.group("op").lower()
        if op == "to":
            op = "<" if what in ("battery", "disk") else ">"
        else:
            op = "<" if op in ("below", "under", "less than") else ">"
        return {"kind": "level", "what": what, "op": op, "n": int(m.group("n")), "say": "", "every": every}
    return None


def describe(t: Dict[str, Any]) -> str:
    if t["kind"] == "app":
        return f"when you open {t['app']}: {t['say']}"
    return f"when {t['what']} goes {'below' if t['op'] == '<' else 'above'} {t['n']}{'' if t['what'] == 'disk' else '%'}"


class Triggers:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        self.items: List[Dict[str, Any]] = []
        if path and os.path.exists(path):
            try:
                self.items = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                self.items = []

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump(self.items, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError:
            pass

    def add(self, t: Dict[str, Any]) -> str:
        t = dict(t, at=round(self.clock(), 1), armed=True)
        self.items.append(t)
        self.save()
        return ("Okay, every time" if t["every"] else "Okay, next time") + (f" you open {t['app']} I'll remind you: {t['say']}." if t["kind"] == "app"
                                                                             else f" your {t['what']} goes {'below' if t['op'] == '<' else 'above'} {t['n']}"
                                                                             + ("" if t["what"] == "disk" else "%") + " I'll tell you.")

    def _fire(self, t: Dict[str, Any]) -> None:
        if t["every"]:
            t["armed"] = False                   # said; armed again when the condition stops being true
        else:
            self.items.remove(t)
        self.save()

    def due_app(self, front: str) -> List[str]:
        """What to say now that `front` (the window title and program, lower case) is in front."""
        out = []
        f = (front or "").lower()
        for t in [t for t in self.items if t["kind"] == "app"]:
            here = t["app"] in f or t["app"].replace(" ", "") in f.replace(" ", "")
            if here and t.get("armed", True):
                out.append(f"You asked me to remind you when you opened {t['app']}: {t['say']}.")
                self._fire(t)
            elif not here and not t.get("armed", True):
                t["armed"] = True
        return out

    def due_level(self, stats: Dict[str, Any]) -> List[str]:
        """What to say now, given the machine's numbers ({"battery", "ram", "cpu", "disk_free_gb"})."""
        out = []
        key = {"battery": "battery", "memory": "ram", "cpu": "cpu", "disk": "disk_free_gb"}
        for t in [t for t in self.items if t["kind"] == "level"]:
            v = stats.get(key[t["what"]])
            if v is None:
                continue
            hit = v < t["n"] if t["op"] == "<" else v > t["n"]
            if hit and t.get("armed", True):
                unit = " GB free" if t["what"] == "disk" else "%"
                out.append(f"Your {t['what']} is at {v:.0f}{unit} -- you asked me to tell you when it went {'below' if t['op'] == '<' else 'above'} {t['n']}.")
                self._fire(t)
            elif not hit and not t.get("armed", True):
                t["armed"] = True
        return out

    def say_all(self) -> str:
        if not self.items:
            return "You haven't asked me to watch for anything."
        return "I'm watching for: " + "; ".join(describe(t) for t in self.items) + "."

    def clear(self) -> int:
        n = len(self.items)
        self.items = []
        self.save()
        return n
