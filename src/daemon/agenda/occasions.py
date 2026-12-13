"""
src/daemon/agenda/occasions.py

JARVIS item 19 (documentation/ideas-2026-12-01c.md): people and occasions. "Omar's birthday is March 3" is kept (name, month, day); "whose birthday is coming up" lists the next ones; "what should I get Omar for his
birthday" says what Omar is known to like (taste.py: what people like, kept from what you said) and how many days are left -- and does not invent products: with nothing known about the person it says so and how to teach it.

    parse_birthday(text)         ("Omar", (3, 3)) | None
    Occasions(path, clock)       .add(name, month, day)  .upcoming(now, days=30)  .for_person(name)  .all()
    person_in(text)              the person a gift question is about ("Omar", "sister"), or ""
    gift_line(name, likes, days) the answer
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import date, datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..companion.cheer import parse_day

_RELATIONS = r"(?:sister|brother|mother|mom|mum|father|dad|friend|wife|husband|son|daughter|cousin|uncle|aunt|girlfriend|boyfriend|boss|colleague|teacher|grandma|grandpa|grandmother|grandfather)"
_BDAY = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|also|ok(?:ay)?|please)[,\s]+)*(?:remember\s+(?:that\s+)?)?(?:it(?:'s|\s+is)\s+)?(?P<n>(?:my\s+" + _RELATIONS + r")|[A-Z][a-zA-Z-]{1,20}(?:\s+[A-Z][a-zA-Z-]{1,20})?)(?:'s|s')?\s+birthday\s+(?:is|falls)\s+(?:on\s+)?(?P<d>.+?)\W*$", re.I)


def parse_birthday(text: str) -> Optional[Tuple[str, Tuple[int, int]]]:
    m = _BDAY.match((text or "").strip())
    if not m:
        return None
    name = m.group("n").strip()
    if re.match(r"^(?:my|your|his|her|the)$", name, re.I) or name.lower() in ("my", "your"):
        return None
    if re.match(r"^my\s+", name, re.I) is None:
        name = name[:1].upper() + name[1:]
    md = parse_day(m.group("d"))
    if not md:
        return None
    return re.sub(r"^my\s+", "", name, flags=re.I), md


def person_in(text: str) -> str:
    t = str(text or "")
    m = re.search(r"\b(?:for|get|buy|give|gift|present(?:\s+for)?|would|does|will)\s+(?:my\s+)?(?P<n>" + _RELATIONS + r"|[A-Z][a-z]{2,20})\b", t)
    if m:
        n = m.group("n")
        return n if n.lower() not in ("would", "does", "will") else ""
    m = re.search(r"\bwhat\s+(?:would|does|will)\s+(?P<n>[A-Z][a-z]{2,20}|" + _RELATIONS + r")\s+(?:like|want|enjoy)\b", t)
    return m.group("n") if m else ""


class Occasions:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        self.rows: Dict[str, Dict[str, Any]] = {}
        if path and os.path.exists(path):
            try:
                self.rows = json.load(open(path, encoding="utf-8"))
            except (OSError, ValueError):
                self.rows = {}

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            json.dump(self.rows, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        except OSError:
            pass

    def add(self, name: str, month: int, day: int) -> None:
        self.rows[name.lower()] = {"name": name, "month": int(month), "day": int(day), "at": self.clock()}
        self.save()

    def all(self) -> List[Dict[str, Any]]:
        return sorted(self.rows.values(), key=lambda r: (r["month"], r["day"]))

    def for_person(self, name: str) -> Optional[Dict[str, Any]]:
        n = str(name or "").lower().strip()
        if n in self.rows:
            return self.rows[n]
        first = n.split()[0] if n else ""
        for k, r in self.rows.items():
            if first and k.split()[0] == first:
                return r
        return None

    @staticmethod
    def days_until(month: int, day: int, today: date) -> int:
        try:
            nxt = date(today.year, month, day)
        except ValueError:
            return 999
        if nxt < today:
            try:
                nxt = date(today.year + 1, month, day)
            except ValueError:
                return 999
        return (nxt - today).days

    def upcoming(self, now: float, days: int = 30) -> List[Tuple[str, int, Tuple[int, int]]]:
        today = datetime.fromtimestamp(now).date()
        out = [(r["name"], self.days_until(r["month"], r["day"], today), (r["month"], r["day"])) for r in self.rows.values()]
        return sorted([x for x in out if x[1] <= days], key=lambda x: x[1])


def _when(n: int) -> str:
    return "today" if n == 0 else "tomorrow" if n == 1 else f"in {n} days"


def say_upcoming(up: List[Tuple[str, int, Tuple[int, int]]]) -> str:
    if not up:
        return "No birthdays in the next month that I know of. Tell me one: “Omar's birthday is March 3”."
    return "Coming up: " + "; ".join(f"{n}'s birthday {_when(d)}" for n, d, _md in up[:5]) + "."


def gift_line(name: str, likes: List[str], days: Optional[int]) -> str:
    when = f" Their birthday is {_when(days)}." if days is not None else ""
    if likes:
        return (f"{name} is known to like {', '.join(likes[:4])}. A present along those lines would fit -- that's all I've been told, so I won't name a product I can't back up.{when}")
    return f"I don't know what {name} likes yet. Tell me (“{name} likes jazz”) and I'll remember it, and then I can point somewhere.{when}"
