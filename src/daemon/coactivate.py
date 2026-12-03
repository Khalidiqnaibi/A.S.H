"""
src/daemon/coactivate.py

E0-E2 of the Mind design: things that happen together wire together. What the person and ASH do are events with a plain token each (an app that came to the front, something said to ASH, something ASH did):

    app:opera          the window of Opera came to the front
    say:take screenshot  the person asked for it (the verb and what it was about, no more)
    act:volume         ASH did something reversible of that kind

E0  note(token, now)           one event; tokens that follow each other within a window of a few minutes co-activate
E1  the weight of a pair grows each time it fires together (a Hebbian count, newer firings weigh more) and fades when it stops, so a pair is a habit only while it keeps happening; the strength is normalised
    (count / sqrt(n_a * n_b)) so a busy token does not wire to everything, and the order is kept (a then b, or the other way)
E2  patterns()                 the pairs that repeated on several different days with a steady order, named in words; next_after(token) says what usually follows
    describe()                 the answer to "what patterns do you see in what I do"

Nothing is kept but the tokens (never titles, never screen text, never what was typed), nothing leaves the machine, no model is involved, and forgetting is one call. A pattern is only ever OFFERED: wiring it
into a routine stays a question to the person (routines.py asks).
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

_SAME_S = 5.0                 # the same token again within this is one event
_PRETTY = {"app": "open {}", "say": "ask for \"{}\"", "act": "do something of kind {}"}


def _day(t: float) -> int:
    return datetime.fromtimestamp(t).toordinal()


def say_token(verb: str, topic: str = "") -> str:
    return "say:" + " ".join(f"{verb} {topic}".split()).lower()[:40]


def describe_token(tok: str) -> str:
    k, _, v = tok.partition(":")
    return _PRETTY.get(k, "{}").format(v)


class CoActivation:
    def __init__(self, path: Optional[str] = None, window_s: float = 180.0, half_life_days: float = 21.0, clock: Callable[[], float] = time.time):
        self.path, self.window_s, self.half_life_days, self.clock = path, float(window_s), float(half_life_days), clock
        self.n: Dict[str, float] = {}                              # token -> weighted count
        self.pairs: Dict[str, Dict[str, Any]] = {}                 # "a|b" (a before b) -> {"w": weight, "days": [ordinals], "k": raw count}
        self.recent: List[Tuple[float, str]] = []
        self.faded_at = 0.0
        self._lock = threading.Lock()
        self._load()

    # ---- persistence
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            d = json.load(open(self.path, encoding="utf-8"))
            self.n, self.pairs, self.faded_at = d.get("n", {}), d.get("pairs", {}), float(d.get("faded_at", 0.0))
        except (OSError, ValueError):
            self.n, self.pairs = {}, {}

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump({"n": self.n, "pairs": self.pairs, "faded_at": self.faded_at}, open(tmp, "w", encoding="utf-8"))
            os.replace(tmp, self.path)
        except OSError:
            pass

    def forget(self) -> None:
        with self._lock:
            self.n, self.pairs, self.recent = {}, {}, []
        self.save()

    # ---- E0/E1: events and the wiring
    def _fade(self, now: float) -> None:
        if self.faded_at <= 0:
            self.faded_at = now
            return
        days = (now - self.faded_at) / 86400.0
        if days < 0.25:
            return
        f = 0.5 ** (days / self.half_life_days)
        self.n = {k: v * f for k, v in self.n.items() if v * f > 0.05}
        for k, p in list(self.pairs.items()):
            p["w"] *= f
            if p["w"] < 0.05:
                del self.pairs[k]
        self.faded_at = now

    def note(self, token: str, now: Optional[float] = None) -> None:
        token = (token or "").strip().lower()
        if not token or token.endswith(":"):
            return
        now = self.clock() if now is None else now
        with self._lock:
            self._fade(now)
            self.recent = [(t, k) for t, k in self.recent if 0 <= now - t <= self.window_s]       # a clock that went back drops what is "in the future"
            if any(k == token and now - t <= _SAME_S for t, k in self.recent):
                return
            seen = set()
            for t, k in reversed(self.recent):
                if k == token or k in seen:
                    continue
                seen.add(k)
                p = self.pairs.setdefault(f"{k}|{token}", {"w": 0.0, "days": [], "k": 0})
                p["w"] += math.exp(-max(0.0, now - t) / self.window_s)          # near in time wires harder
                p["k"] += 1
                d = _day(now)
                if d not in p["days"]:
                    p["days"] = (p["days"] + [d])[-12:]
            self.n[token] = self.n.get(token, 0.0) + 1.0
            self.recent.append((now, token))

    # ---- E2: what has wired
    def _strength(self, a: str, b: str) -> float:
        w = (self.pairs.get(f"{a}|{b}") or {}).get("w", 0.0) + (self.pairs.get(f"{b}|{a}") or {}).get("w", 0.0)
        na, nb = self.n.get(a, 0.0), self.n.get(b, 0.0)
        return w / math.sqrt(na * nb) if na > 0 and nb > 0 else 0.0

    def patterns(self, min_count: int = 3, min_days: int = 2, min_strength: float = 0.5) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        done = set()
        for key, p in self.pairs.items():
            a, b = key.split("|", 1)
            if frozenset((a, b)) in done:
                continue
            rev = self.pairs.get(f"{b}|{a}") or {"w": 0.0, "days": [], "k": 0}
            k = p["k"] + rev["k"]
            days = set(p["days"]) | set(rev["days"])
            s = self._strength(a, b)
            if k < min_count or len(days) < min_days or s < min_strength:
                continue
            done.add(frozenset((a, b)))
            first, second = (a, b) if p["k"] >= rev["k"] else (b, a)
            share = max(p["k"], rev["k"]) / k
            out.append({"first": first, "second": second, "count": k, "days": len(days), "strength": round(s, 2), "ordered": share >= 0.7})
        return sorted(out, key=lambda x: (-x["strength"], -x["count"]))

    def next_after(self, token: str) -> Optional[str]:
        best, bw = None, 0.0
        for key, p in self.pairs.items():
            a, b = key.split("|", 1)
            if a == token and p["k"] >= 3 and p["w"] > bw and self._strength(a, b) >= 0.5:
                best, bw = b, p["w"]
        return best

    def sentence(self, pat: Dict[str, Any]) -> str:
        a, b = describe_token(pat["first"]), describe_token(pat["second"])
        how = f"you {a}, then {b}" if pat["ordered"] else f"you {a} and {b} around the same time"
        return f"{how} ({pat['count']} times over {pat['days']} days)"

    def describe(self, limit: int = 3) -> str:
        pats = self.patterns()
        if not pats:
            return "I haven't seen anything repeat enough to call it a pattern yet. I only count what comes to the front and what you ask me for, nothing you type or see."
        return "What I've noticed: " + "; ".join(self.sentence(p) for p in pats[:limit]) + ". I only keep the names of those things, and I'll ask before turning any of it into a routine."
