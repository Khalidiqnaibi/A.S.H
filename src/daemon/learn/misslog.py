"""
src/daemon/learn/misslog.py

The forecast-and-miss ledger: ASH guesses before it acts, looks at what really happened, and keeps the score -- so it knows WHERE it is weak instead of being told after the fact.

    open(act, topics, now)                       BEFORE acting: the guesses (what route will take the line: a rule or the model; how the person will take it; whether it will be slow), made from what
                                                 the past says for the same kind of line (a lookup of past outcomes, no model); returns the open turn
    route(name, now)                             WHICH handler really took it ("model" when the language model did), and how long it took
    settle(text, act, now)                       the person's NEXT line is the truth: a correction, the same line again, anger, "undo" -> a clear miss; thanks -> a hit; carrying on -> weak evidence of a hit
    weak_spots() / report() / forecast_for()     misses added up by kind of line, by topic and by route; the weakest, in words; the cheap forecast the next open() uses

Only kinds, topics, route names and outcomes are kept (never the words said, never screen text); the file is capped and `forget()` empties it. Nothing here acts on anything: it is a record and a score.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

_BAD = ("corrected", "repeated", "angry", "undone")
_GOOD = ("thanked",)
_THANKS = re.compile(r"^\W*(?:thanks?|thank\s+you|thx|nice|perfect|great|awesome|good\s+(?:job|one)|cheers)\b", re.I)
_UNDO = re.compile(r"^\W*(?:undo(?:\s+that)?|take\s+that\s+back|revert(?:\s+that)?|put\s+it\s+back|cancel\s+that)\W*$", re.I)
_SLOW_S = 8.0
_NOPE = re.compile(r"^\W*(?:no+|nope|nah|wrong|not\s+that|that'?s\s+(?:not|wrong|incorrect)\b)", re.I)
_MIN_N = 3                                 # fewer past cases than this is no basis for a forecast
_KEEP = 1500


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", (s or "").lower()).strip()


def _key(act: str, topics: List[str]) -> str:
    return (act or "?") + "|" + (topics[0].lower()[:30] if topics else "")


def reaction_of(text: str, act: str, prev_text: str = "", gap_s: float = 999.0, kind: str = "") -> str:
    """How the person took the last answer, from their next line: corrected | repeated | angry | undone | thanked | continued."""
    t = (text or "").strip()
    if _UNDO.match(t):
        return "undone"
    if prev_text and gap_s <= 120.0 and _NOPE.match(t):
        return "corrected"                                      # "nope" used to fall through as "continued"
    if act == "correction" or kind in ("correction", "wrong", "why"):
        return "corrected"
    if act == "feeling" and re.search(r"dumb|stupid|useless|idiot|bruh|wtf|shut up|annoying|awful|terrible|hate", t, re.I):
        return "angry"
    if prev_text and gap_s <= 120.0 and len(_norm(t).split()) >= 2 and _norm(t) == _norm(prev_text):
        return "repeated"
    if _THANKS.match(t) or act == "praise":
        return "thanked"
    return "continued"


class MissLog:
    def __init__(self, path: Optional[str] = None, clock: Callable[[], float] = time.time):
        self.path, self.clock = path, clock
        self.turns: List[Dict[str, Any]] = []          # settled turns, oldest first
        self.open_turn: Optional[Dict[str, Any]] = None
        self._prev_text, self._prev_at = "", 0.0
        self._load()

    # ---- persistence
    def _load(self) -> None:
        if not self.path or not os.path.exists(self.path):
            return
        try:
            d = json.load(open(self.path, encoding="utf-8"))
            self.turns = [t for t in d.get("turns", []) if isinstance(t, dict)][-_KEEP:]
        except (OSError, ValueError):
            self.turns = []

    def save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            tmp = self.path + ".tmp"
            json.dump({"turns": self.turns[-_KEEP:]}, open(tmp, "w", encoding="utf-8"))
            os.replace(tmp, self.path)
        except OSError:
            pass

    def forget(self) -> None:
        self.turns, self.open_turn = [], None
        self.save()

    # ---- the guesses
    def forecast_for(self, act: str, topics: List[str]) -> Dict[str, Any]:
        """What the past says about this kind of line: the route that usually takes it, how it usually lands, whether it is usually slow. {} when there is too little to go on."""
        k = _key(act, topics)
        same = [t for t in self.turns if t.get("key") == k]
        if len(same) < _MIN_N:
            same = [t for t in self.turns if t.get("act") == act]            # fall back to the kind of line alone
        if len(same) < _MIN_N:
            return {}
        routes: Dict[str, int] = {}
        for t in same:
            routes[t.get("route", "?")] = routes.get(t.get("route", "?"), 0) + 1
        route, rn = max(routes.items(), key=lambda x: x[1])
        bad = sum(1 for t in same if t.get("reaction") in _BAD)
        slow = sum(1 for t in same if t.get("slow"))
        return {"route": route, "route_p": round(rn / len(same), 2), "reaction": "bad" if bad / len(same) >= 0.4 else "ok", "bad_p": round(bad / len(same), 2),
                "slow": slow / len(same) >= 0.5, "n": len(same)}

    def open(self, act: str, topics: List[str], now: Optional[float] = None) -> Dict[str, Any]:
        now = self.clock() if now is None else now
        self.open_turn = {"act": act or "?", "topics": [x.lower()[:30] for x in topics[:3]], "key": _key(act, topics), "forecast": self.forecast_for(act, topics), "at": now, "route": "", "took_s": 0.0}
        return self.open_turn

    def route(self, name: str, now: Optional[float] = None) -> None:
        """The handler that took the line (the first one to say anything counts)."""
        t = self.open_turn
        if t is not None and not t["route"] and name:
            t["route"] = name.strip("_")[:40]
            t["took_s"] = max(0.0, (self.clock() if now is None else now) - t["at"])

    # ---- the truth
    def settle(self, text: str, act: str, now: Optional[float] = None, kind: str = "") -> Optional[Dict[str, Any]]:
        """The next line says how the last answer landed. Scores the open turn and keeps it; returns it (None when nothing was open or nothing had answered)."""
        now = self.clock() if now is None else now
        t, self.open_turn = self.open_turn, None
        prev, prev_at = self._prev_text, self._prev_at
        self._prev_text, self._prev_at = text or "", now
        if t is None or not t["route"]:
            return None
        r = reaction_of(text, act, prev, now - prev_at, kind)
        f = t["forecast"]
        t["reaction"] = r
        t["slow"] = t["took_s"] > _SLOW_S
        t["miss"] = {"route": bool(f) and f["route"] != t["route"], "reaction": bool(f) and f["reaction"] == "ok" and r in _BAD, "slow": bool(f) and not f["slow"] and t["slow"]}
        t["bad"] = r in _BAD
        self.turns.append({k: t[k] for k in ("act", "topics", "key", "route", "took_s", "reaction", "slow", "miss", "bad", "at", "forecast")})
        del self.turns[:-_KEEP]
        self.save()
        return t

    # ---- how good it is at one thing
    def score_for(self, stems: List[str]) -> Tuple[int, int]:
        """(scored, went badly) over the turns whose route or topic holds one of `stems` ("remind", "media"): the evidence behind "how good are you at X"."""
        st = [s.lower() for s in stems if s]
        ts = [t for t in self.turns if str(t.get("route", "")) != "how_good" and any(s in str(t.get("route", "")).lower() or any(s in str(x) for x in (t.get("topics") or [])) for s in st)]
        return len(ts), sum(1 for t in ts if t.get("bad"))

    def how_good(self, what: str, stems: List[str], proven: int = 5) -> str:
        """In words, from the score only: few cases is said to be unproven, never guessed (P8, P9 in ideas-2026-12-06-more.md)."""
        n, bad = self.score_for(stems)
        if n == 0:
            return f"I haven't scored any {what} yet, so I can't say how good I am at it."
        if n < proven:
            return f"Unproven so far: I've scored only {n} {what}, and {bad} went badly. Ask me again when I've done more."
        ok = n - bad
        rate = ok / n
        verdict = "good" if rate >= 0.9 else "mostly fine" if rate >= 0.75 else "shaky" if rate >= 0.5 else "bad"
        return f"{verdict.capitalize()}: of the last {n} {what}, {ok} went right and {bad} went badly (you corrected me, repeated yourself, got angry or undid it)."

    # ---- calibration: how often the guesses made before acting were right
    def calibration(self) -> Dict[str, Any]:
        """Over the turns that had a forecast: how often the route guessed was the route taken, and -- split by what was expected -- how often an answer expected to
        land well went badly, and one expected to go badly was fine (P35, P36 in ideas-2026-12-06-more.md). The numbers a threshold for asking would be set from."""
        ts = [t for t in self.turns if t.get("forecast")]
        ok_exp = [t for t in ts if t["forecast"].get("reaction") == "ok"]
        bad_exp = [t for t in ts if t["forecast"].get("reaction") == "bad"]
        return {"n": len(ts), "route_right": sum(1 for t in ts if t["forecast"].get("route") == t.get("route")),
                "ok_expected": len(ok_exp), "ok_but_bad": sum(1 for t in ok_exp if t.get("bad")),
                "bad_expected": len(bad_exp), "bad_but_fine": sum(1 for t in bad_exp if not t.get("bad"))}

    def calibration_say(self) -> str:
        c = self.calibration()
        if c["n"] < 5:
            return (f"Too few to say: I've made {c['n']} forecast{'s' if c['n'] != 1 else ''} I could check. Before each answer I guess what will take the line and how you'll take it, "
                    "then score the guess against your next line.")
        s = f"Of {c['n']} guesses I could check, I named the right route {c['route_right']} times."
        if c["ok_expected"]:
            s += f" When I expected an answer to land well ({c['ok_expected']} times) it went badly {c['ok_but_bad']} time{'s' if c['ok_but_bad'] != 1 else ''}"
            s += " -- I'm overconfident there." if c["ok_but_bad"] / c["ok_expected"] >= 0.25 else "."
        if c["bad_expected"]:
            s += f" When I expected trouble ({c['bad_expected']} times) it was fine {c['bad_but_fine']} time{'s' if c['bad_but_fine'] != 1 else ''}"
            s += " -- I worry too much there." if c["bad_but_fine"] / c["bad_expected"] >= 0.5 else "."
        return s

    # ---- what ASH is unsure of
    def unsure(self, proven: int = 5) -> str:
        """"What are you unsure about?": the handlers that have taken too few lines to be proven, and those where the answers went badly most often -- from the score
        alone (P9 in ideas-2026-12-06-more.md). It was answered with the totals of what ASH holds."""
        by: Dict[str, List[Dict[str, Any]]] = {}
        for t in self.turns:
            r = str(t.get("route") or "")
            if r and r not in ("how_good", "decisions", "calibration", "unsure"):
                by.setdefault(r, []).append(t)
        if not by:
            return "I haven't scored any of my answers yet, so I can't say -- each one is scored by how you take it."
        def name(r):
            return "the language model" if r == "model" else r.replace("_", " ")
        thin = sorted((r for r, ts in by.items() if len(ts) < proven), key=lambda r: len(by[r]))
        shaky = sorted(((r, sum(1 for t in ts if t.get("bad")) / len(ts), len(ts)) for r, ts in by.items() if len(ts) >= proven), key=lambda x: -x[1])
        shaky = [(r, rate, n) for r, rate, n in shaky if rate >= 0.25]
        bits = []
        if shaky:
            bits.append("Shakiest: " + "; ".join(f"{name(r)} ({round(rate * 100)}% of {n} went badly)" for r, rate, n in shaky[:3]))
        if thin:
            bits.append("Unproven, too few to tell: " + ", ".join(f"{name(r)} ({len(by[r])})" for r in thin[:5]))
        if not bits:
            return f"Nothing stands out: every part of me that has answered at least {proven} times has gone well at least three times in four."
        return ". ".join(bits) + "."

    def speed(self, budget_s: float = _SLOW_S) -> str:
        """"How fast are you?" / "what's slow about you?": the typical time per route, from the scored turns, and which routes went over the budget (228 in
        ideas-2026-12-06-more.md). Measured, never guessed."""
        by: Dict[str, List[float]] = {}
        for t in self.turns:
            r = str(t.get("route") or "")
            if r:
                by.setdefault(r, []).append(float(t.get("took_s") or 0.0))
        if not by:
            return "I haven't timed any of my answers yet -- each one is timed once you answer back."
        def med(xs):
            xs = sorted(xs)
            return xs[len(xs) // 2]
        def name(r):
            return "the language model" if r == "model" else f"my {r.replace('_', ' ')} rule"
        rules = [x for r, xs in by.items() if r != "model" for x in xs]
        bits = []
        if rules:
            bits.append(f"My rules answer in about {med(rules):.1f} s (typical of {len(rules)})")
        if "model" in by:
            bits.append(f"the language model takes about {med(by['model']):.0f} s (typical of {len(by['model'])})")
        over = sorted(((r, sum(1 for x in xs if x > budget_s), len(xs)) for r, xs in by.items()), key=lambda x: -x[1] / x[2])
        over = [(r, k, n) for r, k, n in over if k]
        s = "; ".join(bits) + "."
        if over:
            s += f" Over {budget_s:.0f} s: " + ", ".join(f"{name(r)} {k} of {n} times" for r, k, n in over[:3]) + "."
        else:
            s += f" None went over {budget_s:.0f} s."
        return s[0].upper() + s[1:]

    def matrix(self, proven: int = 5) -> str:
        """"How are you doing across the board?": each route that has answered, green (under 10% went badly), yellow (under 25%) or red, and grey when unproven
        (242 in ideas-2026-12-06-more.md)."""
        by: Dict[str, List[Dict[str, Any]]] = {}
        for t in self.turns:
            r = str(t.get("route") or "")
            if r and r not in ("how_good", "decisions", "calibration", "unsure", "matrix", "speed", "to_model"):
                by.setdefault(r, []).append(t)
        if not by:
            return "I haven't scored any of my answers yet, so there's nothing to grade."
        cols: Dict[str, List[str]] = {"green": [], "yellow": [], "red": [], "unproven": []}
        for r, ts in sorted(by.items(), key=lambda x: -len(x[1])):
            nm = "the language model" if r == "model" else r.replace("_", " ")
            if len(ts) < proven:
                cols["unproven"].append(nm)
                continue
            rate = sum(1 for t in ts if t.get("bad")) / len(ts)
            cols["green" if rate < 0.10 else "yellow" if rate < 0.25 else "red"].append(f"{nm} ({len(ts) - sum(1 for t in ts if t.get('bad'))}/{len(ts)})")
        parts = [f"{k.capitalize()}: {', '.join(v[:6])}" for k, v in cols.items() if v]
        return "; ".join(parts) + "."

    def to_model(self, min_n: int = 3) -> str:
        """"What do you keep sending to the model?": the kinds of line (act and topic) that reached the language model most often -- each a candidate for a rule of its
        own (235 in ideas-2026-12-06-more.md). Kinds and topics only, never the words."""
        from collections import Counter
        c = Counter()
        for t in self.turns:
            if t.get("route") == "model":
                c[(str(t.get("act") or "?"), ", ".join(t.get("topics") or []) or "no clear topic")] += 1
        if not c:
            return "Nothing I've scored went to the language model -- my rules took all of it."
        top = c.most_common(3)
        s = "Most often to the language model: " + "; ".join(f"a {a} about {tp} ({n} times)" for (a, tp), n in top) + "."
        many = [f"a {a} about {tp}" for (a, tp), n in top if n >= min_n and tp != "no clear topic"]
        return s + (f" {many[0][0].upper() + many[0][1:]} has come up {top[0][1]} times -- that one should get a rule of its own." if many and top[0][1] >= min_n else "")

    # ---- the last decisions, in words
    _REACT = {"corrected": "you corrected me", "repeated": "you said it again", "angry": "you were annoyed", "undone": "you undid it", "thanked": "you thanked me", "continued": "you carried on"}

    def last_decisions(self, n: int = 5) -> str:
        """"Show your last 5 decisions": for each of the last lines, the kind of line it was read as, what took it (a rule by name, or the language model), how long it
        took, and how the person took the answer (232 in ideas-2026-12-06-more.md). Kinds and route names only, as everything here: never the words."""
        ts = [t for t in self.turns if t.get("route") and t.get("route") != "decisions"][-max(1, min(n, 10)):]
        if not ts:
            return "I haven't scored any decisions yet: each one is kept once your next line shows how it landed."
        parts = []
        for i, t in enumerate(reversed(ts), 1):
            r = str(t.get("route"))
            who = "the language model" if r == "model" else f"my {r.replace('_', ' ')} rule"
            took = float(t.get("took_s") or 0.0)
            parts.append(f"{i}) a {t.get('act', '?')} -> {who}" + (f", {took:.0f} s" if took >= 2 else "") + f"; {self._REACT.get(str(t.get('reaction')), 'no reaction')}")
        return f"My last {len(ts)}, newest first: " + "; ".join(parts) + "."

    # ---- where it misses
    def weak_spots(self, min_n: int = 3) -> List[Dict[str, Any]]:
        """Kinds of line and routes ranked by how often the answer went badly (a correction, a repeat, anger, an undo), with how often the forecast was wrong."""
        groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for t in self.turns:
            groups.setdefault(("line", t["key"]), []).append(t)
            groups.setdefault(("route", t["route"]), []).append(t)
        out = []
        for (kind, name), ts in groups.items():
            if len(ts) < min_n:
                continue
            bad = sum(1 for t in ts if t["bad"])
            surprise = sum(1 for t in ts if any(t["miss"].values()))
            if bad == 0 and surprise < 2:
                continue
            out.append({"kind": kind, "name": name, "n": len(ts), "bad": bad, "bad_rate": round(bad / len(ts), 2), "surprises": surprise, "slow": sum(1 for t in ts if t["slow"]),
                        "model": sum(1 for t in ts if t["route"] == "model")})
        return sorted(out, key=lambda x: (-x["bad_rate"] * min(1.0, x["n"] / 8.0), -x["bad"], -x["n"]))

    def describe_spot(self, w: Dict[str, Any]) -> str:
        if w["kind"] == "route":
            what = "the language model" if w["name"] == "model" else f"my {w['name']} handler"
            core = f"{what} took {w['n']} of your lines and {w['bad']} went badly"
        else:
            act, _, topic = w["name"].partition("|")
            what = f"{act}s" + (f" about {topic}" if topic else "")
            core = f"{what}: {w['n']} times, {w['bad']} went badly"
            if w["model"] >= max(2, w["n"] // 2):
                core += f", {w['model']} only the model could take"
        if w["slow"] >= 2:
            core += f", {w['slow']} slow"
        return core

    def report(self, top: int = 3) -> str:
        if len(self.turns) < 6:
            return f"I've only scored {len(self.turns)} of my own answers so far, too few to say where I miss. I keep a score after each one: whether you corrected me, repeated yourself, or carried on."
        spots = self.weak_spots()
        done = len(self.turns)
        bad = sum(1 for t in self.turns if t["bad"])
        head = f"Of my last {done} scored answers, {bad} went badly (you corrected me, repeated yourself, got angry or undid it)."
        if not spots:
            return head + " No kind of line stands out yet."
        top_spots = [w for w in spots if w["bad"] > 0][:top] or spots[:top]
        return head + " Weakest: " + "; ".join(self.describe_spot(w) for w in top_spots) + "."
