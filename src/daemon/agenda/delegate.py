"""
src/daemon/agenda/delegate.py

JARVIS items 11 and 12 (documentation/ideas-2026-12-01c.md): hand over a goal, get a result.

11  Research goals. "Look into FPGA projects with parts I can get here and tell me tomorrow." The goal is kept, run as a job (jobs.py) with learnweb gathering (the same method as "learn about X": your
    own history, then the web when online, then the offline pack), within a BUDGET of lookups; online only because the goal was handed over, every request on the network record (net.py). The result is
    a note with its sources and a one-line summary, said at the next free moment (or tomorrow morning when that was asked) through the attention gate. "What are you working on" lists them.
12  Web watchers. "Tell me when this page changes": a url (the page in front, or one said), a check interval (never under 10 minutes), a stop condition (a day by default, or "stop watching"), ONE
    notification, then it ends. Online only, each check on the network record. (Local things -- a download, a program closing, the battery -- are watch.py's.)

    Goals(path, clock).add(text, due=None, budget=3) / .next_due(now) / .status()
    run_goal(goal, store, fetch, history, teach, embed) -> {"note": ..., "summary": ..., "sources": [...], "used": n}
    WebWatchers(clock).add(url, what, interval_s, stop_s) / .due(now) / .check(w, fetch) -> line | None
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

MIN_INTERVAL_S = 600.0
DAY = 86400.0

_RESEARCH = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:can|could|would)\s+you\s+|please\s+)*(?:look\s+(?:in)?to|research|dig\s+into|find\s+out\s+about|investigate)\s+(?!(?:is|was|are|were|has|had|can|will)\b)(?P<g>.+?)(?:\s+and\s+(?:tell|let|get\s+back\s+to)\s+(?:me|us)\b.*)?\s*[.!]?\s*$", re.I)
_WHEN = re.compile(r"\b(tomorrow|tonight|this\s+evening|later|in\s+the\s+morning|when\s+you\s+(?:have|are\s+done|finish))\b", re.I)


def parse_goal(text: str) -> Optional[Dict[str, Any]]:
    """The goal and when the answer is wanted, from 'look into X and tell me tomorrow'. None for a line that hands over no goal."""
    t = (text or "").strip()
    m = _RESEARCH.match(t)
    if not m or len(t.split()) < 3:
        return None
    goal = re.sub(r"\s+", " ", m.group("g")).strip(" .,")
    if re.match(r"(?:is|was|are|were|has|had|can|will|it|that|this)\b", goal, re.I):
        return None
    w = _WHEN.search(t)
    return {"goal": goal, "when": (w.group(1).lower() if w else "")}


def due_at(when: str, now: float) -> float:
    d = datetime.fromtimestamp(now)
    if when in ("tomorrow", "in the morning"):
        return datetime.combine(d.date() + timedelta(days=1), datetime.min.time()).timestamp() + 9 * 3600
    if when in ("tonight", "this evening"):
        return datetime.combine(d.date(), datetime.min.time()).timestamp() + 19 * 3600 if d.hour < 19 else now
    return now


def wants_goal(text: str) -> bool:
    """A goal handed over: the work AND a report-back clause ("... and tell me tomorrow"). Plain "look into X" stays learnweb's."""
    return parse_goal(text) is not None and bool(re.search(r"\b(?:tell|let|get\s+back\s+to|report\s+back)\b", text or "", re.I))


class Goals:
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
            json.dump(self.items[-30:], open(self.path + ".tmp", "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(self.path + ".tmp", self.path)
        except OSError:
            pass

    def add(self, goal: str, when: str = "", budget: int = 3) -> Dict[str, Any]:
        now = self.clock()
        g = {"id": int(now * 1000) % 10**9, "goal": goal, "asked": now, "due": due_at(when, now), "budget": budget, "used": 0, "state": "queued", "note": "", "summary": "", "sources": [], "said": False}
        self.items.append(g)
        self.save()
        return g

    def ready(self, now: float) -> Optional[Dict[str, Any]]:
        """A finished goal whose time has come and which has not been said."""
        return next((g for g in self.items if g["state"] == "done" and not g["said"] and now >= g["due"]), None)

    def status(self) -> str:
        live = [g for g in self.items if g["state"] in ("queued", "running", "waiting")]
        done = [g for g in self.items if g["state"] == "done" and not g["said"]]
        bits = [f"{g['goal'][:50]} ({g['state']}, {g['used']}/{g['budget']} lookups)" for g in live] + [f"{g['goal'][:50]} (ready for you)" for g in done]
        return ("Goals you handed me: " + "; ".join(bits) + ".") if bits else ""


class _Budget:
    """A fetch that stops after N lookups: the rest is queued by learnweb as if offline."""
    def __init__(self, fetch: Optional[Callable[[str], str]], n: int):
        self.fetch, self.n, self.used = fetch, n, 0

    def __call__(self, q: str) -> str:
        from ..learn import learnweb
        if self.fetch is None or self.used >= self.n:
            raise learnweb.NoConnection()
        self.used += 1
        return self.fetch(q)


def run_goal(goal: Dict[str, Any], store, fetch, history, teach=None, embed=None) -> Dict[str, Any]:
    """Gather what ASH can on the goal within its budget, keep it as lessons (the Learned pane, so it can be forgotten), and write the note with sources."""
    from ..learn import learnweb
    b = _Budget(fetch, int(goal.get("budget", 3)))
    out = learnweb.learn(goal["goal"], store, b, history, teach=teach, embed=embed)
    goal["used"] = b.used
    sources = []
    lines = []
    for c in out.get("saved", []):
        g = (out.get("gists") or {}).get(c)
        src = (g[1] if isinstance(g, (list, tuple)) and len(g) > 1 else (store.items.get(c, {}).get("source") or "?"))
        text = (store.items.get(c, {}).get("summary") or "")[:200]
        sources.append(f"{c}: {src}")
        lines.append(f"{c} -- {text}")
    waiting = list(out.get("queued", []))
    goal["note"] = "\n".join(lines)
    goal["sources"] = sources
    if lines:
        goal["summary"] = f"On “{goal['goal']}”: I looked up {len(lines)} thing{'s' if len(lines) != 1 else ''} -- " + "; ".join(l.split(" -- ")[0] for l in lines[:3]) + ". The note has the sources."
        goal["state"] = "done"
    elif waiting:
        goal["summary"] = ""
        goal["state"] = "waiting"                           # offline: queued, and learnweb drains the queue when the network is back
    else:
        goal["summary"] = f"I found nothing usable on “{goal['goal']}”."
        goal["state"] = "done"
    out["goal"] = goal
    return out


# ---- 12: web watchers -------------------------------------------------------------------------------------------------------------------------
class WebWatchers:
    def __init__(self, clock: Callable[[], float] = time.time, max_n: int = 5):
        self.clock, self.max_n = clock, max_n
        self.items: List[Dict[str, Any]] = []

    def add(self, url: str, what: str, interval_s: float = 1800.0, stop_s: float = DAY, appears: str = "") -> Optional[Dict[str, Any]]:
        if len([w for w in self.items if w["state"] == "on"]) >= self.max_n:
            return None
        now = self.clock()
        w = {"url": url, "what": what, "interval": max(MIN_INTERVAL_S, interval_s), "until": now + stop_s, "next": now, "base": None, "appears": appears.lower(), "state": "on", "checks": 0}
        self.items.append(w)
        return w

    def due(self, now: float) -> List[Dict[str, Any]]:
        for w in self.items:
            if w["state"] == "on" and now > w["until"]:
                w["state"] = "expired"
        return [w for w in self.items if w["state"] == "on" and now >= w["next"]]

    def check(self, w: Dict[str, Any], fetch: Callable[[str, str], Optional[str]], now: float) -> Optional[str]:
        """One check (a GET on the network record). The ONE notification when the condition holds; None otherwise. A failed fetch is not a change."""
        w["next"] = now + w["interval"]
        w["checks"] += 1
        try:
            body = fetch(w["url"], "watching a page you asked about")
        except Exception:
            body = None
        if body is None:
            return None
        if w["appears"]:
            if w["appears"] in body.lower():
                w["state"] = "done"
                return f"{w['what']}: “{w['appears']}” is now on the page."
            return None
        h = hashlib.sha1(re.sub(r"\s+", " ", body).encode("utf-8", "ignore")).hexdigest()
        if w["base"] is None:
            w["base"] = h
            return None
        if h != w["base"]:
            w["state"] = "done"
            return f"{w['what']} has changed."
        return None

    def stop_all(self) -> int:
        n = 0
        for w in self.items:
            if w["state"] == "on":
                w["state"] = "stopped"
                n += 1
        return n

    def status(self) -> str:
        on = [w for w in self.items if w["state"] == "on"]
        return ("Watching: " + "; ".join(f"{w['what']} (every {int(w['interval'] // 60)} min)" for w in on) + ".") if on else ""
