"""
src/daemon/nlu/dialogue.py

M5 of documentation/design-2026-12-01-mind-as-the-driver.md: the conversation as one thing you can see and that obeys two rules.

    pending(rt, now)       every question of ASH's that is waiting for an answer, from the places the runtime keeps them (a dozen attributes, each its own shape), as one list:
                           [{"kind", "ask", "options", "left_s"}], expired ones left out. The person could not tell what a "yes" would do (2 Dec 13:34: 'Keep what you learned' answered a four-minute-old 'Forget them?').
    card(rt, now)          what the conversation card shows: the subjects, the last reading, the claim in play, what is waiting for an answer and for how long, the last thing said
    Asker(clock)           "ask at most one question, never twice in a row": ok(key) is False while the same question was asked in the last two minutes or ASH's last line was itself a question a moment ago
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

# attribute -> (kind, ttl seconds, how to read (age, text) from its value)
def _t(v, i):
    try:
        return float(v[i])
    except Exception:
        return 0.0


def _names(v):
    try:
        return ", ".join(str(n) for n in list(v[0])[:3])
    except Exception:
        return "what I just learned"


_SOURCES = [
    ("_learn_pending", "keep", 180.0, lambda v: _t(v, 1), lambda v: f"Keep {_names(v)}? (yes keeps, no forgets)", ("yes", "no")),
    ("_forget_pending", "forget", 60.0, lambda v: _t(v, 1), lambda v: f"Forget {len(v[0])} lesson{'s' if len(v[0]) != 1 else ''}?", ("yes", "no")),
    ("_dym", "did you mean", 60.0, lambda v: _t(v, 1), lambda v: f"Did you mean “{v[0]}”?", ("yes", "no")),
    ("_plan_pending", "plan", 180.0, lambda v: _t(v, 2), lambda v: f"Go ahead with the plan for {str(v[0])[:60]}?", ("yes", "no")),
    ("_proposal_pending", "teach", 300.0, lambda v: _t(v, 2), lambda v: f"Is “{str(v[0])[:60]}” the same as {v[1]}?", ("yes", "no")),
    ("_recommend_pending", "search", 180.0, lambda v: _t(v, 1), lambda v: f"Open a search for {str(v[0])[:60]}?", ("yes", "no")),
    ("_pipe_pending", "pipe", 180.0, lambda v: _t(v, 2), lambda v: f"Run “{str(v[0])[:60]}”?", ("yes", "no")),
    ("_page_pending", "page", 180.0, lambda v: _t(v, 2), lambda v: "Open it?", ("yes", "no")),
    ("_gap_offer", "learn", 180.0, lambda v: _t(v, 1), lambda v: f"I hold nothing on {v[0]}. Look it up so I can answer better?", ("yes", "no")),
    ("_memdesk_pending", "which", 180.0, lambda v: _t(v, 1), lambda v: "Which store do you mean?", ()),
    ("_install_offer", "install", 180.0, lambda v: float(v.get("at", 0.0)), lambda v: "Download " + ", ".join(v.get("names", [])[:3]) + "?", ("yes", "no")),
    ("_role_offer", "relation", 120.0, lambda v: float(v.get("at", 0.0)), lambda v: f"Is {v.get('n')} your {v.get('r')}?", ("yes", "no")),
    ("_jarvis_pending", "offer", 180.0, lambda v: float(v.get("at", 0.0)), lambda v: f"Should I {str(v.get('what', 'do that'))[:60]}?", ("yes", "no")),
]


def pending(rt: Any, now: float) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for attr, kind, ttl, when, ask, options in _SOURCES:
        v = getattr(rt, attr, None)
        if not v:
            continue
        try:
            age = now - when(v)
            if when(v) <= 0.0 or age > ttl or age < -5.0:
                continue
            out.append({"kind": kind, "ask": ask(v), "options": list(options), "left_s": int(max(0.0, ttl - age)), "age": age, "attr": attr})
        except Exception:
            continue
    dp = getattr(rt, "_doing_pending", None)
    if isinstance(dp, dict) and 0.0 <= now - float(dp.get("at", 0.0) or 0.0) <= 180.0:
        out.append({"kind": str(dp.get("kind", "action")), "ask": f"Go ahead with {dp.get('kind', 'that')}?", "options": ["yes", "no"], "left_s": int(180.0 - (now - float(dp["at"]))),
                    "age": now - float(dp["at"]), "attr": "_doing_pending"})
    return sorted(out, key=lambda p: p["left_s"])


def newest_only(rt: Any, text: str, now: float) -> Optional[Dict[str, Any]]:
    """A bare yes or no answers the LAST question ASH asked, never an older one still waiting (2 Dec: "Keep what you learned" answered a four-minute-old
    "Forget them?"). When more than one offer is open, the older ones are closed before any handler sees the answer. Returns the one left, or None."""
    from . import yesno
    if not (yesno.is_yes(text) or yesno.is_no(text)):
        return None
    open_ = [p for p in pending(rt, now) if p.get("options")]
    if len(open_) < 2:
        return open_[0] if open_ else None
    keep = min(open_, key=lambda p: p["age"])
    for p in open_:
        if p is not keep:
            try:
                setattr(rt, p["attr"], None)
            except Exception:
                pass
    return keep


def card(rt: Any, now: Optional[float] = None) -> Dict[str, Any]:
    now = rt.clock() if now is None else now
    rd = getattr(rt, "_last_reading", None)
    claim = None
    try:
        claim = rt._tstack.claim() if getattr(rt, "_tstack", None) is not None else None
    except Exception:
        claim = None
    why = getattr(rt, "_last_why", None) or {}
    lessons, today = [], ""
    try:
        from ..agenda import debrief
        from ..learn import study
        st = rt._learn_store()
        since = debrief.day_start(now)
        lessons = [{"name": n, "summary": " ".join(str(v.get("summary", "")).split())[:140], "source": str(v.get("source", ""))[:40], "today": float(v.get("at", 0) or 0) >= since}
                   for n, v in list(st.items.items())[-12:]][::-1]
        today = debrief.build(now, st.items, rt._claims().all(), study.due(st, now), study.score(st))
    except Exception:
        pass
    return {"topics": list(getattr(rt, "_topic_stack", ()) or ())[:5], "reading": rd.brief() if rd is not None else "", "act": getattr(rd, "act", "") if rd is not None else "",
            "claim": claim, "pending": pending(rt, now), "last_said": str(getattr(rt, "_last_out", "") or "")[:240], "route": str(why.get("kind", "")),
            "claims": [{"text": c["text"], "kind": c.get("kind"), "status": c.get("status")} for c in (rt._claims().all()[:5] if hasattr(rt, "_claims") else [])],
            "lessons": lessons, "today": today,
            "lecture": ({"on": True, "lines": rt._lecture.count} if getattr(rt, "_lecture", None) is not None else {"on": False, "lines": 0})}


class Asker:
    """Ask at most one question, never twice in a row."""

    def __init__(self, clock: Callable[[], float] = time.time, same_s: float = 120.0, gap_s: float = 20.0):
        self.clock, self.same_s, self.gap_s = clock, same_s, gap_s
        self.last: Dict[str, float] = {}
        self.last_question_at = -1e12

    def ok(self, key: str) -> bool:
        now = self.clock()
        if now - self.last.get(key, -1e12) < self.same_s:
            return False
        if now - self.last_question_at < self.gap_s:
            return False
        return True

    def asked(self, key: str) -> None:
        now = self.clock()
        self.last[key] = now
        self.last_question_at = now
