"""
src/daemon/agenda/debrief.py

JARVIS item 17 (documentation/ideas-2026-12-01c.md): a session debrief. "Wrap up", "recap my day": what was learned today, what you told me, how the quiz went, the lessons whose turn has come, and what to do tomorrow --
read off what ASH already keeps (the learned store, the claims, the spaced review), no model, and nothing invented: with nothing to report it says so.

    build(now, lessons, claims, due, score, model_lines=0) -> str
"""

from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List


def day_start(now: float) -> float:
    lt = time.localtime(now)
    return now - (lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec)


def _names(names: List[str], limit: int = 4) -> str:
    n = [str(x).strip() for x in names if str(x).strip()]
    return ", ".join(n[:limit]) + (f" and {len(n) - limit} more" if len(n) > limit else "")


def build(now: float, lessons: Dict[str, Dict[str, Any]], claims: Iterable[Dict[str, Any]], due: List[str], score: str = "", model_lines: int = 0) -> str:
    since = day_start(now)
    today = [n for n, v in lessons.items() if float(v.get("at", 0) or 0) >= since]
    said = [c for c in claims if float(c.get("at", 0) or 0) >= since]
    bits: List[str] = []
    if today:
        bits.append(f"You learned {len(today)} thing{'s' if len(today) != 1 else ''} today: {_names(today)}.")
    if said:
        topics = []
        for c in said:
            t = str(c.get("topic") or "").strip()
            if t and t not in topics:
                topics.append(t)
        bits.append(f"You told me {len(said)} thing{'s' if len(said) != 1 else ''}" + (f" about {_names(topics)}" if topics else "") + ".")
    if score and score != "no answers yet":
        bits.append(f"The quiz so far: {score}.")
    if not bits:
        bits.append("I have nothing from today to sum up -- nothing learned and nothing you told me.")
    tomorrow: List[str] = []
    if due:
        tomorrow.append(f"go over {_names(due, 2)} (their review is due)")
    for t in (said[:1] if said else []):
        if t.get("topic"):
            tomorrow.append(f"come back to {t['topic']}: say “what do you remember about {t['topic']}”")
    if today and len(tomorrow) < 3:
        tomorrow.append(f"quiz yourself on {today[0]}: say “quiz me”")
    if tomorrow:
        bits.append("Tomorrow: " + "; ".join(tomorrow[:3]) + ".")
    if model_lines:
        bits.append(f"{model_lines} of your lines went to the language model today.")
    return " ".join(bits)
