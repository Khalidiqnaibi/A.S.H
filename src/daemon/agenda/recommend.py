"""
src/daemon/agenda/recommend.py

S8 of documentation/plan-2026-11-30-remaining.md: "recommend me a video". From what the person is studying -- the lesson they keep missing in the quiz, else the one they learned last -- a YouTube search for
"<topic> explained" is OFFERED; only on a yes is the search opened (through the search handler, which is online only when asked and on the record). Nothing is fetched to pick the topic and no video is
invented: ASH says what it would search for and why.

    topic(store, now)     (name, why) | None
    query(name)           "<name> explained"
"""

from __future__ import annotations

from typing import Optional, Tuple


def topic(store, now: float) -> Optional[Tuple[str, str]]:
    best, best_key, why = None, None, ""
    for name, v in store.items.items():
        q = v.get("quiz") or {}
        miss = int(q.get("wrong", 0)) - int(q.get("right", 0))
        key = (miss > 0, miss, float(v.get("at", 0) or 0))
        if best_key is None or key > best_key:
            best, best_key = name, key
            why = f"you've missed it in the quiz {int(q.get('wrong', 0))} time{'s' if int(q.get('wrong', 0)) != 1 else ''}" if miss > 0 else "it's the last thing you learned"
    return (best, why) if best else None


def query(name: str) -> str:
    return f"{name} explained"
