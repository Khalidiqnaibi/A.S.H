"""
src/daemon/recommender/kinds.py

The kinds, and where each one's state comes from. Both are built only from what ASH holds on this machine, so both work with no connection:

  additions  what ASH could be taught next. State: the wishes, what tasks needed and ASH could not do, the lines that had to go to the language model. Already have: every block and skill.
  steps      the next one to three steps toward a goal, or a fix for a step that went wrong. State: the steps the person says are done, the plans accepted lately, the last command.

Videos and code are not here yet: videos need a source of links, which is the one place the web is worth using, and only as an addition to what is already learned and kept locally.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, List, Sequence, Tuple

from .engine import Evidence
from .spec import Kind, registry

logger = logging.getLogger("ash.daemon.recommender.kinds")

KINDS = registry((
    Kind("additions", "feature", "Something ASH should be taught next, that people have asked for or that tasks needed and ASH could not do. Prefer what has the most evidence.",
         goal_required=False),
    Kind("steps", "step", "The next step toward the goal, or the likeliest cause and fix when a step went wrong. Small, concrete, in order, each checkable.",
         goal_required=True, goal_question="What are you trying to get done?", unsourced_ok=True),
))


def _have(rt: Any) -> List[str]:
    out: List[str] = []
    try:
        from ..compose import blocks
        for b in blocks.default().all():
            out.append(f"{b.name.replace('_', ' ')} {b.does}")
    except Exception:
        logger.debug("could not list blocks", exc_info=True)
    try:
        sk = rt._skills_obj()
        out.extend(str(n) for n in list(sk.skills))
    except Exception:
        pass
    return out


def additions_state(rt: Any) -> Tuple[List[Tuple[str, float]], List[str]]:
    ev: List[Tuple[str, float]] = []
    try:
        for w in list(getattr(getattr(rt, "wishes", None), "items", []) or []):
            ev.append((f"You asked me to be able to: {w['text']}", 2.0 + float(w.get("n", 1))))
    except Exception:
        logger.debug("wishes not read", exc_info=True)
    try:
        for what, n in rt._compose_store().top_missing(6):
            ev.append((f"Tasks needed this and I could not do it: {what}", float(n) + 1.0))
    except Exception:
        logger.debug("missing capabilities not read", exc_info=True)
    try:
        rows = list(getattr(getattr(rt, "unrouted", None), "rows", []) or [])[-300:]
        norm = Counter(re.sub(r"[^a-z0-9 ]+", "", str(r.get("text", "")).lower()).strip() for r in rows if r.get("text"))
        for text, n in norm.most_common(5):
            if n >= 2 and text:
                ev.append((f"Said {n} times and no rule took it: {text}", float(n)))
    except Exception:
        logger.debug("unrouted lines not read", exc_info=True)
    return ev, _have(rt)


_DONE = re.compile(r"\b(?:i(?:'ve|\s+have)?\s+(?:already\s+)?(?:done|finished|completed)|already\s+(?:done|did)|done\s+with)\s+(?P<d>[^.?!]{3,200})", re.I)


def done_in(text: str) -> List[str]:
    """Steps the person says are done, in the same line as the goal: 'what's next for the report, I've finished the outline'."""
    return [re.sub(r"\s+", " ", m.group("d")).strip(" ,;") for m in _DONE.finditer(text or "")]


def steps_state(rt: Any, goal: str, done: Sequence[str], broken: str = "") -> Tuple[List[Tuple[str, float]], List[str]]:
    ev: List[Tuple[str, float]] = []
    for d in done:
        ev.append((f"Done already: {d}", 3.0))
    if broken:
        ev.append((f"Reported wrong: {broken}", 5.0))
    try:
        store = rt._compose_store()
        for row in store._read(store.path, 40)[-5:]:
            if str(row.get("status", "")).startswith("accepted"):
                summary = str((row.get("plan") or {}).get("summary") or row.get("request") or "").strip()
                if summary:
                    ev.append((f"A task I set up for you lately: {summary}", 1.0))
    except Exception:
        logger.debug("plan store not read", exc_info=True)
    try:
        last = getattr(rt, "_last_cmd", None)
        if last and last[0]:
            ev.append((f"The last thing you had me do: {last[0]}", 1.0))
    except Exception:
        pass
    return ev, list(done)
