"""
src/daemon/memory/kept.py

One place that finds and forgets what ASH has learned: a lesson (learnweb's store) and the skill that was made for it. "Forget linux pipes" used to reach neither: the lessons were only
reachable by answering "is that right?" with no, and a skill whose name was the first word of what you said ("Linux") was deleted instead (29 Nov).

    candidates(subject, store, skills)   every lesson (and skill) whose NAME holds every word of the subject, best source first
    forget(cands, store, skills)         (what was forgotten, in words; an undo that puts it all back)
    describe(cand)                       'use linux pipes ad an ai agent (from google)'
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Cand:
    kind: str                  # "lesson" | "skill"
    name: str
    source: str = ""
    summary: str = ""


def _stems(text: str) -> List[str]:
    return [w[:5] for w in re.findall(r"[a-z0-9+#]{2,}", (text or "").lower())]


def holds(subject: str, name: str) -> bool:
    """Every word of `subject` is in `name` (so "linux pipes" is in "use linux pipes ad an ai agent", and is NOT in "linux")."""
    s, n = set(_stems(subject)), set(_stems(name))
    return bool(s) and s <= n


def same(subject: str, name: str) -> bool:
    s, n = set(_stems(subject)), set(_stems(name))
    return bool(s) and s == n


def candidates(subject: str, store, skills=None) -> List[Cand]:
    out: List[Cand] = []
    for k, v in (getattr(store, "items", None) or {}).items():
        if holds(subject, k):
            out.append(Cand("lesson", k, str(v.get("source", "")), str(v.get("summary", ""))))
    if skills is not None:
        have = {c.name for c in out}
        for k in (getattr(skills, "skills", None) or {}):
            # a skill is named for its whole phrase: only an exact one (or the skill made for a lesson being forgotten) is forgotten, never one that merely starts the same
            if k not in have and same(subject, k):
                out.append(Cand("skill", k))
    return out


def describe(c: Cand) -> str:
    return f"{c.name} ({c.source})" if c.source else c.name


def forget(cands: List[Cand], store, skills=None) -> Tuple[List[str], Callable[[], None]]:
    """Forget each; a lesson takes the skill that was made for it with it. Returns what was done, and an undo."""
    gone: List[str] = []
    old_items: Dict[str, Any] = {}
    old_skills: Dict[str, Any] = {}
    old_queue: List[str] = []
    for c in cands:
        if c.kind == "lesson" and c.name in store.items:
            old_items[c.name] = store.items.pop(c.name)
            gone.append(f"the lesson “{c.name}”")
            if c.name in store.queue:
                store.queue.remove(c.name)
                old_queue.append(c.name)
            for sk in [k for k in list(getattr(skills, "skills", None) or {}) if same(c.name, k)]:
                old_skills[sk] = skills.skills.pop(sk)
        elif c.kind == "skill" and skills is not None and c.name in skills.skills:
            old_skills[c.name] = skills.skills.pop(c.name)
            gone.append(f"the skill “{c.name}”")
    if gone:
        store.save()
        if skills is not None and old_skills:
            skills.save()

    def undo() -> None:
        store.items.update(old_items)
        store.queue.extend(q for q in old_queue if q not in store.queue)
        store.save()
        if skills is not None and old_skills:
            skills.skills.update(old_skills)
            skills.save()
    return gone, undo
