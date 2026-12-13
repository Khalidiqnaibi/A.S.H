"""
src/daemon/learn/missdrive.py

Misses that drive action: the miss ledger (misslog.py) says WHERE ASH is weak; this turns repeated weak spots into things to do.

    needs(log)                      the list of what to get better at, from the score: subjects it keeps getting wrong, kinds of line that go badly, routes that fail; each with a reason
    describe_needs(log)             'what should you get better at' in words (what it will do about it included)
    Drive.maybe_ask(now)            a repeated weak subject becomes ONE question for the person (a 'term' wonder through the existing wonder flow: asked at a quiet moment, answered into
                                    memory, never re-asked once answered or waved off); rate limited (a gap between questions, a daily cap), only subjects ASH does not already hold
    cases(log) / write_cases(path)  regression cases from repeated misses: the KIND of line and the topic only (a synthetic line is built from them, never the person's words); tests/replay_day.py
                                    --cases runs them

Only kinds, topics, route names and counts are read (that is all misslog keeps). Topics that look private (a path, an address, a number, a long string) are never turned into a question or a case.
No model, no network.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Dict, List, Optional

MIN_BAD = 2                       # a subject must have gone badly this many times before it is worth a question
GAP_S = 3 * 3600.0                # between two questions from the score
DAY_CAP = 2                       # questions from the score in one day
_PRIVATE = re.compile(r"[\\/@:]|\d{3,}|\.\w{2,4}$|https?|www\.", re.I)

# a synthetic line for each kind of line: the kind and the topic stand in for what was said
_TEMPLATES = {
    "question": "what do you know about {t}",
    "command": "can you help me with {t}",
    "statement": "I was thinking about {t}",
    "feeling": "I feel strange about {t} today",
    "correction": "no that is not right about {t}",
    "chatter": "so about {t}",
}


def safe_topic(t: str) -> bool:
    t = (t or "").strip()
    return 2 <= len(t) <= 30 and not _PRIVATE.search(t) and len(t.split()) <= 3


def _split(name: str):
    act, _, topic = name.partition("|")
    return act, topic


def needs(log: Any, min_bad: int = MIN_BAD) -> List[Dict[str, Any]]:
    """What to get better at, most pressing first: {kind: topic|line|route, name, act, topic, bad, n, why}."""
    out: List[Dict[str, Any]] = []
    try:
        spots = log.weak_spots()
    except Exception:
        return out
    seen = set()
    for w in spots:
        if w["bad"] < min_bad:
            continue
        if w["kind"] == "route":
            out.append({"kind": "route", "name": w["name"], "act": "", "topic": "", "bad": w["bad"], "n": w["n"], "why": log.describe_spot(w)})
            continue
        act, topic = _split(w["name"])
        if topic and safe_topic(topic):
            if topic in seen:
                continue
            seen.add(topic)
            out.append({"kind": "topic", "name": w["name"], "act": act, "topic": topic, "bad": w["bad"], "n": w["n"], "why": log.describe_spot(w)})
        elif not topic:
            out.append({"kind": "line", "name": w["name"], "act": act, "topic": "", "bad": w["bad"], "n": w["n"], "why": log.describe_spot(w)})
    return out


def describe_needs(log: Any, known: Optional[Callable[[str], bool]] = None, top: int = 3) -> str:
    if len(getattr(log, "turns", [])) < 6:
        return "I've scored too few of my answers to say yet what I should get better at. Correct me when I'm wrong and it builds up."
    ns = needs(log)
    if not ns:
        return "Nothing stands out: no subject or kind of line has gone badly more than once. I'd rather you told me when I'm off."
    topics = [n for n in ns if n["kind"] == "topic"][:top]
    parts: List[str] = []
    if topics:
        parts.append("subjects I keep getting wrong: " + ", ".join(f"{n['topic']} ({n['bad']} of {n['n']})" for n in topics))
        unknown = [n["topic"] for n in topics if known is None or not known(n["topic"])]
        if unknown:
            parts.append("I hold nothing on " + " and ".join(unknown[:2]) + ", so I'll ask you about " + ("it" if len(unknown[:2]) == 1 else "them") + " at a quiet moment")
    others = [n for n in ns if n["kind"] != "topic"][:2]
    if others:
        parts.append("also " + "; ".join(n["why"] for n in others))
    return "What I should get better at: " + "; ".join(parts) + "."


def cases(log: Any, min_bad: int = MIN_BAD) -> List[Dict[str, Any]]:
    """Regression cases from repeated misses: the kind of line and topic, with a synthetic line. Never the person's words."""
    out, seen = [], set()
    for n in needs(log, min_bad):
        if n["kind"] == "route":
            continue
        act = n["act"] if n["act"] in _TEMPLATES else "question"
        topic = n["topic"]
        line = _TEMPLATES[act].format(t=topic) if topic else _TEMPLATES[act].format(t="that")
        if line in seen:
            continue
        seen.add(line)
        out.append({"act": act, "topic": topic, "line": line, "bad": n["bad"], "n": n["n"]})
    return out


def write_cases(log: Any, path: str) -> int:
    """Keep the cases (merged with any already there, by line); returns how many are on file."""
    try:
        have = json.load(open(path, encoding="utf-8")).get("cases", []) if os.path.exists(path) else []
    except (OSError, ValueError):
        have = []
    by = {c.get("line"): c for c in have if isinstance(c, dict) and c.get("line")}
    for c in cases(log):
        by[c["line"]] = c
    keep = list(by.values())[-60:]
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        json.dump({"cases": keep}, open(tmp, "w", encoding="utf-8"), indent=1)
        os.replace(tmp, path)
    except OSError:
        pass
    return len(keep)


class Drive:
    """Turns a repeated weak subject into one question, at most DAY_CAP a day and GAP_S apart."""

    def __init__(self, log: Any, wonder: Any = None, kb: Any = None, path: Optional[str] = None):
        self.log, self.wonder, self.kb, self.path = log, wonder, kb, path
        self.asked: Dict[str, float] = {}       # topic -> when
        self._load()

    def _load(self) -> None:
        try:
            if self.path and os.path.exists(self.path):
                self.asked = {str(k): float(v) for k, v in json.load(open(self.path, encoding="utf-8")).get("asked", {}).items()}
        except (OSError, ValueError, TypeError):
            self.asked = {}

    def _save(self) -> None:
        if not self.path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            json.dump({"asked": self.asked}, open(self.path, "w", encoding="utf-8"))
        except OSError:
            pass

    def holds(self, topic: str) -> bool:
        kb = self.kb
        try:
            return bool(kb is not None and (kb.term_known(topic) or kb.person_known(topic)))
        except Exception:
            return False

    def maybe_ask(self, now: float) -> Optional[str]:
        """Raise one question about the most pressing subject ASH holds nothing on; returns the topic asked about, or None."""
        if self.wonder is None:
            return None
        recent = sorted(self.asked.values())
        if recent and now - recent[-1] < GAP_S:
            return None
        if sum(1 for t in recent if now - t < 86400.0) >= DAY_CAP:
            return None
        for n in needs(self.log):
            topic = n["topic"]
            if n["kind"] != "topic" or topic in self.asked or self.holds(topic):
                continue
            q = f"I keep getting things about {topic} wrong. In a few words, what is {topic} to you?"
            try:
                w = self.wonder.raise_wonder("term", topic, q, key="miss:" + topic.lower(), data={"term": topic, "from_miss": True}, now=now, source="misslog")
            except Exception:
                return None
            self.asked[topic] = now
            self._save()
            return topic if w is not None else None
        return None
