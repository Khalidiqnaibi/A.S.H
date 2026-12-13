"""
src/daemon/memory/memdesk.py

The memory front desk (ideas-2026-12-01, items 1-4). Eleven doors led into what ASH keeps, each with its own wording and its own store. Every question about WHAT ASH HOLDS comes here first:

    parse(text)                      ("know"|"think", topic) or None -- "what do you know / remember / hold / keep / have about X", "what have you got on X", "what do you think about X"
    stores(rt, now)                  [{"key","label","count","names"}] what is held, per store, with counts
    ask_which(stores)                "I hold 3 things you taught me (...), 2 notes ... Which?"
    choose(text, stores)             a number, an ordinal or a store's name -> the store (or None)
    listing(rt, store, now)          what one store holds, said
    answer(rt, topic)                one answer through knowabout.gather, with where it came from ("" when nothing is held)
    note_for(topic, parts)           what the model is told when the question is "what do you think about X"

It leaves alone what other handlers own: "what did you learn" (learnweb's short status), tidy / forget lines, and "about me / yourself".
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from . import knowabout

_Q = r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:so|and|ok(?:ay)?|but|now|tell\s+me)[,\s]+)*"
_VERB = r"(?:know|remember|hold|keep|store|have\s+stored|have\s+kept|have\s+in\s+(?:your\s+)?memory|have\s+got|got)"
_KNOW = [re.compile(_Q + r"(?:what|which)\s+(?:all\s+)?(?:do|can|did|are)\s+you\s+(?:now\s+)?" + _VERB + r"(?:\s+(?:about|of|on|regarding|around)\s+(?P<t>.{2,60}?))?\W*$", re.I),
         re.compile(_Q + r"(?:what|which)\s+(?:all\s+)?(?:do\s+you\s+)?(?:have|hold|keep|got)\s+(?:you\s+)?(?:got\s+|stored\s+|kept\s+|in\s+memory\s+)?(?:about|on|regarding)\s+(?P<t>.{2,60}?)\W*$", re.I),
         re.compile(_Q + r"what\s+have\s+you\s+(?:got|kept|stored|saved)(?:\s+(?:about|on|regarding)\s+(?P<t>.{2,60}?))?\W*$", re.I),
         re.compile(_Q + r"what\s+(?:is|'s)\s+(?:in\s+)?your\s+memory\s+(?:about|on|of)\s+(?P<t>.{2,60}?)\W*$", re.I),
         re.compile(_Q + r"what\s+have\s+i\s+(?:taught|told)\s+you\s+(?:about|on|of)\s+(?P<t>.{2,60}?)\W*$", re.I)]
_THINK = re.compile(_Q + r"(?:what|how)\s+(?:do|did|would|d)\s+you\s+(?:think|feel|reckon)\s+(?:about|of|on|regarding)\s+(?P<t>.{2,80}?)\W*$|"
                    + _Q + r"what(?:'s|\s+is|\s+are)\s+(?:your\s+(?:take|opinion|view|thoughts?)\s+(?:on|about|of))\s+(?P<t2>.{2,80}?)\W*$", re.I)
_SELF = {"me", "myself", "yourself", "you", "ash", "a.s.h", "the user", "us", "it", "that", "this", "them", "him", "her", "everything", "anything", "all", "stuff", "things", "now", "today", "life"}
_NOT_TOPIC = re.compile(r"^(?:me|myself|yourself|you|us|my\s+(?:life|day|self)|your\s*self|the\s+time|time)\b", re.I)


def parse(text: str) -> Optional[Tuple[str, str]]:
    t = (text or "").strip()
    if not t or len(t.split()) > 18:
        return None
    if re.search(r"\b(?:lear\w*|lern\w*|taught)\b", t, re.I) and not _THINK.match(t):
        return None                                  # "what did you learn about X" (any spelling) is the learning handler's
    m = _THINK.match(t)
    if m:
        topic = (m.group("t") or m.group("t2") or "").strip(" .?!")
        if topic and topic.lower() not in _SELF and not _NOT_TOPIC.match(topic):
            return "think", topic
        return None
    for rx in _KNOW:
        m = rx.match(t)
        if m:
            topic = (m.group("t") or "").strip(" .?!")
            low = topic.lower()
            if topic and (low in _SELF or _NOT_TOPIC.match(low)):
                return None                          # about me / yourself: the people and self-knowledge rules answer those
            return "know", topic
    topic = knowabout.topic_of(t)
    return ("know", topic) if topic else None


def _learned_rows(rt: Any, now: float) -> List[Dict[str, Any]]:
    from ..learn import learned
    try:
        return learned.rows(rt._learn_store(), rt._skills_obj(), now)
    except Exception:
        return []


def stores(rt: Any, now: float) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    rs = _learned_rows(rt, now)
    if rs:
        out.append({"key": "learned", "label": "things you taught me", "count": len(rs), "names": [r["name"] for r in rs]})
    try:
        notes = [str(getattr(n, "said", "")) for n in (getattr(getattr(rt, "notes", None), "items", None) or [])]
    except Exception:
        notes = []
    if notes:
        out.append({"key": "notes", "label": "notes", "count": len(notes), "names": [n[:40] for n in notes[-3:]]})
    try:
        people = [str((p or {}).get("name") or "") for p in list((getattr(getattr(getattr(rt, "wonder", None), "kb", None), "people", {}) or {}).values())]
        people = [p for p in people if p]
    except Exception:
        people = []
    if people:
        out.append({"key": "people", "label": "people you told me about", "count": len(people), "names": people[:4]})
    try:
        pr = list((getattr(getattr(rt, "projects", None), "items", None) or {}).keys())
    except Exception:
        pr = []
    if pr:
        out.append({"key": "projects", "label": "projects", "count": len(pr), "names": pr[:4]})
    try:
        from ..selfaware import manual
        n = len(manual.ENTRIES)
    except Exception:
        n = 0
    if n:
        out.append({"key": "manual", "label": "pages about myself", "count": n, "names": []})
    return out


def ask_which(ss: List[Dict[str, Any]]) -> str:
    if not ss:
        return "I'm not holding anything yet: no lessons, notes or people. Teach me with “learn how to ...” or say “note that ...”."
    bits = []
    for i, s in enumerate(ss, 1):
        nm = f" ({', '.join(s['names'][:3])})" if s["names"] else ""
        bits.append(f"{i}. {s['count']} {s['label']}{nm}")
    return "I hold " + "; ".join(bits) + ". Which one -- say the number or the name?"


_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_ALIASES = {"learned": ("learn", "taught", "lesson", "teach"), "notes": ("note",), "people": ("people", "person", "who"), "projects": ("project",), "manual": ("manual", "pages", "myself", "yourself", "about you")}


def choose(text: str, ss: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    t = (text or "").strip().lower().strip(" .!?")
    m = re.match(r"^(?:the\s+|number\s+|no\.?\s*|#\s*)?(\d{1,2}|first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|one|two|three|four|five)(?:\s+one)?$", t)
    if m:
        w = m.group(1)
        n = int(w) if w.isdigit() else _ORD.get(w)
        return ss[n - 1] if n and 1 <= n <= len(ss) else None
    if len(t.split()) > 6:
        return None
    for s in ss:
        if any(a in t for a in _ALIASES.get(s["key"], ())):
            return s
    return None


def listing(rt: Any, s: Dict[str, Any], now: float) -> str:
    k = s["key"]
    if k == "learned":
        rs = _learned_rows(rt, now)
        lines = [f"{r['n']}. {r['name']} -- {r['source'] or 'unknown source'}" for r in rs[:10]]
        more = f" ...and {len(rs) - 10} more." if len(rs) > 10 else ""
        return "From what you taught me (and what I learned): " + "; ".join(lines) + more + " Say “forget number 2” to drop one."
    if k == "notes":
        return "From your notes: " + "; ".join(str(getattr(n, "said", ""))[:80] for n in rt.notes.items[-8:]) + "."
    if k == "people":
        return "From the people you told me about: " + ", ".join(s["names"]) + (" ..." if s["count"] > len(s["names"]) else "") + "."
    if k == "projects":
        return "From your projects: " + rt.projects.say_all().replace("Your projects: ", "")
    return "From my manual: " + str(s["count"]) + " pages about what I can do. Say “what can you do” or “list your features”."


def answer(rt: Any, topic: str) -> str:
    parts = knowabout.gather(rt, topic)
    if not parts:
        return ""
    src = sorted({p[0].split(",")[0] for p in parts})
    return knowabout.say(topic, parts) + " (from: " + "; ".join(src) + ")"


def note_for(topic: str, parts: List[Tuple[str, str]]) -> str:
    if not parts:
        return ""
    held = " | ".join(f"{s}: {t}" for s, t in parts)
    return (f"What you already hold about {topic}, from your own memory (use it, say where it came from, do not invent more): {held}")[:900]
