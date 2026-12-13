"""
src/daemon/learn/lessons.py

Learning made useful (ideas-2026-12-01 items 16-19):

    three(summary)               (lines, rest): what it is, one example, one prerequisite -- and the rest of the text, kept for "more"
    asks_more(text)              "more", "tell me more", "go on"
    strip_ideas(problem)         ("how to use FPGAs", True) for "... and list me ideas for projects"
    ideas(text, maker)           project ideas from a lesson's text and the maker profile (parts on hand, budget, what cannot be got)
    teach_topic(text)            X for "teach me X" / "teach me about X" / "teach me how to X"
    asks_status(text)            "memory status", "how much do you hold"
    status_line(rt)              one line: lessons, notes, people, rules, "3 unreviewed"
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

_EX = re.compile(r"\b(?:for example|for instance|such as|e\.g\.|like a|imagine)\b", re.I)
_PRE = re.compile(r"\b(?:requires?|needs?|depends? on|based on|built (?:on|from)|prerequisite|before you|first learn|assumes?|builds on|made (?:of|from)|uses?)\b", re.I)


def _sentences(s: str) -> List[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", s or "").strip()) if len(x.strip()) > 8]


def three(summary: str) -> Tuple[List[str], str]:
    ss = _sentences(summary)
    if len(ss) < 4:
        return [], ""
    picks = [("What it is", ss[0])]
    ex = next((x for x in ss[1:] if _EX.search(x)), None)
    pre = next((x for x in ss[1:] if _PRE.search(x) and x != ex), None)
    for label, x in (("Example", ex), ("Needs", pre)):
        if x:
            picks.append((label, x))
    for x in ss[1:]:                                   # fewer than three found: the next plain sentences fill in
        if len(picks) >= 3:
            break
        if all(x != p[1] for p in picks):
            picks.append(("Also", x))
    used = {p[1] for p in picks}
    return [f"{a}: {b[:200]}" for a, b in picks], " ".join(x for x in ss if x not in used)


_MORE = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|yes|yeah|sure|please)[,\s]+)*(?:more|tell\s+me\s+more|go\s+on|continue|the\s+rest|and\s+the\s+rest|what\s+else)\W*$", re.I)


def asks_more(text: str) -> bool:
    return bool(_MORE.match((text or "").strip()))


_IDEAS = re.compile(r"\s*(?:,\s*)?(?:and\s+)?(?:then\s+)?(?:list|give|suggest|generate|show|make)\s+(?:me\s+)?(?:a\s+list\s+of\s+)?(?:some\s+)?(?:project\s+)?ideas\b.*$", re.I)


def strip_ideas(problem: str) -> Tuple[str, bool]:
    m = _IDEAS.search(problem or "")
    if not m:
        return problem, False
    return (problem[:m.start()].strip(" ,"), True)


def ideas(text: str, maker: Any = None, n: int = 4) -> str:
    """Ideas for projects from what a lesson says and what the user can build with: the parts they have first, never what they said cannot be got."""
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z+#-]{3,}", text or "") if w.lower() not in
             ("this", "that", "with", "which", "from", "their", "there", "these", "those", "have", "been", "also", "into", "such", "than", "when", "what", "where")]
    topic = next((w for w in words if w[0].isupper() or w.isupper()), words[0] if words else "it")
    have = list((getattr(maker, "d", None) or {}).get("have", [])) if maker is not None else []
    cant = list((getattr(maker, "d", None) or {}).get("cant", [])) if maker is not None else []
    budget = (getattr(maker, "d", None) or {}).get("budget") if maker is not None else None
    base = [f"a blinking pattern controller using {topic}", f"a tiny logger that records a sensor with {topic}", f"a game of reaction time built on {topic}", f"a home-made timer or alarm with {topic}",
            f"a small display showing live data from {topic}", f"a remote switch for a lamp using {topic}"]
    out = []
    for i, b in enumerate(base[:n]):
        if have:
            b += f" (from your {have[i % len(have)]})"
        out.append(f"{i + 1}. {b}")
    tail = []
    if budget:
        tail.append(f"kept under your budget of {budget}")
    if cant:
        tail.append("nothing that needs " + ", ".join(cant[:2]) + ", which you can't get")
    return "Project ideas: " + "; ".join(out) + (" -- " + ", ".join(tail) if tail else "") + "."


_TEACH = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please)[,\s]+)*teach\s+me\s+(?:about\s+|how\s+to\s+|how\s+)?(?P<t>[\w .'+#-]{3,60}?)\W*$", re.I)


def teach_topic(text: str) -> Optional[str]:
    m = _TEACH.match((text or "").strip())
    return m.group("t").strip() if m else None


_STATUS = re.compile(r"^\W*(?:(?:hey\s+)?ash[,\s]+)?(?:(?:ok(?:ay)?|so|and|please)[,\s]+)*(?:(?:what(?:'s|\s+is)\s+)?(?:the\s+)?(?:status\s+of\s+(?:your|my)\s+memory|memory\s+status)|how\s+much\s+(?:do\s+you\s+)?(?:hold|remember|have\s+(?:stored|kept))|(?:give\s+me\s+)?a\s+memory\s+(?:status|summary))\W*$", re.I)


def asks_status(text: str) -> bool:
    return bool(_STATUS.match((text or "").strip()))


def status_line(rt: Any) -> str:
    try:
        items = rt._learn_store().items
        unrev = sum(1 for v in items.values() if not (v.get("quiz") or {}).get("at"))
    except Exception:
        items, unrev = {}, 0
    notes = len(getattr(getattr(rt, "notes", None), "items", None) or [])
    try:
        people = len(getattr(getattr(getattr(rt, "wonder", None), "kb", None), "people", {}) or {})
    except Exception:
        people = 0
    rules = len(getattr(getattr(rt, "logic", None), "rules", None) or [])
    return (f"I hold {len(items)} lesson{'s' if len(items) != 1 else ''}, {notes} note{'s' if notes != 1 else ''}, {people} {'person' if people == 1 else 'people'}, {rules} rule{'s' if rules != 1 else ''}"
            + (f", {unrev} unreviewed" if unrev else "") + ".")
