"""
src/daemon/agenda/decide.py

JARVIS item 15 (documentation/ideas-2026-12-01c.md): a decision helper. "Should I learn Rust or Go", "help me choose between an Arduino and a Raspberry Pi": the options are pulled out of the line, what ASH actually HOLDS about each
(a lesson, something you told it) is laid side by side with the cues for and against each (cheaper, faster, easier ... / expensive, slow, hard ...), and your own constraints (what does not arrive where you live, your
budget) are checked against each. It does not choose for you and does not invent: with nothing held about either option and no constraint to check, it says nothing (None) and the line goes on to the model.

    parse_options(text)                     ["rust", "go"] | None
    facts_for(option, lessons, claims)      [(sentence, source)]
    lean(sentence)                          +1 for | -1 against | 0
    compose(options, facts, constraints)    the answer, or None when there is nothing to put beside the options
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

_LEAD = r"^\W*(?:(?:and|so|ok(?:ay)?|hey)[,\s]+)*(?:ash[,\s]+)?(?:please\s+)?"
_FRAMES = [
    re.compile(_LEAD + r"(?:should|shall|do|would)\s+(?:i|we)\s+(?:learn|use|pick|choose|get|buy|build|start\s+with|go\s+with|try|take|study|do|make)\s+(?P<a>.+?)\s+or\s+(?P<b>.+?)\W*$", re.I),
    re.compile(_LEAD + r"(?:help\s+me\s+)?(?:choose|decide|pick)\s+(?:between\s+)?(?P<a>.+?)\s+(?:and|or)\s+(?P<b>.+?)\W*$", re.I),
    re.compile(_LEAD + r"which\s+(?:is|one\s+is|would\s+be)\s+(?:better|best|easier|cheaper|faster)(?:\s+for\s+me)?[,:]?\s+(?P<a>.+?)\s+or\s+(?P<b>.+?)\W*$", re.I),
    re.compile(_LEAD + r"(?P<a>[\w'+# .-]{1,40}?)\s+or\s+(?P<b>[\w'+# .-]{1,40}?),?\s+which\s+(?:one\s+)?(?:should\s+i|is\s+better|would\s+you)\b.*$", re.I),
    re.compile(_LEAD + r"i\s+(?:can(?:'|no)?t|cannot|don'?t\s+know)\s+(?:decide|choose|pick)\s+(?:between\s+)?(?P<a>.+?)\s+(?:and|or)\s+(?P<b>.+?)\W*$", re.I),
    re.compile(_LEAD + r"(?:help\s+me\s+)?decide\s+whether\s+(?:to\s+)?(?:use\s+|learn\s+|buy\s+|build\s+|pick\s+)?(?P<a>.+?)\s+or\s+(?P<b>.+?)\W*$", re.I),
]
_ART = re.compile(r"^(?:a|an|the|some|my|to)\s+", re.I)
_POS = re.compile(r"\b(?:cheap(?:er)?|fast(?:er)?|easy|easier|simple|simpler|free|popular|beginner[- ]friendly|powerful|flexible|reliable|available|well[- ]supported|widely\s+used|lightweight|low[- ]power)\b", re.I)
_NEG = re.compile(r"\b(?:expensive|slow(?:er)?|hard(?:er)?|complex|difficult|steep|limited|rare|requires?|needs?|unavailable|discontinued|heavy|power[- ]hungry|niche|deprecated)\b", re.I)


def _clean(o: str) -> str:
    o = re.sub(r"\s+(?:for|in|on|with|to\s+use\s+for)\s+(?:this|my|the|our|a)\b.*$", "", str(o or "").strip(" .?!,"), flags=re.I)
    o = re.sub(r"^whether\s+(?:to\s+)?(?:use\s+|learn\s+|buy\s+|build\s+|pick\s+)?", "", o, flags=re.I)
    if len(o.split()) > 2:
        o = re.sub(r"^.+?\s+(?:with|using|from)\s+", "", o, count=1, flags=re.I)          # "the robot arm with servos" -> "servos"
    o = _ART.sub("", re.sub(r"\s+", " ", o.strip(" .?!,")))
    return _ART.sub("", o).strip().lower()


def parse_options(text: str) -> Optional[List[str]]:
    t = (text or "").strip()
    if not t or len(t.split()) > 22:
        return None
    for rx in _FRAMES:
        m = rx.match(t)
        if m:
            a, b = _clean(m.group("a")), _clean(m.group("b"))
            if a and b and a != b and 1 <= len(a.split()) <= 4 and 1 <= len(b.split()) <= 4 and not re.search(r"\b(?:i|you|we)\b", a + " " + b):
                return [a, b]
    return None


def _stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _mentions(sentence: str, option: str) -> bool:
    ws = [_stem(w) for w in re.findall(r"[a-z0-9+#]{2,}", option.lower())]
    s = sentence.lower()
    return bool(ws) and all(w in s for w in ws)


def facts_for(option: str, lessons: Dict[str, Dict[str, Any]], claims: Iterable[Dict[str, Any]] = ()) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for name, v in lessons.items():
        for sent in re.split(r"(?<=[.!?])\s+", str(v.get("summary", ""))):
            if sent.strip() and (_mentions(sent, option) or _mentions(name, option)):
                out.append((" ".join(sent.split())[:160], f"a lesson ({str(v.get('source', ''))[:24]})"))
                break
    for c in claims:
        if _mentions(str(c.get("text", "")) + " " + str(c.get("topic", "")), option):
            out.append((" ".join(str(c.get("text", "")).split())[:160], "what you told me"))
    return out[:3]


def lean(sentence: str) -> int:
    p, n = len(_POS.findall(sentence or "")), len(_NEG.findall(sentence or ""))
    return 1 if p > n else -1 if n > p else 0


def compose(options: List[str], facts: Dict[str, List[Tuple[str, str]]], constraints: Dict[str, str]) -> Optional[str]:
    if not any(facts.get(o) for o in options) and not any(constraints.get(o) for o in options):
        return None
    a, b = options[0], options[1]
    bits = [f"{a} or {b}."]
    held = []
    for o in options:
        fs = facts.get(o) or []
        held.append(f"{o}: " + (" / ".join(f"{s} ({src})" for s, src in fs[:2]) if fs else "nothing yet"))
    bits.append("What I hold -- " + "; ".join(held) + ".")
    for_, against = [], []
    for o in options:
        for s, _src in facts.get(o) or []:
            k = lean(s)
            (for_ if k > 0 else against if k < 0 else []).append(o)
    if for_ or against:
        bits.append("Leans: " + ("for " + ", ".join(dict.fromkeys(for_)) if for_ else "") + ("; against " + ", ".join(dict.fromkeys(against)) if against else "") + " -- from the wording of what I hold, not a verdict.")
    cs = [f"{o}: {constraints[o]}" for o in options if constraints.get(o)]
    if cs:
        bits.append("Your constraints -- " + " ".join(cs))
    missing = [o for o in options if not facts.get(o)]
    if missing:
        bits.append(f"I hold nothing on {' or '.join(missing)}; say “learn about {missing[0]}” and I'll look it up.")
    bits.append("It's your call: tell me “I'll go with …” and why, and I'll keep it.")
    return " ".join(bits)
