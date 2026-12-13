"""
src/daemon/companion/affect.py

The sentiment classifier is a language model fine-tuned on reviews: given "learn from my notes", "diagnosis" or "up arrow" it answers -0.999 or +0.97 with full confidence, and ASH wrote that into the episode as the
person's mood (3 Dec, 50 episodes: every command and question was extreme, unrelated to its words), and into the concepts as their valence. A reading of how someone feels needs something in the words that carries
feeling. gate(text, sentiment) returns the classifier's answer only when the line has an affect word (a feeling, an insult, praise, thanks, a swear word, an exclamation) and otherwise says neutral; a
classifier answer on a line with one is shrunk when it is longer than five words and mixed (it is a review model, not a person).
"""

from __future__ import annotations

import re
from typing import Any, Dict

_AFFECT = re.compile(
    r"\b(?:love|loved|hate|hated|like|liked|enjoy|awesome|great|good|nice|amazing|perfect|excellent|brilliant|wonderful|fantastic|cool|sweet|thanks|thank|thx|please|sorry|"
    r"bad|worse|worst|terrible|awful|horrible|useless|stupid|dumb|dumbass|idiot|idiotic|annoying|annoyed|angry|mad|furious|sad|upset|tired|bored|stressed|happy|glad|excited|"
    r"worried|scared|afraid|hopeless|frustrat\w*|disappoint\w*|wow|bruh|ugh|damn|shit|fuck\w*|crap|hell|wtf|lol|haha\w*|pathetic|ridiculous|broken|wrong|sucks?|suck|sick|miss|proud|fun|funny|boring|nope|"
    r"enough|shut\s+up|stop\s+it|good\s+job|well\s+done|nice\s+one)\b", re.I)


def has_affect(text: str) -> bool:
    t = text or ""
    return bool(_AFFECT.search(t)) or t.count("!") >= 1 and len(t.split()) <= 8


def gate(text: str, sentiment: Dict[str, Any]) -> Dict[str, Any]:
    """The classifier's reading, or neutral when the words carry no feeling."""
    s = dict(sentiment or {})
    if not s:
        return s
    if not has_affect(text):
        return {"sentiment": "neutral", "confidence": 1.0, "gated": True}
    if len((text or "").split()) > 5:
        try:
            s["confidence"] = min(float(s.get("confidence", 0.0) or 0.0), 0.7)       # a review model is sure of everything: a long mixed line is never certain
        except (TypeError, ValueError):
            pass
    return s
