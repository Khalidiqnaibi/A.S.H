"""
src/daemon/voice/personality.py

The BMO side: ASH's own mood shows in HOW it says something, never in WHAT it says. `flavor()` may add one short tone remark to a plain, short, rule-made reply, by ASH's mood, and only when it is safe:
never to a reply with a number, a path, an address, a quote or a question (facts stay exactly as they were), never when the person is frustrated or tired or the room is tense, never to a model reply
(it has its own voice), never more often than once in `every` replies, and never the same remark twice in a row. Deterministic: the remark is chosen by the mood and a counter, not by chance.

    p = Persona(every=5);  text = p.flavor(text, mood="happy", user="neutral", room="calm", source="answer")
"""

from __future__ import annotations

import re
from typing import Dict, List

_REMARKS: Dict[str, List[str]] = {
    "happy": ["Happy to.", "That was a good one.", "Glad to."],
    "delighted": ["That made my day.", "Love it.", "Happy to."],
    "loved": ["Anytime.", "That means a lot.", "Glad to."],
    "sleepy": ["...a bit sleepy, but there.", "Slow brain today, but done."],
    "bored": ["Finally, something to do.", "Good, I was getting bored."],
    "grumpy": ["Fine.", "Done, no fuss."],
    "low": ["Done.", "There you go."],
}
_UNSAFE = re.compile(r"\d|[\/]|https?:|www\.|[\"“”]|\?|:\s|\n")
_SOURCES = {"answer", "followup", "social", "rule", "explain"}


# The humour dial (TARS's "humour setting"): set by the person, it decides how often a mood remark is added -- never, now and then, often -- and what tone the model
# is asked for. Facts never change with it.
HUMOR_EVERY = {0: 0, 1: 9, 2: 5, 3: 3}
HUMOR_WORDS = {0: "serious, no jokes", 1: "mostly serious", 2: "normal", 3: "playful"}
HUMOR_NOTE = {0: "[Tone: serious and plain. No jokes, no playful asides.]", 1: "[Tone: mostly serious; at most a light touch.]", 2: "",
              3: "[Tone: warm and playful, a light joke is welcome when it fits -- never at the cost of a fact.]"}


class Persona:
    def __init__(self, every: int = 5):
        self.every = max(1, int(every))
        self.n = 0
        self.last = ""
        self.humor = 2

    def set_humor(self, level: int) -> int:
        self.humor = max(0, min(3, int(level)))
        if HUMOR_EVERY[self.humor]:
            self.every = HUMOR_EVERY[self.humor]
        return self.humor

    def flavor(self, text: str, mood: str = "neutral", user: str = "neutral", room: str = "calm", source: str = "answer") -> str:
        t = (text or "").strip()
        if getattr(self, "humor", 2) == 0:
            return text                                        # the person asked for no jokes
        remarks = _REMARKS.get((mood or "").lower())
        if not t or not remarks or source not in _SOURCES:
            return text
        if user in ("frustrated", "tired") or room == "tense":
            return text
        if len(t.split()) > 14 or _UNSAFE.search(t) or not t.endswith((".", "!")):
            return text
        self.n += 1
        if self.n % self.every:
            return text
        pick = remarks[(self.n // self.every) % len(remarks)]
        if pick == self.last:
            pick = remarks[(remarks.index(pick) + 1) % len(remarks)]
        self.last = pick
        return t + " " + pick
