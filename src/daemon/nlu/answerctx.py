"""
src/daemon/nlu/answerctx.py

The context every answer reads. Before the model is asked anything, ASH knows:

    emotions   the person (frustrated / tired / low / upbeat / ok -- from how the last answers landed and what they just said), ASH itself (its own mood, feelings.py: cheer and energy, the BMO side), and the room
               (the overall tone of the last few lines: tense / calm / upbeat)
    forecast   what the past says about this kind of line (misslog.py): which route takes it, whether it usually lands badly, whether it is slow
    needs      what ASH lacks for this line: the subjects it holds nothing on (the Reading's gaps) and the subjects it keeps getting wrong

and what follows from them, by rule, so the same state always gives the same behaviour:

    brief      the person is frustrated or tired: short and plain, at most two sentences, no jokes
    ask_first  past answers to this kind of line went badly (40% or more, five or more cases) and the model would take it: one short clarifying question is better than a confident guess
    offer      a need worth looking up is named, never looked up by itself

`note()` is the line the model is given (a style and honesty brief, never a script); `trim()` applies `brief` to a reply. Nothing here speaks; it only shapes what is said and records why.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

_NEG = re.compile(r"\b(?:useless|stupid|dumb|idiot|hate|awful|terrible|annoying|wrong|broken|slow|sucks?|wtf|bruh|ugh|angry|stressed|worried|sad|tired|exhausted|bored|upset|fail(?:ed|s|ing)?|bad|worst)\b", re.I)
_POS = re.compile(r"\b(?:thanks?|great|awesome|nice|perfect|love|cool|good|amazing|happy|excited|brilliant|well\s+done|nailed|works?)\b", re.I)
_TIRED = re.compile(r"\b(?:tired|exhausted|sleepy|drained|burnt?\s*out|can'?t\s+think|long\s+day)\b", re.I)
_ANGRY = re.compile(r"\b(?:useless|stupid|dumb\s*ass|dumbass|idiot|wtf|bruh|shut\s+up|so\s+annoying|hate\s+(?:this|you|it))\b", re.I)


@dataclass
class Context:
    user: str = "ok"                       # frustrated | tired | low | upbeat | ok
    ash: str = "neutral"                   # ASH's own mood label (feelings.label), or neutral
    room: str = "calm"                     # tense | calm | upbeat
    forecast: dict = field(default_factory=dict)
    needs: List[str] = field(default_factory=list)
    brief: bool = False
    ask_first: bool = False
    offer: str = ""

    def note(self) -> str:
        """What the model is told about the state, in a line or two ('' when nothing needs saying)."""
        bits: List[str] = []
        if self.brief:
            bits.append("The person sounds " + ("frustrated" if self.user == "frustrated" else "tired") + ": answer in at most two short plain sentences, no jokes, no filler.")
        if self.ask_first:
            bits.append("Answers to this kind of request have often gone wrong; if you are not sure what they mean, ask one short question instead of guessing.")
        if self.room == "tense" and not self.brief:
            bits.append("The mood around is tense: stay calm and plain.")
        if self.ash in ("sleepy", "bored", "grumpy", "low") and not self.brief:
            bits.append(f"Your own mood is {self.ash}: it may show lightly in your tone, never in the facts.")
        return ("[Context: " + " ".join(bits) + "]") if bits else ""

    def trim(self, text: str) -> str:
        """`brief` applied: the first two sentences of a longer reply. A list stays whole: it is the answer, not padding."""
        if not self.brief or not text:
            return text
        from ..voice.speech import list_lines
        if list_lines(text):
            return text
        parts = [p for p in re.split(r"(?<=[.!?])(?<!\b\d\.)(?<!\b\d\d\.)\s+", text.strip()) if p]      # "1." and "12." are markers, not sentences
        return " ".join(parts[:2]) if len(parts) > 2 else text

    def trace(self) -> str:
        f = self.forecast
        return (f"user {self.user}, me {self.ash}, room {self.room}; " + (f"forecast {f['route']} (bad {int(f['bad_p'] * 100)}% of {f['n']})" if f else "no forecast yet")
                + (f"; needs {', '.join(self.needs[:3])}" if self.needs else ""))


def user_mood(text: str, recent_reactions: Sequence[str]) -> str:
    """From what was just said and how the last answers landed."""
    if _ANGRY.search(text or ""):
        return "frustrated"
    bad = sum(1 for r in list(recent_reactions)[-5:] if r in ("corrected", "repeated", "angry", "undone"))
    if bad >= 2:
        return "frustrated"
    if _TIRED.search(text or ""):
        return "tired"
    if _NEG.search(text or ""):
        return "low"
    if _POS.search(text or ""):
        return "upbeat"
    return "ok"


def room_tone(lines: Sequence[str]) -> str:
    """The overall tone of the last few lines: more negative words than positive ones is tense."""
    neg = sum(len(_NEG.findall(x or "")) for x in list(lines)[-8:])
    pos = sum(len(_POS.findall(x or "")) for x in list(lines)[-8:])
    return "tense" if neg >= 2 and neg > pos else ("upbeat" if pos >= 2 and pos > neg else "calm")


def build(text: str, gaps: Sequence[str] = (), recent_lines: Sequence[str] = (), misslog: Any = None, feelings: Any = None, now: Optional[float] = None, act: str = "", topics: Sequence[str] = ()) -> Context:
    c = Context()
    reacts = [t.get("reaction", "") for t in (getattr(misslog, "turns", None) or [])[-5:]]
    c.user = user_mood(text, reacts)
    c.room = room_tone(list(recent_lines) + [text])
    try:
        lab = str(feelings.label(now)) if feelings is not None else ""
        c.ash = lab.lower() if lab.lower() in ("sleepy", "bored", "grumpy", "low", "happy", "delighted", "loved") else "neutral"
    except Exception:
        c.ash = "neutral"
    if misslog is not None:
        try:
            c.forecast = dict(misslog.forecast_for(act, list(topics))) if act else {}
            weak = [w["name"].partition("|")[2] for w in misslog.weak_spots() if w["kind"] == "line" and w["bad"] >= 2 and "|" in w["name"]]
            c.needs = [g for g in list(gaps)[:3]] + [w for w in weak if w and w not in gaps][:2]
        except Exception:
            c.needs = list(gaps)[:3]
    else:
        c.needs = list(gaps)[:3]
    f = c.forecast
    c.brief = c.user in ("frustrated", "tired")
    c.ask_first = bool(f) and f.get("n", 0) >= 5 and f.get("bad_p", 0.0) >= 0.4 and f.get("route") == "model"
    c.offer = c.needs[0] if c.needs and gaps else ""
    return c
