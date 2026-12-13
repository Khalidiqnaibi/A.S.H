"""
src/daemon/nlu/meaning_ctl.py

Labels for the control-and-hearing package (ideas 2026-12-01b items 26, 27, 29, 30), reached by MEANING (meaning.py merges this in, as it does meaning_more.py).

  ctl_why      "Why do you do it in the window?", "you just didn't go back", "you didn't type it, you just typed it without clicking the search bar" -- about the last control action
  ctl_repeat   "keep pressing up until you see IWR"
  read_last    "read me that list"        read_screen  "what's on the screen" / "read me what's on the screen"
  face_mood    "make a happy face" (and "make a hubby face": the mood word is put right by sound)
Each builder gives the canonical phrase the handler (ctlbridge.py) or the existing rule understands. NONE: ordinary talk with the same words.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional

from ..devices import ctlmore


def _fixed(p: str) -> Callable[[str], Optional[str]]:
    return lambda text: p


_COMPLAINT = re.compile(r"\b(?:you\s+(?:keep|kept|are|were|just|said|say|saying|write|wrote|writing|didn'?t|did\s+not|made|make|making)|why\s+(?:are|do|did|is)\s+you|hallucinat\w*|mak(?:e|es|ing)\s+(?:things|stuff)\s+up|"
                        r"i\s+(?:didn'?t|did\s+not)\s+(?:ask|tell|say))\b", re.I)


def _read(phrase: str) -> Callable[[str], Optional[str]]:
    """'what's on the screen' by meaning -- but a COMPLAINT that mentions the screen ('why are you saying something that you didn't write on the screen', 'you keep saying stuff that is not on the screen')
    is about ASH's own words, not a request to read it (2 Dec 13:36-13:37: 'I can't read anything on the screen right now.' x3)."""
    return lambda text: None if _COMPLAINT.search(text or "") else phrase


def _repeat(text: str) -> Optional[str]:
    r = ctlmore.repeat_parse(text)
    return f"keep pressing {r[0]} until you see {r[1]}" if r else None


def _mood(text: str) -> Optional[str]:
    c = ctlmore.mood_face(text)
    return f"make a {c[0]} face" if c and len(c) == 1 else None


SEEDS: Dict[str, List[str]] = {
    "ctl_why": ["why do you do it in the window", "why did you press that", "you just didn't go back", "you didn't type it, you just typed it without clicking the search bar", "why did you click there",
                "you didn't click the search bar first", "that is not what I meant, you pressed the wrong thing"],
    "ctl_repeat": ["keep pressing up until you see IWR", "keep hitting down until you reach settings", "press the down arrow until you see the pause button", "keep pressing tab until you find the search box",
                   "keep clicking next until you see chapter five"],
    "read_last": ["read me that list", "read that list out to me", "can you read the list again", "read out the list you just made", "say that list out loud"],
    "read_screen": ["what's on the screen", "read me what's on the screen", "read the screen to me", "tell me what the screen says", "read out whatever the screen says right now"],
    "face_mood": ["make a happy face", "make a hubby face", "give me a sad face", "do an angry face", "pull a surprised face", "show me a sleepy look"],
}
BUILD: Dict[str, Callable[[str], Optional[str]]] = {
    "ctl_why": _fixed("why did you do that"), "ctl_repeat": _repeat, "read_last": _read("read me that list"), "read_screen": _read("read me what's on the screen"), "face_mood": _mood,
}
EFFECT = {"ctl_repeat"}
SIBLINGS = [{"read_last", "read_screen"}, {"ctl_why", "ctl_repeat"}]
NONE: List[str] = [
    "why do you think the page loads so slowly", "I didn't go to the gym today", "you didn't tell me about the party", "why did you leave so early yesterday", "I just typed the whole report in one go",
    "keep pressing on with the project until it is done", "the list on the fridge is long", "I read the list to my mom", "what's on tv tonight", "what's on your mind", "the screen on my phone is cracked",
    "she made a sad face when she heard", "he pulled a funny face in the photo", "I could see the happy look on his face", "my face looks tired today",
]
