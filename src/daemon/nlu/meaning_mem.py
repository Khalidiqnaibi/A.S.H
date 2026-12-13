"""
src/daemon/nlu/meaning_mem.py

Labels of the memory front desk (memdesk.py) and, later, the manual / planning / learning features of 1 Dec, reached by MEANING (meaning.py merges this in). The builders turn a line into the canonical phrase
the handler's own parser understands, so a new wording needs no new regex.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip(" .?!,'\"")).strip()


def _topic_after(text: str) -> Optional[str]:
    m = re.search(r"\b(?:about|on|regarding|around|concerning|of)\s+(?P<t>[^?.!]{2,60})$", _clean(text), re.I)
    return _clean(m.group("t")) if m else None


def _memory(text: str) -> Optional[str]:
    t = _topic_after(text)
    if not t or re.match(r"^(?:me|myself|you|yourself|it|that|this|us)$", t, re.I):
        return None
    return f"what do you know about {t}"


SEEDS: Dict[str, List[str]] = {
    "memory_ask": ["what have you got stored about my project", "is there anything in your memory about pushdown automata", "what do you hold on logic gates", "tell me what you have kept about FPGAs",
                   "what have I taught you about pipes", "do you have anything saved about my brother", "what's in your memory on raspberry pi", "show me everything you remember about the chip project",
                   "what did I tell you about my conspiracy theory", "anything you've stored on compilers", "what notes and lessons do you have about stacks"],
    "manual_find": ["which command is for setting an alarm", "is there a command to find my files", "what's the command for taking notes", "which feature lets me ask about the weather", "how do I set a reminder",
                    "how can I see my projects", "how do I get a quiz on what I studied", "is there a way to control the music by voice"],
    "manual_list": ["list your features", "show me all your commands", "show section learning", "which sections does your manual have", "read me the sections of your manual", "give me the list of your commands by section"],
    "plan_breakdown": ["break this down into steps", "chunk this project into smaller tasks", "split the robot arm into steps", "can you divide this goal into smaller pieces", "plan the steps for building a weather station",
                       "cut this down into tasks I can do one at a time"],
    "plan_next": ["what's next", "what should I do next on the project", "which task is next", "what do I work on next"],
    "plan_blocking": ["what's blocking me", "what is holding me up on this project", "what is the bottleneck", "what's stopping me from going forward"],
    "plan_tick": ["I'm done with the first one", "tick off the second task", "finished the third step", "cross off the last one"],
    "plan_timebox": ["give each of those 25 minutes", "put twenty minutes on every task", "time box them at 30 minutes", "set each step to 45 minutes"],
    "plan_howlong": ["how long will this take", "how long will the project take", "how long is this going to take me"],
    "manual_export": ["export what you know", "export your manual to a markdown file", "save everything you know into one file", "write your manual and my lessons into a single file", "give me a file with all you know"],
}


def _find(text: str) -> Optional[str]:
    t = _clean(text)
    m = re.search(r"(?:command|way|feature|page)\s+(?:is\s+)?(?:for|to|that)\s+(?P<q>.+)$|how\s+(?:do|can|would)\s+(?:i|we)\s+(?P<q2>.+)$", t, re.I)
    q = _clean((m.group("q") or m.group("q2")) if m else "")
    return f"which command is for {q}" if q else None


def _section(text: str) -> Optional[str]:
    from ..selfaware import manualpages
    s = manualpages.find_section(text)
    return f"show section {s}" if s else "list your features"


BUILD: Dict[str, Callable[[str], Optional[str]]] = {"memory_ask": _memory, "manual_find": _find, "manual_list": _section, "manual_export": lambda t: "export what you know",
                                                 "plan_breakdown": lambda t: "break this down", "plan_next": lambda t: "what's next", "plan_blocking": lambda t: "what's blocking me",
                                                 "plan_tick": lambda t: (lambda m: f"done with the {m.group(1).lower()} one" if m else None)(re.search(r"\b(first|second|third|fourth|fifth|sixth|seventh|last)\b", t, re.I)),
                                                 "plan_timebox": lambda t: (lambda m: f"give each of those {m.group(1)} minutes" if m else None)(re.search(r"(\d{1,3})", t)), "plan_howlong": lambda t: "how long will this take"}
EFFECT: set = set()
SIBLINGS: List[set] = []
NONE: List[str] = [
    "I have a lot stored in my garage", "my brother keeps everything on his phone", "do you know where my keys are", "do you know what time it is", "I know a lot about cars",
    "what do you think of the new phone I bought", "what time do you have", "she remembers everything about that trip", "I have notes about the meeting on my desk",
    "how do I get to the airport from here", "how do I cook rice", "how do I lose weight", "how do I teach my dog to sit", "show me the list of groceries", "the manual for my washing machine is lost",
    "I broke my phone screen yesterday", "what's next on the playlist", "the next bus is at five", "we split the bill at dinner", "my project is blocking the whole road", "I finished the first season last night",
    "she gave each of the kids a cookie", "how long will the movie be", "what is next in the sequence two four six", "break the ice with a joke",
    "what have you been doing all day", "I keep my passwords in a notebook", "what do you want for dinner",
]
